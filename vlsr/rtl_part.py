"""A block given as Verilog, measured on the flow our own cells went through, and handed to ``vlsr circuit``.

    vlsr circuit mac:int8 --rtl my_mac.v --top my_mac --ports a=x,w=y,c=sum_in,y=sum_out,clk=clock --tie rst=0

Four steps: Yosys reads the design; Icarus checks it against exact results, and a design that computes something else is refused; a 4 x 4 mesh of our cell with it inside is synthesized,
placed and routed on NanGate45 at 3.138 ns; the routed gates are simulated with and without cell delays and OpenSTA reads the switching. The scripts are those of
physical/openroad/number_formats, so the numbers stand beside our block g32 of data/number_formats/nangate45_format_blocks.json. ``CONTRACT`` says what the module must do.
Needs Docker (image openroad/orfs) and Icarus Verilog; nothing else in VLSR does.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from vlsr._resources import resource_path
from vlsr.circuit_parts import PartError

# block: role -> (direction, bits)
PORTS = {"mac:int8": {"a": ("input", 8), "w": ("input", 8), "c": ("input", 32), "y": ("output", 32), "clk": ("input", 1)}}
CONTRACT = {"mac:int8": "y = c + a * w: a and w signed 8 bits, c and y signed 32 bits, wrapping. clk only if it has registers: any number up to 8, a new operation every clock, a, w and c given in the same one"}
PERIOD_NS, MOST_REGISTERS = 3.138, 8
YOSYS = "/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys"
LIB = "/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
ZEROS = {0.25: "quarter_zeros", 0.5: "half_zeros", 0.75: "three_quarters_zeros"}


def image() -> str:
    return os.environ.get("VLSR_ORFS_IMAGE", "openroad/orfs:latest")


def missing() -> Optional[str]:
    """What to install, in one line, or None."""
    need = []
    if not shutil.which("docker"):
        need.append("Docker, then: docker pull openroad/orfs")
    elif subprocess.run(["docker", "image", "inspect", image()], capture_output=True).returncode:
        need.append(f"the OpenROAD image (4 GB): docker pull {image()}")
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        need.append("Icarus Verilog 12 or newer: apt install iverilog, or brew install icarus-verilog")
    return "--rtl needs " + "; and ".join(need) if need else None


def _pairs(text: Optional[str], what: str) -> Dict[str, str]:
    out = {}
    for item in filter(None, (text or "").split(",")):
        name, eq, value = item.partition("=")
        if not (eq and re.fullmatch(r"[A-Za-z_]\w*", name.strip()) and re.fullmatch(r"[\w']+", value.strip())):
            raise PartError(f"{what} {item!r}: write NAME=VALUE, separated by commas")
        out[name.strip()] = value.strip()
    return out


def _docker(work: Path, script: str, log: str, **env: str) -> None:
    """One script inside the image, with ``work`` at /w. What it writes belongs to you afterwards."""
    end = f"; s=$?; chown -R {os.getuid()}:{os.getgid()} /w; exit $s"
    ran = subprocess.run(["docker", "run", "--rm", *(x for k, v in env.items() for x in ("-e", f"{k}={v}")), "-v", f"{work}:/w", image(), "bash", "-c", f"cd /w; ({script}) > /w/{log} 2>&1{end}"], capture_output=True, text=True)
    if ran.returncode:
        said = (work / log).read_text().strip().splitlines() if (work / log).is_file() else []
        why = next((line for line in said if "ERROR" in line), said[-1] if said else ran.stderr.strip()[-300:])
        raise PartError(f"{why.replace('/w/src/', '')} (whole log: {work / log})")


def _connect(ports: Mapping[str, Mapping[str, Any]], block: str, top: str, names: Mapping[str, str], ties: Mapping[str, str]) -> str:
    """The wrapper that gives the module the contract's port names, or what is wrong with its ports."""
    want = PORTS[block]
    have = ", ".join(f"{p['direction']} {n}[{len(p['bits'])}]" for n, p in ports.items())
    say = f"{top} has {have}. {block} needs {CONTRACT[block]}"
    if unknown := sorted(set(names) - set(want)):
        raise PartError(f"--ports {unknown[0]}: the ports of {block} are {', '.join(want)}")
    named = {role: names.get(role, role) for role in want}
    if named["clk"] not in ports and "clk" not in names:
        named.pop("clk")
    for role, name in named.items():
        direction, bits = want[role]
        if name not in ports:
            raise PartError(f"no port {name!r} for {role}: name yours with --ports {role}=NAME. {say}")
        if ports[name]["direction"] != direction or len(ports[name]["bits"]) != bits:
            raise PartError(f"port {name} must be an {direction} of {bits} bit{'s' * (bits > 1)}. {say}")
    if wrong := sorted(t for t in ties if t not in ports or ports[t]["direction"] != "input" or t in named.values()):
        raise PartError(f"--tie {wrong[0]}: not a free input. {say}")
    if loose := [n for n, p in ports.items() if p["direction"] == "input" and n not in named.values() and n not in ties]:
        raise PartError(f"nothing drives input {loose[0]}: hold it with --tie {loose[0]}=0 or =1. {say}")
    pins = [f".{name}({role})" for role, name in named.items()] + [f".{n}({v})" for n, v in ties.items()]
    decl = ", ".join(f"{d} {'' if b == 1 else f'[{b - 1}:0] '}{role}" for role, (d, b) in want.items())
    return f"module vlsr_yours ({decl});\n  {top} yours ({', '.join(pins)});\nendmodule\n"


def read(work: Path, files: Sequence[Path], block: str, top: Optional[str], ports: Mapping[str, str], ties: Mapping[str, str], params: Mapping[str, str]) -> Dict[str, Any]:
    """The design through Yosys: its ports joined to the contract's, with every multiplier in a module of its own (yours.il), and flat as Verilog (yours.v)."""
    (work / "src").mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(f, work / "src")
    names = " ".join(f"src/{Path(f).name}" for f in files)
    if re.search(r"[^\w./ -]", names) or (top and not re.fullmatch(r"\w+", top)):
        raise PartError("file and module names may hold letters, digits, _, - and .")
    sv = "-sv " if any(str(f).endswith(".sv") for f in files) else ""
    chparam = "".join(f" -chparam {k} {v}" for k, v in params.items())
    start = f"read_verilog {sv}-Isrc {names}; hierarchy -check {f'-top {top}{chparam}' if top else '-auto-top'}; proc"
    _docker(work, f"{YOSYS} -q -p '{start}; write_json ports.json'", "read.log")
    modules = json.loads((work / "ports.json").read_text())["modules"]
    found = next(n for n, m in modules.items() if int(str(m["attributes"].get("top", "0")), 2))
    if re.search(r"[^\w]", found) and not top:
        raise PartError("which module? name it with --top")
    top = top or found
    (work / "wrap.v").write_text(_connect(modules[found]["ports"], block, top, ports, ties))
    # a module with parameters given is renamed by Yosys, so they are set again on the instance
    if params:
        text = (work / "wrap.v").read_text().replace(f"  {top} yours", f"  {top} #({', '.join(f'.{k}({v})' for k, v in params.items())}) yours")
        (work / "wrap.v").write_text(text)
    # Written as c + a * w, Yosys would build a multiplier as wide as the sum: each product goes into a module of its own first (number_formats/README.md). Nothing else is touched before
    # synth.sh; the flat copy is for the check and the questions below.
    _docker(work, f"{YOSYS} -q -p 'read_verilog {sv}-Isrc {names}; read_verilog wrap.v; hierarchy -check -top vlsr_yours; proc; wreduce; design -save read; setattr -set submod \"product\" t:$mul; submod; "
                  f"write_rtlil yours.il; design -load read; flatten; opt -full; opt_clean -purge; check -assert; write_json flat.json; write_verilog -noattr yours.v'", "flat.log")
    flat = json.loads((work / "flat.json").read_text())["modules"]["vlsr_yours"]
    kinds = [c["type"] for c in flat["cells"].values()]
    if bad := [k for k in kinds if "mem" in k or "latch" in k]:
        raise PartError(f"{top} holds {'a memory' if 'mem' in bad[0] else 'a latch'}, which this flow does not measure")
    from_registers = {b for c in flat["cells"].values() if "dff" in c["type"] for b in c["connections"].get("Q", [])}
    return {"top": top, "registered_output": all(b in from_registers for b in flat["ports"]["y"]["bits"] if isinstance(b, int)), "multipliers": kinds.count("$mul")}


_TB = """`timescale 1ps/1ps
module tb; reg clk=0; reg [47:0] v[0:%(n)d]; reg [47:0] x=0; wire [31:0] y; integer t, f;
 vlsr_yours u (.a(x[7:0]), .w(x[15:8]), .c(x[47:16]), .y(y), .clk(clk));
 initial begin $readmemh("check_in.hex", v); f = $fopen("check_out.hex");
  for (t=0; t<%(n)d; t=t+1) begin x = v[t]; #500; $fwrite(f, "%%h\\n", y); clk=1; #500; clk=0; end
  $fclose(f); $finish; end
endmodule
"""


def operations() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of INT8 values once, in an order without a pattern, each with a random sum to add to."""
    rng = np.random.default_rng(2)
    pair = rng.permutation(1 << 16)
    c = rng.integers(-(1 << 31), 1 << 31, size=pair.size)
    c[::4] >>= 12                                                   # sums of the size a model's are
    return (pair & 255).astype(np.int64) - 128, (pair >> 8).astype(np.int64) - 128, c


def verdict(got: Sequence[Optional[int]], a: np.ndarray, w: np.ndarray, c: np.ndarray) -> int:
    """How many registers the design has, when every output is right. ``got``: what it gave each clock, None for unknown bits. Otherwise an error that shows one wrong result."""
    word = lambda v: np.asarray(v) & 0xFFFFFFFF
    out = np.array([-1 if g is None else g for g in got], dtype=np.int64)
    n, right = len(a), word(c + a * w)
    hits = [int((out[k:] == right[:n - k]).sum()) for k in range(MOST_REGISTERS + 1)]
    k = int(np.argmax(hits))
    if hits[k] == n - k:
        return k
    ua, uw = a & 255, w & 255
    guesses = {"it reads a and w as unsigned": c + ua * uw, "it reads a as unsigned": c + ua * w, "it reads w as unsigned": c + a * uw, "it never adds c": a * w,
               "it subtracts the product": c - a * w, "it gives a + w + c": a + w + c}
    share = {why: max(int((out[j:] == word(v)[:n - j]).sum()) / (n - j) for j in range(MOST_REGISTERS + 1)) for why, v in guesses.items()}
    why = max(share, key=share.get)
    if hits[k] < 0.01 * n:
        signed = f"none of its outputs is right with 0 to {MOST_REGISTERS} registers"
        k = 0
    else:
        signed = f"{hits[k]:,} of {n - k:,} results are right"
    at = next(i for i in range(max(n - k - 1, 0)) if i >= MOST_REGISTERS and out[i + k] != right[i])
    show = lambda v: "unknown (x)" if v < 0 else str(int(v) - (1 << 32) if v >> 31 else int(v))
    return_ = f"it computes the wrong thing, so it was not measured: {signed}. a = {a[at]}, w = {w[at]}, c = {c[at]} must give {show(right[at])} and gave {show(out[at + k])}"
    raise PartError(return_ + (f". It looks as if {why}" if share[why] > 0.99 else ""))


def check(work: Path) -> int:
    """All 65,536 pairs of operands through the design, one a clock. The number of registers from inputs to output."""
    a, w, c = operations()
    more = MOST_REGISTERS + 1
    rows = [f"{(int(z) & 0xFFFFFFFF) << 16 | (int(y) & 255) << 8 | int(x) & 255:012x}" for x, y, z in zip(a, w, c)]
    (work / "check_in.hex").write_text("\n".join(rows + rows[:more + 1]) + "\n")
    (work / "check.v").write_text(_TB % {"n": len(rows) + more})
    for command in (["iverilog", "-g2012", "-s", "tb", "-o", "check.vvp", "check.v", "yours.v"], ["vvp", "-n", "check.vvp"]):
        ran = subprocess.run(command, cwd=work, capture_output=True, text=True)
        if ran.returncode:
            raise PartError(f"Icarus Verilog: {(ran.stderr or ran.stdout).strip().splitlines()[0]}")
    got = [int(line, 16) if re.fullmatch(r"[0-9a-f]+", line) else None for line in (work / "check_out.hex").read_text().split()]
    return verdict(got[:len(rows)], a, w, c)


_FLOW = ("synth.sh", "flow.tcl", "gls.sh", "zd.sh", "power.tcl", "block.sdc", "tb_mesh.v", "vectors.py", "format_mesh.v", "yours_cell.v")


def _scripts() -> Path:
    return resource_path("physical", "openroad", "number_formats")


@lru_cache(maxsize=1)
def _collect():
    spec = importlib.util.spec_from_file_location("vlsr_number_format_blocks", _scripts() / "collect.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tail(path: Path) -> str:
    return (path.read_text().strip().splitlines() or ["no output"])[-1] if path.is_file() else "no output"


def route(work: Path, registers: int, registered_output: bool) -> None:
    """A 4 x 4 mesh of our cell with the design in place of our multiply-add, synthesized, placed and routed by the scripts of number_formats."""
    here = _scripts()
    for name in _FLOW[:-2]:
        shutil.copy(here / name, work)
    mesh = (here / "format_mesh.v").read_text()
    cell = (here / "yours_cell.v").read_text().replace("ADDS_REGISTER = 1", f"ADDS_REGISTER = {int(not registered_output)}")
    (work / "format_mesh.v").write_text(cell + mesh[mesh.index("module format_mesh"):])
    _docker(work, f"cp {LIB} typ.lib && bash synth.sh yours format_mesh '-set FMT 0 -set W 32 -set GEM 1'", "route.log", YOURS="/w/yours.il")


def simulate(work: Path, stages: int, zeros: float) -> None:
    """The routed gates on the operands of vectors.py, with cell delays and without, and the power of both."""
    models = subprocess.run([sys.executable, str(resource_path("physical", "openroad", "sim", "lib2verilog.py")), "typ.lib", "cells.v", "--specify", "--skip-unsupported"], cwd=work, capture_output=True, text=True)
    if models.returncode:
        raise PartError(f"cell models: {models.stderr.strip().splitlines()[-1]}")
    if "module TAPCELL_X1 " not in (work / "cells.v").read_text():
        with open(work / "cells.v", "a") as f:
            f.write("module TAPCELL_X1 (); endmodule\n")
    env = {**os.environ, "ORFS": image(), "DATA": f"zeros:{zeros}" if zeros else "gauss", "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    for command in ([sys.executable, "vectors.py", "mesh", "vec/yours", "0", "32", "1", str(stages)], ["bash", "gls.sh", "yours", "mesh", "FMT=0", "W=32", "GEM=1", f"START={max(8, 4 * stages + 4)}"], ["bash", "zd.sh", "yours"]):
        ran = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True)
        if ran.returncode:
            raise PartError(f"{command[1]}: {(ran.stderr.strip() or ran.stdout.strip() or _tail(work / 'out/yours/power.log')).splitlines()[-1]} (files: {work})")


def measure(block: str, files: Sequence[Any], top: Optional[str] = None, *, ports: Optional[str] = None, tie: Optional[str] = None, param: Optional[str] = None, zeros: float = 0.0,
            work: Any = None, say: Callable[[str], None] = lambda line: None) -> Dict[str, Any]:
    """Everything above, in order. ``work`` keeps the netlist, the layout and the logs, and the same question asked again is answered from there."""
    if block not in PORTS:
        raise PartError(f"--rtl measures {', '.join(PORTS)}; {block} has no port contract yet")
    if zeros and zeros not in ZEROS:
        raise PartError(f"--zeros {zeros:g}: our own cell was measured with {', '.join(f'{z:g}' for z in ZEROS)}, so only these can be compared")
    if need := missing():
        raise PartError(need)
    begun = time.monotonic()
    if gone := next((f for f in files if not Path(f).is_file()), None):
        raise PartError(f"no such file: {gone}")
    asked = hashlib.sha256(json.dumps([block, [Path(f).read_text() for f in files], top, ports, tie, param, zeros, [(_scripts() / n).read_text() for n in _FLOW]]).encode()).hexdigest()
    if work and (Path(work) / "measured.json").is_file() and (kept := json.loads((Path(work) / "measured.json").read_text())).get("asked") == asked:
        say(f"         already measured, in {work}")
        return kept
    folder = Path(work).resolve() if work else Path(tempfile.mkdtemp(prefix="vlsr-rtl-"))
    folder.mkdir(parents=True, exist_ok=True)
    tell = lambda line: say(f"{time.monotonic() - begun:5.0f} s  {line}")
    tell("reading the design with Yosys")
    design = read(folder, [Path(f) for f in files], block, top, _pairs(ports, "--ports"), _pairs(tie, "--tie"), _pairs(param, "--param"))
    tell("checking all 65,536 products against exact results")
    registers = check(folder)
    stages = max(registers, 1) if design["registered_output"] else registers + 1           # clocks a sum takes through the cell
    tell(f"correct, {registers} register{'s' * (registers != 1)} deep; placing and routing 16 of them in our cell (the longest step, a few minutes)")
    route(folder, registers, design["registered_output"])
    tell("simulating the routed gates, with and without cell delays")
    simulate(folder, stages, zeros)
    row = _collect().block(folder / "out/yours", f"{design['top']}, given as Verilog, in our Gemmini-shaped cell", 16)
    row.update(top=design["top"], registers=stages - 1, period_ns=PERIOD_NS - row["setup_slack_ns"], zeros=zeros, asked=asked, seconds=round(time.monotonic() - begun), files=[Path(f).name for f in files])
    if row["gate_level_mismatches"]:
        raise PartError(f"the routed gates gave {row['gate_level_mismatches']} wrong sums in {row['gate_level_vectors']}" + (f": it needs {row['period_ns']:.2f} ns and ran at {PERIOD_NS}" if row["setup_slack_ns"] < 0 else "") + f". Files: {folder}")
    if row["drc_violations"]:
        raise PartError(f"the router left {row['drc_violations']} rule violations, so its wires are not real. Files: {folder}")
    (folder / "measured.json").write_text(json.dumps(row, indent=1) + "\n")
    if not work:
        shutil.rmtree(folder, ignore_errors=True)
    return row


# Into the chip ------------------------------------------------------------------------------------------------------------------------------------------------

def ours(zeros: float = 0.0) -> Dict[str, float]:
    """Our cell g32, measured the same way."""
    from vlsr.array_corrections import _blocks, _zeros
    row = dict(_blocks()["g32"])
    if zeros:
        row.update(_zeros()[ZEROS[zeros]])
    return {**row, "period_ns": PERIOD_NS - row["setup_slack_ns"], "registers": 0}


def carried(own: Any, seen: Mapping[str, Any], share: float, yours_share: Optional[float] = None) -> Dict[str, Any]:
    """What the chip's block takes with the design in it. ``own``: the chip's block. The chip's cell sits in a larger mesh than the 4 x 4 one measured here, so switching, clock, leakage, area and
    period move by the ratio of the two measured cells, as other number formats do (vlsr/number_formats.py); glitches are added at ``share`` of what gate-level simulation shows, as the engine does."""
    ref = ours(seen["zeros"])
    extra = lambda row: row["pj_per_mac_with_glitches"] - row["pj_per_mac"]
    still = own["energy_pj"] - share * extra(ref)
    ratio = lambda key: seen[key] / ref[key]
    return {"energy_pj": still * ratio("pj_per_mac") + (share if yours_share is None else yours_share) * extra(seen), "idle_pj": own["idle_pj"] * ratio("idle_pj_per_cycle"),
            "leakage_w": own["leakage_w"] * ratio("leakage_w"), "area_um2": own["area_um2"] * ratio("area_um2"),
            "period_ns": {corner: ns * ratio("period_ns") for corner, ns in own["period_ns"].items()}, "registers": own["registers"] + seen["registers"]}


def answer(block: str, seen: Mapping[str, Any], *, chip: Any = None, name: Optional[str] = None, **how: Any) -> Dict[str, Any]:
    """The answer of ``vlsr circuit`` for a measured design, with the energy if none and if all of its glitches were real."""
    from vlsr import accuracy
    from vlsr import circuit_answer as c
    from vlsr.array_corrections import SPICE_SHARE
    from vlsr.ideas.circuits import _resolved, _spec
    chip = c.CHIP if chip is None else chip
    spec = _spec(_resolved("smollm2_135m", chip)[1])
    if seen["zeros"]:
        given = spec.get("accuracy") or {}
        spec["accuracy"] = {**({"use": given} if isinstance(given, str) else given), "int8_zeros": ZEROS[seen["zeros"]]}
    share = {"spice": SPICE_SHARE, "counted": 1.0}.get(accuracy.check(spec.get("accuracy")).get("array_glitches"), 0.0)
    name = name or seen["top"]
    source = f"{', '.join(seen['files'])}, routed on NanGate45 at {PERIOD_NS} ns by vlsr circuit --rtl"
    make = lambda own, s=None: own.but(name, source=source, **carried(own, seen, share, s))
    found = c.answer(block, {}, chip=spec, name=name, source=source, make=make, ends=(lambda own: make(own, 0.0), lambda own: make(own, 1.0)), **how)
    return {**found, "chip": chip if isinstance(chip, str) else found["chip"], "measured": dict(seen), "measured_ours": ours(seen["zeros"]), "glitch_share": share}


def table(seen: Mapping[str, Any]) -> List[str]:
    ref = ours(seen["zeros"])
    rows = [("energy, no glitches", "pj_per_mac", 1, "pJ"), ("energy, all glitches", "pj_per_mac_with_glitches", 1, "pJ"), ("clock, a cycle", "idle_pj_per_cycle", 1, "pJ"), ("leakage", "leakage_w", 1e6, "uW"),
            ("area", "area_um2", 1, "um2"), ("shortest period", "period_ns", 1, "ns")]
    zeros = f", {seen['zeros']:.0%} of the activations zero" if seen["zeros"] else ""
    head = f"  Measured in 16 routed cells, NanGate45, 1.1 V, 25 C{zeros}"
    lines = [head, f"  {'':24s}{'yours':>9s}{'ours':>9s}{'ratio':>8s}"]
    lines += [f"  {what:24s}{seen[key] * by:9.4g}{ref[key] * by:9.4g}{seen[key] / ref[key]:8.3f}  {unit}" for what, key, by, unit in rows]
    return lines


def text(found: Mapping[str, Any]) -> str:
    from vlsr import circuit_answer as c
    seen = found["measured"]
    slack = seen["setup_slack_ns"]
    limits = [f"  All 65,536 products are exact, and {seen['gate_level_vectors']} sums of the routed gates. {seen['registers']} registers inside the cell. Took {seen['seconds'] / 60:.1f} minutes.",
              "  The same circuit written three ways came out up to 3% from ours in energy, so read nothing into less.",
              f"  Range: none or all of its glitches count; the answer takes {found['glitch_share']:.0%}, what SPICE kept of them in our own cell, which yours may not share.",
              "  Operands are Gaussian, not captured. Wires add no delay to the glitches. Ratios to our cell in a 4 x 4 mesh are assumed to hold in the chip's.",
              *([f"  It was asked for {PERIOD_NS} ns and missed by {-slack:.2f}."] if slack < 0 else ["  It was asked for 3.138 ns, not for its best: the shortest period is what this layout reaches."])]
    return "\n".join([*table(seen), "", c.text(found), *limits])

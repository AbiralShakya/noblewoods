"""A block given as Verilog, measured on the flow our own cells went through, and handed to ``vlsr circuit``.

    vlsr circuit mac:int8 --rtl my_mac.v --top my_mac --ports a=x,w=y,c=sum_in,y=sum_out,clk=clock --tie rst=0

Four steps: Yosys reads the design; Icarus checks it against exact results, and a design that computes something else is refused; a 4 x 4 mesh of our cell with it inside is synthesized,
placed and routed on NanGate45 at 3.138 ns; the routed gates are simulated with and without cell delays and OpenSTA reads the switching. The scripts are those of
physical/openroad/number_formats, so the numbers stand beside our block g32 of data/number_formats/nangate45_format_blocks.json. ``CONTRACT`` says what the module must do.
Needs Docker (image openroad/orfs) and Icarus Verilog; nothing else in VLSR does.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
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
PORTS = {"mac:int8": {"a": ("input", 8), "w": ("input", 8), "c": ("input", 32), "y": ("output", 32), "clk": ("input", 1)},
         "mac:bf16": {"a": ("input", 16), "w": ("input", 16), "c": ("input", 32), "y": ("output", 32), "clk": ("input", 1)},
         "lane": {"a": ("input", 32), "w": ("input", 32), "c": ("input", 32), "y": ("output", 32), "clk": ("input", 1)}}
_CLOCKED = "clk only if it has registers: any number up to 8, a new operation every clock, a, w and c given in the same one"
CONTRACT = {"mac:int8": "y = c + a * w: a and w signed 8 bits, c and y signed 32 bits, wrapping. " + _CLOCKED,
            "mac:bf16": "y = c + a * w rounded once to nearest, ties to even: a and w BF16, c and y FP32, as IEEE bits. " + _CLOCKED,
            "lane": "its multiply-add, y = c + a * w rounded once to nearest, ties to even: all four FP32, as IEEE bits. " + _CLOCKED}
_FLOATS = "Subnormals, infinities and NaNs were not tried"
CHECKED = {"mac:int8": "All 65,536 products are exact", "mac:bf16": f"65,536 results are right to the last bit: every product of two significands, at four alignments of the sum. {_FLOATS}",
           "lane": f"65,536 results are right to the last bit: random significands at four alignments of the sum. {_FLOATS}"}
PERIOD_NS, MOST_REGISTERS = 3.138, 8
MINUTES = {"mac:int8": 3, "mac:bf16": 5, "lane": 3}
YOSYS = "/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys"
LIB = "/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
ZEROS = {0.25: "quarter_zeros", 0.5: "half_zeros", 0.75: "three_quarters_zeros"}


def image() -> str:
    return os.environ.get("VLSR_ORFS_IMAGE", "openroad/orfs:latest")


def _by_hand(block: str) -> str:
    return f"Numbers of your own need no layout: vlsr circuit {block} --energy PJ --period NS --area UM2"


def missing(spice: bool = False) -> Optional[str]:
    """What to install, in one line, or None."""
    need = []
    if not shutil.which("docker"):
        need.append("Docker, then: docker pull openroad/orfs")
    elif (ran := subprocess.run(["docker", "image", "inspect", image()], capture_output=True, text=True)).returncode:
        need.append(f"the OpenROAD image (4 GB): docker pull {image()}" if "o such image" in ran.stderr else f"a Docker that answers ({(ran.stderr.strip().splitlines() or ['no reason given'])[-1]})")
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        need.append("Icarus Verilog 12 or newer: apt install iverilog, or brew install icarus-verilog")
    if spice and not shutil.which("ngspice"):
        need.append("ngspice, for --spice: apt install ngspice, or brew install ngspice")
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
        why = next((line for mark in (" error: ", "ERROR") for line in said if mark in line), said[-1] if said else ran.stderr.strip()[-300:])
        raise PartError(f"{why.replace('/w/', '').replace('src/', '')} (whole log: {work / log})")


def _own_yosys(work: Path, name: str) -> None:
    ran = subprocess.run(["yosys", f"{name}.ys"], cwd=work, capture_output=True, text=True)
    (work / f"{name}.log").write_text(ran.stdout + ran.stderr)
    if ran.returncode:
        said = (ran.stdout + ran.stderr).strip().splitlines()
        raise PartError(next((line for line in said if "ERROR" in line), said[-1] if said else "Yosys stopped without a word").replace("src/", ""))


@lru_cache(maxsize=1)
def _own_slang() -> bool:
    """Whether the Yosys on this computer reads all of SystemVerilog. Without it, its own reader takes the simpler files."""
    return not subprocess.run(["yosys", "-p", "plugin -i slang"], capture_output=True).returncode


def _checked_only(block: str, need: str, tell: Callable[[str], None], *design: Any) -> None:
    """Without Docker: no layout, so no numbers, but whether the design computes the right thing is known in seconds. Always ends in an error, which says what is left to do."""
    with tempfile.TemporaryDirectory(prefix="vlsr-rtl-") as folder:
        tell("no Docker, so no layout; reading the design with the Yosys on this computer")
        found = read(Path(folder), *design, own=True)
        tell("checking 65,536 operations against exact results")
        registers = check(Path(folder), block)
    raise PartError(f"{found['top']} computes the right thing ({registers} register{'s' * (registers != 1)} deep, 65,536 operations). Its energy, clock and area need a layout: {need}. {_by_hand(block)}")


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
    wide = set()
    for role, name in named.items():
        direction, bits = want[role]
        if name not in ports:
            alone = "A multiplier alone is not enough: put it in a module of your own that adds c to its product. " if role == "c" else ""
            raise PartError(f"no port {name!r} for {role}: name yours with --ports {role}=NAME. {alone}{say}")
        if role in "aw" and bits == 16 and ports[name]["direction"] == direction and len(ports[name]["bits"]) == 32:
            wide.add(role)                                          # an FP32 port: BF16 is its upper half
        elif ports[name]["direction"] != direction or len(ports[name]["bits"]) != bits:
            raise PartError(f"port {name} must be an {direction} of {bits} bit{'s' * (bits > 1)}. {say}")
    if wrong := sorted(t for t in ties if t not in ports or ports[t]["direction"] != "input" or t in named.values()):
        raise PartError(f"--tie {wrong[0]}: not a free input. {say}")
    if loose := [n for n, p in ports.items() if p["direction"] == "input" and n not in named.values() and n not in ties]:
        raise PartError(f"nothing drives input {loose[0]}: hold it with --tie {loose[0]}=0 or =1. {say}")
    pins = [f".{name}({{{role}, 16'b0}})" if role in wide else f".{name}({role})" for role, name in named.items()] + [f".{n}({v})" for n, v in ties.items()]
    decl = ", ".join(f"{d} {'' if b == 1 else f'[{b - 1}:0] '}{role}" for role, (d, b) in want.items())
    return f"module vlsr_yours ({decl});\n  {top} yours ({', '.join(pins)});\nendmodule\n"


def read(work: Path, files: Sequence[Path], block: str, top: Optional[str], ports: Mapping[str, str], ties: Mapping[str, str], params: Mapping[str, str], include: Sequence[Path] = (), own: bool = False) -> Dict[str, Any]:
    """The design through Yosys: its ports joined to the contract's, with every multiplier in a module of its own (yours.il), and flat, as AND gates, inverters and flip-flops (bits.json). ``own``: with the Yosys on this computer in place of the image's."""
    (work / "src").mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(f, work / "src")
        for header in (h for h in Path(f).resolve().parent.iterdir() if h.suffix in (".vh", ".svh", ".vi", ".h")):       # what `include may name
            shutil.copy(header, work / "src")
    for folder in include:
        if not folder.is_dir():
            raise PartError(f"--include {folder}: no such folder")
        for header in (h for h in folder.rglob("*") if h.suffix in (".vh", ".svh", ".vi", ".h")):
            (work / "src" / header.relative_to(folder)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(header, work / "src" / header.relative_to(folder))
    names = " ".join(f"src/{Path(f).name}" for f in files)
    if re.search(r"[^\w./ -]", names) or (top and not re.fullmatch(r"\w+", top)):
        raise PartError("file and module names may hold letters, digits, _, - and .")
    sv = any(Path(f).suffix == ".sv" for f in files)                # SystemVerilog goes through the slang reader, which knows packages and structs
    slang = sv and not (own and not _own_slang())
    given = "".join(f" -G {k}={v}" if slang else f" -chparam {k} {v}" for k, v in params.items())

    def load(extra: str, name: str, chosen: str = "") -> str:
        if slang:
            return f"plugin -i slang; read_slang --std latest -Isrc{f' --top {name}' if name else ''}{chosen} {names}{extra}; hierarchy -check {f'-top {name}' if name else '-auto-top'}; proc"
        return f"read_verilog {'-sv ' if sv else ''}-Isrc {names}{extra}; hierarchy -check {f'-top {name}{chosen}' if name else '-auto-top'}; proc"

    def yosys(name: str, commands: str) -> None:                    # through a file, so that nothing of a design's names or values reaches a shell
        (work / f"{name}.ys").write_text(commands + "\n")
        _own_yosys(work, name) if own else _docker(work, f"{YOSYS} {name}.ys", f"{name}.log")
    yosys("read", f"{load('', top or '', given)}; write_json ports.json")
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
    yosys("flat", f"{load(' wrap.v', 'vlsr_yours')}; wreduce; design -save read; setattr -set submod \"product\" t:$mul; submod; write_rtlil yours.il; design -load read; flatten; opt -full; opt_clean -purge; "
                  "check -assert; write_json flat.json; techmap; opt -fast; dfflegalize -cell $_DFF_P_ x; aigmap; opt_clean -purge; write_json bits.json")
    flat = json.loads((work / "flat.json").read_text())["modules"]["vlsr_yours"]
    kinds = [c["type"] for c in flat["cells"].values()]
    if bad := [k for k in kinds if "mem" in k or "latch" in k]:
        raise PartError(f"{top} holds {'a memory' if 'mem' in bad[0] else 'a latch'}, which this flow does not measure")
    from_registers = {b for c in flat["cells"].values() if "dff" in c["type"] for b in c["connections"].get("Q", [])}
    return {"top": top, "registered_output": all(b in from_registers for b in flat["ports"]["y"]["bits"] if isinstance(b, int)), "multipliers": kinds.count("$mul")}


WORD = 0xFFFFFFFF


class Int8:
    """Every pair of INT8 values once, in an order without a pattern, each with a random sum to add to."""

    def __init__(self):
        rng = np.random.default_rng(2)
        pair = rng.permutation(1 << 16)
        self.c = rng.integers(-(1 << 31), 1 << 31, size=pair.size)
        self.c[::4] >>= 12                                          # sums of the size a model's are
        self.a, self.w = (pair & 255).astype(np.int64) - 128, (pair >> 8).astype(np.int64) - 128
        self.inputs = self.a & 255, self.w & 255, self.c & WORD
        self.right = (self.c + self.a * self.w) & WORD

    def guesses(self):
        a, w, c = self.a, self.w, self.c
        ua, uw = a & 255, w & 255
        return {"it reads a and w as unsigned": c + ua * uw, "it reads a as unsigned": c + ua * w, "it reads w as unsigned": c + a * uw, "it never adds c": a * w, "it subtracts the product": c - a * w,
                "it gives a + w + c": a + w + c}

    def show(self, v):
        return str(int(v) - (1 << 32) if v >> 31 else int(v))

    def example(self, i):
        return f"a = {self.a[i]}, w = {self.w[i]}, c = {self.c[i]}"


def _f32(x):
    """FP64 to the bits of FP32."""
    with np.errstate(over="ignore", under="ignore"):
        return np.asarray(x, dtype=np.float64).astype(np.float32).view(np.uint32).astype(np.int64)


def _sum(p, c):
    """p + c in FP64, rounded to odd, so that rounding it once more to FP32 is right (Boldo and Melquiond, IEEE Trans. Computers 57(4), 2008): FP64 has more than two bits more than FP32."""
    s = p + c
    z = s - p
    lost = (p - (s - z)) + (c - z)                                  # exact (Knuth's two-sum)
    even = (s.view(np.int64) & 1) == 0
    return np.where((lost != 0) & even, np.nextafter(s, np.where(lost > 0, np.inf, -np.inf)), s)


class Floats:
    """a * w + c at four alignments of the sum: far below the product, near it, near with the opposite sign so that it cancels, and far above. ``fraction`` 7: BF16 operands, and every product of
    two significands (128 x 128). 23: FP32 operands, random significands."""

    def __init__(self, fraction: int):
        rng = np.random.default_rng(2)
        n = 1 << 16
        self.fraction = fraction
        at = rng.permutation(n)
        kind = at >> 14
        ea, ew = rng.integers(97, 158, (2, n))
        sa, sw = rng.integers(0, 2, (2, n))
        fa, fw = (at & 127, at >> 7 & 127) if fraction == 7 else rng.integers(0, 1 << fraction, (2, n))
        a, w = ((s << 8 | e) << fraction | f for s, e, f in ((sa, ea, fa), (sw, ew, fw)))
        self.a, self.w = (np.asarray(v << (23 - fraction), dtype=np.uint32).view(np.float32).astype(np.float64) for v in (a, w))
        p = self.a * self.w                                         # exact: at most 48 bits
        gap = np.choose(kind, [rng.integers(-40, -3, n), rng.integers(-3, 4, n), rng.integers(-1, 2, n), rng.integers(4, 40, n)])
        size = np.ldexp(1 + rng.integers(0, 1 << 23, n) / (1 << 23), np.frexp(p)[1] - 1 + gap)
        near = p * (1 + rng.integers(-64, 65, n) * 2.0 ** -23)      # all but the last bits cancel
        c = np.where(kind == 2, -np.where(rng.random(n) < 0.5, near, np.copysign(size, p)), np.copysign(size, rng.random(n) - 0.5))
        c[::97] = 0.0
        self.c = c.astype(np.float32).astype(np.float64)
        self.p, self.inputs, self.right = p, (a, w, _f32(self.c)), _f32(_sum(p, self.c))

    def guesses(self):
        odd = _sum(self.p, self.c)
        near = odd.astype(np.float32)
        cut = np.where(np.abs(near.astype(np.float64)) > np.abs(odd), np.nextafter(near, np.float32(0)), near).view(np.uint32).astype(np.int64)
        out = {"it cuts the result off where it should round it": cut, "it never adds c": _f32(self.p), "it subtracts the product": _f32(_sum(-self.p, self.c))}
        if self.fraction == 7:
            p = _f32(self.p)
            out["it rounds the product to BF16 before it adds"] = _f32(_sum(((p + 0x7FFF + (p >> 16 & 1)) >> 16 << 16).astype(np.uint32).view(np.float32).astype(np.float64), self.c))
        else:
            out["it rounds the product before it adds: a multiplier and an adder, not one operation"] = _f32(_sum(self.p.astype(np.float32).astype(np.float64), self.c))
        return out

    def show(self, v):
        return f"{np.uint32(int(v)).view(np.float32):.9g} (0x{int(v):08x})"

    def example(self, i):
        return "a = %s, w = %s, c = %s" % tuple(f"{x[i]:.9g} (0x{int(code[i]):0{k}x})" for x, code, k in zip((self.a, self.w, self.c), self.inputs, (4, 4, 8) if self.fraction == 7 else (8, 8, 8)))


@lru_cache(maxsize=None)
def operations(block: str):
    """The operands a design is checked with, and the exact results."""
    return Int8() if block == "mac:int8" else Floats(7 if block == "mac:bf16" else 23)


def verdict(block: str, got: Sequence[int]) -> int:
    """How many registers the design has, when every output is right. ``got``: what it gave each clock. Otherwise an error that shows one wrong result."""
    ops = operations(block)
    out, right = np.array(got, dtype=np.int64), ops.right
    if block != "mac:int8":                                         # a zero may have either sign
        out, right = np.where(out == 1 << 31, 0, out), np.where(right == 1 << 31, 0, right)
    n = len(right)
    hits = [int((out[k:] == right[:n - k]).sum()) for k in range(MOST_REGISTERS + 1)]
    k = int(np.argmax(hits))
    if hits[k] == n - k:
        return k
    share = {why: max(int((out[j:] == (np.asarray(v) & WORD)[:n - j]).sum()) / (n - j) for j in range(MOST_REGISTERS + 1)) for why, v in ops.guesses().items()}
    why = max(share, key=share.get)
    if hits[k] < 0.01 * n:
        found, k = f"none of its outputs is right with 0 to {MOST_REGISTERS} registers", 0
    else:
        found = f"{hits[k]:,} of {n - k:,} results are right"
    at = next((i for i in range(MOST_REGISTERS, n - k) if out[i + k] != right[i]), 0)
    raise PartError(f"it computes the wrong thing, so it was not measured: {found}. {ops.example(at)} must give {ops.show(right[at])} and gave {ops.show(out[at + k])}" + (f". It looks as if {why}" if share[why] > 0.98 else ""))


def _planes(values: np.ndarray, bits: int) -> List[np.ndarray]:
    """Bit k of every value, 64 operations to a word."""
    return [np.packbits((values >> k & 1).astype(np.uint8), bitorder="little").view(np.uint64) for k in range(bits)]


def check(work: Path, block: str) -> int:
    """65,536 operations through the design, one a clock. The number of registers from inputs to output.

    Every signal is a row of 65,536 bits, one for each clock, and a flip-flop is that row a clock later, so a design is worked through once, gate by gate. That holds as long as no register
    depends on its own past; one that does (an accumulator, a state machine) cannot meet the contract, where a result depends on one operation."""
    net = json.loads((work / "bits.json").read_text())["modules"]["vlsr_yours"]
    width, ports = PORTS[block]["a"][1], {name: p["bits"] for name, p in net["ports"].items()}
    none, every = np.zeros(1024, dtype=np.uint64), np.full(1024, ~np.uint64(0))
    row: Dict[Any, np.ndarray] = {"0": none, "1": every, "x": none, "z": none}            # an undriven bit becomes 0 in synthesis too (setundef -zero)
    for role, values in zip("awc", operations(block).inputs):
        row.update(zip(ports[role], _planes(np.asarray(values, dtype=np.int64), 32 if role == "c" else width)))
    gates = {}
    for cell in net["cells"].values():
        pins = {k: v[0] for k, v in cell["connections"].items()}
        flop = cell["type"] == "$_DFF_P_"
        if not flop and cell["type"] not in ("$_AND_", "$_NOT_"):
            raise PartError(f"it holds a {cell['type'].strip('$_')} cell, which this check cannot follow")
        if flop and pins["C"] != ports["clk"][0]:
            raise PartError("it holds a register clocked by something other than the rising edge of clk")
        gates[pins["Q" if flop else "Y"]] = cell["type"], [pins[k] for k in "ABD" if k in pins]
    open_, todo = set(), [b for b in ports["y"] if b not in row]
    while todo:
        out = todo[-1]
        if out in row:
            todo.pop()
            continue
        if out not in gates:
            raise PartError("an output bit is driven by nothing")
        kind, ins = gates[out]
        if need := [b for b in ins if b not in row]:
            open_.add(out)
            if any(b in open_ for b in need):
                raise PartError("a register in it depends on its own past, as in an accumulator or a state machine. Here every result must depend on one a, w and c only: the arrays pass the sum from cell to cell")
            todo += need
            continue
        open_.discard(out)
        todo.pop()
        if kind == "$_AND_":
            row[out] = row[ins[0]] & row[ins[1]]
        elif kind == "$_NOT_":
            row[out] = ~row[ins[0]]
        else:                                                       # a clock later
            v = row[ins[0]]
            row[out] = v << np.uint64(1) | np.concatenate((np.zeros(1, dtype=np.uint64), v[:-1] >> np.uint64(63)))
    got = sum(np.unpackbits(row[b].view(np.uint8), bitorder="little").astype(np.int64) << k for k, b in enumerate(ports["y"]))
    return verdict(block, got)


# block: cells of ours the design is laid out in, and the parameters synth.sh sets
MESH = {"mac:int8": ("format_mesh", 16, "-set FMT 0 -set W 32 -set GEM 1"), "mac:bf16": ("bf16_mesh", 4, "-set STAGES 2"), "lane": ("lane_cell", 1, "-set FP 32")}
_FLOW = ("synth.sh", "flow.tcl", "gls.sh", "zd.sh", "power.tcl", "block.sdc", "tb_mesh.v", "tb_lane.v", "vectors.py", "format_mesh.v", "yours_cell.v", "lane_cell.v")
_BF16 = ("tb_bf16.v", "bf16_vectors.py", "bf16_power.sh", "bf16_power.tcl", "bf16_mesh.v")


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


def _models(work: Path) -> None:
    """Simulation models of the library's cells, from its Liberty file."""
    ran = subprocess.run([sys.executable, str(resource_path("physical", "openroad", "sim", "lib2verilog.py")), "typ.lib", "cells.v", "--specify", "--skip-unsupported"], cwd=work, capture_output=True, text=True)
    if ran.returncode:
        raise PartError(f"cell models: {ran.stderr.strip().splitlines()[-1]}")
    if "module TAPCELL_X1 " not in (work / "cells.v").read_text():
        with open(work / "cells.v", "a") as f:
            f.write("module TAPCELL_X1 (); endmodule\n")


def route(work: Path, block: str, registered_output: bool, clock_ns: float) -> int:
    """A small mesh of our cell with the design in place of our multiply-add, synthesized, placed and routed by the scripts of number_formats. Peak memory, bytes."""
    here, bench = _scripts(), resource_path("repro", "circuit_corner")
    for name in _FLOW[:-3]:
        shutil.copy(here / name, work)
    for name in _BF16[:-1]:
        shutil.copy(bench / name, work)
    (work / "block.sdc").write_text((here / "block.sdc").read_text().replace("-period 3.138", f"-period {clock_ns:g}"))
    top, _, params = MESH[block]
    own = (here / ("lane_cell.v" if block == "lane" else "yours_cell.v")).read_text().replace("ADDS_REGISTER = 1", f"ADDS_REGISTER = {int(not registered_output)}")
    if block == "mac:bf16":                                         # the same cell, 16 bits wide, under the name that mesh gives it
        own += """module bf16_pe #(parameter STAGES=2) (input clk, input [15:0] a_i, output [15:0] a_o, input [31:0] b_i, output [31:0] b_o, input [31:0] d_i, output [31:0] d_o, input [7:0] ctl_i, output [7:0] ctl_o);
  pe #(.AB(16), .WB(16)) cell_ (.clk(clk), .a_i(a_i), .a_o(a_o), .b_i(b_i), .b_o(b_o), .d_i(d_i), .d_o(d_o), .ctl_i(ctl_i), .ctl_o(ctl_o));
endmodule

"""
    if block != "lane":
        mesh = (here / "format_mesh.v" if block == "mac:int8" else bench / "bf16_mesh.v").read_text()
        own += mesh[mesh.index(f"module {top}"):]
    (work / f"{top}.v").write_text(own)
    threads = min(os.cpu_count() or 1, 8)                           # the router gives the same layout with any number
    _docker(work, f"cp {LIB} typ.lib && bash synth.sh yours {top} '{params}' && (cat /sys/fs/cgroup/memory.peak > peak || true)", "route.log", YOURS="/w/yours.il", THREADS=str(threads), ABC_D=str(round(2600 * clock_ns / PERIOD_NS)))
    said = (work / "peak").read_text().strip() if (work / "peak").is_file() else ""
    return int(said) if said.isdigit() else 0


def _lane_vectors(folder: Path, n: int = 408) -> None:
    """Gaussian operands, and sums of the size a few such products reach."""
    rng = np.random.default_rng(1)
    a, w = (rng.standard_normal(n).astype(np.float32) for _ in "aw")
    c = (rng.standard_normal(n) * 6).astype(np.float32)
    word = lambda x: x.view(np.uint32).tolist()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "x.hex").write_text("\n".join(f"{z:08x}{y:08x}{x:08x}" for x, y, z in zip(word(a), word(w), word(c))))
    (folder / "y.hex").write_text("\n".join(f"{int(y):08x}" for y in _f32(_sum(a.astype(np.float64) * w, c.astype(np.float64)))))


def simulate(work: Path, block: str, stages: int, zeros: float, clock_ns: float) -> Dict[str, Any]:
    """The routed gates with cell delays and without, their switching, and the power of both."""
    _models(work)
    env = {**os.environ, "ORFS": image(), "DATA": f"zeros:{zeros}" if zeros else "gauss", "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    out, collect = work / "out/yours", _collect()
    cells = MESH[block][1]
    slack = collect.layout(out, cells)["setup_slack_ns"]
    if block == "mac:bf16":
        if clock_ns - slack > 11.5:
            raise PartError(f"it needs {clock_ns - slack:.1f} ns, and BF16 cells are simulated at a clock of 12. Files: {work}")
        shutil.copy(work / "block.sdc", out)
        steps = [[sys.executable, "bf16_vectors.py", f"vec/bf{stages - 1}", str(stages - 1)], ["bash", "bf16_power.sh", "yours", str(stages - 1)]]
    else:
        if slack < 0:                                               # too slow for the clock it was laid out for: simulated at one it makes
            clock_ns = math.ceil((clock_ns - slack) * 10 + 1) / 10
            (work / "block.sdc").write_text((_scripts() / "block.sdc").read_text().replace("-period 3.138", f"-period {clock_ns:g}"))
        period, zero_delay = f"P={round(1000 * clock_ns)}", ["bash", "zd.sh", "yours"]
        if block == "lane":
            _lane_vectors(work / "vec/yours")
            steps = [["bash", "gls.sh", "yours", "lane", f"L={stages}", period], zero_delay]
        else:
            steps = [[sys.executable, "vectors.py", "mesh", "vec/yours", "0", "32", "1", str(stages)], ["bash", "gls.sh", "yours", "mesh", "FMT=0", "W=32", "GEM=1", period, f"START={max(8, 4 * stages + 4)}"], zero_delay]
    for command in steps:
        ran = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True)
        (work / f"{Path(command[1]).stem}.log").write_text(ran.stdout + ran.stderr)
        if ran.returncode:
            raise PartError(f"{command[1]}: {(ran.stderr.strip() or ran.stdout.strip() or _tail(out / 'power.log')).splitlines()[-1]} (files: {work})")
    if block != "mac:bf16":
        return collect.block(out, "", cells, clock_ns)
    seen = [tuple(map(int, m)) for m in re.findall(r"checked (\d+) vectors, (\d+) mismatches", (work / "bf16_power.log").read_text())]
    power = (work / "w/yours/power.txt").read_text()
    (still, leak), (moving, _), (idle, _) = (collect.power(power, k) for k in ("z/act", "g/act", "z/idle"))
    per = 12e3 / cells                                              # W to pJ a cell: bf16_power.sh simulates a clock of 12 ns
    return {**collect.layout(out, cells), "units": cells, "pj_per_mac": (still - idle) * per, "pj_per_mac_with_glitches": (moving - idle) * per, "idle_pj_per_cycle": (idle - leak) * per, "leakage_w": leak / cells,
            "gate_level_vectors": min(n for n, _ in seen), "gate_level_mismatches": max(bad for _, bad in seen)}


def _spice_share(work: Path, row: Dict[str, Any]) -> None:
    """What part of the glitches is left when one of the routed cells is simulated as transistors: number_formats/glitch_share.py."""
    ran = subprocess.run([sys.executable, str(_scripts() / "glitch_share.py"), str(work), str(row["registers"] + 1), "--jobs", str(min(os.cpu_count() or 1, 4))], env={**os.environ, "ORFS": image()}, capture_output=True, text=True)
    if ran.returncode:
        raise PartError(f"SPICE: {(ran.stderr.strip().splitlines() or ['no reason given'])[-1]}. Files: {work}")
    found = json.loads((work / "glitch_share.json").read_text())
    if wrong := sum(part["settled_values_that_differ"] for part in found["stretches_from_the_last"]):
        raise PartError(f"SPICE: {wrong} nets did not settle to the value of the gates, so its glitches are not counted. Files: {work}")
    row["spice_glitch_share"] = found["share"]
    (work / "measured.json").write_text(json.dumps(row, indent=1) + "\n")


def measure(block: str, files: Sequence[Any], top: Optional[str] = None, *, ports: Optional[str] = None, tie: Optional[str] = None, param: Optional[str] = None, include: Sequence[Any] = (), zeros: float = 0.0,
            clock_ns: float = PERIOD_NS, spice: bool = False, work: Any = None, say: Callable[[str], None] = lambda line: None) -> Dict[str, Any]:
    """Everything above, in order. ``work`` keeps the netlist, the layout and the logs, and the same question asked again is answered from there."""
    if block not in PORTS:
        raise PartError(f"--rtl measures {', '.join(PORTS)}; {block} has no port contract yet")
    if zeros and block != "mac:int8":
        raise PartError("--zeros is for mac:int8: our own floating-point units have not been measured with zeros, so there is nothing to compare with")
    if not 1.0 <= clock_ns <= 20:
        raise PartError(f"--clock {clock_ns:g}: between 1 and 20 ns; our cells were laid out at {PERIOD_NS}")
    if zeros and zeros not in ZEROS:
        raise PartError(f"--zeros {zeros:g}: our own cell was measured with {', '.join(f'{z:g}' for z in ZEROS)}, so only these can be compared")
    if spice and block == "lane":
        raise PartError("--spice changes nothing for a lane: the chip's lanes are charged no glitches, ours or yours")
    if gone := next((f for f in files if not Path(f).is_file()), None):
        raise PartError(f"no such file: {gone}")
    begun = time.monotonic()
    tell = lambda line: say(f"{time.monotonic() - begun:5.0f} s  {line}")
    if need := missing(spice):
        if not shutil.which("docker") and shutil.which("yosys"):
            _checked_only(block, need, tell, [Path(f) for f in files], block, top, _pairs(ports, "--ports"), _pairs(tie, "--tie"), _pairs(param, "--param"), [Path(d) for d in include])
        raise PartError(f"{need}. {_by_hand(block)}")
    asked = hashlib.sha256(json.dumps([block, [Path(f).read_text() for f in files], top, ports, tie, param, [str(d) for d in include], zeros, clock_ns, [(_scripts() / n).read_text() for n in _FLOW], [(resource_path("repro", "circuit_corner") / n).read_text() for n in _BF16]]).encode()).hexdigest()
    if work and (Path(work) / "measured.json").is_file() and (kept := json.loads((Path(work) / "measured.json").read_text())).get("asked") == asked:
        say(f"         already measured, in {work}")
        if spice and "spice_glitch_share" not in kept:
            say("         simulating one cell as transistors, to see how many glitches are real (2 to 15 minutes, up to an hour without registers inside)")
            _spice_share(Path(work).resolve(), kept)
        return kept
    folder = Path(work).resolve() if work else Path(tempfile.mkdtemp(prefix="vlsr-rtl-"))
    folder.mkdir(parents=True, exist_ok=True)
    tell("reading the design with Yosys")
    design = read(folder, [Path(f) for f in files], block, top, _pairs(ports, "--ports"), _pairs(tie, "--tie"), _pairs(param, "--param"), [Path(d) for d in include])
    tell("checking 65,536 operations against exact results")
    registers = check(folder, block)
    stages = max(registers, 1) if design["registered_output"] else registers + 1           # clocks a sum takes through the cell
    cells = MESH[block][1]
    tell(f"correct, {registers} register{'s' * (registers != 1)} deep; placing and routing {cells} of them in our cell (the longest step: about {MINUTES[block]} minutes on 4 cores, up to 25 if it is much slower than {clock_ns:g} ns)")
    peak = route(folder, block, design["registered_output"], clock_ns)
    tell("simulating the routed gates, with cell delays and without")
    row = simulate(folder, block, stages, zeros, clock_ns)
    row.update(what=f"{design['top']}, given as Verilog, in our cell", block=block, top=design["top"], registers=stages - 1, clock_ns=clock_ns, period_ns=clock_ns - row["setup_slack_ns"], zeros=zeros,
               asked=asked, seconds=round(time.monotonic() - begun), peak_memory_bytes=peak, files=[Path(f).name for f in files])
    if row["gate_level_mismatches"]:
        raise PartError(f"the routed gates gave {row['gate_level_mismatches']} wrong sums in {row['gate_level_vectors']}" + f". Files: {folder}")
    if row["drc_violations"]:
        raise PartError(f"the router left {row['drc_violations']} rule violations, so its wires are not real. Files: {folder}")
    (folder / "measured.json").write_text(json.dumps(row, indent=1) + "\n")
    if spice:
        tell("simulating one cell as transistors, to see how many glitches are real (2 to 15 minutes, up to an hour without registers inside)")
        _spice_share(folder, row)
    if not work:
        shutil.rmtree(folder, ignore_errors=True)
    return row


# Into the chip ------------------------------------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _floating() -> Dict[str, Any]:
    return json.loads(resource_path("data", "number_formats", "nangate45_floating_cells.json").read_text())


def _charged(block: str, seen: Mapping[str, Any], share: float) -> float:
    """The share of its glitches a design is charged. The chip counts ``share`` of ours, whatever the block; a design whose glitches went through SPICE is charged more or less by as much as SPICE
    kept more or less of its glitches than of ours."""
    return share * seen["spice_glitch_share"] / _floating()["spice_glitch_share"][block] if "spice_glitch_share" in seen else share


def ours(block: str = "mac:int8", zeros: float = 0.0) -> Dict[str, Any]:
    """Our own cell, measured by the same scripts: g32, the BF16 cell, or the multiply-add of the vector lane."""
    from vlsr.array_corrections import _blocks, _zeros
    if block != "mac:int8":
        return dict(_floating()["cells"][block])
    row = dict(_blocks()["g32"])
    if zeros:
        row.update(_zeros()[ZEROS[zeros]])
    return {**row, "period_ns": PERIOD_NS - row["setup_slack_ns"], "registers": 0}


def _extra(row: Mapping[str, Any]) -> float:
    return row["pj_per_mac_with_glitches"] - row["pj_per_mac"]


def carried(block: str, own: Any, seen: Mapping[str, Any], share: float, yours_share: Optional[float] = None) -> Dict[str, Any]:
    """What the chip's block takes with the design in it. ``own``: the chip's block. The chip's cell sits in a larger mesh than the one measured here and comes from another synthesis, so switching,
    glitches, clock, leakage, area and period each move by the ratio of the two cells measured here, as other number formats do (vlsr/number_formats.py). ``share``: how much of the glitches of
    gate-level simulation the chip counts, for ours and, unless ``yours_share`` says otherwise, for yours."""
    from vlsr.array_corrections import GLITCH_BLOCK, _blocks
    ref = ours(block, seen["zeros"])
    if block == "lane":
        return _in_the_lane(own, seen, ref, yours_share or 0.0)
    name, how = GLITCH_BLOCK[block.removeprefix("mac:")]            # how the engine put glitches into its own number
    if how == "added":
        glitches = share * _extra(ref)
    else:
        rate = share * _extra(_blocks()[name]) / _blocks()[name]["pj_per_mac"]
        glitches = own["energy_pj"] * rate / (1 + rate)
    ratio = lambda key: seen[key] / ref[key]
    kept = 1.0 if yours_share is None or not share else yours_share / share
    return {"energy_pj": (own["energy_pj"] - glitches) * ratio("pj_per_mac") + glitches * kept * _extra(seen) / _extra(ref), "idle_pj": own["idle_pj"] * ratio("idle_pj_per_cycle"),
            "leakage_w": own["leakage_w"] * ratio("leakage_w"), "area_um2": own["area_um2"] * ratio("area_um2"),
            "period_ns": {corner: ns * ratio("period_ns") for corner, ns in own["period_ns"].items()}, "registers": own["registers"] + seen["registers"] - ref["registers"]}


def _in_the_lane(own: Any, seen: Mapping[str, Any], ref: Mapping[str, Any], share: float) -> Dict[str, Any]:
    """The lane holds more than its multiply-add, all of it from the same library, so the multiply-add is exchanged by difference and the rest stays. The operations that run in it keep their ratios.
    The engine charges a lane no glitches; ``share`` counts that much of both. The period follows the multiply-add's until the casts, next in our lane, are the longest."""
    from vlsr.circuit_parts import FMA_OPS, LANE_PARTS_NS
    at = lambda row: row["pj_per_mac"] + share * _extra(row)
    energy = own["energy_pj"]
    by = 1 + (at(seen) - at(ref)) / energy["fma"]
    plus = lambda key, now, was: own[key] + now - was
    casts = LANE_PARTS_NS["library"]["lane: casts"] / 10.77         # of the multiply-add's, both at the slow library (docs/results/one_corner.md)
    out = {"energy_pj": {op: pj * by if op in FMA_OPS else pj for op, pj in energy.items()}, "idle_pj": plus("idle_pj", seen["idle_pj_per_cycle"], ref["idle_pj_per_cycle"]),
           "leakage_w": plus("leakage_w", seen["leakage_w"], ref["leakage_w"]), "area_um2": plus("area_um2", seen["area_um2"], ref["area_um2"]),
           "period_ns": {corner: ns * max(seen["period_ns"] / ref["period_ns"], casts) for corner, ns in own["period_ns"].items()}, "registers": own["registers"] + seen["registers"] - ref["registers"]}
    if min(by, out["idle_pj"], out["leakage_w"], out["area_um2"]) <= 0:
        raise PartError("it takes so much less than our multiply-add that nothing would be left of the lane around it: the two cannot be exchanged by difference")
    return out


def _with_arrays(chip: Mapping[str, Any], count: int) -> Dict[str, Any]:
    chip = copy.deepcopy(dict(chip))
    chip["compute"]["arrays"]["count"] = count
    return chip


def _that_fit(chip: Mapping[str, Any]) -> Optional[int]:
    """How many arrays the die holds with the design in them. None when all of them do, or when the chip file does not count arrays."""
    from vlsr.ideas.circuits import compiled
    count = ((chip.get("compute") or {}).get("arrays") or {}).get("count") if isinstance(chip.get("compute"), Mapping) else None
    for n in range(count if type(count) is int else 1, 0, -1):
        try:
            compiled(chip if n == count or type(count) is not int else _with_arrays(chip, n))
            return None if n == count or type(count) is not int else n
        except ValueError as e:
            if "available" not in str(e) or n == 1:
                raise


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
    share = {"spice": SPICE_SHARE, "counted": 1.0}.get(accuracy.check(spec.get("accuracy")).get("array_glitches"), 0.0) if block != "lane" else 0.0
    name = name or seen["top"]
    source = f"{', '.join(seen['files'])}, routed on NanGate45 at {seen['clock_ns']:g} ns by vlsr circuit --rtl"
    mine = _charged(block, seen, share)
    make = lambda own, s=mine: own.but(name, source=source, **carried(block, own, seen, share, s))
    from vlsr.ideas.circuits import installed, swap
    fewer = _that_fit(swap(spec, block, make(installed(spec)[block])))
    found = c.answer(block, {}, chip=spec, name=name, source=source, make=make, ends=(lambda own: make(own, 0.0), lambda own: make(own, 1.0)), fit=(lambda chip: _with_arrays(chip, fewer)) if fewer else None, **how)
    return {**found, "chip": chip if isinstance(chip, str) else found["chip"], "measured": dict(seen), "measured_ours": ours(block, seen["zeros"]), "glitch_share": share, "glitch_share_of_yours": mine, "arrays": fewer and {"before": spec["compute"]["arrays"]["count"], "after": fewer}, "range_is": "none to all of its glitches" if block != "lane" else "none to all of the glitches of both"}


def table(seen: Mapping[str, Any], share: Optional[float] = None) -> List[str]:
    from vlsr.array_corrections import SPICE_SHARE
    ref, share = ours(seen["block"], seen["zeros"]), (SPICE_SHARE if seen["block"] != "lane" else 0.0) if share is None else share
    at = lambda s: lambda row: row["pj_per_mac"] + s * _extra(row)
    mine, theirs = _charged(seen["block"], seen, share), _floating()["spice_glitch_share"][seen["block"]]
    how = ("pJ   the chip's lanes are charged none" if not share else
           f"pJ   {mine:.0%} of yours, {share:.0%} of ours: SPICE kept {seen['spice_glitch_share']:.0%} of yours and {theirs:.0%} of ours" if "spice_glitch_share" in seen else
           f"pJ   {share:.0%} of them, the share SPICE kept in our own INT8 cell. Not measured on yours: --spice does that")
    rows = [("energy, no glitches", at(0), at(0), "pJ"), ("energy, all glitches", at(1), at(1), "pJ"), ("energy, as charged", at(mine), at(share), how),
            ("clock, a cycle", *(2 * [lambda row: row["idle_pj_per_cycle"]]), "pJ"), ("leakage", *(2 * [lambda row: 1e6 * row["leakage_w"]]), "uW"), ("area", *(2 * [lambda row: row["area_um2"]]), "um2"), ("shortest period", *(2 * [lambda row: row["period_ns"]]), "ns")]
    zeros = f", {seen['zeros']:.0%} of the activations zero" if seen["zeros"] else ""
    head = f"  Measured in {seen['units']} routed cells, NanGate45, 1.1 V, 25 C{zeros}"
    lines = [head, f"  {'':24s}{'yours':>9s}{'ours':>9s}{'ratio':>8s}"]
    lines += [f"  {what:24s}{yours(seen):9.4g}{our(ref):9.4g}{yours(seen) / our(ref):8.3f}  {unit}" for what, yours, our, unit in rows]
    return lines


def text(found: Mapping[str, Any]) -> str:
    from vlsr import circuit_answer as c
    seen = found["measured"]
    slack = seen["setup_slack_ns"]
    memory = f", {seen['peak_memory_bytes'] / 2 ** 30:.1f} GB at most" if seen.get("peak_memory_bytes") else ""
    asked = f"{seen['clock_ns']:g} ns"
    limits = [f"  {CHECKED[seen['block']]}.", f"  The routed gates gave {seen['gate_level_vectors']} of {seen['gate_level_vectors']} right. {seen['registers']} registers inside the cell, before the one that holds the {'result' if seen['block'] == 'lane' else 'sum'}. Took {seen['seconds'] / 60:.1f} minutes{memory}.",
              "  The same INT8 circuit written three ways came out up to 3% from ours in energy, so read nothing into less.",
              "  Operands are Gaussian, not captured. Wires add no delay to the glitches. " + ("Ratios to our cell in a small mesh are assumed to hold in the chip's." if seen["block"] != "lane" else "The rest of the lane is kept as it is."),
              *([f"  SPICE kept {_floating()['spice_glitch_share']['mac:bf16']:.0%} of the glitches of our BF16 cell, and the chip is charged {found['glitch_share']:.0%}: its own BF16 energy is probably low."] if seen["block"] == "mac:bf16" and found["glitch_share"] else []),
              f"  It was asked for {asked} and missed by {-slack:.2f}." if slack < 0 else f"  It was asked for {asked}, not for its best: the shortest period is what this layout reaches. --clock asks for another."]
    room = [f"  With yours the die holds {found['arrays']['after']} arrays, not {found['arrays']['before']}. That is counted below.", ""] if found.get("arrays") else []
    return "\n".join([*table(seen, found["glitch_share"]), "", *room, c.text(found), *limits])

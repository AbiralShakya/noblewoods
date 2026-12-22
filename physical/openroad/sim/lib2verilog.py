"""Generate zero-delay functional Verilog models of standard cells from a Liberty file.

usage: python3 lib2verilog.py <cells.lib[.gz]> [<more.lib[.gz]> ...] <out.v> [--skip-unsupported] [--specify]

The platform libraries ship with no simulation models, so the gate-level activity runs use
models written from the Liberty `function`, `ff`, `latch` and `three_state` attributes of the
same .lib that STA and power analysis read. Supported: combinational pins (! & | ^ and
parentheses, plus Liberty's + * ' forms), ff groups with next_state/clocked_on/clear/preset,
latch groups with enable/data_in, three_state outputs. Cells without functions (fill, tap,
antenna) become empty modules. Integrated clock-gating cells (statetable) raise an error
unless they are never instantiated (pass --skip-unsupported to emit them as stubs that
$fatal at time 0 if used).

--specify adds a specify block per cell with one zero-delay path for every delay arc of the Liberty timing groups
(combinational, edge, clear and preset arcs; constraint arcs such as setup and hold are left out), so an SDF from
STA can annotate cell and interconnect delays for gate-level timing simulation (iverilog -gspecify -ginterconnect).
Icarus Verilog 13 drops fractional delays of an SDF in TIMESCALE 1ns (checked on a two-inverter test: 0.1 ns paths
annotated as 0); write the SDF in picoseconds (sfu/gls.sh converts OpenSTA's output) before annotating.
"""

from __future__ import annotations

import re
import sys
from typing import Dict, List, Optional, Tuple


_DELAY_ARCS = {None, "combinational", "combinational_rise", "combinational_fall", "rising_edge", "falling_edge",
               "clear", "preset", "three_state_enable", "three_state_disable"}


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return text.replace("\\\n", " ")


def _groups(text: str, name: str):
    """Yield (arg, body) for each top-level `name (arg) { body }` in text."""
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(([^)]*)\)\s*\{")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            return
        depth, i = 1, m.end()
        while depth:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        yield m.group(1).strip().strip('"'), text[m.end():i - 1]
        pos = i


def _attr(body: str, key: str) -> Optional[str]:
    # only attributes at this group's top level: blank out nested groups first
    flat, depth = [], 0
    for c in body:
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0:
            flat.append(c)
    m = re.search(r"\b" + key + r"\s*:\s*(\"[^\"]*\"|[^;]+);", "".join(flat))
    return m.group(1).strip().strip('"') if m else None


def _expr(f: str) -> str:
    """Liberty boolean expression -> Verilog expression."""
    f = f.strip()
    f = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\s*'", r"!\1", f)          # postfix complement A'
    f = f.replace("+", "|").replace("*", "&").replace("!", "~")
    # implicit AND by whitespace between operands (rare in this library)
    f = re.sub(r"([A-Za-z0-9_)])\s+([A-Za-z_(~])", r"\1 & \2", f)
    f = f.replace("&  &", "&").replace("| &", "|").replace("& |", "|").replace("^ &", "^").replace("& ^", "^")
    if f in ("0", "1"):
        return "1'b" + f
    return f


def _specify(body: str) -> List[str]:
    paths = []
    for pname, pbody in _groups(body, "pin"):
        if (_attr(pbody, "direction") or "") != "output":
            continue
        for _, tbody in _groups(pbody, "timing"):
            kind = _attr(tbody, "timing_type")
            if kind not in _DELAY_ARCS:
                continue
            for rel in (_attr(tbody, "related_pin") or "").split():
                # edge arcs as edge-sensitive paths, so an SDF "(IOPATH (posedge CK) Q ...)" matches them
                edge = {"rising_edge": "posedge ", "falling_edge": "negedge "}.get(kind)
                line = (f"    ({edge}{rel} => ({pname} +: {rel})) = 0;" if edge else f"    ({rel} => {pname}) = 0;")
                if line not in paths:
                    paths.append(line)
    return ["  specify", *paths, "  endspecify"] if paths else []


def cell_models(lib_text: str, skip_unsupported: bool = False, specify: bool = False) -> List[str]:
    text = _strip_comments(lib_text)
    out = []
    for lib_name, lib_body in _groups(text, "library"):
        for cname, body in _groups(lib_body, "cell"):
            pins: List[Tuple[str, str, Optional[str], Optional[str]]] = []
            for pname, pbody in _groups(body, "pin"):
                pins.append((pname, _attr(pbody, "direction") or "", _attr(pbody, "function"),
                             _attr(pbody, "three_state")))
            ffs = list(_groups(body, "ff"))
            latches = list(_groups(body, "latch"))
            has_statetable = bool(list(_groups(body, "statetable")))
            ports = [p[0] for p in pins if p[1] in ("input", "output", "inout")]
            lines = [f"module {cname} ({', '.join(ports)});"]
            for p, d, _, _ in pins:
                if d in ("input", "output", "inout"):
                    lines.append(f"  {d} {p};")
            if has_statetable:
                if not skip_unsupported:
                    raise ValueError(f"cell {cname}: statetable cells are not supported")
                lines.append(f"  initial $fatal(1, \"{cname}: no functional model (statetable)\");")
                lines.append("endmodule")
                out.append("\n".join(lines))
                continue
            for arg, fbody in ffs:
                q, qn = [s.strip().strip("\"") for s in arg.split(",")]
                nxt = _expr(_attr(fbody, "next_state"))
                ck = _attr(fbody, "clocked_on")
                clr, pre = _attr(fbody, "clear"), _attr(fbody, "preset")
                lines.append(f"  reg {q};")
                lines.append(f"  wire {qn} = ~{q};")
                ck_edge = "negedge" if ck.strip().startswith("!") else "posedge"
                ck_sig = ck.strip().lstrip("!")
                sens = [f"{ck_edge} {ck_sig}"]
                body_lines = []
                cond = []
                if clr:
                    s = clr.strip()
                    sens.append(("negedge " if s.startswith("!") else "posedge ") + s.lstrip("!"))
                    cond.append((_expr(clr), f"{q} <= 1'b0;"))
                if pre:
                    s = pre.strip()
                    sens.append(("negedge " if s.startswith("!") else "posedge ") + s.lstrip("!"))
                    cond.append((_expr(pre), f"{q} <= 1'b1;"))
                if cond:
                    first = True
                    for c, act in cond:
                        body_lines.append(f"    {'if' if first else 'else if'} ({c}) {act}")
                        first = False
                    body_lines.append(f"    else {q} <= {nxt};")
                else:
                    body_lines.append(f"    {q} <= {nxt};")
                lines.append(f"  always @({' or '.join(sens)})")
                lines.append("  begin")
                lines += body_lines
                lines.append("  end")
            for arg, lbody in latches:
                q, qn = [s.strip().strip("\"") for s in arg.split(",")]
                en = _expr(_attr(lbody, "enable"))
                din = _expr(_attr(lbody, "data_in"))
                clr, pre = _attr(lbody, "clear"), _attr(lbody, "preset")
                lines.append(f"  reg {q};")
                lines.append(f"  wire {qn} = ~{q};")
                lines.append("  always @*")
                lines.append("  begin")
                kw = "if"
                if clr:
                    lines.append(f"    {kw} ({_expr(clr)}) {q} = 1'b0;")
                    kw = "else if"
                if pre:
                    lines.append(f"    {kw} ({_expr(pre)}) {q} = 1'b1;")
                    kw = "else if"
                lines.append(f"    {kw} ({en}) {q} = {din};")
                lines.append("  end")
            for p, d, fn, ts in pins:
                if d == "output" and fn is not None:
                    e = _expr(fn)
                    if ts is not None:
                        lines.append(f"  assign {p} = ({_expr(ts)}) ? 1'bz : ({e});")
                    else:
                        lines.append(f"  assign {p} = {e};")
            if specify:
                lines += _specify(body)
            lines.append("endmodule")
            out.append("\n".join(lines))
    return out


def _read(path: str) -> str:
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "rt") as fh:
            return fh.read()
    with open(path) as fh:
        return fh.read()


def main(argv):
    skip = "--skip-unsupported" in argv
    specify = "--specify" in argv
    args = [a for a in argv if not a.startswith("--")]
    libs, dst = args[:-1], args[-1]
    models = []
    for lib in libs:
        models += cell_models(_read(lib), skip_unsupported=skip, specify=specify)
    with open(dst, "w") as fh:
        fh.write(f"// generated by physical/openroad/sim/lib2verilog.py from {', '.join(l.split('/')[-1] for l in libs)}\n")
        fh.write("// functional models with zero-delay specify paths for SDF annotation\n" if specify else
                 "// zero-delay functional models (no timing): for switching-activity simulation only\n")
        fh.write("`timescale 1ps/1ps\n")
        fh.write("\n\n".join(models) + "\n")
    print(f"{len(models)} cell models -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1:])

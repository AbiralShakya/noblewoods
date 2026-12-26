"""python3 wrap.py FOLDER R C LR: a module with buses around the routed netlist, and its delays in picoseconds without the wires' own (as physical/openroad/number_formats/gls.sh)."""
import re, sys
out, (R, C, LR) = sys.argv[1], map(int, sys.argv[2:5])
head = ""
with open(f"{out}/routed.v") as f:
    for line in f:
        head += line if head or line.startswith("module slice") else ""
        if head and ");" in line: break
con = []
for q in (x.strip() for x in head.split("(", 1)[1].rsplit(");", 1)[0].split(",")):
    m = re.match(r"\\?(\w+)\[(\d+)\]", q); con.append(f".\\{m[1]}[{m[2]}] ({m[1]}[{m[2]}])" if m else f".{q}({q})")
bits = {"clk": 1, "act": R * 8, "v": 1, "s": 1, "wr": 1, "first": 1, "bank": 1, "addr": 9, "wdat": LR * C * 8, "wv": 1, "wg": 3, "drain": C * 32, "drain_v": C // 2, "clash": 1}
outs = {"drain", "drain_v", "clash"}
open(f"{out}/wrap.v", "w").write("module slice_wrap(" + ", ".join(("output" if k in outs else "input") + (f" [{b - 1}:0] {k}" if b > 1 else f" {k}") for k, b in bits.items())
                                 + ");\n slice u(" + ",\n ".join(c + " " for c in con) + ");\nendmodule\n")
ps = lambda m: f"({round(float(m[1]) * 1000)}:{round(float(m[1]) * 1000)}:{round(float(m[2]) * 1000)})"
with open(f"{out}/routed.sdf") as f, open(f"{out}/ps.sdf", "w") as g:
    for line in f:
        if "INTERCONNECT" in line: continue
        g.write(line.replace("(TIMESCALE 1ns)", "(TIMESCALE 1ps)") if "IOPATH" not in line else re.sub(r"\((-?[0-9.]+)::(-?[0-9.]+)\)", ps, line))

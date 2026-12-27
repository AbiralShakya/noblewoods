"""python3 wrap_bf16.py FOLDER C LR NB: a module with buses around the routed BF16 netlist (plain.v), as ../array_slice/wrap.py for INT8."""
import re
import sys

out, C, LR, NB = sys.argv[1], *map(int, sys.argv[2:5])
R, head = 64, ""
with open(f"{out}/plain.v") as f:
    for line in f:
        head += line if head or line.startswith("module slice") else ""
        if head and ");" in line:
            break
con = []
for q in (x.strip() for x in head.split("(", 1)[1].rsplit(");", 1)[0].split(",")):
    m = re.fullmatch(r"(\w+?)_(\d+)_", q)
    con.append(f".{q}({m[1]}[{m[2]}])" if m else f".{q}({q})")
bits = {"clk": 1, "act": R * 16, "v": 1, "s": 1, "wr": 1, "first": 1, "bank": 1, "addr": 10 if NB == 4 else 9, "wdat": LR * C * 16, "wv": 1, "wg": 3, "drain": C * 32, "drain_v": C // 2, "clash": 1}
outs = {"drain", "drain_v", "clash"}
open(f"{out}/wrap.v", "w").write("module slice_wrap(" + ", ".join(("output" if k in outs else "input") + (f" [{b - 1}:0] {k}" if b > 1 else f" {k}") for k, b in bits.items())
                                 + ");\n slice u(" + ",\n ".join(c + " " for c in con) + ");\nendmodule\n")

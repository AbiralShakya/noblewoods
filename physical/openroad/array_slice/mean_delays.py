"""python3 mean_delays.py routed.sdf cells.v out.v: cell models with each arc's mean delay in this layout, ps. Icarus cannot annotate a delay file of 100 MB in useful time.
Clock buffers and gates keep no delay, so that the clock stays level; wires add none, as in physical/openroad/number_formats."""
import re, sys
from collections import defaultdict
total = defaultdict(lambda: [0, 0.0, 0.0]); cell = None
arc = re.compile(r"IOPATH (?:\((?:posedge|negedge) )?(\w+)\)? (\w+) \((-?[\d.]+)::(-?[\d.]+)\)(?: \((-?[\d.]+)::(-?[\d.]+)\))?")
for line in open(sys.argv[1]):
    if "CELLTYPE" in line: cell = line.split('"')[1]
    elif "IOPATH" in line and (m := arc.search(line)):
        t = total[cell, m[1], m[2]]; t[0] += 1; t[1] += float(m[4]) * 1000; t[2] += float(m[6] or m[4]) * 1000
out, cell = [], None
for line in open(sys.argv[2]):
    if line.startswith("module "): cell = line.split()[1]
    m = re.match(r"(\s+\((?:posedge )?(\w+) => (?:\((\w+) \+: \w+\)|(\w+))\)) = 0;", line)
    if m and not cell.startswith(("CLKBUF", "CLKGATE")):
        t = total.get((cell, m[2], m[3] or m[4]))
        if t: line = f"{m[1]} = ({round(t[1] / t[0])}, {round(t[2] / t[0])});\n"
    out.append(line)
open(sys.argv[3], "w").writelines(out)

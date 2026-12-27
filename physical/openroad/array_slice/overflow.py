"""python3 -I overflow.py LOG CONGESTION_RPT [CUTS_UM]: tracks used and over by layer from the global router's log, and where the overflowing cells lie. DEF units: 2,000 a um."""
import re, sys
from collections import Counter
log = open(sys.argv[1]).read()
for line in log[log.rfind("Final congestion report"):].splitlines()[:14]: print(line)
try: t = open(sys.argv[2]).read()
except FileNotFoundError: t = ""
seen = Counter(); boxes = Counter()
for kind, body in re.findall(r"violation type: (.*?)\n(.*?)(?=violation type|\Z)", t, re.S):
    m = re.search(r"bbox = \(([\d.]+), ([\d.]+)\) - \(([\d.]+), ([\d.]+)\)", body); o = re.search(r"capacity:(\d+) usage:(\d+)", body)
    if m: x, y = float(m[1]), float(m[2]); n = int(o[2]) - int(o[1]) if o else 1; seen[kind.strip()] += n; boxes[round(y / 20) * 20, kind.strip()] += n
print("over, tracks:", dict(seen)); print("by height, um (20 um bins):")
for (y, k), n in sorted(boxes.items()): print(f"  y {y:6} {k:28} {n}")

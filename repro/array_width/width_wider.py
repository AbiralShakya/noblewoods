"""python3 -I width_wider.py MAPPED_V LIB COLUMNS: WIDER for flow_d.tcl so that a mesh column of a 64-row slice is 55.5 um wide, as in D's 8-column slice. The first lines of the floorplan in flow_d.tcl, solved for the width."""
import math, re, sys
COLUMN, R, UTIL, MACRO = 55.5, 64, 0.60, 205.96
netlist, lib, C = sys.argv[1], sys.argv[2], int(sys.argv[3])
area = {m[1]: float(m[2]) for m in re.finditer(r"\n\s*cell\s*\(\s*\"?(\w+)\"?\s*\)\s*\{.*?\n\s*area\s*:\s*([\d.]+)", open(lib).read(), re.S)}


def cells(text):
    """Standard-cell area of a hierarchical netlist, um2."""
    body = {}
    for m in re.finditer(r"\nmodule\s+(\\\S+|\w+)[^;]*;(.*?)\nendmodule", "\n" + text, re.S):
        body[m[1]] = re.findall(r"\n\s+(\\\S+|\w+)\s+(?:\\\S+|\w+)\s+\(", m[2])
    memo = {}
    def total(name):
        if name not in memo: memo[name] = sum(area[k] if k in area else total(k) if k in body else 0.0 for k in body[name])
        return memo[name]
    return total("slice")


S = cells(open(netlist).read()); triangle = R * (R + 1) / 2 * 8 * 4.6
pitch = math.sqrt((S / UTIL - triangle / UTIL) / (R * C)); width = max(C * pitch + triangle / UTIL / (R * pitch), MACRO + 70)
print(f"{COLUMN * C / (1 - triangle / S) - width:.1f}")
print(f"cells {S:.0f} um2, width without WIDER {width:.1f}, with {COLUMN * C / (1 - triangle / S):.1f}", file=sys.stderr)

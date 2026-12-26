"""python3 plain.py FOLDER: the routed netlist, its parasitics and the list of parts with plain names (plain.v, plain.spef, plain_parts.json). OpenSTA does not match a VCD's names when they hold brackets
and slashes: it annotated one pin in eight and guessed the rest."""
import json, re, sys
out = sys.argv[1]; names = {}
def new(n):
    return names.setdefault(n, re.sub(r"\W", "_", n) if re.fullmatch(r"\w+\[\d+\]", n) else f"e{len(names)}")
esc = re.compile(r"\\(\S+) "); port = re.compile(r"\w+\\\[\d+\\\]")
with open(f"{out}/routed.v") as f, open(f"{out}/plain.v", "w") as g:
    for line in f: g.write(esc.sub(lambda m: new(m[1]) + " ", line))
where = None
with open(f"{out}/routed.spef") as f, open(f"{out}/plain.spef", "w") as g:
    for line in f:
        if line.startswith("*NAME_MAP"): where = "map"
        elif line.startswith(("*PORTS", "*D_NET")): where = None
        elif where == "map" and line.startswith("*"):
            i, n = line.split(None, 1); n = n.strip().replace("\\", ""); line = f"{i} {names.get(n, n)}\n"
        elif "\\[" in line: line = port.sub(lambda m: new(m[0].replace("\\", "")), line)
        g.write(line)
parts = json.load(open(f"{out}/parts.json"))
json.dump({names.get(i.replace("\\", ""), i): g for i, g in parts.items()}, open(f"{out}/plain_parts.json", "w"))
print(len(names), "names made plain")

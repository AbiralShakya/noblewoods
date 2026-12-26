"""openroad -python measure.py NAME [routed]: area, wire and registers by what they belong to, from the netlist's own names. Repeaters count to the net they repeat."""
import json, os, sys
import odb
from openroad import Design, Tech
name, stage = sys.argv[1], (sys.argv[2:] or ["routed"])[0]
out = f"/w/out/{name}"
db = odb.dbDatabase.create(); db = odb.read_db(db, f"{out}/{stage}.odb"); block = db.getChip().getBlock(); u = block.getDbUnitsPerMicron()


def owner(inst):
    n = inst.getName().replace("\\", "")
    for start, group in (("g_r[", "cell"), ("feed/", "activation skew"), ("g_ws[", "weight skew"), ("g_s[", "sums"), ("clkbuf", "clock"), ("clkload", "clock"), ("delaybuf", "clock"), ("TAPCELL", "tap"), ("PHY", "tap"), ("FILL", "fill")):
        if n.startswith(start):
            return group
    return "control"


def is_buffer(inst):
    return inst.getMaster().getName().startswith(("BUF_", "CLKBUF_", "INV_")) and "/" not in inst.getName()


root = {}
def source(net):
    """The group that drives this net, through repeaters."""
    seen = []
    while net.getId() not in root:
        seen.append(net); drv = net.getFirstOutput()
        if drv is None:
            root[net.getId()] = ("pins", net.getName()); break
        inst = drv.getInst(); g = owner(inst)
        if g == "clock" or not is_buffer(inst):
            root[net.getId()] = (g, net.getName()); break
        before = [t.getNet() for t in inst.getITerms() if t.isInputSignal() and t.getNet()]
        if not before or before[0] in seen:
            root[net.getId()] = (g, net.getName()); break
        net = before[0]
    for s in seen:
        root[s.getId()] = root[net.getId()]
    return root[net.getId()]


area, count, macros, wire, layers, buses = {}, {}, 0, {}, {}, {}
flops = {}
for i in block.getInsts():
    m = i.getMaster(); a = m.getWidth() * m.getHeight() / u / u
    if m.isBlock():
        macros += a; continue
    g = owner(i)
    if g == "control" and is_buffer(i):
        o = i.getFirstOutput()
        if o and o.getNet():
            g = source(o.getNet())[0]; count["repeaters: " + g] = count.get("repeaters: " + g, 0) + 1; area["repeaters: " + g] = area.get("repeaters: " + g, 0) + a
    area[g] = area.get(g, 0) + a; count[g] = count.get(g, 0) + 1
    if m.getName().startswith("DFF"): flops[g] = flops.get(g, 0) + 1
for n in block.getNets():
    if n.getSigType() in ("POWER", "GROUND"):
        continue
    w = n.getWire()
    if w is None:
        continue
    length = w.getLength() / u; g = "clock" if n.getSigType() == "CLOCK" else source(n)[0]
    sinks = {owner(t.getInst()) for t in n.getITerms() if t.isInputSignal() and not is_buffer(t.getInst())}
    where = g
    if g == "weight skew": where = "weight bus"  if "cell" in sinks or is_buffer(n.getFirstOutput().getInst()) else "weight skew, inside"
    if g == "sums": where = "sum return" if "cell" in sinks or "u_top" in source(n)[1] else "sum SRAM"
    if g == "cell" and "sums" in sinks: where = "sums to SRAM"
    if g == "pins" and n.getFirstOutput() is None: where = "pins"
    wire[where] = wire.get(where, 0) + length
box, core = block.getDieArea(), block.getCoreArea()
r = {"name": name, "die_um": [box.dx() / u, box.dy() / u], "core_mm2": core.dx() * core.dy() / u / u / 1e6, "macro_mm2": macros / 1e6, "cell_um2": {k: round(v, 1) for k, v in sorted(area.items())},
     "instances": dict(sorted(count.items())), "flip_flops": flops, "wire_mm": {k: round(v / 1000, 2) for k, v in sorted(wire.items())}}
json.dump(r, open(f"{out}/measure_{stage}.json", "w"), indent=1); print(json.dumps(r, indent=1))

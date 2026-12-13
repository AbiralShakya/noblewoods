"""Write an OpenROAD top-level assembly of a placed design from its inspection JSON.

Usage: make_chip.py INSPECT_JSON WORK [--die NAME]

The accepted floorplan's blocks on one die become hard macros at their placed positions: an
abstract LEF (outline, bus pins where the floorplan's routes end, metal6 power pins, obstructions
on metal1-metal5) and a Liberty view (clock and bus pins, and the block's peak power as leakage so
the power-grid analysis draws its current). Every on-die route becomes one net per installed wire
between the two blocks. The top level has only these macros, the chip clock net to every compute
bank, and the power grid; ORFS then builds the clock tree, routes globally and analyzes IR drop.

Power pins. PDNSim (OpenROAD psm, ir_network.cpp generatePolygonsFromITerms) puts one terminal node at the
centre of each rectangle of a macro's power pin and feeds the instance current to those terminals through
1 mOhm virtual edges. A power pin drawn as one strip over the block's full height would make the whole block
current flow along the strip to its midpoint (about 1.4 V on a 5.8 mm metal6 strip of a compute bank), a drop
of the abstract view, not of the grid. Each strip is therefore written as segments one metal7 strap pitch long,
so the block draws its current where the chip grid's straps reach it.

Supply bumps. The bump array PDNSim analyzes is the power-pad lattice of the power-delivery derivation
(noblewoods.derivations.pdn, data/derivations/pdn.json, option "microbump"): pads on the tech's microbump site
pitch, one VDD pad every pad_spacing_um in x and y, pad size half the site pitch. Two sensitivity cases vary
the pad size and the pad spacing.
"""

import argparse
import hashlib
import json
import re
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from math import ceil, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from noblewoods.chip_routes import installed_routes  # noqa: E402

PDN_JSON = REPO / "data" / "derivations" / "pdn.json"
PDN_OPTION = "microbump"
FLOW_SCRIPTS = ("chip_place.tcl", "chip_route_grid.tcl", "chip_pdn.tcl", "chip_analyze.tcl", "chip_database.tcl")
MANUFACTURING_GRID_UM = Decimal("0.005")  # Nangate45 tech LEF MANUFACTURINGGRID
# Leave room outside the floorplan for the two rails of the M6/M7 core ring.
DIE_MARGIN_UM = Decimal("8")
# ORFS rounds the core inward to Nangate45 placement rows (0.19 × 1.4 µm sites).
MACRO_SHIFT_UM = DIE_MARGIN_UM + Decimal("1.4") + MANUFACTURING_GRID_UM
TARGET_GCELLS_SHORT_AXIS = 256
DBU_PER_UM = 2000  # Nangate45 tech LEF DATABASE MICRONS
PIN_PITCH_UM = {"metal5": 0.28, "metal6": 0.28}
# Preferred-direction track offsets in the Nangate45 platform's make_tracks.tcl.
PIN_TRACK_OFFSET_UM = {"metal5": 0.07, "metal6": 0.095}
PIN_SIZE_UM = 0.14
POWER_PITCH_UM, POWER_WIDTH_UM = 40.0, 2.0
EDGE_UM = 1.0


def strap_pitch_um(layer="metal7", pdn_tcl=HERE / "chip_pdn.tcl"):
    """Pitch of the chip grid's stripes on ``layer``, read from the PDN script the flow runs."""
    found = re.search(r"add_pdn_stripe\s.*-layer\s+\{%s\}.*-pitch\s+\{([\d.]+)\}" % layer, pdn_tcl.read_text())
    if not found:
        raise ValueError(f"{pdn_tcl}: no {layer} stripe with a pitch")
    return float(found.group(1))


def pin_segments(low, high, segment_um):
    """[low, high] cut into consecutive pieces of at most ``segment_um`` (the whole span when 0)."""
    if not isfinite(segment_um) or segment_um < 0:
        raise ValueError("power_pin_segment_um: expected a finite nonnegative length")
    start, stop = (Decimal(str(v)) for v in (low, high))
    if segment_um == 0:
        return [(low, high)]
    step = (Decimal(str(segment_um)) / MANUFACTURING_GRID_UM).to_integral_value(
        rounding=ROUND_FLOOR) * MANUFACTURING_GRID_UM
    if step == 0:
        raise ValueError(f"power_pin_segment_um: use 0 or at least {MANUFACTURING_GRID_UM} um")
    count = ceil((stop - start) / step)
    return [(float(start + i * step), float(min(stop, start + (i + 1) * step))) for i in range(count)]


def bump_cases(pdn_json=PDN_JSON, option=PDN_OPTION):
    """PDNSim bump settings from the power-delivery derivation's pad lattice, with two sensitivity cases.

    PDNSim places a bump every bump_dx, bump_dy (integer um) and keeps one in bump_interval of them; a square
    VDD lattice of pad_spacing_um is bump_dx = bump_dy = pad_spacing_um with interval 1."""
    rows = {r["option"]: r for r in json.loads(Path(pdn_json).read_text())["options"]}
    row = rows[option]
    if not row["feasible"]:
        raise ValueError(f"{pdn_json}: option {option} is not feasible")
    spacing, pad, site = row["pad_spacing_um"], row["pad_um"], row["pitch_um"]
    cases = [("reference", spacing, pad), ("pad_0.6x", spacing, 0.6 * pad), ("spacing_2x", 2 * spacing, pad)]
    out = []
    for tag, dx, size in cases:
        if abs(dx - round(dx)) > 1e-9 or abs(size - round(size)) > 1e-9:
            raise ValueError(f"PDNSim takes integer um bump settings; {tag} has pitch {dx} and size {size}")
        out.append({"case": tag, "bump_dx_um": int(round(dx)), "bump_dy_um": int(round(dx)),
                    "bump_size_um": int(round(size)), "bump_interval": 1})
    return {"cases": out, "site_pitch_um": site, "pad_shape_derivation": row["pad_shape"],
            "source": f"{Path(pdn_json).relative_to(REPO)} option {option}: pads on the {site:g} um microbump sites, "
                      f"one VDD pad every {spacing:g} um in x and y, {pad:g} um pads (half the site pitch); "
                      "PDNSim draws each bump as a square of bump_size_um"}


def name_of(key):
    return re.sub(r"[^A-Za-z0-9_]", "_", key)


def bank_power_w(logic):
    """Peak power of one compute bank: every mesh clocked, the busiest format active, plus leakage."""
    matrix = logic["matrix"]
    clock_hz = matrix["clock_ghz"] * 1e9
    meshes = matrix["meshes"].values()
    idle = sum(m["idle_pj_per_cycle"] for m in meshes)
    active = max(m["energy_pj_per_mac"] * m["rows"] * m["columns"] for m in meshes)
    leakage = sum(m["leakage_w"] for m in meshes)
    vector = logic.get("vector") or {}
    idle += vector.get("idle_pj_per_cycle", 0.0)
    leakage += vector.get("leakage_w", 0.0)
    return (idle + active) * 1e-12 * clock_hz + leakage


def nearest_edge(block, x_um, y_um):
    w, h = block["w"], block["h"]
    rx, ry = x_um - block["x"], y_um - block["y"]
    distances = {"W": rx, "E": w - rx, "S": ry, "N": h - ry}
    side = min(distances, key=distances.get)
    along = ry if side in "WE" else rx
    return side, min(max(along, EDGE_UM), (h if side in "WE" else w) - EDGE_UM)


def track_origin(block, side, layer):
    origin = block["y"] if side in "WE" else block["x"]
    return PIN_TRACK_OFFSET_UM[layer] - origin - float(MACRO_SHIFT_UM)


def place_pins(block, side, pins):
    """Pack all pins on one edge, preserving their preferred order and separation."""
    layer = "metal5" if side in "WE" else "metal6"
    length = block["h"] if side in "WE" else block["w"]
    pitch = PIN_PITCH_UM[layer] * 2
    # Reserve the north-edge centre for the clock pin of a compute macro.
    blocked = block.get("clock_offset") if side == "N" else None
    origin = track_origin(block, side, layer)
    first = origin + ceil((EDGE_UM - origin) / pitch) * pitch
    slots = [first + i * pitch for i in range(int((length - EDGE_UM - first) / pitch) + 1)]
    if blocked is not None:
        slots = [slot for slot in slots if abs(slot - blocked) >= pitch]
    if len(pins) > len(slots):
        raise ValueError(f"{block['name']} {side} edge needs {len(pins)} {layer} pins but fits {len(slots)}")
    result = []
    start = 0
    for index, (name, direction, preferred) in enumerate(sorted(pins, key=lambda pin: pin[2])):
        stop = len(slots) - (len(pins) - index)
        while start < stop and abs(slots[start + 1] - preferred) < abs(slots[start] - preferred):
            start += 1
        result.append((name, direction, side, slots[start], layer))
        start += 1
    return result


def rect(side, offset, block, layer):
    s = PIN_SIZE_UM / 2
    w, h = block["w"], block["h"]
    x, y = {"W": (s, offset), "E": (w - s, offset), "S": (offset, s), "N": (offset, h - s)}[side]
    return f"      LAYER {layer} ;\n        RECT {x - s:.3f} {y - s:.3f} {x + s:.3f} {y + s:.3f} ;\n"


def build(inspect, die_name=None):
    plan = inspect["fabric"]["floorplan"]
    logic = inspect["fabric"]["logic"]
    dies = plan["dies"]
    if die_name is None:
        die_name = next((n for n, d in dies.items() if any(k.startswith("array/") for k in d["blocks"])), None)
    if die_name not in dies:
        raise ValueError(f"fabric.floorplan.dies: no selected compute die ({die_name!r})")
    die = dies[die_name]
    blocks = {}
    names = set()
    for key, b in die["blocks"].items():
        name = name_of(key)
        if name in names:
            raise ValueError(f"fabric.floorplan.dies.{die_name}.blocks.{key}: colliding assembly name {name!r}")
        names.add(name)
        blocks[key] = {"name": name, "x": b["x_mm"] * 1000, "y": b["y_mm"] * 1000,
                       "w": b["width_mm"] * 1000, "h": b["height_mm"] * 1000, "pins": [], "clock": key.startswith("array/")}

    def owner(index, route, end, point):
        field = f"fabric.floorplan.routes[{index}].{end}"
        x, y = (v * 1000 for v in point)
        inside = [k for k, b in blocks.items()
                  if b["x"] - 1e-3 <= x <= b["x"] + b["w"] + 1e-3 and b["y"] - 1e-3 <= y <= b["y"] + b["h"] + 1e-3]
        declared = route.get(f"{end}_block", route.get(end))
        if declared is not None:
            if declared not in inside:
                raise ValueError(f"{field}: pin {point!r} does not belong to placed block {declared!r}")
            return declared
        if len(inside) != 1:
            raise ValueError(f"{field}: pin {point!r} needs one named placed block; candidates {inside}")
        return inside[0]

    nets = []
    for index, route, points, bundles in installed_routes(plan, die_name):
        a = owner(index, route, "from", points[0])
        b = owner(index, route, "to", points[-1])
        if a == b:
            raise ValueError(f"fabric.floorplan.routes[{index}]: both terminals belong to {a!r}")
        wires = route["lane_count"]
        names = [f"r{index}_{bit}" for bit in range(wires)]
        for end, (key, point) in enumerate(((a, points[0]), (b, points[-1]))):
            block = blocks[key]
            side, centre = nearest_edge(block, point[0] * 1000, point[1] * 1000)
            layer = "metal5" if side in "WE" else "metal6"
            pitch = 2 * PIN_PITCH_UM[layer]
            directions = [bundle[end] for bundle in bundles for _ in range(bundle[2])]
            block["pins"].extend((name, direction, side, centre + (bit - (wires - 1) / 2) * pitch)
                                 for bit, (name, direction) in enumerate(zip(names, directions)))
        nets.append({"route": index, "family": route["family"], "from": a, "to": b, "wires": wires,
                     "names": [(name, name) for name in names]})
    for block in blocks.values():
        x0, y0 = (snap_nearest(block[key]) for key in ("x", "y"))
        x1, y1 = (snap_nearest(block[pos] + block[size]) for pos, size in (("x", "w"), ("y", "h")))
        block.update(x=x0, y=y0, w=x1 - x0, h=y1 - y0)
        if block["clock"]:
            origin = track_origin(block, "N", "metal6")
            pitch = PIN_PITCH_UM["metal6"]
            block["clock_offset"] = origin + round((block["w"] / 2 - origin) / pitch) * pitch
        pending = block["pins"]
        block["pins"] = [pin for side in "WESN" for pin in place_pins(
            block, side, [(n, d, c) for n, d, edge, c in pending if edge == side])]
    return die_name, die, blocks, nets, [], bank_power_w(logic), logic["matrix"]["clock_ghz"]


def strip_offsets(width, net):
    x = POWER_PITCH_UM / 2 + (0 if net == "VDD" else POWER_PITCH_UM / 2)
    while x + POWER_WIDTH_UM < width:
        yield x
        x += POWER_PITCH_UM


def power_pin_counts(blocks, segment_um):
    counts = {}
    for block in blocks.values():
        pieces = pin_segments(EDGE_UM, snap_nearest(block["h"] - EDGE_UM), segment_um)
        for net in ("VDD", "VSS"):
            strips = sum(1 for _ in strip_offsets(block["w"], net))
            if not strips or not pieces:
                raise ValueError(f"{block['name']}: dimensions cannot hold {net} power pins")
            counts[f"u_{block['name']}/{net}"] = [strips * len(pieces)]
    return counts


def lef(blocks, segment_um):
    out = ["VERSION 5.8 ;", "BUSBITCHARS \"[]\" ;", "DIVIDERCHAR \"/\" ;", ""]
    for b in blocks.values():
        out += [f"MACRO {b['name']}", "  CLASS BLOCK ;", "  ORIGIN 0 0 ;", f"  SIZE {b['w']:.3f} BY {b['h']:.3f} ;",
                "  SYMMETRY X Y ;"]
        if b["clock"]:
            out += ["  PIN clock", "    DIRECTION INPUT ;", "    USE CLOCK ;", "    PORT",
                    rect("N", b["clock_offset"], b, "metal6").rstrip(), "    END", "  END clock"]
        for name, direction, side, offset, layer in b["pins"]:
            out += [f"  PIN {name}", f"    DIRECTION {direction} ;", "    USE SIGNAL ;", "    PORT",
                    rect(side, offset, b, layer).rstrip(), "    END", f"  END {name}"]
        for net, use in (("VDD", "POWER"), ("VSS", "GROUND")):
            out += [f"  PIN {net}", "    DIRECTION INOUT ;", f"    USE {use} ;", "    PORT", "      LAYER metal6 ;"]
            pieces = pin_segments(EDGE_UM, snap_nearest(b["h"] - EDGE_UM), segment_um)
            for x in strip_offsets(b["w"], net):
                for y0, y1 in pieces:
                    out.append(f"        RECT {x:.3f} {y0:.3f} {x + POWER_WIDTH_UM:.3f} {y1:.3f} ;")
            out += ["    END", f"  END {net}"]
        out += ["  OBS"]
        for layer in ("metal1", "metal2", "metal3", "metal4", "metal5"):
            out += [f"    LAYER {layer} ;", f"      RECT 0 0 {b['w']:.3f} {b['h']:.3f} ;"]
        out += [f"  END", f"END {b['name']}", ""]
    out.append("END LIBRARY")
    return "\n".join(out) + "\n"


def liberty(blocks, bank_power_w, clock_cap_ff):
    out = ["library (chip_blocks) {", "  delay_model : table_lookup ;", "  time_unit : \"1ns\" ;",
           "  voltage_unit : \"1V\" ;", "  current_unit : \"1mA\" ;", "  capacitive_load_unit (1,ff) ;",
           "  leakage_power_unit : \"1nW\" ;", "  pulling_resistance_unit : \"1kohm\" ;",
           "  nom_voltage : 1.1 ;", "  nom_temperature : 25 ;", "  nom_process : 1 ;"]
    for b in blocks.values():
        power_nw = bank_power_w * 1e9 if b["clock"] else 0.0
        out += [f"  cell ({b['name']}) {{", f"    area : {b['w'] * b['h']:.3f} ;", "    dont_touch : true ;",
                f"    cell_leakage_power : {power_nw:.17g} ;",
                "    pg_pin (VDD) { voltage_name : VDD ; pg_type : primary_power ; }",
                "    pg_pin (VSS) { voltage_name : VSS ; pg_type : primary_ground ; }"]
        if b["clock"]:
            out += [f"    pin (clock) {{ direction : input ; clock : true ; capacitance : {clock_cap_ff} ; }}"]
        for name, direction, *_ in b["pins"]:
            out += [f"    pin ({name}) {{ direction : {direction.lower()} ; capacitance : 1.0 ; }}"]
        out += ["  }"]
    out.append("}")
    return "\n".join(out) + "\n"


def verilog(blocks, nets):
    wires, ports = {}, {b["name"]: [] for b in blocks.values()}
    for net in nets:
        for bit, (src, dst) in enumerate(net["names"]):
            wire = f"n{net['route']}_{bit}"
            wires[wire] = True
            ports[blocks[net["from"]]["name"]].append((src, wire))
            ports[blocks[net["to"]]["name"]].append((dst, wire))
    out = ["module chip (input clock);"] + [f"  wire {w};" for w in wires]
    for b in blocks.values():
        conns = ([".clock(clock)"] if b["clock"] else []) + [f".{p}({w})" for p, w in ports[b["name"]]]
        out.append(f"  (* keep *) {b['name']} u_{b['name']} ({', '.join(conns)});")
    out.append("endmodule")
    return "\n".join(out) + "\n"


def snap_up(value):
    return (Decimal(str(value)) / MANUFACTURING_GRID_UM).to_integral_value(
        rounding=ROUND_CEILING) * MANUFACTURING_GRID_UM


def snap_nearest(value):
    return float((Decimal(str(value)) / MANUFACTURING_GRID_UM).to_integral_value(
        rounding=ROUND_HALF_UP) * MANUFACTURING_GRID_UM)


def floorplan_bounds(width_um, height_um):
    width, height = map(snap_up, (width_um, height_um))
    margin = DIE_MARGIN_UM
    die = (Decimal(0), Decimal(0), width + 2 * MACRO_SHIFT_UM, height + 2 * MACRO_SHIFT_UM)
    core = (margin, margin, die[2] - margin, die[3] - margin)
    return die, core


def expected_database(die, blocks, nets):
    """Expected OpenDB geometry and terminal identities for the inspected routes."""
    die_bounds, core_bounds = floorplan_bounds(die["width_mm"] * 1000, die["height_mm"] * 1000)
    to_dbu = lambda values: [round(float(v) * DBU_PER_UM) for v in values]
    margin = float(MACRO_SHIFT_UM)
    macros = {"u_" + b["name"]: to_dbu((b["x"] + margin, b["y"] + margin,
                                        b["x"] + b["w"] + margin, b["y"] + b["h"] + margin))
              for b in blocks.values()}
    directions = {key: {p[0]: p[1] for p in block["pins"]} for key, block in blocks.items()}
    signals = {}
    for route in nets:
        origin, dest = route["from"], route["to"]
        for bit, (src, dst) in enumerate(route["names"]):
            signals[f"n{route['route']}_{bit}"] = sorted(
                f"u_{blocks[key]['name']}/{pin}:{directions[key][pin]}" for key, pin in ((origin, src), (dest, dst)))
    clock_sinks = sorted(f"u_{b['name']}/clock" for b in blocks.values() if b["clock"])
    return {"dbu": DBU_PER_UM, "die": to_dbu(die_bounds), "requested_core": to_dbu(core_bounds),
            "macro": macros, "signal": signals, "clock_sinks": clock_sinks,
            "target_global_route_tile_um": float(snap_up(min(die_bounds[2:]) / TARGET_GCELLS_SHORT_AXIS))}

def write(inspect_path, work, die_name=None, clock_cap_ff=1.421, segment_um=None):
    inspect_bytes = Path(inspect_path).read_bytes()
    inspect = json.loads(inspect_bytes)
    die_name, die, blocks, nets, skipped, power, clock_ghz = build(inspect, die_name)
    segment_um = strap_pitch_um() if segment_um is None else segment_um
    if not isfinite(segment_um) or segment_um < 0:
        raise ValueError("power_pin_segment_um: expected a finite nonnegative length")
    if not isfinite(clock_cap_ff) or clock_cap_ff <= 0:
        raise ValueError("bank_clock_pin_cap_ff: expected a positive finite capacitance")
    bumps = bump_cases()
    work.mkdir(parents=True, exist_ok=True)
    supply_rectangles = power_pin_counts(blocks, segment_um)
    (work / "blocks.lef").write_text(lef(blocks, segment_um))
    (work / "psm_sources.tcl").write_text("set nw_bump_cases {\n" + "".join(
        f"  {{{c['case']} {c['bump_dx_um']} {c['bump_dy_um']} {c['bump_size_um']} {c['bump_interval']}}}\n"
        for c in bumps["cases"]) + "}\nset nw_bank_loads {\n" + "".join(
        f"  u_{b['name']} {power:.17g}\n" for b in blocks.values() if b["clock"]) + "}\n")
    (work / "blocks.lib").write_text(liberty(blocks, power, clock_cap_ff))
    (work / "chip.v").write_text(verilog(blocks, nets))
    expected = expected_database(die, blocks, nets)
    rows = [f"  {{{name} {' '.join(map(str, xy))}}}" for name, xy in expected["macro"].items()]
    # Copy the flow scripts beside the generated design so its inputs do not depend on the checkout location.
    for script in FLOW_SCRIPTS:
        (work / script).write_bytes((HERE / script).read_bytes())
    (work / "blocks.tcl").write_text(
        "source [file join [file dirname [info script]] chip_place.tcl]\nplace_chip_macros {\n" + "\n".join(rows) + "\n}\n")
    width, height = die["width_mm"] * 1000, die["height_mm"] * 1000
    die_bounds, core_bounds = floorplan_bounds(width, height)
    tile_um = snap_up(min(die_bounds[2:]) / TARGET_GCELLS_SHORT_AXIS)
    (work / "route_grid.tcl").write_text(
        f"set nw_route_tile_um {tile_um}\nsource [file join [file dirname [info script]] chip_route_grid.tcl]\n")
    period = 1 / clock_ghz
    (work / "constraint.sdc").write_text(
        f"current_design chip\ncreate_clock -name core_clock -period {period:.4f} [get_ports clock]\n")
    (work / "config.mk").write_text(
        "export PLATFORM = nangate45\n"
        "export DESIGN_NAME = chip\n"
        f"export DESIGN_NICKNAME = {work.name}\n"
        "export VERILOG_FILES = $(dir $(DESIGN_CONFIG))chip.v\n"
        "export SDC_FILE = $(dir $(DESIGN_CONFIG))constraint.sdc\n"
        "export ADDITIONAL_LEFS = $(dir $(DESIGN_CONFIG))blocks.lef\n"
        "export ADDITIONAL_LIBS = $(dir $(DESIGN_CONFIG))blocks.lib\n"
        f"export DIE_AREA = {' '.join(map(str, die_bounds))}\n"
        f"export CORE_AREA = {' '.join(map(str, core_bounds))}\n"
        "export MACRO_PLACEMENT_TCL = $(dir $(DESIGN_CONFIG))blocks.tcl\n"
        "export MACRO_PLACE_HALO = 2 2\n"
        "export PLACE_DENSITY = 0.30\n"
        # Cut placement rows at the macros. The upper-metal abstract has no standard-cell supply.
        "export TAPCELL_TCL =\n"
        "export PDN_TCL = $(dir $(DESIGN_CONFIG))chip_pdn.tcl\n"
        "export PRE_GLOBAL_ROUTE_TCL = $(dir $(DESIGN_CONFIG))route_grid.tcl\n"
        "export POST_GLOBAL_ROUTE_TCL = $(dir $(DESIGN_CONFIG))chip_analyze.tcl\n"
        # Match the layer adjustments in the analytical stack.
        "export GLOBAL_ROUTE_USE_CUGR = 1\n"
        "export GLOBAL_ROUTE_CUGR_ADJUSTMENT_SCALE = 1.0\n"
        "export SYNTH_HIERARCHICAL = 0\n"
        "export TNS_END_PERCENT = 100\n")
    summary = {"die": die_name, "die_um": [width, height], "blocks": len(blocks),
               "inspect_sha256": hashlib.sha256(inspect_bytes).hexdigest(),
               "assembly_die_bounds_um": list(map(float, die_bounds)),
               "assembly_core_bounds_um": list(map(float, core_bounds)),
               "target_global_route_tile_um": float(tile_um),
               "compute_banks": sum(b["clock"] for b in blocks.values()), "nets": sum(n["wires"] for n in nets),
               "routes": len(nets), "skipped_routes": skipped, "bank_peak_power_w": power, "clock_ghz": clock_ghz,
               "bank_clock_pin_cap_ff": clock_cap_ff,
               "power_scope": "compute banks draw their peak power (every mesh clocked, busiest format active, "
                              "leakage); other blocks draw none in this assembly",
               "wires": "one net per installed conductor, retaining shared or separate directions",
               "zero_length_sram_routes": sum(r["host"] == die_name and r["family"] == "SRAM gap" and
                                              r.get("length_mm") == 0 for r in inspect["fabric"]["floorplan"]["routes"]),
               "blocks_without_signal_pins": [k for k, b in blocks.items() if not b["pins"] and not b["clock"]],
               "power_pin_segment_um": segment_um,
               "power_pin_rectangles": sum(v[0] for v in supply_rectangles.values()),
               "power_pins": (f"metal6 VDD and VSS strips {POWER_WIDTH_UM:g} um wide every {POWER_PITCH_UM:g} um per net, "
                              + (f"each cut into segments of at most {segment_um:g} um (the metal7 strap pitch) so "
                                 "PDNSim draws the block current along the strip" if segment_um > 0 else
                                 "each one rectangle: PDNSim draws the block current at the strip midpoint")),
               "bumps": bumps}
    (work / "chip-inputs.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inspect", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--die")
    parser.add_argument("--power-pin-segment-um", type=float,
                        help="longest rectangle of a macro power pin (default: the chip grid's metal7 strap pitch; "
                             "0 draws each strip as one rectangle)")
    parser.add_argument("--bank-clock-pin-cap-ff", type=float, default=1.421,
                        help="input capacitance of a bank's root clock buffer (Nangate45 CLKBUF_X3 A pin)")
    args = parser.parse_args()
    try:
        result = write(args.inspect, args.work.resolve(), args.die, args.bank_clock_pin_cap_ff,
                       segment_um=args.power_pin_segment_um)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f"{args.inspect}: {exc}")
    print(json.dumps(result, indent=1))

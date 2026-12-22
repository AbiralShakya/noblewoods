"""Whole-chip analytical model of a placed die: floorplan, global wiring, clock tree and power grid.

The floorplan (vlsr.floorplan) places the die's blocks and routes; the characterized blocks carry their own
energy, area and clock trees. This module adds what only the assembled chip has, each part from an established
method and the same stack the OpenROAD assembly (physical/openroad/chip) builds, data/chip/nangate45_chip.yaml:

* Floorplan: die and block areas by kind, and the utilization of the die.
* Global wiring: every installed on-die wire from the floorplan's routes (Manhattan, as the floorplan routes
  them), its total length, and routing demand against track capacity on a grid of tiles by RUDY (rectangular
  uniform wire density: Spindler and Johannes, DATE 2007): a net of n wires spanning a w x h box puts n / h
  horizontal and n / w vertical tracks per micron uniformly over the box. Capacity is the LEF track count of every
  routing layer the global router may use, less the platform's layer adjustment, less the power straps and block
  pins on those layers, and over a block only the layers the block does not obstruct.
* Clock tree: vlsr.chip_assembly (the buffered CLKBUF_X3 H-tree of vlsr.clock_htree).
* Power grid: the static drop of one supply net over each loaded block, by the power-delivery derivation's
  periodic pad-cell solver (silicon.links.cell_ir_drop; docs/POWER_DELIVERY.md) on the grid over the blocks (chip
  metal7 straps crossing the blocks' metal6 power pins), with the block's peak power spread over its area and the
  supply pads of data/derivations/pdn.json. An explicit stripe, via and pin mesh of one periodic cell
  (``pad_cell_mesh``) checks the homogenised sheet, and with the block's pins tied to one node it reproduces the
  load model OpenROAD's PDNSim uses for a hard macro.

Everything is reported beside the block-sum ledger; nothing here is charged to step energy.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vlsr._resources import resource_path
from vlsr.chip_routes import installed_routes

STACK_PATH = ("data", "chip", "nangate45_chip.yaml")
RUDY_TILE_UM = 100.0        # numerical: analysis tile; RUDY spreads a net over at least one tile in each direction
MAX_PERIODIC_NODES = 4096  # two dense matrices of this order take at most 256 MiB
STAR_OHM = 0.001            # PDNSim TermConnection::kResistance (OpenROAD 93e80ffb10 psm/src/connection.h:145)


@lru_cache(maxsize=None)
def load_stack(path: Optional[str] = None) -> Dict[str, Any]:
    import yaml

    with open(path or resource_path(*STACK_PATH)) as fh:
        return yaml.safe_load(fh)


def block_kind(key: str) -> str:
    return key.split("/")[0] if "/" in key else key


# ----------------------------------------------------------------------------------------------------------------
# Block power: the load the chip grid carries
# ----------------------------------------------------------------------------------------------------------------

def bank_peak_power_w(logic: Dict[str, Any]) -> float:
    """Peak power of one compute bank: every mesh clocked, the busiest format active, plus leakage, and the vector
    bank's idle power and leakage (the same rule as physical/openroad/chip/make_chip.py bank_power_w)."""
    matrix = logic["matrix"]
    clock_hz = matrix["clock_ghz"] * 1e9
    meshes = matrix["meshes"].values()
    idle = sum(m["idle_pj_per_cycle"] for m in meshes)
    active = max(m["energy_pj_per_mac"] * m["rows"] * m["columns"] for m in meshes)
    leakage = sum(m["leakage_w"] for m in meshes)
    vector = logic.get("vector") or {}
    idle += vector.get("idle_pj_per_cycle", float())
    leakage += vector.get("leakage_w", float())
    return (idle + active) * 1e-12 * clock_hz + leakage


# ----------------------------------------------------------------------------------------------------------------
# Floorplan
# ----------------------------------------------------------------------------------------------------------------

def _die_outline(die: Dict[str, Any]) -> Tuple[float, float]:
    width, height = die["width_mm"], die["height_mm"]
    if not (0 < width < math.inf and 0 < height < math.inf):
        raise ValueError(f"chip model: the die outline must be positive and finite, got {width} x {height} mm")
    return width, height


def floorplan_summary(die: Dict[str, Any]) -> Dict[str, Any]:
    area = math.prod(_die_outline(die))
    kinds: Dict[str, Dict[str, float]] = {}
    for key, b in die["blocks"].items():
        row = kinds.setdefault(block_kind(key), {"blocks": int(), "area_mm2": float()})
        row["blocks"] += 1
        row["area_mm2"] += b["width_mm"] * b["height_mm"]
    placed = sum(r["area_mm2"] for r in kinds.values())
    return {"die_mm": [die["width_mm"], die["height_mm"]], "die_area_mm2": area, "blocks": len(die["blocks"]),
            "block_area_mm2": placed, "utilization": placed / area, "by_kind": kinds}


# ----------------------------------------------------------------------------------------------------------------
# Global wiring
# ----------------------------------------------------------------------------------------------------------------

def die_routes(plan: Dict[str, Any], die_name: str) -> List[Dict[str, Any]]:
    """On-die bundles at their declared path lengths, one entry per route."""
    return [{"route": index, "family": route["family"], "wires": route["lane_count"], "points_mm": points,
             "length_mm": route.get("length_mm", sum(abs(a[0] - b[0]) + abs(a[1] - b[1])
                                                      for a, b in zip(points, points[1:])))}
            for index, route, points, _ in installed_routes(plan, die_name)]


def track_capacity(stack: Dict[str, Any], over_block: bool) -> Dict[str, float]:
    """Usable tracks per micron in each direction ('x' wires run horizontally) of one region."""
    routing, grid = stack["routing"], stack["power_grid"]
    blocked = set(routing["macro_obstructs"]) if over_block else set()
    # Power shapes on routing layers (both nets): straps over everything, block pins and core straps by region.
    shapes = [grid["straps"]] + ([grid["block_pins"]] if over_block else grid.get("core_straps", []))
    power = {f"metal{s['layer'][1:]}": 2 * s["width_um"] / s["pitch_um"] for s in shapes}
    cap = dict.fromkeys(("x", "y"), float())
    for layer in routing["layers"]:
        if layer["layer"] in blocked:
            continue
        cap[layer["direction"]] += (1 - layer["adjustment"]) / layer["pitch_um"] * (1 - power.get(layer["layer"], 0))
    return cap


def global_wiring(plan: Dict[str, Any], die_name: str, stack: Dict[str, Any], tile_um: float = RUDY_TILE_UM,
                  extra_wire_mm: float = float()) -> Dict[str, Any]:
    import numpy as np

    die = plan["dies"][die_name]
    routes = die_routes(plan, die_name)
    width, height = (side * 1000 for side in _die_outline(die))
    x = np.minimum(np.arange(math.ceil(width / tile_um) + 1) * tile_um, width)
    y = np.minimum(np.arange(math.ceil(height / tile_um) + 1) * tile_um, height)
    demand = {"x": np.zeros((len(x) - 1, len(y) - 1)), "y": np.zeros((len(x) - 1, len(y) - 1))}
    covered = np.zeros_like(demand["x"])
    rectangles = [(b["x_mm"] * 1000, b["y_mm"] * 1000, (b["x_mm"] + b["width_mm"]) * 1000,
                   (b["y_mm"] + b["height_mm"]) * 1000) for b in die["blocks"].values()]
    for rect in _disjoint_rectangles(rectangles):
        tiles, fraction = _coverage(x, y, *rect)
        covered[tiles] += fraction
    covered = np.clip(covered, 0.0, 1.0)
    free, over = track_capacity(stack, False), track_capacity(stack, True)
    capacity = {d: free[d] * (1 - covered) + over[d] * covered for d in ("x", "y")}
    by_family: Dict[str, Dict[str, float]] = {}
    total_mm = 0.0
    for route in routes:
        wires = route["wires"]
        length = wires * route["length_mm"]
        total_mm += length
        fam = by_family.setdefault(route["family"], {"routes": int(), "wires": int(), "wire_mm": float()})
        fam["routes"] += 1
        fam["wires"] += wires
        fam["wire_mm"] += length
        for a, b in zip(route["points_mm"], route["points_mm"][1:]):
            x0, x1 = sorted((a[0] * 1000, b[0] * 1000))
            y0, y1 = sorted((a[1] * 1000, b[1] * 1000))
            w, h = x1 - x0, y1 - y0
            dx, dy = max(0.0, tile_um - w) / 2, max(0.0, tile_um - h) / 2
            left, right = max(0.0, x0 - dx), min(width, x1 + dx)
            bottom, top = max(0.0, y0 - dy), min(height, y1 + dy)
            box_area = (right - left) * (top - bottom)
            if right <= left or top <= bottom:
                continue
            tiles, fraction = _coverage(x, y, left, bottom, right, top)
            demand["x"][tiles] += fraction * (wires * w / box_area)
            demand["y"][tiles] += fraction * (wires * h / box_area)
    ratio = {d: demand[d] / capacity[d] for d in ("x", "y")}
    perpendicular = {"x": np.diff(y)[None, :], "y": np.diff(x)[:, None]}
    overflow = {d: float((np.maximum(0, demand[d] - capacity[d]) * perpendicular[d]).sum()) for d in ("x", "y")}
    peak = {d: float(ratio[d].max()) for d in ("x", "y")}
    return {
        "routes": len(routes), "wires": sum(r["wires"] for r in routes),
        "signal_wire_mm": total_mm, "clock_wire_mm": extra_wire_mm,
        "total_wire_mm": total_mm + extra_wire_mm, "by_family": by_family,
        "capacity_tracks_per_um": {"between_blocks": free, "over_blocks": over},
        "peak_demand_over_capacity": peak, "tiles_over_capacity": {d: int((ratio[d] > 1).sum()) for d in ratio},
        "rudy_overflow_tracks": overflow, "tile_um": tile_um,
        "method": ("signal wires: each installed wire at the Manhattan length of its floorplan route; demand by RUDY "
                   "(Spindler and Johannes, DATE 2007) against LEF track capacity less the router's layer "
                   "adjustment and the power shapes, metal6-metal10 only over blocks"),
    }


def _disjoint_rectangles(rectangles):
    """Slice a rectangle union into nonoverlapping rectangles."""
    edges = sorted({x for left, _, right, _ in rectangles for x in (left, right)})
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in rectangles if x0 <= left and right <= x1)
        merged = []
        for bottom, top in intervals:
            if merged and bottom <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(top, merged[-1][1]))
            else:
                merged.append((bottom, top))
        for bottom, top in merged:
            yield left, bottom, right, top


def _coverage(x, y, x0, y0, x1, y1):
    """Return the affected tile slice and each tile's covered fraction."""
    import numpy as np

    fractions, slices = [], []
    for edges, low, high in ((x, x0, x1), (y, y0, y1)):
        start = max(0, min(len(edges) - 1, np.searchsorted(edges, low, side="right") - 1))
        stop = min(len(edges) - 1, np.searchsorted(edges, high))
        left, right = edges[start:stop], edges[start + 1:stop + 1]
        fractions.append(np.maximum(0, np.minimum(right, high) - np.maximum(left, low)) / (right - left))
        slices.append(slice(start, stop))
    return tuple(slices), np.outer(*fractions)


# ----------------------------------------------------------------------------------------------------------------
# Power grid
# ----------------------------------------------------------------------------------------------------------------

def pad_lattice(option: Optional[str] = None) -> Dict[str, Any]:
    """The supply pad lattice of the power-delivery derivation (data/derivations/pdn.json)."""
    import json

    stack = load_stack()
    option = option or stack["pads"]["derivation_option"]
    from vlsr.techpack import data_file

    with open(data_file("derivations.pdn")) as fh:
        rows = {r["option"]: r for r in json.load(fh)["options"]}
    row = rows[option]
    return {"option": option, "site_pitch_um": row["pitch_um"], "spacing_um": row["pad_spacing_um"],
            "pad_um": row["pad_um"], "shape": stack["pads"]["shape"],
            "source": f"data/derivations/pdn.json option {option}"}


def over_block_sheet(tech, stack: Dict[str, Any]) -> Tuple[float, float]:
    """(r_x, r_y) ohm/sq of one net over a block: metal7 straps in x, the block's metal6 pins in y."""
    g = stack["power_grid"]
    out = {}
    for s in (g["straps"], g["block_pins"]):
        lay = tech.layer(s["layer"])
        out[s["direction"]] = lay.r_ohm_per_um * lay.width_um * s["pitch_um"] / s["width_um"]
    return out["x"], out["y"]


def block_drop(tech, stack, pads, power_w, area_mm2, *, spacing_um=None, pad_um=None) -> Dict[str, Any]:
    """Homogenised static drop of one net over a block drawing ``power_w`` uniformly over ``area_mm2``."""
    from silicon.links import cell_ir_drop

    g = stack["power_grid"]
    rx, ry = over_block_sheet(tech, stack)
    vdd = g["vdd_v"]
    j = power_w / vdd / (area_mm2 * 1e6)
    cell = spacing_um or pads["spacing_um"]
    c = cell_ir_drop(rx, ry, cell, cell, pads["shape"], pad_um or pads["pad_um"], j,
                     landing=(g["straps"]["pitch_um"], g["straps"]["width_um"]))
    return {"w_per_mm2": power_w / area_mm2, "j_a_per_um2": j, "sheet_ohm_sq": [rx, ry], "cell_um": cell,
            "max_one_net_mv": c["max_v"] * 1e3, "mean_one_net_mv": c["mean_v"] * 1e3,
            "vdd_loss_w": c["loss_w"] * (area_mm2 * 1e6) / cell ** 2}


def power_grid(die: Dict[str, Any], block_power_w: Dict[str, float], tech, stack, pads=None) -> Dict[str, Any]:
    pads = pads or pad_lattice()
    rows = {}
    for key, p in block_power_w.items():
        if key not in die["blocks"]:
            raise ValueError(f"power grid: {key!r} has a load but no placed block on this die")
        if not 0 <= p < math.inf:
            raise ValueError(f"power grid: {key} load must be finite and nonnegative, got {p} W")
        b = die["blocks"][key]
        if p == 0:
            continue
        rows[key] = block_drop(tech, stack, pads, p, b["width_mm"] * b["height_mm"])
    worst = max(rows, key=lambda k: rows[k]["max_one_net_mv"]) if rows else None
    smallest = min((min(die["blocks"][k]["width_mm"], die["blocks"][k]["height_mm"]) for k in rows), default=float())
    return {
        "pads": pads, "vdd_v": stack["power_grid"]["vdd_v"], "loaded_blocks": len(rows),
        "worst_block": worst, "worst_one_net_mv": rows[worst]["max_one_net_mv"] if worst else 0.0,
        "vdd_loss_w": sum(r["vdd_loss_w"] for r in rows.values()),
        "charged": False,
        "scope": "Static VDD estimate under the declared compute-bank loads. Loss is reported separately from step energy.",
        "cells_across_smallest_block": smallest * 1000 / pads["spacing_um"] if rows else None,
        "blocks": rows,
        "method": ("periodic pad cell (silicon.links.cell_ir_drop) of the over-block grid, the block's peak power "
                   "uniform over its area; valid where a block spans many pad cells (cells_across_smallest_block)"),
    }


def pad_cell_mesh(tech, stack, pads, j_a_per_um2: float, *, pin_x0_um: float = float(), segment_um: Optional[float] = None,
                  terminal_y0_um: float = float(), load: str = "uniform", spacing_um: Optional[float] = None,
                  pad_um: Optional[float] = None, node_um: float = 2.5) -> Dict[str, Any]:
    """Explicit periodic mesh of one net over a block: metal7 straps (x), the block's metal6 pins (y), a via6 array at
    every crossing, one load terminal at the centre of every ``segment_um`` piece of pin (as the OpenROAD assembly
    writes the pins), and pad sources at 0 V on the strap nodes under each pad (PDNSim BUMPS: pads at
    spacing/2 + k spacing from the origin; a pad that covers no strap takes the nearest strap node).

    ``load`` 'uniform': every terminal sinks J x (pin pitch x segment). 'star': every terminal is tied through
    STAR_OHM to one node that sinks the cell's current (PDNSim's hard-macro model). Coordinates are die
    coordinates: straps at offset + k pitch, pins at ``pin_x0_um`` + k pitch, terminals at ``terminal_y0_um`` +
    (i + 1/2) segment. Returns the node drops (V) and the netlist for ngspice."""
    from vlsr.derivations.pdn import _via_stack_ohm

    g = stack["power_grid"]
    st, pin = g["straps"], g["block_pins"]
    segment_um = st["pitch_um"] if segment_um is None else segment_um
    s = pads["spacing_um"] if spacing_um is None else spacing_um
    pad = pads["pad_um"] if pad_um is None else pad_um
    for field, length in {"spacing_um": s, "pad_um": pad, "segment_um": segment_um, "node_um": node_um}.items():
        if not math.isfinite(length) or length * 1000 < 1:
            raise ValueError(f"{field}: expected a finite length of at least 0.001 µm")
    px = _lcm(s, pin["pitch_um"])
    py = _lcm(s, st["pitch_um"], segment_um)
    rows, columns = round(py / st["pitch_um"]), round(px / pin["pitch_um"])
    estimated_nodes = rows * (columns + round(px / node_um)) + columns * (rows + round(py / segment_um)) + 1
    if estimated_nodes > MAX_PERIODIC_NODES:
        raise ValueError(f"periodic mesh: {estimated_nodes} estimated nodes exceeds {MAX_PERIODIC_NODES}; "
                         "use commensurate pitches or coarser strap sampling")
    r7 = tech.layer(st["layer"]).r_ohm_per_um * tech.layer(st["layer"]).width_um / st["width_um"]
    r6 = tech.layer(pin["layer"]).r_ohm_per_um * tech.layer(pin["layer"]).width_um / pin["width_um"]
    r_via = _via_stack_ohm([g["via"]], pin["width_um"], st["width_um"])
    straps = [(st["offset_um"] + st["width_um"] / 2 + k * st["pitch_um"]) % py for k in range(round(py / st["pitch_um"]))]
    pins = [(pin_x0_um + pin["width_um"] / 2 + k * pin["pitch_um"]) % px for k in range(round(px / pin["pitch_um"]))]
    terms = [(terminal_y0_um + (i + 0.5) * segment_um) % py for i in range(round(py / segment_um))]
    pad_x = [(s / 2 + k * s) % px for k in range(round(px / s))]
    pad_y = [(s / 2 + k * s) % py for k in range(round(py / s))]

    def wrap(d, period):
        return (d + period / 2) % period - period / 2

    names: Dict[Any, int] = {}

    def node(key):
        return names.setdefault(key, len(names))

    edges: List[Tuple[int, int, float]] = []
    sources = set()
    # Straps: nodes at every pin crossing and at node_um steps.
    xs = sorted(set([round(x, 6) for x in pins] + [round(k * node_um, 6) for k in range(round(px / node_um))]))
    for j, _ in enumerate(straps):
        for i, x in enumerate(xs):
            nxt = xs[(i + 1) % len(xs)]
            edges.append((node(("m7", j, x)), node(("m7", j, nxt)), r7 * ((nxt - x) % px or px)))
    for xpad in pad_x:
        for ypad in pad_y:
            contacts = [(j, x) for j, y in enumerate(straps) if abs(wrap(y - ypad, py)) <= (pad + st["width_um"]) / 2
                        for x in xs if abs(wrap(x - xpad, px)) <= pad / 2]
            if not contacts:
                # Fall back even when the rectangle intersects a strap but covers no discrete node.
                j = min(range(len(straps)), key=lambda k: abs(wrap(straps[k] - ypad, py)))
                x = min(xs, key=lambda coord: abs(wrap(coord - xpad, px)))
                contacts.append((j, x))
            sources.update(node(("m7", j, x)) for j, x in contacts)
    # Pins: nodes at strap crossings and terminals; vias to the straps.
    terminals = []
    for i, x in enumerate(pins):
        ys = sorted(set([round(y, 6) for y in straps] + [round(t, 6) for t in terms]))
        for k, y in enumerate(ys):
            nxt = ys[(k + 1) % len(ys)]
            edges.append((node(("m6", i, y)), node(("m6", i, nxt)), r6 * ((nxt - y) % py or py)))
        for j, y in enumerate(straps):
            edges.append((node(("m6", i, round(y, 6))), node(("m7", j, round(x, 6))), r_via))
        terminals += [node(("m6", i, round(t, 6))) for t in terms]
    i_cell = j_a_per_um2 * px * py
    sinks: Dict[int, float] = {}
    if load == "star":
        base = node(("base",))
        for t in terminals:
            edges.append((t, base, STAR_OHM))
        sinks[base] = i_cell
    elif load == "uniform":
        for t in terminals:
            sinks[t] = sinks.get(t, 0.0) + i_cell / len(terminals)
    else:
        raise ValueError(f"load {load!r}: uniform or star")
    drop = _solve(len(names), edges, sorted(sources), sinks)
    report = [n for k, n in names.items() if k[0] != "base"]
    return {"load": load, "cell_um": [px, py], "nodes": len(names), "sources": len(sources),
            "terminals": len(terminals), "i_cell_a": i_cell, "r_strap_ohm_per_um": r7, "r_pin_ohm_per_um": r6,
            "r_via_ohm": r_via, "max_v": float(max(drop[n] for n in report)),
            "mean_v": float(sum(drop[n] for n in report) / len(report)),
            "terminal_max_v": float(max(drop[t] for t in terminals)),
            "base_v": float(drop[names[("base",)]]) if ("base",) in names else None,
            "netlist": _netlist(names, edges, sources, sinks)}


def _lcm(*values: float) -> float:
    scaled = [round(v * 1000) for v in values]
    out = scaled[0]
    for v in scaled[1:]:
        out = out * v // math.gcd(out, v)
    return out / 1000


def _solve(n, edges, sources, sinks):
    """Node drops (V below the pads) of a resistor network with the pad nodes held at 0 and current sinks."""
    import numpy as np

    gmat = np.zeros((n, n))
    for a, b, r in edges:
        if a == b:
            continue
        g = 1.0 / r
        gmat[a, a] += g
        gmat[b, b] += g
        gmat[a, b] -= g
        gmat[b, a] -= g
    fixed = np.zeros(n, dtype=bool)
    fixed[list(sources)] = True
    free = np.flatnonzero(~fixed)
    rhs = np.zeros(n)
    for k, i in sinks.items():
        rhs[k] += i                     # drop d = -V solves G d = I_sink
    d = np.zeros(n)
    d[free] = np.linalg.solve(gmat[np.ix_(free, free)], rhs[free])
    return d


def _netlist(names, edges, sources, sinks) -> str:
    label = {i: f"n{i}" for i in names.values()}
    for s in sources:
        label[s] = "0"
    out = ["* periodic over-block grid cell (vlsr.chip_model.pad_cell_mesh)"]
    for k, (a, b, r) in enumerate(edges):
        if label[a] != label[b]:
            out.append(f"R{k} {label[a]} {label[b]} {r:.9g}")
    for k, (n, i) in enumerate(sinks.items()):
        out.append(f"I{k} {label[n]} 0 {i:.9g}")
    out += [".control", "set filetype=ascii", "op", "write {raw}", ".endc", ".end"]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------------
# The chip
# ----------------------------------------------------------------------------------------------------------------

def bank_powers(die: Dict[str, Any], logic: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Peak power per placed block: each compute bank its peak (bank_peak_power_w); other blocks are not loaded in
    this model (their power is in the ledger, not placed)."""
    p = bank_peak_power_w(logic) if logic and logic.get("matrix", {}).get("meshes") else 0.0
    return {k: (p if k.startswith("array/") else 0.0) for k in die["blocks"]}


def whole_chip(plan: Dict[str, Any], compute_die: str, clock: Dict[str, Any], logic: Optional[Dict[str, Any]],
               tech_name: Optional[str] = None) -> Dict[str, Any]:
    from silicon.tech import load_tech

    stack = load_stack()
    tech_name = stack["tech"] if tech_name is None else tech_name
    if stack["tech"] != tech_name:
        return {"die": compute_die, "status": f"not modelled: the chip stack {stack['name']} is for {stack['tech']}, "
                                              f"the die's wiring technology is {tech_name}"}
    die = plan["dies"][compute_die]
    tech = load_tech(tech_name)
    powers = bank_powers(die, logic)
    return {
        "die": compute_die, "stack": stack["name"],
        "floorplan": floorplan_summary(die),
        "global_wiring": global_wiring(plan, compute_die, stack, extra_wire_mm=clock["wire_mm"]),
        "power_grid": power_grid(die, powers, tech, stack),
        "power_scope": "compute banks at peak power (every mesh clocked, busiest format active, leakage); "
                       "other blocks unloaded, as in the OpenROAD assembly",
    }

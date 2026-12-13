"""Clock distribution inside each clock domain: a buffered H-tree per tile.

The derivation is written out by hand in docs/backends/CLOCK_TREE.md; this module evaluates the same
formulas. A domain's members are laid out as square tiles of their recorded area. Each tile receives
the domain clock at its centre from the chip-level distribution and spreads it over a binary H-tree
to its leaves. Every branch point holds an inverting buffer that drives both arms; an arm longer than
the repeater spacing carries repeaters. The tree is sized bottom-up at the logical-effort stage
effort, repeaters at the delay-optimal size and spacing. All device and wire constants come from the
silicon technology card the clock handoffs already require (``silicon/presets``).

* Timing: the Elmore time constant of each stage times ln 2 (50 % crossing), summed along the
  root-to-leaf path. Leaves of one tile are symmetric, so their nominal skew is zero. The reported
  domain skew is the spread of insertion delay across the domain's tiles before any balancing.
* Energy: every node of the tree charges and discharges once per cycle, E = C V^2 per cycle and
  P = C V^2 f at the domain clock, plus the card's measured short-circuit fraction.

The result is an additive, labelled report. Characterized blocks already include their own routed
clock trees in their energy, and the chip-level tree between tiles belongs to the placed floorplan,
so the evaluator does not charge this tree.

``python -m noblewoods.derivations.clock_tree spice`` reruns the ngspice check at held-out tile
sizes and writes ``data/derivations/clock_tree.json``; ``... routed`` prints the comparison with
the routed clock power of the Nangate45 array characterization.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from noblewoods._resources import resource_path

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = resource_path("data", "derivations", "clock_tree.json")
ROUTED_PATH = resource_path("data", "openroad", "nangate45_characterization.json")
CELLS_PATH = REPO / "silicon" / "cards" / "freepdk45" / "nangate45_cells.sp"

LAYER_ROLE = "semi_global"      # the same routing role as the SRAM address and data H-tree
LEAF_INPUT_UNITS = 1.0          # each leaf ends on the X1-sized input of the block's own clock buffer
SCOPE = ("Unbalanced buffered H-tree from each tile centre to its leaves. Reported beside the energy ledger, "
         "not charged: routed blocks already contain their own clock trees, and the chip-level tree between "
         "tiles is the placed floorplan's.")
METHOD = ("Binary H-tree per tile; logical-effort branch buffers; delay-optimal repeaters on long arms; "
          "Elmore delay x ln 2; C V^2 f.")


@dataclass(frozen=True)
class TreeTech:
    name: str
    vdd: float
    layer: str
    r_unit_ohm: float           # unit inverter effective resistance at vdd
    c_in_ff: float              # unit inverter input capacitance
    gamma: float                # output diffusion / input capacitance
    r_ohm_per_um: float
    c_ff_per_um: float          # with two quiet neighbours (Miller 1)
    short_circuit_frac: float
    stage_effort: float         # logical-effort optimum rho (rho (ln rho - 1) = gamma)
    leak_uw_per_unit: float
    area_a_um2: float
    area_b_um2_per_um: float
    unit_width_um: float
    ln2: float

    @property
    def repeater_spacing_um(self) -> float:
        # Bakoglu: l_opt = sqrt(2 R0 C0 (1 + gamma) / (r c))
        return math.sqrt(2 * self.r_unit_ohm * self.c_in_ff * (1 + self.gamma) / (self.r_ohm_per_um * self.c_ff_per_um))

    @property
    def repeater_size(self) -> float:
        # Bakoglu: k_opt = sqrt(R0 c / (r C0))
        return math.sqrt(self.r_unit_ohm * self.c_ff_per_um / (self.r_ohm_per_um * self.c_in_ff))

    def area_um2(self, size: float) -> float:
        return self.area_a_um2 + self.area_b_um2_per_um * size * self.unit_width_um


@lru_cache(maxsize=None)
def tree_tech(technology: str = "45nm", layer: Optional[str] = None, vdd: Optional[float] = None) -> TreeTech:
    from silicon.links import optimal_stage_effort
    from silicon.tech import ELMORE, load_tech

    t = load_tech(technology)
    v = t.vdd_nom if vdd is None else vdd
    name = layer or t.roles[LAYER_ROLE]
    metal = t.layer(name)
    area = t.circuit("area")
    u = t.units
    return TreeTech(t.name, v, name, t.r_unit_at(v), u.c_in_ff, u.gamma, metal.r_ohm_per_um, metal.c_total_ff_per_um,
                    u.short_circuit_frac, optimal_stage_effort(u.gamma), t.leak_power_uw(1.0, v),
                    area["a_um2"], area["b_um2_per_um"], t.unit_inv.wn_um + t.unit_inv.wp_um, ELMORE)


def arms(width_um: float, height_um: float, levels: int) -> List[Tuple[str, float]]:
    """(axis, arm length) of each binary level from the root: split the longer side; the arm is a quarter of it."""
    out = []
    w, h = width_um, height_um
    for _ in range(levels):
        if w >= h:
            out.append(("x", w / 4))
            w /= 2
        else:
            out.append(("y", h / 4))
            h /= 2
    return out


def htree(width_um: float, height_um: float, leaves: int, leaf_ff: float, tech: TreeTech) -> Dict[str, Any]:
    """Size and time a buffered binary H-tree over one tile with ``leaves`` equal loads at 2^B positions.

    B = ceil(log2(leaves)). Every level is sized as if full, so every leaf sees the same path."""
    if width_um <= 0 or height_um <= 0 or leaves < 1 or leaf_ff < 0:
        raise ValueError("clock tree: tile sides, leaf count and leaf load must be positive")
    levels = math.ceil(math.log2(leaves)) if leaves > 1 else 0
    r0, c0, g, rho = tech.r_unit_ohm, tech.c_in_ff, tech.gamma, tech.stage_effort
    r, c = tech.r_ohm_per_um, tech.c_ff_per_um
    k_rep, spacing = tech.repeater_size, tech.repeater_spacing_um

    def stage_ps(size, wire_um, load_ff, wires=1):
        # Elmore: driver resistance into its own diffusion, every driven wire and load; plus one wire's
        # distributed RC into its far-end load. Times ln 2 for the 50 % crossing.
        cw = c * wire_um
        tau = (r0 / size) * (g * size * c0 + wires * (cw + load_ff)) + r * wire_um * (cw / 2 + load_ff)
        return tech.ln2 * tau * 1e-3, tau * 1e-3

    rows = []
    downstream = leaf_ff
    for depth, (axis, arm) in reversed(list(enumerate(arms(width_um, height_um, levels), start=1))):
        segments = max(1, math.ceil(arm / spacing))
        seg = arm / segments
        first_load = k_rep * c0 if segments > 1 else downstream
        branch_load = 2 * (c * seg + first_load)
        size = max(1.0, branch_load / (rho * c0))
        delay, tau = stage_ps(size, seg, first_load, wires=2)
        taus = [tau]
        for index in range(segments - 1):
            load = downstream if index == segments - 2 else k_rep * c0
            d, t_ = stage_ps(k_rep, seg, load)
            delay += d
            taus.append(t_)
        # A level holds at most one arm per leaf: an unfilled tree omits the arms and buffers of absent leaves.
        used = math.ceil(leaves / 2 ** (levels - depth))
        rows.append({"level": depth, "axis": axis, "arm_um": arm, "arms": used, "segments_per_arm": segments,
                     "branch_buffers": math.ceil(leaves / 2 ** (levels - depth + 1)),
                     "branch_size": size,
                     "repeaters": used * (segments - 1), "repeater_size": k_rep if segments > 1 else None,
                     "stage_delay_ps": delay, "max_tau_ps": max(taus)})
        downstream = size * c0
    rows.reverse()
    if not rows:
        # One leaf at the tile centre: one buffer at the logical-effort size drives it.
        size = max(1.0, leaf_ff / (rho * c0))
        delay, tau = stage_ps(size, 0.0, leaf_ff)
        rows.append({"level": 0, "axis": None, "arm_um": 0.0, "arms": 0, "segments_per_arm": 0, "branch_buffers": 1,
                     "branch_size": size, "repeaters": 0, "repeater_size": None, "stage_delay_ps": delay,
                     "max_tau_ps": tau})
    wire_um = sum(row["arms"] * row["arm_um"] for row in rows)
    units = sum(row["branch_buffers"] * row["branch_size"] + row["repeaters"] * (row["repeater_size"] or 0.0)
                for row in rows)
    buffers = sum(row["branch_buffers"] + row["repeaters"] for row in rows)
    sinks = leaves
    wire_ff, device_ff, leaf_total_ff = c * wire_um, (1 + g) * c0 * units, sinks * leaf_ff
    switched_ff = wire_ff + device_ff + leaf_total_ff
    energy_pj = switched_ff * tech.vdd ** 2 * (1 + tech.short_circuit_frac) * 1e-3
    area_um2 = sum(row["branch_buffers"] * tech.area_um2(row["branch_size"])
                   + row["repeaters"] * (tech.area_um2(row["repeater_size"]) if row["repeater_size"] else 0.0)
                   for row in rows)
    return {
        "width_um": width_um, "height_um": height_um, "levels": levels, "leaves": sinks, "leaf_load_ff": leaf_ff,
        "layer": tech.layer, "vdd": tech.vdd, "root_to_leaf_um": sum(row["arm_um"] for row in rows),
        "wire_um": wire_um, "buffers": buffers, "buffer_unit_sizes": units,
        "switched_ff": {"wire": wire_ff, "buffers": device_ff, "leaves": leaf_total_ff, "total": switched_ff},
        "energy_pj_per_cycle": energy_pj, "insertion_delay_ps": sum(row["stage_delay_ps"] for row in rows),
        "root_input_ff": rows[0]["branch_size"] * c0, "max_stage_tau_ps": max(row["max_tau_ps"] for row in rows),
        "leakage_w": units * tech.leak_uw_per_unit * 1e-6, "buffer_area_mm2": area_um2 * 1e-6, "stages": rows,
    }


def power_w(tree: Mapping[str, Any], clock_ghz: float) -> float:
    return tree["energy_pj_per_cycle"] * 1e-12 * clock_ghz * 1e9


# --------------------------------------------------------------------------------------
# Leaf loads and leaf pitch from cited cells and the routed characterization
# --------------------------------------------------------------------------------------

def _gate_width_um(cell: str, pin: str) -> float:
    text = CELLS_PATH.read_text()
    body = re.search(rf"^\.SUBCKT {cell} .*?^\.ENDS", text, flags=re.MULTILINE | re.DOTALL)
    if not body:
        raise ValueError(f"clock tree: {cell} is missing from {CELLS_PATH.name}")
    total = float()
    for line in body.group(0).splitlines():
        parts = line.split()
        if parts and parts[0].upper().startswith("M") and len(parts) > 5 and parts[2] == pin:
            total += float(re.search(r"W=([0-9.eE+-]+)U", line).group(1))
    return total


@lru_cache(maxsize=None)
def flop_clock_pin_ff(technology: str = "45nm") -> float:
    """DFF_X1 CK gate capacitance: its gate width over the unit inverter's, times the measured unit input."""
    t = tree_tech(technology)
    return _gate_width_um("DFF_X1", "CK") / _gate_width_um("INV_X1", "A") * t.c_in_ff


@lru_cache(maxsize=None)
def _routed_blocks() -> Dict[str, Any]:
    data = json.loads(ROUTED_PATH.read_text())
    return {f"{fmt}:{shape}": array for fmt, row in data["formats"].items()
            for shape, array in row["arrays"].items() if array.get("stage") == "final"}


@lru_cache(maxsize=None)
def leaf_block() -> Tuple[str, float]:
    """The largest detailed-routed Nangate45 block: its own routed clock tree is inside its energy."""
    name, block = max(_routed_blocks().items(), key=lambda kv: kv[1]["area_um2"]["die"])
    return name, block["area_um2"]["die"]


# --------------------------------------------------------------------------------------
# Per-domain tiles
# --------------------------------------------------------------------------------------

def _tiles(hw, resource) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The identical square tiles of one member, or the reason it has none."""
    from noblewoods.presets import tile_derivations as td

    kind, _, name = resource.partition(":")
    block_name, block_um2 = leaf_block()
    if kind == "compute":
        unit = next((u for u in hw.compute if u.name == name), None)
        if unit is None or not unit.area_mm2:
            return None, "no area record"
        count = max(1, unit.count)
        area = unit.area_mm2 * 1e6 / count
        return {"count": count, "area_um2": area, "leaves": max(1, math.ceil(area / block_um2)),
                "leaf": f"one routed block ({block_name}, {block_um2 * 1e-6:.4g} mm²) per leaf"}, None
    if kind == "memory":
        tier = next((t for t in hw.memory if t.name == name), None)
        detail = hw.meta.get("fabric", {}).get("memory", {}).get(name, {})
        regions = detail.get("bank_regions")
        if tier is None or not tier.area_mm2:
            return None, "no area record"
        if not regions or tier.kind == "cache":
            return None, "no characterized macro layout"
        macros = max(1, round(tier.capacity_bytes / (td.SRAM_MACRO_KB * 1024)))
        return {"count": regions, "area_um2": tier.area_mm2 * 1e6 / regions, "leaves": max(1, math.ceil(macros / regions)),
                "leaf": f"one {td.SRAM_MACRO_KB} KB OpenRAM macro clock input per leaf"}, None
    return None, {"controller": "controller logic has no separate area record",
                  "device": "off-die device clock",
                  "link": "wire clock outside the unit tiles",
                  "router": "router pipeline area is outside the unit tiles",
                  "port": "placed bus endpoint outside the unit tiles"}.get(kind, "no tile")


def domain_distribution(hw, technology: Optional[str] = None) -> Dict[str, Any]:
    """Per clock domain: one H-tree per member tile, domain totals at the installed domain clock."""
    clocks = hw.meta.get("_clock_domains")
    if not clocks:
        return {}
    tech = tree_tech(technology or hw.tech)
    leaf_ff = LEAF_INPUT_UNITS * tech.c_in_ff
    domains: Dict[str, Any] = {}
    for resource, clock in clocks.items():
        row = domains.setdefault(clock.domain, {"clock_ghz": clock.ghz, "members": {}, "outside": {}})
        tile, reason = _tiles(hw, resource)
        if tile is None:
            row["outside"][resource] = reason
            continue
        side = math.sqrt(tile["area_um2"])
        tree = htree(side, side, tile["leaves"], leaf_ff, tech)
        row["members"][resource] = {
            "tiles": tile["count"], "side_um": side, "leaf": tile["leaf"], "levels": tree["levels"],
            "leaves_per_tile": tree["leaves"], "root_to_leaf_um": tree["root_to_leaf_um"],
            "wire_um_per_tile": tree["wire_um"], "buffers_per_tile": tree["buffers"],
            "insertion_delay_ps": tree["insertion_delay_ps"], "max_stage_tau_ps": tree["max_stage_tau_ps"],
            "energy_pj_per_cycle_per_tile": tree["energy_pj_per_cycle"], "switched_ff_per_tile": tree["switched_ff"],
            "leakage_w_per_tile": tree["leakage_w"], "buffer_area_mm2_per_tile": tree["buffer_area_mm2"],
            "stages": tree["stages"]}
    for row in domains.values():
        members = row["members"].values()
        energy = sum(m["tiles"] * m["energy_pj_per_cycle_per_tile"] for m in members)
        delays = [m["insertion_delay_ps"] for m in members]
        row.update({
            "tiles": sum(m["tiles"] for m in members),
            "wire_mm": sum(m["tiles"] * m["wire_um_per_tile"] for m in members) * 1e-3,
            "buffers": sum(m["tiles"] * m["buffers_per_tile"] for m in members),
            "energy_pj_per_cycle": energy, "power_w": energy * 1e-12 * row["clock_ghz"] * 1e9,
            "leakage_w": sum(m["tiles"] * m["leakage_w_per_tile"] for m in members),
            "buffer_area_mm2": sum(m["tiles"] * m["buffer_area_mm2_per_tile"] for m in members),
            "insertion_delay_ps": max(delays, default=None),
            "skew_ps": (max(delays) - min(delays)) if delays else None,
        })
    return {"method": METHOD, "scope": SCOPE, "charged": False, "layer": tech.layer, "vdd": tech.vdd,
            "technology": tech.name, "leaf_load_ff": leaf_ff, "repeater_spacing_um": tech.repeater_spacing_um,
            "repeater_size": tech.repeater_size, "stage_effort": tech.stage_effort,
            "skew_definition": ("spread of tile insertion delay within the domain before balancing; "
                                "the leaves of one tile are symmetric"),
            "domains": domains}


MODES = ("reported", "charged")
CHARGE_COMPONENT = "static:clock_tree"
BOUNDARY = ("The tree ends at the clock input of each routed block or SRAM macro. The characterized block energy "
            "contains everything after that pin: the block's own routed clock tree and its flops. The leaf pin itself "
            "is a primary input of the routed block, so its charge belongs to the driving tree and appears here once. "
            "Charged clock crossings keep their own handoff energy and idle clock power; the tree adds none of those.")


def charge_mode(value) -> str:
    """Validate ``options.clock_distribution``."""
    if value not in MODES:
        raise ValueError(f"options.clock_distribution must be one of {', '.join(MODES)}, not {value!r}")
    return value


def charged_members(hw) -> List[Dict[str, Any]]:
    """Per member with a tile: tree power at the installed domain clock, its leakage and the die it sits on.

    The tree switches every cycle of its domain clock for the whole step, so its C V^2 f is charged like
    installed clock power: power times step time, with the buffer leakage beside it.
    """
    tree = domain_distribution(hw)
    if not tree:
        return []
    fabric = hw.meta.get("fabric", {})
    logic = next((die["name"] for die in fabric.get("dies", ()) if die.get("role") == "logic"), None)
    topology = fabric.get("memory", {})
    rows = []
    for domain, row in tree["domains"].items():
        for resource, member in row["members"].items():
            kind, _, name = resource.partition(":")
            host = topology.get(name, {}).get("host", logic) if kind == "memory" else logic
            rows.append({"domain": domain, "member": resource, "node": name, "host": host,
                         "on_logic_die": host == logic,
                         "dynamic_w": member["tiles"] * member["energy_pj_per_cycle_per_tile"] * 1e-12
                         * row["clock_ghz"] * 1e9,
                         "leakage_w": member["tiles"] * member["leakage_w_per_tile"]})
    return rows


def charged_summary(rows: Iterable[Mapping[str, Any]], step_s: float) -> Dict[str, Any]:
    domains: Dict[str, Any] = {}
    for row in rows:
        entry = domains.setdefault(row["domain"], {"dynamic_w": float(), "leakage_w": float(), "hosts": []})
        entry["dynamic_w"] += row["dynamic_w"]
        entry["leakage_w"] += row["leakage_w"]
        if row["host"] not in entry["hosts"]:
            entry["hosts"].append(row["host"])
    for entry in domains.values():
        entry["energy_j"] = (entry["dynamic_w"] + entry["leakage_w"]) * step_s
    return {"component": CHARGE_COMPONENT, "boundary": BOUNDARY, "domains": domains,
            "power_w": sum(entry["dynamic_w"] + entry["leakage_w"] for entry in domains.values()),
            "energy_j": sum(entry["energy_j"] for entry in domains.values())}


# --------------------------------------------------------------------------------------
# Characterized crossing energy, per domain
# --------------------------------------------------------------------------------------

def crossing_energy_by_domain(summary: Mapping[str, Any], energy_by_component: Mapping[str, float],
                              step_s: Optional[float] = None) -> Dict[str, Any]:
    """Split each charged handoff and its installed idle power evenly between its two endpoint domains."""
    from noblewoods.clock_domains import bridge_component

    owner = {resource: name for name, row in summary.get("domains", {}).items() for resource in row["members"]}
    out: Dict[str, Any] = {name: {"crossings": [], "dynamic_j": float(), "idle_w": float()}
                           for name in summary.get("domains", {})}
    for crossing in summary.get("crossings", ()):
        pair = tuple(crossing["endpoints"])
        energy = energy_by_component.get(bridge_component(pair), float())
        idle = crossing["idle_clock_w"] + crossing["leakage_w"]
        sides = [owner[endpoint] for endpoint in pair]
        for side, peer in zip(sides, reversed(sides)):
            row = out[side]
            row["crossings"].append({"endpoints": list(pair), "peer_domain": peer, "charged_j": energy,
                                     "attributed_j": energy / 2, "idle_w": idle, "attributed_idle_w": idle / 2})
            row["dynamic_j"] += energy / 2
            row["idle_w"] += idle / 2
    for row in out.values():
        if step_s is not None:
            row["idle_j"] = row["idle_w"] * step_s
    return {"basis": ("Charged word handoff energy per rank and installed idle clock plus leakage, each split evenly "
                      "between the two endpoint domains (the characterization gives one total per word)."),
            "domains": {name: row for name, row in out.items() if row["crossings"]}}


def format_distribution(summary: Mapping[str, Any]) -> Iterable[str]:
    tree = summary.get("distribution")
    if tree:
        if charged := tree.get("charged_energy"):
            yield (f"  Clock tree per domain on {tree['layer']} at {tree['vdd']:g} V, charged as "
                   f"{charged['component']}: {charged['power_w']:.4g} W, {charged['energy_j']:.4g} J per rank over the "
                   f"step. {charged['boundary']}")
        else:
            yield (f"  Clock tree per domain on {tree['layer']} at {tree['vdd']:g} V, reported and not charged. "
                   f"{tree['scope']}")
        for name, row in tree["domains"].items():
            if not row["members"]:
                continue
            yield (f"    {name} · {row['tiles']} tile(s) · {row['wire_mm']:.4g} mm wire · {row['buffers']} buffers · "
                   f"insertion {row['insertion_delay_ps']:.4g} ps · skew {row['skew_ps']:.4g} ps · "
                   f"{row['energy_pj_per_cycle']:.4g} pJ/cycle · {row['power_w']:.4g} W at {row['clock_ghz']:g} GHz")
            for member, m in row["members"].items():
                yield (f"      {member} · {m['tiles']} × {m['side_um'] / 1000:.4g} mm tile · {m['levels']} levels to "
                       f"{m['leaves_per_tile']} leaves · {m['root_to_leaf_um'] / 1000:.4g} mm root to leaf · "
                       f"{m['insertion_delay_ps']:.4g} ps")
    crossings = summary.get("crossing_energy_by_domain")
    if crossings and crossings["domains"]:
        yield f"  Clock crossing energy by domain per rank. {crossings['basis']}"
        for name, row in crossings["domains"].items():
            peers = ", ".join(f"with {c['peer_domain']} {c['attributed_j']:.4g} J" for c in row["crossings"])
            idle = f" · idle {row['idle_w']:.4g} W" + (f", {row['idle_j']:.4g} J over the step" if "idle_j" in row else "")
            yield f"    {name} · words {row['dynamic_j']:.4g} J ({peers}){idle}"


# --------------------------------------------------------------------------------------
# Checks: routed clock power and an ngspice tree at held-out sizes
# --------------------------------------------------------------------------------------

def routed_comparison(technology: str = "45nm") -> List[Dict[str, Any]]:
    """Model clock-network power of each detailed-routed array (H-tree to every flop) against its routed clock group.

    Nothing is fitted: the same tree, cell constants and wire layers, with the routed core area, flop count and
    achieved period as inputs. Both a local and a semi-global layer are shown.
    """
    from silicon.tech import load_tech

    roles = load_tech(technology).roles
    pin = flop_clock_pin_ff(technology)
    rows = []
    for name, block in sorted(_routed_blocks().items()):
        side = math.sqrt(block["area_um2"]["core"])
        ghz = 1 / block["achieved_period_ns"]
        clock = block["vectorless_power_at_target"]["clock"]
        routed = clock["internal_w"] + clock["switching_w"]
        model = {role: power_w(htree(side, side, block["cells"]["sequential"], pin, tree_tech(technology, roles[role])),
                               ghz) for role in ("local", "semi_global")}
        rows.append({"block": name, "core_side_um": side, "flops": block["cells"]["sequential"], "clock_ghz": ghz,
                     "routed_clock_w": routed, "routed_clock_buffers": block["cells"]["clock_tree"],
                     "model_w": model, "ratio": {role: value / routed for role, value in model.items()}})
    return rows


# Held-out tiles for the ngspice check: no tile here is a characterized block, an example design or a value
# any constant of the tree was taken from.
SPICE_TILES = ({"name": "tile_a", "side_um": 1500.0, "leaves": 64}, {"name": "tile_b", "side_um": 600.0, "leaves": 16})
SPICE_CLOCK_GHZ = 0.5


def spice_bench(side_um: float, leaves: int, *, technology: str = "45nm", clock_ghz: float = SPICE_CLOCK_GHZ,
                edge_ps: float = 20.0, n_pi: int = 4, cycle: int = 3, threshold: float = 0.5):
    """The modeled tree as a transistor netlist: same buffer sizes, RC pi ladders, X1 leaf inputs."""
    from silicon.links import Channel
    from silicon.netlist import Avg, Cap, Delay, Inst, Integ, Netlist, Pulse, VSrc, unit_inverter
    from silicon.spice_gen import rc_ladder
    from silicon.tech import load_tech

    t = load_tech(technology)
    tech = tree_tech(technology)
    tree = htree(side_um, side_um, leaves, LEAF_INPUT_UNITS * tech.c_in_ff, tech)
    period = 1e3 / clock_ghz
    nl = Netlist(f"clock H-tree {side_um:g} um, {tree['leaves']} leaves", t, "TT", tran_step_ps=1.0,
                 tran_stop_ps=(cycle + 2) * period)
    nl.sub(unit_inverter(t))
    vdd = tech.vdd
    nl.add(VSrc("dut", "vdd_dut", "0", vdd), VSrc("aux", "vdd_aux", "0", vdd))
    pulse = Pulse(0.0, vdd, period / 2, edge_ps, edge_ps, period / 2 - edge_ps, period)
    nl.add(VSrc("clk", "clk_raw", "0", pulse=pulse))
    root = tree["stages"][0]["branch_size"]
    pre = max(1.0, root / tech.stage_effort)
    # The source pre-driver (on the auxiliary rail) gives the root a realistic edge; the charge into the root's
    # gate is measured through a 0 V ammeter.
    nl.add(Inst("src", ("clk_raw", "clk_b", "vdd_aux", "0"), "inv1x", (("mult", round(pre, 3)),)),
           VSrc("amm", "clk_b", "root_in", 0.0))

    def ladder(node, length_um, prefix):
        ch = Channel("wire", (("RC", tech.r_ohm_per_um * length_um, tech.c_ff_per_um * length_um, 0.0),), 1.0,
                     f"{tech.layer} {length_um:.0f} um", repeatable=True)
        return rc_ladder(nl, ch, node, prefix, n_pi)[0] if length_um > 0 else node

    stages = tree["stages"]
    count = [0]

    def inv(a, y, size):
        count[0] += 1
        nl.add(Inst(f"b{count[0]}", (a, y, "vdd_dut", "0"), "inv1x", (("mult", round(size, 3)),)))

    leaves_out: List[str] = []

    def grow(node, level, path):
        if level == len(stages):
            leaves_out.append(node)
            return
        row = stages[level]
        out = f"n{path}"
        inv(node, out, row["branch_size"])
        seg = row["arm_um"] / row["segments_per_arm"]
        for side in "01":
            here = ladder(out, seg, f"w{path}{side}_")
            for r in range(row["segments_per_arm"] - 1):
                rep = f"r{path}{side}{r}"
                inv(here, rep, row["repeater_size"])
                here = ladder(rep, seg, f"w{path}{side}r{r}_")
            grow(here, level + 1, path + side)

    if stages[0]["arms"] == 0:
        inv("root_in", "n", stages[0]["branch_size"])
        leaves_out.append("n")
    else:
        grow("root_in", 0, "")
    for i, node in enumerate(leaves_out):
        nl.add(Cap(f"leaf{i}", node, "0", LEAF_INPUT_UNITS * tech.c_in_ff))
    first, last = leaves_out[0], leaves_out[-1]
    h = threshold * vdd
    # Rising source edges at (n - 1/2) periods; the window is one period from a quarter period before edge `cycle`.
    window = ((cycle - 1) * period + period / 4, cycle * period + period / 4)
    inversions = len(stages) + sum(max(0, r["segments_per_arm"] - 1) for r in stages)
    out_rise = "fall" if inversions % 2 else "rise"
    out_fall = "rise" if inversions % 2 else "fall"
    nl.meas(
        Delay("t_r_first", first, h, out_rise, cycle, trig="root_in", trig_val=h, trig_edge="rise", trig_n=cycle),
        Delay("t_f_first", first, h, out_fall, cycle, trig="root_in", trig_val=h, trig_edge="fall", trig_n=cycle),
        Delay("t_r_last", last, h, out_rise, cycle, trig="root_in", trig_val=h, trig_edge="rise", trig_n=cycle),
        Delay("t_f_last", last, h, out_fall, cycle, trig="root_in", trig_val=h, trig_edge="fall", trig_n=cycle),
        Integ("q_dut", "dut", *window),
        Integ("q_in", "amm", window[0], window[0] + period / 2),
        Avg("i_quiet", "dut", period / 2 - period / 4, period / 2 - 2 * edge_ps),
    )
    nl.supplies = {"dut": vdd, "amm": vdd}
    return nl, tree, {"period_ps": period, "window_ps": window, "edge_ps": edge_ps, "n_pi": n_pi, "cycle": cycle,
                      "threshold": threshold, "inversions": inversions}


def run_spice(side_um: float, leaves: int, **kwargs) -> Dict[str, Any]:
    from silicon.spice_runner import parse_measures, run_ngspice_cir

    nl, tree, plan = spice_bench(side_um, leaves, **kwargs)
    out = run_ngspice_cir(nl.to_ngspice())
    m = parse_measures(out, [x.name for x in nl.measures])
    vdd = tree["vdd"]
    # ngspice reports source current flowing into the positive node, so supply charge is negative.
    # One full period of the tree's rail, quiet leakage removed, plus the charge into the root gate on its
    # rising edge (the half period that contains it).
    leak_a = -m["i_quiet"]
    energy_pj = (-m["q_dut"] - leak_a * plan["period_ps"] * 1e-12 + m["q_in"]) * vdd * 1e12
    delays = [m[k] * 1e12 for k in ("t_r_first", "t_f_first", "t_r_last", "t_f_last")]
    return {"side_um": side_um, "leaves": tree["leaves"], "plan": plan,
            "spice": {"insertion_delay_ps": sum(delays) / 4, "rise_ps": (delays[0] + delays[2]) / 2,
                      "fall_ps": (delays[1] + delays[3]) / 2, "leaf_spread_ps": max(delays) - min(delays),
                      "energy_pj_per_cycle": energy_pj, "leakage_w": leak_a * vdd},
            "model": {"insertion_delay_ps": tree["insertion_delay_ps"], "energy_pj_per_cycle": tree["energy_pj_per_cycle"],
                      "leakage_w": tree["leakage_w"]}}


def spice_check() -> Dict[str, Any]:
    """Nominal run per held-out tile, then each bench choice varied on its own."""
    from silicon.spice_runner import ngspice_version

    variations = {"nominal": {}, "edge_40ps": {"edge_ps": 40.0}, "edge_10ps": {"edge_ps": 10.0},
                  "ladder_16pi": {"n_pi": 16}, "window_cycle_4": {"cycle": 4}, "window_cycle_2": {"cycle": 2},
                  "strobe_40pct": {"threshold": 0.4}, "strobe_60pct": {"threshold": 0.6},
                  "clock_0p25ghz": {"clock_ghz": 0.25}}
    tiles = {}
    for tile in SPICE_TILES:
        runs = {name: run_spice(tile["side_um"], tile["leaves"], **kw) for name, kw in variations.items()}
        nominal = runs["nominal"]["spice"]
        tiles[tile["name"]] = {
            "side_um": tile["side_um"], "leaves": tile["leaves"], "model": runs["nominal"]["model"], "spice": nominal,
            "error": {key: runs["nominal"]["model"][key] / nominal[key] - 1
                      for key in ("insertion_delay_ps", "energy_pj_per_cycle")},
            "bench_sensitivity": {name: {key: run["spice"][key] / nominal[key] - 1
                                         for key in ("insertion_delay_ps", "energy_pj_per_cycle")}
                                  for name, run in runs.items() if name != "nominal"},
            "plan": runs["nominal"]["plan"]}
    a, b = (tiles[t["name"]] for t in SPICE_TILES)
    return {"simulator": ngspice_version(), "technology": tree_tech().name, "layer": tree_tech().layer,
            "stimulus": ("Pulse clock at 0.5 GHz with the stated edge through a logical-effort pre-driver on a separate "
                         "rail; tree and root-gate charge measured over one period after two settling periods."),
            "strobe": "50 % Vdd crossings of root input and first and last leaf, third rising and falling edges",
            "window": "one clock period starting a quarter period before the third rising edge",
            "sensitivity": ("each bench choice varied alone: source edge 10 and 40 ps, 16 pi sections per segment, "
                            "second and fourth cycle, 40 % and 60 % strobe, 0.25 GHz clock"),
            "tiles": tiles,
            "domain_skew": {"model_ps": a["model"]["insertion_delay_ps"] - b["model"]["insertion_delay_ps"],
                            "spice_ps": a["spice"]["insertion_delay_ps"] - b["spice"]["insertion_delay_ps"]}}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m noblewoods.derivations.clock_tree")
    parser.add_argument("stage", choices=("spice", "routed"))
    args = parser.parse_args(argv)
    if args.stage == "routed":
        for row in routed_comparison():
            print(f"{row['block']:<14} {row['flops']:>6} flops  routed {row['routed_clock_w'] * 1e3:8.3f} mW  "
                  + "  ".join(f"{role} {value * 1e3:8.3f} mW ({row['ratio'][role]:.2f}x)"
                              for role, value in row["model_w"].items()))
        return 0
    record = {"routed_comparison": routed_comparison(), "spice": spice_check()}
    JSON_PATH.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps(record["spice"]["domain_skew"]), {k: v["error"] for k, v in record["spice"]["tiles"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

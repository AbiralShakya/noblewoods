"""Process-node scaling of the characterized 45 nm blocks to 16, 7, 5 and 3 nm (predictive).

Inputs: data/process_nodes/node_table.yaml (every cell sourced, or marked not published). Rules (docs/predictions/
process_nodes.md section 1):

* logic dynamic energy (pJ per MAC / op, idle pJ per cycle, powered idle W): C·V², C ∝ sqrt(CPP·P1);
* logic area: 45 -> 16 and 45 -> 7 nm by cell-site area CPP·H; 7 -> 5 -> 3 nm by the foundry's published logic-density gains;
* leakage: 45 -> 7 nm by the simulated inverter leakage ratio; 16, 5 and 3 nm held at 7 nm (not published, labelled);
* SRAM macro area: as logic 45 -> 7 nm, then by the published HD bit-cell ratio; SRAM access energy
  sqrt(area ratio)·V²; SRAM leakage per bit as logic;
* on-die wire energy per bit: (c per mm)·V²; bond energy V²; HBM interface lanes unchanged;
* clock held at the 45 nm routed clock (iso-clock).

Each factor carries a band: the central inputs give the central value, the published input ranges give an input
band, and the 7 nm check (``check_7nm``: the same rule against the routed ASAP7 blocks and their matched 45 nm
controls) gives a model band, ``rule x [min(1, k), max(1, k)]`` with k = measured / predicted at 7 nm.

``use(node)`` makes a node active for a block of code; ``openram.macro`` and the chip-spec runner read
``active()``. 45 nm is the identity.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
from dataclasses import dataclass, field
from functools import lru_cache
from math import sqrt
from pathlib import Path
from typing import Dict, Iterator, Optional

import yaml

from vlsr._resources import resource_path

NODES = (45, 16, 7, 5, 3)           # 16: for machines of parts (vlsr.ideas.machine); chip specs accept the others (vlsr.chipspec.NODE_NM)
# One 64-bit read of an 8 KB SRAM, pJ: N. P. Jouppi et al., Ten Lessons From Three Generations Shaped Google's TPUv4i, ISCA 2021, Table 2, doi
# 10.1109/ISCA52012.2021.00010. Our macros are 4 KiB. Larger ones gain more in the same table (32 KB: 20 to 8.5; 1 MB: 100 to 14), mostly in wire.
GOOGLE_SRAM_PJ = {45: 10.0, 7: 7.5}
CATEGORIES = ("logic_energy", "logic_area", "leakage", "sram_area", "sram_energy", "wire_energy", "bond_energy")


@lru_cache(maxsize=1)
def table() -> dict:
    return yaml.safe_load(Path(resource_path("data", "process_nodes", "node_table.yaml")).read_text())


def _cell(node: int, key: str, pick: str = "value") -> Optional[float]:
    row = table()["nodes"][node].get(key) or {}
    if pick == "value":
        v = row.get("value")
        return None if isinstance(v, list) else v
    rng = row.get("range")
    if rng is None:
        return row.get("value") if not isinstance(row.get("value"), list) else None
    return rng[0] if pick == "low" else rng[1]


def _inputs(node: int, pick: str) -> dict:
    """The table inputs one factor computation needs, at the central value or an end of the published range."""
    g = lambda k, p=pick: _cell(node, k, p if p != "central" else "value")
    return {"vdd": g("vdd_v"), "sram_vdd": g("sram_vdd_v"), "cpp": g("cpp_nm"), "m1": g("m1_pitch_nm"),
            "h": _cell(node, "cell_height_nm"), "bitcell": _cell(node, "sram_bitcell_um2", "value")
            if pick == "central" else g("sram_bitcell_um2"),
            "c_wire": _cell(node, "global_wire_c_ff_per_mm"), "k": _cell(node, "dielectric_k"),
            "leak": _cell(node, "inverter_leakage_w"),
            "density_gain": _cell(node, "logic_density_gain_vs_prior")}


def _rule(node: int, pick: str = "central") -> Dict[str, float]:
    """The rule factors (node / 45 nm) at the central inputs or at an end of the published input ranges."""
    if node == 45:
        return {**dict.fromkeys(CATEGORIES, 1.0), "wire_c": 1.0, "vdd_v": _cell(45, "vdd_v")}
    base = _inputs(45, "central")
    x = _inputs(node, pick)
    s7 = _inputs(7, "central")
    c_ratio = sqrt(x["cpp"] * x["m1"] / (base["cpp"] * base["m1"]))
    v2 = (x["vdd"] / base["vdd"]) ** 2
    area7 = s7["cpp"] * s7["h"] / (base["cpp"] * base["h"])
    if node == 16:
        logic_area = x["cpp"] * x["h"] / (base["cpp"] * base["h"])
    elif node == 7:
        logic_area = area7
    elif node == 5:
        logic_area = area7 / x["density_gain"]
    else:
        logic_area = area7 / _inputs(5, "central")["density_gain"] / x["density_gain"]
    sram_area = area7 * (1.0 if node == 7 else (x["bitcell"] or _cell(node, "sram_bitcell_um2")) / s7["bitcell"])
    sram_v2 = (x["sram_vdd"] / base["sram_vdd"]) ** 2
    leak = s7["leak"] / base["leak"]                         # 5 and 3 nm: held at the 7 nm value (not published)
    c_wire = x["c_wire"] if x["c_wire"] else base["c_wire"] * x["k"] / base["k"]
    return {"logic_energy": c_ratio * v2, "logic_area": logic_area, "leakage": leak, "sram_area": sram_area,
            "sram_energy": sqrt(sram_area) * sram_v2, "wire_energy": c_wire / base["c_wire"] * v2,
            "bond_energy": v2, "wire_c": c_wire / base["c_wire"], "vdd_v": x["vdd"]}


# ------------------------------------------------------------------------------------------- the 7 nm check
def _replay() -> dict:
    return json.loads(Path(resource_path("data", "process_nodes", "asap7_replay.json")).read_text())


def _evidence() -> dict:
    return json.loads(Path(resource_path("data", "process_nodes", "asap7.json")).read_text())["components"]


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


# Circuit-level results of the ASAP7 port (asap7_port/RESULTS.md, "Answer" table, ngspice TT):
# 45 nm and 7 nm fJ per bit on the identical circuit and clock. Not in the repo's data tree, so carried here with
# their location; replace by reading the port's out/ files if they move into the repo.
PORT_CIRCUITS = {
    "bus_14p49mm_one_hop": {"nm45_fj": 824.0, "nm7_fj": 408.0, "category": "wire_energy",
                            "source": "asap7_port/RESULTS.md Answer table row 'bus 14.49 mm, one hop at 3,138 ps'"},
    "hybrid_bond_9um_5V_cdm": {"nm45_fj": 3.75, "nm7_fj": 1.42, "category": "bond_energy",
                               "source": "asap7_port/RESULTS.md Answer table row 'hybrid bond 9 um, 5 V CDM ESD'"},
}


def check_7nm() -> list:
    """Rule-predicted ASAP7 / FreePDK45 ratio against the measured ratio for every matched block."""
    rule = _rule(7)
    rep = _replay()["freepdk45_control"]
    ev = _evidence()
    rows = []

    def add(block, quantity, category, measured, source):
        rows.append({"block": block, "quantity": quantity, "category": category, "predicted": rule[category],
                     "measured": measured, "error": rule[category] / measured - 1, "source": source})

    for mesh in ("gemmini_int8_4x4", "gemmini_bf16_4x4"):
        pairs = rep[mesh]["paired_activity"]
        acts = ev[mesh]["activity"]
        add(mesh, "incremental pJ/MAC", "logic_energy",
            _mean(p["asap7_energy_pj_per_mac"] / p["freepdk45_energy_pj_per_mac"] for p in pairs),
            "asap7_replay.json freepdk45_control.paired_activity (same stimuli)")
        add(mesh, "idle pJ/cycle", "logic_energy",
            _mean(a["idle_dynamic_pj_per_cycle"] for a in acts) / _mean(p["freepdk45_idle_dynamic_pj_per_cycle"]
                                                                       for p in pairs),
            "asap7.json activity vs freepdk45_control idle")
        add(mesh, "core area", "logic_area", ev[mesh]["route"]["core_um2"] / rep[mesh]["core_um2"],
            "routed core_um2, ASAP7 vs FreePDK45")
        add(mesh, "leakage", "leakage",
            _mean(a["active_leakage_w"] for a in acts) / _mean(p["freepdk45_active_leakage_w"] for p in pairs),
            "active leakage, ASAP7 vs FreePDK45")
    fp = rep["fpnew_vector_bank"]
    for op in ("fma", "add", "mul"):
        p = next(x for x in fp["paired_activity"] if x["op"] == op and x["operand_source"] == "real")
        add("fpnew_lane", f"incremental pJ/{op}", "logic_energy",
            p["asap7_incremental_pj_per_op"] / p["freepdk45_incremental_pj_per_op"], "fpnew paired_activity")
    add("fpnew_lane", "idle pJ/cycle", "logic_energy",
        fp["idle_dynamic_pj_per_cycle"]["asap7"] / fp["idle_dynamic_pj_per_cycle"]["freepdk45"], "fpnew idle")
    add("fpnew_lane", "core area", "logic_area", ev["fpnew_vector_bank"]["route"]["core_um2"] / fp["core_um2"],
        "routed core_um2")
    add("fpnew_lane", "leakage", "leakage", fp["idle_leakage_w"]["asap7"] / fp["idle_leakage_w"]["freepdk45"],
        "fpnew idle leakage")
    from vlsr.backends import openram
    m45 = openram.macro("freepdk45", 512, 64, 1, "1rw", node_scaled=False)
    sram7 = ev["sram"]
    add("sram_512x64", "macro area", "sram_area", sram7["area_um2"] / (m45["area_mm2"] * 1e6),
        "ASAP7 srambank_128x4x64_6t122 LEF area vs OpenRAM freepdk45_w64_d512 area")
    t45 = openram.load_table("freepdk45")["leakage_model"]["1rw"]["fits"]["cells"]["coef"][0]
    hold7 = next(r for r in sram7["bitcell_hold"] if r["temperature_c"] == 25)["leakage_w_per_bit"]
    add("sram_bitcell", "hold leakage per bit, 25 C", "leakage", hold7 / t45,
        "asap7.json bitcell_hold (Xyce) vs OpenRAM freepdk45 leakage fit per cell (ngspice)")
    for name, c in PORT_CIRCUITS.items():
        add(name, "fJ/bit", c["category"], c["nm7_fj"] / c["nm45_fj"], c["source"])
    return rows


@lru_cache(maxsize=1)
def model_error() -> Dict[str, float]:
    """k = measured / predicted at 7 nm per category (geometric mean over the matched blocks of that category)."""
    by = {}
    for r in check_7nm():
        by.setdefault(r["category"], []).append(r["measured"] / r["predicted"])
    out = {}
    for cat, ks in by.items():
        prod = 1.0
        for k in ks:
            prod *= k
        out[cat] = prod ** (1 / len(ks))
    out.setdefault("sram_energy", out.get("logic_energy", 1.0))   # no matched SRAM energy measurement at 7 nm
    return out


CLOCK_BASES = ("iso_45", "asap7_signoff")          # of a 7 nm chip
# ASAP5 (docs/results/split_by_node.md). It has no cell library, only transistors, rules and four cells. Area: our synthesis of the INT8 and BF16 multiply-adds with those four kinds of cell in both kits, 0.364
# to 0.377 of ASAP7's. Period: AN ASSUMPTION. The same synthesis has 0.43 to 0.46 with the wires inside the cells and none between them; the foundry's published step is 15% more speed, 0.87.
ASAP5_AREA, ASAP5_PERIOD = 0.366, 0.67
ASAP5_BASIS = "asap5_estimate"


@dataclass(frozen=True)
class NodeScaling:
    node: int
    factors: Dict[str, float]
    bands: Dict[str, tuple] = field(default_factory=dict)
    provenance: str = "characterized"
    # ASAP7 anchoring (7 nm only): per compute unit factors, per value source labels, clock basis and period ratios.
    unit_factors: Dict[str, Dict[str, float]] = field(default_factory=dict)
    sources: Dict[str, dict] = field(default_factory=dict)
    clock_basis: str = "iso_45"
    period_ratio: Dict[str, float] = field(default_factory=dict)

    def f(self, category: str) -> float:
        if category == "sram_energy" and self.node != 45:
            from vlsr.accuracy import choice
            if choice("node_sram_energy"):              # 5 and 3 nm: the rule's own step from 7 nm on
                return GOOGLE_SRAM_PJ[7] / GOOGLE_SRAM_PJ[45] * _rule(self.node)["sram_energy"] / _rule(7)["sram_energy"]
        if category in self.factors:
            return self.factors[category]
        return self.factors[_FALLBACK[category]]

    def unit(self, name: str) -> "NodeScaling":
        """The scaling of one compute unit (its own ASAP7 block ratios where anchored, else this scaling)."""
        uf = self.unit_factors.get(name)
        return self if not uf else NodeScaling(self.node, {**self.factors, **uf}, self.bands, self.provenance)

    def wire(self, base_vdd: float) -> float:
        """Energy factor of an on-die wire characterized at ``base_vdd`` at 45 nm: c ratio x (V_node / base)^2;
        anchored at 7 nm: the ASAP7 port's measured full-swing bus or low-swing link ratio."""
        if "wire_full_swing" in self.factors:
            return self.factors["wire_low_swing" if base_vdd < 0.8 else "wire_full_swing"]
        return self.factors["wire_c"] * (self.factors["vdd_v"] / base_vdd) ** 2

    def summary(self) -> dict:
        out = {"node_nm": self.node, "provenance": self.provenance, "factors_vs_45nm": dict(self.factors),
               "bands_vs_45nm": {k: list(v) for k, v in self.bands.items()},
               "clock": "held at the 45 nm routed clock (iso-clock)",
               "unscaled": ["HBM interface lanes (JEDEC interface voltage)", "HBM devices",
                            "clock-tree, PDN and FIFO roles carried by the 45 nm techpack"],
               "table": "data/process_nodes/node_table.yaml"}
        if self.sources:
            out.update(unit_factors_vs_45nm={k: dict(v) for k, v in self.unit_factors.items()},
                       value_sources=dict(self.sources), clock_basis=self.clock_basis,
                       period_ratio_vs_45nm=dict(self.period_ratio), clock=_CLOCK_TEXT[self.clock_basis])
        return out


# Categories a scaling may not carry on its own, and the one they fall back to.
_FALLBACK = {"logic_idle": "logic_energy", "sram_leakage": "leakage"}

_CLOCK_TEXT = {
    "iso_45": "held at the 45 nm routed clock (iso-clock)",
    "asap7_signoff": "each block's 45 nm period x its ASAP7 sign-off ratio (period less worst setup slack, the same "
                     "rule as the 45 nm setup-derived periods); one shared clock, set by the slowest block",
    ASAP5_BASIS: f"each block's ASAP7 sign-off period x {ASAP5_PERIOD} (an assumption between our ASAP5 synthesis without wires, 0.43 to 0.46, and the foundry's published 0.87); one shared "
                 "clock, set by the slowest block"}


# ----------------------------------------------------------------------- 7 nm anchored on our ASAP7 characterization
# Wire and clock values of the ASAP7 port (asap7_port/RESULTS.md Answer table and
# table_45nm_vs_7nm.csv, ngspice TT), fJ per bit on the identical circuit at 45 and 7 nm.
PORT_WIRES = {
    "bus_one_hop_3138ps": (824.0, 408.0, "bus 14.49 mm, one hop at 3,138 ps"),
    "bus_least_energy_3138ps": (824.0, 279.0, "bus 14.49 mm, least energy at 3,138 ps (4 pipelined hops)"),
    "low_swing_3138ps": (305.0, 235.0, "shielded low-swing link, 9 hops, at 3,138 ps"),
    "flop_clock_fj": (8.46, 1.42, "flop clock energy per cycle, TT (DFF_X1 vs DFFHQNx1)"),
}
# The one-hop 7 nm bus needs 2,950 ps at sign-off: it closes at the 45 nm 3,138 ps clock (iso_45), not at the
# faster asap7_signoff clock, where the least-energy pipelined bus (4 hops, measured at 3,138 ps) is used.
_ONE_HOP_SIGNOFF_PS = 2950.0
_FLOP_OVERHEAD_PS = 86.7 + 12.0          # DFFHQNx1 clock-to-Q + setup at sign-off (RESULTS.md section 2.2)


def _geo(xs):
    xs = list(xs)
    prod = 1.0
    for x in xs:
        prod *= x
    return prod ** (1 / len(xs))


def _signoff_periods() -> Dict[str, dict]:
    """ASAP7 and FreePDK45 sign-off periods of the matched routed blocks: routed period less worst setup slack."""
    ev, rep = _evidence(), _replay()["freepdk45_control"]
    out = {}
    for block, key in (("gemmini_int8_4x4", "int8"), ("gemmini_bf16_4x4", "bf16"), ("fpnew_vector_bank", "fpnew")):
        r7 = ev[block]["route"]
        p7 = r7["period_ns"] - r7["setup_slack_ns"]
        p45 = rep[block]["setup_derived_period_ns"]
        out[key] = {"asap7_ns": p7, "freepdk45_ns": p45, "ratio": p7 / p45,
                    "asap7_constraint_ns": r7["period_ns"], "asap7_setup_slack_ns": r7["setup_slack_ns"],
                    "source": f"data/process_nodes/asap7.json {block}.route (period - setup slack) vs "
                              f"asap7_replay.json freepdk45_control.{block}.setup_derived_period_ns"}
    return out


@lru_cache(maxsize=None)
def anchored(clock_basis: str = "iso_45") -> NodeScaling:
    """7 nm with our ASAP7 characterization used directly where it exists, the rule elsewhere (labelled)."""
    if clock_basis not in CLOCK_BASES:
        raise ValueError(f"clock.basis: {clock_basis!r}; choose {', '.join(CLOCK_BASES)}")
    rule = scaling(7)
    rows = {(r["block"], r["quantity"]): r["measured"] for r in check_7nm()}
    m = lambda b, q: rows[(b, q)]
    mesh = {"logic_energy": _geo([m("gemmini_int8_4x4", "incremental pJ/MAC"), m("gemmini_bf16_4x4", "incremental pJ/MAC")]),
            "logic_idle": _geo([m("gemmini_int8_4x4", "idle pJ/cycle"), m("gemmini_bf16_4x4", "idle pJ/cycle")]),
            "logic_area": _geo([m("gemmini_int8_4x4", "core area"), m("gemmini_bf16_4x4", "core area")]),
            "leakage": _geo([m("gemmini_int8_4x4", "leakage"), m("gemmini_bf16_4x4", "leakage")])}
    fp = {"logic_energy": _geo([m("fpnew_lane", f"incremental pJ/{op}") for op in ("fma", "add", "mul")]),
          "logic_idle": m("fpnew_lane", "idle pJ/cycle"), "logic_area": m("fpnew_lane", "core area"),
          "leakage": m("fpnew_lane", "leakage")}
    generic = {k: _geo([mesh[k], fp[k]]) for k in mesh}
    periods = _signoff_periods()
    one_hop = clock_basis == "iso_45"
    bus = PORT_WIRES["bus_one_hop_3138ps" if one_hop else "bus_least_energy_3138ps"]
    ls = PORT_WIRES["low_swing_3138ps"]
    factors = {**rule.factors, **generic,
               "sram_area": m("sram_512x64", "macro area"), "sram_leakage": m("sram_bitcell", "hold leakage per bit, 25 C"),
               "bond_energy": m("hybrid_bond_9um_5V_cdm", "fJ/bit"),
               "wire_full_swing": bus[1] / bus[0], "wire_low_swing": ls[1] / ls[0], "wire_energy": bus[1] / bus[0]}
    A, S, P = "ASAP7-characterized", "scaled", "published"
    src = {
        "arrays (mxu): energy per MAC, idle, area, leakage": {"basis": A, "value": mesh, "source":
            "routed ASAP7 Gemmini INT8 and BF16 4x4 meshes vs their FreePDK45 controls on the same stimuli "
            "(geometric mean of the two formats); data/process_nodes/asap7.json, asap7_replay.json"},
        "vector lanes (vpu): energy per op, idle, area, leakage": {"basis": A, "value": fp, "source":
            "routed ASAP7 FPnew lane vs its FreePDK45 control (fma/add/mul geometric mean)"},
        "SFU and exp unit (beside the FPnew bank)": {"basis": S, "value": fp, "source":
            "not routed at 7 nm: the FPnew lane's ASAP7 ratios applied"},
        "controllers, route repeaters, other logic": {"basis": S, "value": generic, "source":
            "not characterized at 7 nm: geometric mean of the mesh and FPnew ASAP7 ratios"},
        "flop clock energy": {"basis": A, "value": PORT_WIRES["flop_clock_fj"][1] / PORT_WIRES["flop_clock_fj"][0],
            "source": "inside the routed blocks' idle pJ/cycle (their flops and clock tree); the 0.168 circuit ratio "
                      "(RESULTS.md) is the check, not applied a second time"},
        "on-die full-swing wire": {"basis": A, "value": bus[1] / bus[0], "source": f"ASAP7 port: {bus[2]}, "
            f"{bus[1]:.0f} vs {bus[0]:.0f} fJ/bit" + ("" if one_hop else "; the one-hop bus needs 2,950 ps at "
            "sign-off and does not close at the asap7_signoff clock; energy at that period not simulated "
            "(1,000 ps point 375 fJ), pipeline latency of the extra hops not modelled")},
        "on-die low-swing link": {"basis": A, "value": ls[1] / ls[0], "source": f"ASAP7 port: {ls[2]}, 235 vs 305 fJ/bit"},
        "hybrid bond": {"basis": A, "value": factors["bond_energy"], "source": "ASAP7 port: 9 um bond, 5 V CDM, 1.42 vs 3.75 fJ"},
        "SRAM macro area": {"basis": A, "value": factors["sram_area"], "source":
            "ASAP7 srambank_128x4x64_6t122 LEF area (0.3185 mm2/MiB) vs OpenRAM freepdk45 512x64 (12.25 mm2/MiB); "
            "ratio applied to every macro geometry"},
        "SRAM leakage": {"basis": A, "value": factors["sram_leakage"], "source":
            "ASAP7 bit-cell hold leakage (Xyce, 25 C) vs the OpenRAM freepdk45 per-cell fit; periphery not characterized"},
        "SRAM access energy": {"basis": S, "value": rule.f("sram_energy"), "source":
            "no full-macro ASAP7 read/write energy: rule sqrt(area ratio) x V^2 (vlsr.node_scaling)"},
        "SRAM and controller timing": {"basis": S, "value": 1.0, "source": "45 nm macro and controller periods kept"},
        "HBM devices, interface lanes, package": {"basis": P, "value": 1.0, "source":
            "JEDEC / Ayna device energy and the package technology, node-independent"},
        "die outline": {"basis": S, "value": None, "source": "45 nm outline x used area at 7 nm / used area at 45 nm, "
            "floored by the HBM shoreline (vlsr.fabric._node_die_area)"},
        "clock": {"basis": A if clock_basis == "asap7_signoff" else S, "value": {k: v["ratio"] for k, v in periods.items()},
                  "source": _CLOCK_TEXT[clock_basis] + "; " + "; ".join(v["source"] for v in periods.values())},
    }
    ratios = {k: v["ratio"] for k, v in periods.items()} if clock_basis == "asap7_signoff" else {}
    return NodeScaling(7, factors, rule.bands, "predictive, anchored on routed ASAP7 blocks and the ASAP7 circuit port",
                       {"mxu": mesh, "vpu": fp}, src, clock_basis, ratios)


@lru_cache(maxsize=None)
def scaling(node: int) -> NodeScaling:
    if node not in NODES:
        raise ValueError(f"process.node: {node!r} is not in the node table; choose one of {', '.join(map(str, NODES))}")
    central = _rule(node)
    if node == 45:
        return NodeScaling(45, central, {k: (1.0, 1.0) for k in central}, "characterized")
    ends = [_rule(node, "low"), _rule(node, "high")]
    k7 = model_error()
    bands = {}
    for cat, v in central.items():
        cand = [e[cat] for e in ends] + [v]
        k = k7.get(cat, 1.0)
        cand += [v * k]
        bands[cat] = (min(cand), max(cand))
    return NodeScaling(node, central, bands, table()["nodes"][node]["provenance"])


@lru_cache(maxsize=None)
def chained(node: int) -> NodeScaling:
    """5 and 3 nm reached from the routed 7 nm blocks: each measured 45 to 7 nm ratio times the rule's own step from 7 on. ``scaling`` applies the rule from 45 nm all the way, and so gives a
    5 nm SRAM 1.6 times the area of the 7 nm one and a tenth of its leakage. 7 nm itself is ``anchored``. Energies at 5 nm stay a little above those at 7: the table's supplies are 0.75 and 0.70 V."""
    seven = anchored()
    if node == 7:
        return seven
    here, there, plain = _rule(node), _rule(7), scaling(node)
    like = {"logic_idle": "logic_energy", "sram_leakage": "leakage", "wire_full_swing": "wire_energy", "wire_low_swing": "wire_energy"}
    step = lambda k: here[like.get(k, k)] / there[like.get(k, k)]
    return NodeScaling(node, {k: v * step(k) for k, v in seven.factors.items()}, plain.bands, "predictive, from the routed ASAP7 blocks by the node table's step from 7 nm",
                       {unit: {k: v * step(k) for k, v in f.items()} for unit, f in seven.unit_factors.items()})


@lru_cache(maxsize=None)
def asap5(clock_basis: str = "iso_45") -> NodeScaling:
    """5 nm with ASAP5's logic area, as we synthesized it, in place of the node table's; the rest as ``chained``. ``asap5_estimate`` moves the clock too, else it stays at 45 nm's."""
    step, seven, signoff = chained(5), anchored(), anchored("asap7_signoff")
    moved = clock_basis == ASAP5_BASIS
    A, S = "assumed", "scaled"
    area = {"factors": {**step.factors, "logic_area": seven.factors["logic_area"] * ASAP5_AREA},
            "units": {u: {**f, "logic_area": seven.unit_factors[u]["logic_area"] * ASAP5_AREA} for u, f in step.unit_factors.items()}}
    ratios = {b: r * ASAP5_PERIOD for b, r in signoff.period_ratio.items()} if moved else {}
    src = {
        "logic area": {"basis": "synthesis", "value": area["factors"]["logic_area"], "source": f"routed ASAP7 blocks x {ASAP5_AREA}: INT8 and BF16 multiply-adds mapped to four ASAP5 cells and the same "
                       "four of ASAP7, no wires between cells (repro/split_by_node/synth.json); the node table's published density gain would give 0.54"},
        "logic energy and leakage": {"basis": S, "value": {k: area["factors"][k] for k in ("logic_energy", "logic_idle", "leakage")}, "source": "routed ASAP7 blocks x the node table's step from 7 to 5 nm; "
                                     "leakage held at 7 nm's (not published)"},
        "SRAM macro area": {"basis": S, "value": area["factors"]["sram_area"], "source": "ASAP7's bank x the published bit cells, 0.021 over 0.027 um2"},
        "SRAM access energy and leakage": {"basis": S, "value": {"energy, by rule": area["factors"]["sram_energy"], "leakage": area["factors"]["sram_leakage"]}, "source": "node table's step from 7 nm; with "
                                           "accuracy.node_sram_energy the energy starts from Google's published 7 nm value"},
        "on-die wires": {"basis": S, "value": area["factors"]["wire_full_swing"], "source": "energy: the ASAP7 port's one-hop bus x the node table's step. No 5 nm wire was simulated: tracks and delay are 7 nm's or the "
                         "45 nm plan's"},
        "SRAM and controller timing": {"basis": S, "value": 1.0, "source": "45 nm macro and controller periods kept"},
        "clock": {"basis": A if moved else S, "value": ratios or 1.0, "source": _CLOCK_TEXT[clock_basis]},
    }
    return NodeScaling(5, area["factors"], step.bands, "predictive, from the routed ASAP7 blocks and four synthesized ASAP5 cells", area["units"], src, clock_basis, ratios)


def _central(node: int, clock_basis: Optional[str], chain: Optional[str]) -> NodeScaling:
    if clock_basis == ASAP5_BASIS and (node != 5 or chain != "asap5"):
        raise ValueError(f"clock.basis: {ASAP5_BASIS} needs process.node 5 and accuracy.node_chain: asap5")
    if clock_basis not in (None, "iso_45", ASAP5_BASIS) and node != 7:
        raise ValueError(f"clock.basis: {clock_basis} needs process.node 7 (the only node with routed sign-off)")
    if chain == "asap5":
        if node != 5:
            raise ValueError(f"accuracy.node_chain: asap5 is a 5 nm kit; this chip is at {node} nm")
        return asap5(clock_basis or "iso_45")
    if node == 7:
        return anchored(clock_basis or "iso_45")
    return chained(node) if chain and node in (3, 5) else scaling(node)


def provenance(node: Optional[int], clock_basis: Optional[str] = None, chain: Optional[str] = None) -> Optional[dict]:
    """What a run at ``node`` used, for its output: the scaling summary with each value's basis (ASAP7-characterized,
    scaled, published) at 7 nm. None at the characterized 45 nm point."""
    if node in (None, 45):
        return None
    s = _central(int(node), clock_basis, chain)
    out = s.summary()
    out["label"] = (f"{s.node} nm PREDICTIVE" + (", ASAP5's area and an assumed clock on our ASAP7 blocks" if chain == "asap5" else ", by the node table from our ASAP7 blocks" if chain and s.node < 7 else
                                                  ", anchored on our ASAP7 characterization" if s.sources else
                                                  ", scaled from the 45 nm design by the node table"))
    return out


def provenance_lines(prov: Optional[dict]) -> list:
    """One line per value source, for text reports."""
    if not prov:
        return []
    lines = [f"process: {prov['label']}; clock: {prov['clock']}"]
    for what, v in (prov.get("value_sources") or {}).items():
        lines.append(f"process {prov['node_nm']} nm, {what}: {v['basis']} ({v['source']})")
    return lines


# ------------------------------------------------------------------------------------------ active node
_ACTIVE: contextvars.ContextVar[Optional[NodeScaling]] = contextvars.ContextVar("vlsr_node", default=None)


def active() -> Optional[NodeScaling]:
    """The active scaling, or None at the characterized 45 nm point."""
    s = _ACTIVE.get()
    return None if s is None or s.node == 45 else s


@contextlib.contextmanager
def use(node: Optional[int], band: str = "central", clock_basis: Optional[str] = None,
        anchor: bool = True, chain: bool | str = False) -> Iterator[Optional[NodeScaling]]:
    """Evaluate a block at ``node`` (None or 45: unchanged). ``chain``: 5 and 3 nm from the 7 nm blocks (``chained``; accuracy.node_chain for a chip file). ``band`` 'low'/'high' uses the band ends. At 7 nm the
    central scaling is anchored on our ASAP7 characterization (``anchored``) unless ``anchor`` is False;
    ``clock_basis`` 'asap7_signoff' (7 nm only) moves the clock to the ASAP7 sign-off periods, 'asap5_estimate' (5 nm, with node_chain: asap5) to 0.67 of them."""
    from vlsr.accuracy import choice
    if node in (None, 45):
        if clock_basis not in (None, "iso_45"):
            _central(45, clock_basis, None)
        yield None
        return
    chosen = choice("node_chain") or ("from_7nm" if chain is True else chain or None)
    s = _central(int(node), clock_basis, chosen)
    if band != "central" or not anchor:
        s = scaling(int(node))
    if band != "central":
        i = {"low": 0, "high": 1}[band]
        s = NodeScaling(s.node, {k: v[i] for k, v in s.bands.items()}, s.bands, s.provenance)
    token = _ACTIVE.set(s)
    try:
        yield s
    finally:
        _ACTIVE.reset(token)


_SKIP = ("fraction", "per_s", "rate", "assumption", "source", "cycles")


def _skip(key: str) -> bool:
    return any(w in key.lower() for w in _SKIP)


def _kind(key: str) -> Optional[str]:
    k = key.lower()
    if "idle" in k and "pj" in k:
        return "logic_idle"
    if "leakage_w" in k:
        return "leakage"
    if k == "powered_idle_w":
        return "logic_idle"
    if "pj" in k:
        return "logic_energy"
    if "area" in k and ("mm2" in k or "um2" in k):
        return "logic_area"
    return None


def scale_logic(obj, s: NodeScaling, _kind_of=None):
    """Scale a logic profile or vector-bank row in place: every pJ (energy) field by the logic-energy factor,
    every leakage_w by the leakage factor, every area field by the logic-area factor. Rates, counts, clocks and
    fractions are untouched. Returns obj."""
    if isinstance(obj, dict):
        for key, v in obj.items():
            if _skip(str(key)):
                continue
            kind = _kind(str(key)) or _kind_of
            if isinstance(v, (dict, list)):
                scale_logic(v, s, kind)
            elif kind and isinstance(v, (int, float)) and not isinstance(v, bool):
                obj[key] = v * s.f(kind)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                scale_logic(v, s, _kind_of)
            elif _kind_of and isinstance(v, (int, float)) and not isinstance(v, bool):
                obj[i] = v * s.f(_kind_of)
    return obj


def scale_sram_macro(row: dict, s: NodeScaling) -> dict:
    """An OpenRAM macro result at ``s.node``: access energies, area and leakage scaled; timing unchanged."""
    for k in ("read_energy_pj", "write_energy_pj"):
        if row.get(k) is not None:
            row[k] *= s.f("sram_energy")
    if row.get("area_mm2") is not None:
        row["area_mm2"] *= s.f("sram_area")
    if row.get("leakage_w") is not None:
        row["leakage_w"] *= s.f("sram_leakage")
    row["source"] = (row.get("source", "") + f"; scaled to {s.node} nm (PREDICTIVE, vlsr.node_scaling: "
                     f"energy x{s.f('sram_energy'):.3g}, area x{s.f('sram_area'):.3g}, leakage "
                     f"x{s.f('sram_leakage'):.3g}" + ("; area and leakage ASAP7-characterized, energy scaled"
                                                       if s.sources else "") + ")")
    return row

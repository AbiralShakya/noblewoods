"""ESD capacitance on off-die links: energy, rate, area and bandwidth density with and without ESD.

For each off-die link kind (microbump_3d, interposer_25d, serdes, hybrid_bond_3d) and each ESD target the
derivation sizes the link twice with silicon.links at the same objective, minimum energy that still meets the
clock (``meet_clock``), and once more ``delay_optimal`` for the fastest lane the channel allows (the maximum rate).
It reports pJ/bit at the link's activity, the lane and maximum rates, the TX driver area, the I/O cell and lane
areas, the bandwidth density and the ESD share of the channel capacitance (C_link = C_pad/bond (FasterCap) +
C_ESD (device card) + C_trace). ``hybrid_bond_argument`` asks whether a hybrid bond needs ESD at all after
bonding: none (wafer-on-wafer with an assessed process), CDM-only reduced targets (3 V, 5 V), the 30 V CoW
minimum, and an external-pin HBM level for contrast. ``spice_check`` simulates the diodes with the device card's
own BSIM4 junctions in ngspice (nonlinear, bias-dependent) at geometries the derivation does not use elsewhere.

Run: ``python -m noblewoods.derivations.esd_links [--spice]`` (writes data/derivations/esd_links.json).
Derivation: docs/ESD.md.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = REPO / "data" / "derivations" / "esd_links.json"

TECH = "45nm"
# Link cases: each kind at the geometry the technology's tables centre on.
CASES = (
    ("hybrid_bond_3d", {"pitch_um": 4.0}),
    ("microbump_3d", {"pitch_um": 50.0}),
    ("interposer_25d", {"length_mm": 4.0}),
    ("serdes", {"pitch_um": 4.0, "mux_ratio": 4}),
)
# Targets swept (V): CDM 3 / 5 V (JEP196 die-to-die roadmap), 30 V (JEP196 CoW minimum), 125 / 250 V (JS-002
# test condition / package-pin CDM level); HBM 0.5 / 1 / 2 kV.
TARGETS = (None, ("cdm", 3.0), ("cdm", 5.0), ("cdm", 30.0), ("cdm", 125.0), ("cdm", 250.0),
           ("hbm", 500.0), ("hbm", 1000.0), ("hbm", 2000.0))
HB_PITCHES_UM = (1.0, 2.0, 4.0, 10.0)
HB_SCENARIOS = (
    ("none", None, "wafer-on-wafer bonding with an assessed process: JEP196 Sec. 4.3(1), no added ESD protection"),
    ("cdm_3v", ("cdm", 3.0), "JEP196 Sec. 4.3(2): 3 V CDM, the roadmap target for high-density D2D beyond 2028"),
    ("cdm_5v", ("cdm", 5.0), "JEP196 Sec. 4.3(2): 5 V CDM for D2D at <= 10 um bond pitch from 2024"),
    ("cdm_30v", ("cdm", 30.0), "JEP196 Sec. 4.3(2): 30 V CDM minimum for chip-on-wafer and electrically tested D2D"),
    ("hbm_2kv", ("hbm", 2000.0), "contrast: the pad treated as an external pin at 2 kV HBM"),
)


def _esd(target) -> Optional[Dict[str, Any]]:
    if target is None:
        return None
    return dict(target) if isinstance(target, Mapping) else {"model": target[0], "target_v": target[1]}


def point(kind: str, geom: Mapping[str, Any], target, tech: str = TECH) -> Dict[str, Any]:
    """One link at one ESD target: meet-clock design + delay-optimal maximum rate."""
    from silicon.links import area_from_width, characterize_link_detailed, inverter_width_um
    from silicon.tech import load_tech

    t = load_tech(tech)
    kw = dict(geom)
    if target is not None:
        kw["esd"] = _esd(target)
    lm, d = characterize_link_detailed("esd_study", tech, kind, **kw)
    _, dfast = characterize_link_detailed("esd_study", tech, kind, sizing="delay_optimal", **kw)
    drv = area_from_width(t, inverter_width_um(t, sum(d.taper) + d.repeater_size))
    out = {
        "kind": kind, **{k: v for k, v in geom.items()},
        "esd": "none" if target is None else f"{target[0]} {target[1]:g} V",
        "pj_per_bit": lm.energy_pj_per_bit, "activity": lm.activity,
        "lane_rate_gbps": d.lane_rate_gbps, "max_rate_gbps": dfast.link_rate_gbps,
        "driver_size": d.repeater_size, "driver_area_um2": drv,
        "cell_area_um2": d.cell_area_um2, "lane_area_um2": d.lane_area_um2,
        "density_tbps_per_mm2": d.lane_rate_gbps / d.lane_area_um2 * 1e3,
        "c_esd_ff_per_pad": d.c_esd_ff, "esd_area_um2_per_pad": d.esd_area_um2,
    }
    if d.c_esd_ff:
        out["c_channel_ff"] = d.c_channel_ff
        out["esd_share_of_c"] = 2.0 * d.c_esd_ff / d.c_channel_ff
    else:
        from silicon.links import link_channel, resolve_params

        ch = link_channel(t, kind, resolve_params(t, kind, dict(geom)))
        out["c_channel_ff"] = ch.c_gnd_ff + ch.c_coup_ff
        out["esd_share_of_c"] = 0.0
    return out


def study(tech: str = TECH, cases=CASES, targets=TARGETS) -> List[Dict[str, Any]]:
    rows = []
    for kind, geom in cases:
        base = None
        for tg in targets:
            r = point(kind, geom, tg, tech)
            if tg is None:
                base = r
            r["pj_per_bit_vs_none"] = r["pj_per_bit"] / base["pj_per_bit"]
            r["max_rate_vs_none"] = r["max_rate_gbps"] / base["max_rate_gbps"]
            r["density_vs_none"] = r["density_tbps_per_mm2"] / base["density_tbps_per_mm2"]
            rows.append(r)
    return rows


def hybrid_bond_argument(tech: str = TECH, pitches=HB_PITCHES_UM) -> List[Dict[str, Any]]:
    rows = []
    for p in pitches:
        base = None
        for name, tg, why in HB_SCENARIOS:
            r = point("hybrid_bond_3d", {"pitch_um": p}, tg, tech)
            if tg is None:
                base = r
            r.update(scenario=name, basis=why,
                     pj_per_bit_vs_none=r["pj_per_bit"] / base["pj_per_bit"],
                     max_rate_vs_none=r["max_rate_gbps"] / base["max_rate_gbps"],
                     density_vs_none=r["density_tbps_per_mm2"] / base["density_tbps_per_mm2"])
            rows.append(r)
    return rows


# --------------------------------------------------------------------------------------
# ngspice: the diodes as the card's own BSIM4 drain junctions
# --------------------------------------------------------------------------------------

DIODE_L_UM = 0.05          # gate of the off device that carries the junction (cancelled by the difference run)
DIODE_W_UM = 0.09


def _diode_lines(tech, name: str, pad: str, rail: str, area_um2: float, perim_um: float) -> List[str]:
    """An off NMOS (gate and source at VSS) whose drain junction is the N+/P-well diode and an off PMOS (gate and
    source at the rail) whose drain junction is the P+/N-well diode, with the derived area and perimeter."""
    c = tech.card
    return [
        f"M{name}n {pad} 0 0 0 {c.nmos} l={DIODE_L_UM}u w={DIODE_W_UM}u ad={area_um2:.6g}p pd={perim_um:.6g}u as=0 ps=0",
        f"M{name}p {pad} {rail} {rail} {rail} {c.pmos} l={DIODE_L_UM}u w={DIODE_W_UM}u ad={area_um2:.6g}p "
        f"pd={perim_um:.6g}u as=0 ps=0",
    ]


def junction_charge_spice(tech_name: str, area_um2: float, perim_um: float, vdd: float, ramp_ps: float,
                          settle_ps: float) -> float:
    """Charge (fC) the pad source delivers to the dual diode when the pad ramps 0 -> Vdd, minus the same bench
    with zero junction geometry (removes the off devices' gate overlap and gate-edge terms)."""
    from silicon.spice_runner import parse_measures, run_ngspice_cir
    from silicon.tech import load_tech

    t = load_tech(tech_name)
    t0 = 100.0
    q = []
    for a, p in ((area_um2, perim_um), (0.0, 0.0)):
        lines = [f"* ESD dual-diode junction charge, ramp {ramp_ps} ps, window to +{settle_ps} ps",
                 *[f".include {f}" for f in (t.card.path, *t.card.extra_paths)],
                 ".temp 27",
                 f"Vdd vdd 0 DC {vdd}",
                 f"Vpad pad 0 PWL(0 0 {t0}p 0 {t0 + ramp_ps}p {vdd})",
                 *(_diode_lines(t, "d", "pad", "vdd", a, p) if a else
                   [f"Mdn pad 0 0 0 {t.card.nmos} l={DIODE_L_UM}u w={DIODE_W_UM}u",
                    f"Mdp pad vdd vdd vdd {t.card.pmos} l={DIODE_L_UM}u w={DIODE_W_UM}u"]),
                 f".tran {max(ramp_ps / 200.0, 0.05)}p {t0 + ramp_ps + settle_ps}p",
                 f".meas tran q INTEG i(Vpad) FROM={t0 - 50.0}p TO={t0 + ramp_ps + settle_ps}p",
                 ".end"]
        q.append(-parse_measures(run_ngspice_cir("\n".join(lines) + "\n"), ["q"])["q"] * 1e15)
    return q[0] - q[1]


def spice_junction_check(tech: str = TECH, targets=(("cdm", 10.0), ("hbm", 1500.0)),
                         ramps_ps=(10.0, 100.0, 1000.0), settles_ps=(200.0, 1000.0)) -> List[Dict[str, Any]]:
    """Closed-form C_eff (silicon.esd, from the card parameters) against ngspice's BSIM4 junction charge at
    targets the study does not use (10 V CDM, 1.5 kV HBM); stimulus ramp and window are varied."""
    from silicon.esd import esd_cell
    from silicon.tech import load_tech

    t = load_tech(tech)
    vdd = t.vdd_nom
    out = []
    for tg in targets:
        cell = esd_cell(t, _esd(tg), vdd)
        runs = []
        for r in ramps_ps:
            for s in settles_ps:
                qs = junction_charge_spice(tech, cell.area_um2, cell.perimeter_um, vdd, r, s)
                runs.append({"ramp_ps": r, "window_after_ramp_ps": s, "c_eff_spice_ff": qs / vdd})
        cs = [x["c_eff_spice_ff"] for x in runs]
        out.append({"target": f"{tg[0]} {tg[1]:g} V", "perimeter_um": cell.perimeter_um, "area_um2": cell.area_um2,
                    "c_eff_analytical_ff": cell.c_eff_ff, "c_eff_spice_ff": cs[0],
                    "error_rel": cell.c_eff_ff / cs[0] - 1.0,
                    "stimulus_spread_rel": (max(cs) - min(cs)) / cs[0], "runs": runs})
    return out


def spice_link_check(tech: str = TECH, kind: str = "microbump_3d", geom: Mapping[str, Any] = None,
                     target=("cdm", 10.0), clocks_ghz=(1.8, 1.2)) -> Dict[str, Any]:
    """The meet-clock link sized with the analytical (linear C_eff) ESD term, simulated in ngspice with the ESD as
    nonlinear BSIM4 junctions on both pads instead. Held out: 45 um microbump pitch and a 10 V CDM target are used
    nowhere else. The bench clock (data hold window) is varied to show the result does not depend on it."""
    from dataclasses import replace

    from silicon.links import characterize_link_detailed, resolve_params, link_esd
    from silicon.spice_gen import Bench, link_bench
    from silicon.spice_runner import simulate_bench
    from silicon.tech import load_tech

    geom = dict(geom or {"pitch_um": 45.0})
    t = load_tech(tech)
    protection = _esd(target)
    if not protection or protection["model"] == "none":
        raise ValueError("SPICE ESD junction replay requires a diode size from a target or an asserted peak current")
    if "c_esd_ff" in protection:
        raise ValueError("esd.c_esd_ff: use the analytical bench for an asserted capacitance. "
                         "The nonlinear SPICE bench uses the physically sized diode junctions.")
    _, d = characterize_link_detailed("esd_check", tech, kind, esd=protection, **geom)
    _, d0 = characterize_link_detailed("esd_check", tech, kind, **geom)
    cell = link_esd(t, resolve_params(t, kind, {**geom, "esd": protection}))
    if d.n_repeaters != 1:
        raise ValueError("the check expects a single-stage bond link")
    runs = []
    for f in clocks_ghz:
        p = resolve_params(t, kind, {**geom, "clock_ghz": f})

        def wrap(b):
            far = next(e.nodes[0] for e in b.netlist.elements if getattr(e, "name", "") == "rx")
            extra = (_diode_lines(t, "near", "w0_1", "vdd_dut", cell.area_um2, cell.perimeter_um)
                     + _diode_lines(t, "far", far, "vdd_dut", cell.area_um2, cell.perimeter_um))

            class _B(Bench):
                def ngspice(self) -> str:
                    txt = self.netlist.to_ngspice()
                    i = txt.index("\n.tran ")
                    return txt[:i] + "\n" + "\n".join(extra) + txt[i:]
            nb = _B(b.netlist, b.kind, b.vdd, b.t_clk_ps, b.plan, None)
            nb.rebuild = (lambda est, _r=b.rebuild: wrap(_r(est))) if b.rebuild else None
            return nb

        # the bench drives the exact sizing of the ESD design; its channel is the bond without the linear ESD term
        b = wrap(link_bench(t, kind, p, design=replace(d, delay_ps=d.delay_ps)))
        r = simulate_bench(b)
        e_toggle_spice = 0.5 * r.e_dyn_cycle_pj         # a 0->1->0 cycle is two toggles
        runs.append({"bench_clock_ghz": f, "delay_ps": r.delay_ps, "e_toggle_pj": e_toggle_spice,
                     "phase_ps": b.plan.get("phase_ps")})
    base = runs[0]
    # The same bench without ESD (its own meet-clock sizing): the model's error on the link itself, so that the
    # ESD increment can be compared on its own.
    r0 = simulate_bench(link_bench(t, kind, resolve_params(t, kind, dict(geom)), design=d0))
    e0 = 0.5 * r0.e_dyn_cycle_pj
    return {
        "no_esd": {"driver_size": d0.repeater_size, "analytical_e_toggle_pj": d0.e_toggle_pj,
                   "spice_e_toggle_pj": e0, "analytical_delay_ps": d0.delay_ps, "spice_delay_ps": r0.delay_ps,
                   "energy_error_rel": d0.e_toggle_pj / e0 - 1.0, "delay_error_rel": d0.delay_ps / r0.delay_ps - 1.0},
        "esd_energy_increment": {"analytical_pj": d.e_toggle_pj - d0.e_toggle_pj, "spice_pj": base["e_toggle_pj"] - e0,
                                 "error_rel": (d.e_toggle_pj - d0.e_toggle_pj) / (base["e_toggle_pj"] - e0) - 1.0},
        "kind": kind, **geom,
        "target": (f"{protection['model']} {protection['target_v']:g} V" if "target_v" in protection
                   else f"asserted {cell.ipeak_ma:g} mA"),
        "c_esd_ff_per_pad": cell.c_eff_ff,
        "driver_size": d.repeater_size, "taper": list(d.taper),
        "analytical": {"delay_ps": d.delay_ps, "e_toggle_pj": d.e_toggle_pj},
        "spice": runs,
        "delay_error_rel": d.delay_ps / base["delay_ps"] - 1.0,
        "energy_error_rel": d.e_toggle_pj / base["e_toggle_pj"] - 1.0,
        "window_spread_rel": {"delay": abs(runs[-1]["delay_ps"] / base["delay_ps"] - 1.0),
                              "energy": abs(runs[-1]["e_toggle_pj"] / base["e_toggle_pj"] - 1.0)},
    }


def spice_check(tech: str = TECH) -> Dict[str, Any]:
    from silicon.spice_runner import ngspice_version

    return {"simulator": ngspice_version(), "junction": spice_junction_check(tech), "link": spice_link_check(tech)}


def build(tech: str = TECH, spice: bool = False) -> Dict[str, Any]:
    from silicon.esd import CDM_SOURCE, HBM_SOURCE, IT2_SOURCE, LAYOUT_SOURCE

    out = {"tech": tech, "sources": {"hbm": HBM_SOURCE, "cdm": CDM_SOURCE, "it2": IT2_SOURCE, "layout": LAYOUT_SOURCE},
           "study": study(tech), "hybrid_bond": hybrid_bond_argument(tech)}
    if spice:
        out["spice"] = spice_check(tech)
    return out


def _round(x: Any) -> Any:
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spice", action="store_true", help="also run the ngspice check")
    ap.add_argument("--out", default=str(JSON_PATH))
    a = ap.parse_args(argv)
    res = _round(build(spice=a.spice))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    cols = ("kind", "esd", "pj_per_bit", "lane_rate_gbps", "max_rate_gbps", "driver_area_um2", "lane_area_um2",
            "density_tbps_per_mm2", "esd_share_of_c")
    print(" | ".join(cols))
    for r in res["study"] + res["hybrid_bond"]:
        print(" | ".join(str(r.get(c)) for c in cols) + (f" | {r['scenario']} p={r['pitch_um']}" if "scenario" in r else ""))
    if "spice" in res:
        print(json.dumps({k: v for k, v in res["spice"].items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()

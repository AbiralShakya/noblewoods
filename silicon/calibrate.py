"""Fit the analytical device abstraction (and the clocked-circuit constants) of a TechSpec to SPICE.

``calibrate_tech(tech)`` runs ngspice on the tech's own card and returns a new TechSpec whose
``units`` (FO4, unit-inverter input capacitance, diffusion ratio gamma, leakage, alpha-power fit,
short-circuit fraction and the slow-edge crowbar term over input edge and output load) and StrongARM /
boundary-flop constants (clock and
data capacitance, D-pin capacitance = the link receiver's load where the tech says so, t_cq, setup) are
measured, plus a report with every fit's range and residual.
Results are cached in memory and on disk (``$VLSR_CACHE_DIR`` or ``~/.cache/vlsr``) under a key
over everything the measurement depends on: card bytes, unit device, corners (and PDK corner cards), flop
cell netlist, supply points, circuit definitions, clock, and the bond / metal / interposer / link-default data
of the StrongARM fit channel. ngspice missing -> NgspiceNotFound.

What the fit does NOT cover: the hiraki95_cs / zhang98_pd curve fits (they stay as fitted to the
legacy 45 nm bench), wire/bond/interposer parasitics (data from the YAML), and SRAM or MAC
energies, which this layer does not derive at all.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

from silicon.tech import ELMORE, DeviceUnits, TechSpec, load_tech

_MEM: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
_MEM_SIZE = 64


def _make_room(cache: Dict[Any, Any], size: int) -> None:
    """Drop the oldest entries of a plain dict cache until one more fits. Threads may share the cache."""
    while len(cache) >= size:
        try:
            cache.pop(next(iter(cache)), None)
        except (StopIteration, RuntimeError):       # another thread emptied or resized it meanwhile
            continue


def _cache_directory() -> Path:
    return Path(os.environ.get("VLSR_CACHE_DIR", Path.home() / ".cache" / "vlsr"))


def _read_calibration(key):
    directory = _cache_directory()
    path = directory / "silicon_calibration" / f"{key}.json"
    try:
        entry = json.loads(path.read_text())
        return entry["fit"], entry["report"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        entry = json.loads((directory / "silicon_calibration.json").read_text())[key]
        return entry["fit"], entry["report"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _store_calibration(key, fit, report):
    directory = _cache_directory() / "silicon_calibration"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as scratch:
            pending = Path(scratch) / "calibration.json"
            pending.write_text(json.dumps({"fit": fit, "report": report}, indent=1))
            pending.replace(directory / f"{key}.json")
    except OSError:
        pass  # The cache is optional.


# Fields this module writes (measured); the cache key is computed on the definitions without them, so a preset
# loaded with or without its calibration file maps to the same key.
_MEASURED_CIRCUIT_FIELDS = {
    "boundary_ff": {"c_clk_ff", "c_data_ff", "leak_units", "c_d_pin_ff"},
    "strongarm": {"t_resolve_ps", "e_clk_pj", "r_drive_factor"},
    "area": {"a_um2", "b_um2_per_um", "fit_rms_rel"},
    "full_swing": {"rx_load_ff"},
}
_MEASURED_TIMING_FIELDS = {"t_cq_fo4", "t_setup_fo4", "fo4_ps", "delay_guard", "source"}


def _definitions(t: TechSpec) -> Dict[str, Any]:
    """Everything a calibration depends on: the card (bytes), unit device, corner (and its PDK corner cards), flop
    cell netlist, supply points, circuit definitions, clock, and the bond / metal / interposer / link-default data
    of the StrongARM fit channel. Measured values and free-text sources are left out."""
    from silicon.tech import card_digest

    circ = {}
    for blk, vals in t.circuits.items():
        drop = _MEASURED_CIRCUIT_FIELDS.get(blk, set()) | {"source"}
        if blk == "full_swing" and vals.get("rx_load") is None:
            drop = drop - {"rx_load_ff"}              # a typed-in receiver load is a definition, not a measurement
        circ[blk] = {k: v for k, v in vals.items() if k not in drop}
        if isinstance(vals.get("cell_netlist"), str):
            circ[blk]["cell_netlist_sha256"] = card_digest([vals["cell_netlist"]])
    nosrc = lambda dc: {k: v for k, v in dataclasses.asdict(dc).items() if k != "source"}
    return {
        "card": card_digest(t.card.files), "nmos": t.card.nmos, "pmos": t.card.pmos,
        "inv": nosrc(t.unit_inv), "corners": {k: nosrc(c) for k, c in t.corners.items()},
        "corner_cards": {k: card_digest(c.card_paths) for k, c in t.corners.items() if c.card_paths},
        "vdd": t.vdd_nom, "vdds": list(t.calibration_vdds), "circuits": circ,
        "timing": {k: v for k, v in dataclasses.asdict(t.timing).items() if k not in _MEASURED_TIMING_FIELDS},
        "hybrid_bond": nosrc(t.hybrid_bond), "microbump": nosrc(t.microbump), "interposer": nosrc(t.interposer),
        "metal": {k: nosrc(m) for k, m in t.metal.items()}, "roles": t.roles,
        "link_defaults": {k: v for k, v in t.link_defaults.items() if k != "source"},
    }


def _key(t: TechSpec, corner: str) -> str:
    encoded = json.dumps({"defs": _definitions(t), "corner": corner, "v": 8}, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:24]


def _fit_alpha_power(vs: List[float], fo4s: List[float], vdd_nom: float) -> Tuple[float, float, float]:
    """Fit fo4(V)/fo4(Vnom) = (V/Vnom) * ((Vnom - vth)/(V - vth))**alpha. Returns (alpha, vth, rms_rel_err)."""
    ref = fo4s[vs.index(vdd_nom)]
    best = (1.3, 0.3, float("inf"))
    for vth in [0.05 + 0.005 * i for i in range(int((min(vs) - 0.1) / 0.005))]:
        for alpha in [1.0 + 0.01 * j for j in range(101)]:
            err = 0.0
            for v, f in zip(vs, fo4s):
                pred = (v / vdd_nom) * ((vdd_nom - vth) / (v - vth)) ** alpha
                err += (pred / (f / ref) - 1.0) ** 2
            if err < best[2]:
                best = (alpha, vth, err)
    return best[0], best[1], math.sqrt(best[2] / len(vs))


def _fit_leak(vs: List[float], leaks: List[float], vdd_nom: float) -> Tuple[float, float]:
    ref = leaks[vs.index(vdd_nom)]
    best = (1.5, float("inf"))
    for k in [0.01 * i for i in range(0, 801)]:
        err = sum(((v / vdd_nom) * math.exp(-k * (vdd_nom - v)) / (lk / ref) - 1.0) ** 2 for v, lk in zip(vs, leaks))
        if err < best[1]:
            best = (k, err)
    return best[0], math.sqrt(best[1] / len(vs))


def _fit_area(t: TechSpec, c_in_ff: float) -> Optional[Dict[str, float]]:
    """area = a + b * W_total from a reference inverter family (e.g. NanGate45 INV_X1..X32 LEF areas), where the
    width of the X1 reference is inferred from its library input capacitance and the measured gate cap per um."""
    a = t.circuit("area")
    if a.get("derive_from"):
        base, _ = calibrate_tech(a["derive_from"])
        ba = base.circuit("area")
        return {"a_um2": ba["a_um2"] * a["a_scale"], "b_um2_per_um": ba["b_um2_per_um"] * a["b_scale"],
                "fit_rms_rel": ba.get("fit_rms_rel", 0.0), "derived_from": a["derive_from"]}
    ref = a.get("reference")
    if not ref:
        return None
    xs = [float(x) for x in ref["inv_areas_um2"]]
    ys = [float(ref["inv_areas_um2"][x]) for x in ref["inv_areas_um2"]]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    icpt = my - slope * mx
    rms = math.sqrt(sum(((icpt + slope * x) / y - 1.0) ** 2 for x, y in zip(xs, ys)) / n)
    if "inv_x1_width_um" in ref:                       # X1 transistor widths known from the cell netlist
        w_x1 = ref["inv_x1_width_um"]
    else:                                              # infer from the library input capacitance
        w_x1 = ref["inv_x1_cin_ff"] / (c_in_ff / (t.unit_inv.wn_um + t.unit_inv.wp_um))
    return {"a_um2": icpt, "b_um2_per_um": slope / w_x1, "fit_rms_rel": rms, "w_x1_um": w_x1}


def _measure(t: TechSpec, corner: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from silicon.links import bond_channel
    from silicon.spice_gen import fo4_bench, strongarm_bench
    from silicon.spice_runner import measure_fo4, ngspice_version, run_bench, simulate_bench, simulate_seq_capture

    vn = t.vdd_nom
    fo4 = measure_fo4(vn, corner, tech=t)
    b2 = fo4_bench(t, vn, corner, fanout=2.0)
    m2 = run_bench(b2)
    t2 = 0.5 * (m2["tp_hl"] + m2["tp_lh"]) * 1e12
    t4 = fo4["fo4_ps"]
    rc = (t4 - t2) / (2.0 * ELMORE)              # ELMORE*R*C per unit electrical effort, / ELMORE
    gamma = t4 / (ELMORE * rc) - 4.0
    c_in = fo4["c_in_1x_ff"]
    i_leak = fo4["i_leak_4x_na"] / 4.0
    # FO4 stage: DUT of size 4 drives size 16: switched C = gamma*4*c + 16*c; energy beyond C V^2 is short-circuit
    sc = fo4["e_4x_cycle_pj"] / ((gamma * 4.0 + 16.0) * c_in * 1e-3 * vn ** 2) - 1.0
    vs = list(t.calibration_vdds) if t.calibration_vdds else [round(vn * f, 4) for f in (1.0, 0.9, 0.8, 0.7, 0.6)]
    if vs[0] != vn:
        raise ValueError(f"{t.name}: calibration vdd_points must start at vdd_nom = {vn} V")
    fo4s, leaks = [], []
    for v in vs:
        r = fo4 if v == vn else measure_fo4(v, corner, tech=t)
        fo4s.append(r["fo4_ps"])
        leaks.append(r["i_leak_4x_na"] / 4.0)
    alpha, vth, fit_rms = _fit_alpha_power(vs, fo4s, vn)
    k_leak, leak_rms = _fit_leak(vs, leaks, vn)
    # crowbar: unit inverter energy per 0->1->0 vs single-pole input edge; slope per ps of 10-90 % edge time
    from silicon.spice_gen import crowbar_bench

    units_partial = dict(fo4_ps=t4, c_in_ff=c_in, gamma=gamma, i_leak_na=i_leak, alpha=alpha, vth_n=vth, vth_p=vth,
                         leak_dibl_per_v=k_leak, short_circuit_frac=sc, crowbar_fj_per_ps=0.0, crowbar_load_c=1.0,
                         fit_vdd_min=min(vs), fit_vdd_max=max(vs))

    # Crowbar: a unit inverter driven by single-pole edges tau_in = tau_ref .. 16 tau_ref (tau_ref = FO4 / ln 2, the FO4
    # edge) into fanout 4 (the short_circuit_frac condition), 16 and 64. Model per edge and unit size (TechSpec.crowbar_fj):
    # E = k tau_in x / (x + c), x = tau_in / tau_out. Within each load the cycle energy above its tau_ref point is fitted
    # as 2 [E(tau_in, tau_out) - E(tau_ref, tau_out)]: c by a scan, k by least squares through the origin for each c.
    # The 0.5 tau_ref point at fanout 4 measures what the per-stage floor at zero over-counts for edges faster than FO4.
    from silicon.spice_gen import CROWBAR_FANOUTS, crowbar_out_tau_ps

    tau_ref = t4 / ELMORE
    edge_mults = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)                       # calibration grid, in units of tau_ref
    ramps = [tau_ref * f for f in edge_mults]
    t_cb = dataclasses.replace(t, units=DeviceUnits(**units_partial, source="calibration in progress"))
    e_cb: Dict[float, List[float]] = {}
    tau_out: Dict[float, float] = {}
    for fan in CROWBAR_FANOUTS:
        tau_out[fan] = crowbar_out_tau_ps(t_cb, vn, fan)
        e_cb[fan] = []
        for tr in ramps:
            bb = crowbar_bench(t_cb, vn, tr, corner, fanout=fan)
            mb = run_bench(bb)
            e_cb[fan].append(-vn * mb["q_cyc"] * 1e12 + vn * (mb["i_lo"] + mb["i_hi"]) * bb.plan["hold_ps"])  # no leak
    i_ref = edge_mults.index(1.0)
    pts = [(tr, tau_out[fan], e - e_cb[fan][i_ref], e) for fan in CROWBAR_FANOUTS
           for tr, e in zip(ramps, e_cb[fan]) if tr > tau_ref]

    def shape(c: float, tr: float, to: float) -> float:         # 2 edges per 0->1->0 cycle
        x, xr = tr / to, tau_ref / to
        return 2.0 * (tr * x / (x + c) - tau_ref * xr / (xr + c))

    best = None
    for i in range(241):                                          # c from 0.01 to 100, log-spaced scan
        c_try = 10.0 ** (-2.0 + i / 60.0)
        fs = [shape(c_try, tr, to) for tr, to, _, _ in pts]
        k_try = sum(f * y for f, (_, _, y, _) in zip(fs, pts)) / sum(f * f for f in fs)
        sse = sum((k_try * f - y) ** 2 for f, (_, _, y, _) in zip(fs, pts))
        if best is None or sse < best[0]:
            best = (sse, k_try, c_try)
    _, slope, c_load = best
    fit = [slope * shape(c_load, tr, to) for tr, to, _, _ in pts]
    cb_rms = math.sqrt(sum((f / y - 1.0) ** 2 for f, (_, _, y, _) in zip(fit, pts)) / len(pts))
    # the same residual as a share of the stage's whole cycle energy (what it does to a link's energy)
    cb_rms_stage = math.sqrt(sum(((f - y) / e) ** 2 for f, (_, _, y, e) in zip(fit, pts)) / len(pts))
    crowbar = max(slope, 0.0) * 1e3                                    # fJ per unit inverter per ps of tau
    e_fo4 = e_cb[CROWBAR_FANOUTS[0]]
    floor_bias = (e_fo4[i_ref] - e_fo4[0]) / e_fo4[i_ref]             # share of the stage energy over-counted
    units = dict(fo4_ps=t4, c_in_ff=c_in, gamma=gamma, i_leak_na=i_leak, alpha=alpha, vth_n=vth, vth_p=vth,
                 leak_dibl_per_v=k_leak, short_circuit_frac=sc, crowbar_fj_per_ps=crowbar, crowbar_load_c=c_load,
                 fit_vdd_min=min(vs), fit_vdd_max=max(vs),
                 fit_rms_rel={"alpha_power_fo4": fit_rms, "leakage": leak_rms, "crowbar_linear": cb_rms})
    t_units = dataclasses.replace(t, units=DeviceUnits(**units, source="calibration in progress"),
                                  timing=dataclasses.replace(t.timing, fo4_ps=t4))
    # Capture flop D-pin capacitance (the load a link receiver drives); mean of the master-transparent and
    # master-opaque clock states.
    from silicon.spice_gen import d_pin_bench

    dp = run_bench(d_pin_bench(t_units, vn, corner))
    c_d_pin = 0.5 * (dp["q_d0"] + dp["q_d1"]) / vn * 1e15
    # flop: clk-to-Q, setup, leakage-free clock and data capacitance, leakage in unit-inverter leakages; its Q drives
    # one unit inverter (the receiving logic), which c_data excludes
    ff = simulate_seq_capture("tg_ff", vn, 1, c_in, corner, tech=t_units)
    if not ff["passed"]:
        raise RuntimeError(f"tg_ff calibration bench failed on {t.name}: {ff['reason']}")
    timing = {"t_cq_fo4": ff["t_cq_ps"] / t4, "t_setup_fo4": ff["t_setup_ps"] / t4}
    circuits: Dict[str, Dict[str, float]] = {
        "boundary_ff": {"c_clk_ff": ff["e_idle_clk_pj"] / vn ** 2 * 1e3,
                        "c_data_ff": ff["e_data_only_010_pj"] / vn ** 2 * 1e3 - c_in,
                        "leak_units": ff["p_leak_uw"] / (i_leak * 1e-3 * vn),
                        "c_d_pin_ff": c_d_pin},
    }
    if t.circuit("full_swing").get("rx_load") == "capture_flop_d_pin":
        circuits["full_swing"] = {"rx_load_ff": c_d_pin}
    area = _fit_area(t, c_in)
    if area:
        circuits["area"] = {"a_um2": area["a_um2"], "b_um2_per_um": area["b_um2_per_um"], "fit_rms_rel": area["fit_rms_rel"]}
        t_units = dataclasses.replace(t_units, circuits={**t_units.circuits, "area": {**t_units.circuits["area"],
                                                                                    **circuits["area"]}})
    t_units = dataclasses.replace(t_units, timing=dataclasses.replace(t.timing, **timing, fo4_ps=t4))
    # StrongARM: clock energy per strobe and resolve time, on the shortest bond channel, TX sized as silicon.links does
    pitch = max(t.hybrid_bond.pitch_min_um, min(4.0, t.hybrid_bond.pitch_max_um))
    # TX size: delay-optimal, which does not depend on the (not yet measured) resolve time or clock energy
    t_sa = dataclasses.replace(t_units, circuits={**t_units.circuits, "strongarm": {
        **t_units.circuits["strongarm"], "t_resolve_ps": 0.0, "e_clk_pj": 0.0, "r_drive_factor": 1.0}})
    k = 1.0           # unit-width TX NMOS: the size the default (meet_clock) sizing picks for bonds
    ch = bond_channel(t_units, "hybrid_bond", pitch, t.link_defaults["miller"], t.link_defaults["bond_scale"], corner)
    sa = simulate_bench(strongarm_bench(t_sa, ch, vn, k, corner, est_channel_ps=t4))
    from silicon.links import strongarm_point

    an = strongarm_point(t_sa, ch, vn, k, 0.5)                        # with r_drive_factor = 1
    r_factor = (sa.extra["t_channel_ps"] - an["t_gate"]) / an["t_line"]
    circuits["strongarm"] = {"t_resolve_ps": sa.extra["t_resolve_ps"], "e_clk_pj": sa.e_clk_pj,
                             "r_drive_factor": r_factor}
    report = {
        "simulator": ngspice_version(), "card": Path(t.card.path).name, "corner": corner,
        "fo4_ps_by_vdd": dict(zip(vs, fo4s)), "i_leak_na_by_vdd": dict(zip(vs, leaks)), "fo2_ps": t2,
        "alpha_power_fit_rms_rel": fit_rms, "leak_fit_rms_rel": leak_rms, "short_circuit_frac": sc,
        "crowbar_bench": "unit inverter, fanout-4 / 16 / 64 load, single-pole input edge",
        "crowbar_input_tau_ps": ramps, "crowbar_cycle_energy_pj_by_fanout": {str(f): v for f, v in e_cb.items()},
        "crowbar_output_tau_ps_by_fanout": {str(f): v for f, v in tau_out.items()},
        "crowbar_fit_rms_rel": cb_rms, "crowbar_load_c": c_load,
        "crowbar_tau_ref_ps": tau_ref, "crowbar_fit_range_tau_ps": [tau_ref, ramps[-1]],
        "crowbar_fit_range_tau_out_ps": [min(tau_out.values()), max(tau_out.values())],
        "crowbar_fit_rms_of_stage_energy": cb_rms_stage,
        "crowbar_floor_bias_at_half_tau_ref": floor_bias,
        "capture_flop_d_pin_ff": c_d_pin, "capture_flop_d_pin_by_clock_state_ff":
            {"clock_low": dp["q_d0"] / vn * 1e15, "clock_high": dp["q_d1"] / vn * 1e15},
        "tg_ff_t_cq_ps": ff["t_cq_ps"], "tg_ff_t_setup_ps": ff["t_setup_ps"],
        "strongarm_t_resolve_ps": sa.extra["t_resolve_ps"], "strongarm_e_clk_pj": sa.e_clk_pj,
        "strongarm_r_drive_factor": r_factor, "strongarm_t_channel_ps": sa.extra["t_channel_ps"],
        "strongarm_fit_point": f"{pitch} um hybrid bond, {vn} V, TX k={k:.2f}",
        "area_fit": area,
    }
    return {"units": units, "timing": timing, "circuits": circuits}, report


def calibrate_tech(tech: Any, corner: str = "TT", use_cache: bool = True) -> Tuple[TechSpec, Dict[str, Any]]:
    """Return (TechSpec with SPICE-fitted units and clocked-circuit constants, fit report)."""
    from silicon.spice_runner import ngspice_binary

    t = load_tech(tech, allow_uncalibrated=True) if isinstance(tech, str) else load_tech(tech)
    ngspice_binary()                                   # raise NgspiceNotFound before anything else
    key = _key(t, corner)
    hit = _MEM.get(key)
    if hit is None and use_cache:
        hit = _read_calibration(key)
    if hit is None or not use_cache:
        hit = _measure(t, corner)
        _store_calibration(key, *hit)
    if key not in _MEM:
        _make_room(_MEM, _MEM_SIZE)
    _MEM[key] = hit
    fit, report = hit
    units = DeviceUnits(**fit["units"], source=f"spice: silicon.calibrate on {Path(t.card.path).name} "
                                                f"({report['simulator']}, {corner})")
    circuits = {k: dict(v) for k, v in t.circuits.items()}
    for blk, vals in fit["circuits"].items():
        circuits[blk].update(vals)
        circuits[blk]["source"] = circuits[blk].get("source", "") + f" [{', '.join(vals)} re-fitted by silicon.calibrate]"
    timing = dataclasses.replace(t.timing, **fit["timing"], fo4_ps=units.fo4_ps)
    return dataclasses.replace(t, units=units, timing=timing, circuits=circuits, name=f"{t.name}@spice"), report


def write_calibration(name: str) -> Path:
    """Measure a preset on its own card and write <preset>.calibration.yaml next to it."""
    import yaml

    from silicon.tech import _resolve_preset_path, calibration_path, card_digest, clear_cache

    t, rep = calibrate_tech(name, "TT", use_cache=False)
    u = dataclasses.asdict(t.units)
    fit = _MEM[_key(load_tech(name, allow_uncalibrated=True), "TT")][0]
    how = f"spice: silicon.calibrate on {rep['card']} ({rep['simulator']}, {rep['corner']})"
    flop = t.circuit("boundary_ff").get("cell") or "tg_ff"
    srcs = {"boundary_ff": (f"{how}: {flop} flop bench (Q drives one unit inverter), leakage measured on a clock-held "
                            f"copy and removed; c_d_pin: charge into D over a rising edge / Vdd, mean of clock held low "
                            f"and high"),
            "full_swing": (f"{how}: rx_load_ff = the {flop} D-pin capacitance (charge into D over a rising edge / Vdd, "
                           f"mean of clock held low and high)"),
            "strongarm": f"{how}: StrongARM bench at {rep['strongarm_fit_point']}",
            "area": (f"derived from {rep['area_fit'].get('derived_from')} area fit with the tech's scale factors"
                     if rep.get("area_fit") and rep["area_fit"].get("derived_from") else
                     f"{how}: least-squares fit to the reference inverter areas and the X1 width")}
    out = {
        "card_sha256": card_digest(t.card.files),
        "units": u,
        "timing": {**fit["timing"], "source": f"{how}: {flop} clock-to-Q and D-to-master delay, in FO4"},
        "circuits": {k: {**v, "source": srcs.get(k, how)} for k, v in fit["circuits"].items()},
        "calibration_report": {"source": f"{how}: raw sweep and fit residuals", **json.loads(json.dumps(rep, default=str))},
    }
    path = calibration_path(_resolve_preset_path(name))
    header = (f"# GENERATED by `python -m silicon.calibrate {name}` ({rep['simulator']}, card {rep['card']}). Do not edit.\n"
              "# Device units, flop timing and the StrongARM / flop / area constants of this tech, measured on its\n"
              "# own card; calibration_report holds the fit residuals and the raw sweep.\n")
    path.write_text(header + yaml.safe_dump(out, sort_keys=False))
    clear_cache()
    return path


def main(argv: Optional[List[str]] = None) -> None:
    import sys

    from silicon.tech import preset_names

    names = (argv if argv is not None else sys.argv[1:]) or preset_names(include_aliases=False)
    for n in names:
        print(f"{n}: wrote {write_calibration(n)}")


if __name__ == "__main__":
    main()

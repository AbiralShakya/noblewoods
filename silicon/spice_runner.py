"""Run the silicon/spice_gen benches in ngspice and turn raw measurements into results.

No silent fallbacks: if ngspice is not installed, every function here raises
:class:`NgspiceNotFound`. A measurement that does not trigger raises :class:`MeasureFailed`
(callers that sweep corners record it as a functional failure with the reason).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from silicon.links import (
    LinkDesign,
    _boundary_ff,
    area_from_width,
    design_link,
    inverter_width_um,
    link_channel,
    link_rate_gbps,
    spice_only_estimate_ps,
    strongarm_rx_width_um,
)
from silicon.spice_gen import (
    Bench,
    CornerKind,
    NeighborMode,
    SeqCaptureTopo,
    _legacy_fs_bench,
    bond_channel,
    domino_bench,
    fo4_bench,
    hiraki95_bench,
    interposer_channel,
    legacy_channel,
    legacy_strongarm_bench,
    link_bench,
    seq_capture_bench,
    wire_channel,
    zhang98_bench,
)
from silicon.tech import TechSpec, load_tech
from silicon.analytical import sweep_receiver_crossover  # noqa: F401  re-export of the one implementation (scripts import it here)

NGSPICE_ENV = "NOBLEWOODS_NGSPICE"      # override the binary (path or name)
TIMEOUT_S = float(os.environ.get("NOBLEWOODS_NGSPICE_TIMEOUT", "120"))


class NgspiceNotFound(RuntimeError):
    pass


class MeasureFailed(RuntimeError):
    pass


def ngspice_binary() -> str:
    name = os.environ.get(NGSPICE_ENV, "ngspice")
    path = shutil.which(name)
    if not path:
        raise NgspiceNotFound(
            f"SPICE was requested but ngspice ({name!r}) is not on PATH. Install ngspice (e.g. apt install ngspice) "
            f"or set {NGSPICE_ENV}; analytical results are available without calibrate='spice'."
        )
    return path


def ngspice_version() -> str:
    out = subprocess.run([ngspice_binary(), "-v"], capture_output=True, text=True, timeout=30).stdout
    m = re.search(r"ngspice-(\S+)", out)
    return f"ngspice-{m.group(1)}" if m else "ngspice"


def run_ngspice_cir(netlist: str) -> str:
    """Run a netlist in ngspice batch mode and return stdout+stderr."""
    exe = ngspice_binary()
    with tempfile.TemporaryDirectory(prefix="nw_spice_") as d:
        path = Path(d) / "bench.cir"
        path.write_text(netlist)
        proc = subprocess.run([exe, "-b", str(path)], capture_output=True, text=True, timeout=TIMEOUT_S, cwd=d)
    out = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"ngspice exited with {proc.returncode}:\n{out[-2000:]}")
    return out


_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


def parse_measures(out: str, names: Sequence[str]) -> Dict[str, float]:
    vals: Dict[str, float] = {}
    missing: List[str] = []
    for n in names:
        m = re.search(rf"^\s*{re.escape(n)}\s*=\s*{_NUM}", out, flags=re.MULTILINE | re.IGNORECASE)
        if m:
            vals[n] = float(m.group(1))
        else:
            missing.append(n)
    if missing:
        raise MeasureFailed(f"measurement(s) {missing} did not trigger (signal never crossed in its window)")
    return vals


def run_bench(b: Bench) -> Dict[str, float]:
    out = run_ngspice_cir(b.ngspice())
    return parse_measures(out, [m.name for m in b.netlist.measures])


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SpiceResult:
    """Measured link behaviour. Energies in pJ; leakage is separated from switching energy."""
    delay_ps: float
    e_cycle_010_pj: float          # energy of sending 0->1->0 (two bits) incl. clock and leakage over two bit periods
    e_random_bit_pj: float         # per random bit (toggle probability 0.5) incl. clock and leakage over one bit period
    e_dyn_cycle_pj: float          # switching energy of one 0->1->0 data cycle, leakage removed
    e_clk_pj: float = 0.0          # clocked receivers: energy per strobe (charged every bit)
    p_leak_uw: float = 0.0
    t_bit_ps: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)


def _t_bit(t: TechSpec, delay_ps: float, vdd: float, f_clk_ghz: float) -> float:
    return 1000.0 / min(link_rate_gbps(t, delay_ps, vdd), f_clk_ghz)


def _fullswing_result(b: Bench, m: Dict[str, float], t: TechSpec) -> SpiceResult:
    v, ph = b.vdd, b.plan["phase_ps"]
    delay = 0.5 * (m["t_r"] + m["t_f"]) * 1e12
    # SPICE source currents are negative when the source delivers charge: energy drawn = -V * integral(i)
    i_lo, i_hi = -m["i_lo"], -m["i_hi"]
    # the 0 V ammeter's current is positive into the link input (charge the source delivers to the first gate)
    e_dyn = (-v * m["q_dut"] + v * m["q_in"]) * 1e12 - v * (i_lo + i_hi) * ph
    p_leak = v * 0.5 * (i_lo + i_hi) * 1e6
    tb = _t_bit(t, delay, v, 1000.0 / b.t_clk_ps)
    e_leak = p_leak * tb * 1e-6
    return SpiceResult(delay, e_dyn + 2 * e_leak, 0.25 * e_dyn + e_leak, e_dyn, 0.0, p_leak, tb,
                       {"t_rise_in_ps": m["t_r"] * 1e12, "t_fall_in_ps": m["t_f"] * 1e12,
                        "e_input_gate_pj": v * abs(m["q_in"]) * 1e12})


def _strongarm_result(b: Bench, m: Dict[str, float], t: TechSpec) -> SpiceResult:
    v, ph, T, N, t1 = b.vdd, b.plan["phase_ps"], b.t_clk_ps, b.plan["N"], b.plan["t1"]
    t_ch = m["t_ch"] * 1e12
    t_out = m["t_outn"] * 1e12
    t_cb = m["t_cbuf"] * 1e12
    edge = b.plan["edge_ps"]
    k = math.floor((t_out - 0.5 * edge - t_cb) / T)
    strobe = k * T + 0.5 * edge + t_cb
    if k * T < t1 - 1e-6:
        raise MeasureFailed(f"sense amp output fired at {t_out:.0f} ps, before the data launch at {t1:.0f} ps")
    t_res = t_out - strobe
    # Every strobe costs about the same whatever the data; use the average over the 2N strobes of the data
    # pattern (includes the SA's own leakage over a cycle). The data-dependent part is the TX and the line.
    e_clk = -v * m["q_sa"] * 1e12 / (2 * N)
    i_sw = -(m["i_sw_lo"] + m["i_sw_hi"])
    i_tx = -(m["i_tx_lo"] + m["i_tx_hi"])
    i_leak = i_sw + i_tx
    # The swing rail is an LDO from Vdd: it can source but not sink. On short channels the TX gate's coupling
    # pushes more charge back into the ideal Vsw source than the line draws; that charge is lost, not
    # credited, so the rail's net energy over the cycle is floored at zero (raw value kept in `extra`).
    e_sw_raw = -v * m["q_sw"] * 1e12 - v * i_sw * ph
    e_dyn = max(0.0, e_sw_raw) + (-v * m["q_tx"] * 1e12 - v * i_tx * ph)
    p_leak = v * 0.5 * i_leak * 1e6
    delay = t_ch + t_res
    tb = _t_bit(t, delay, v, 1000.0 / T)
    e_leak = p_leak * tb * 1e-6
    return SpiceResult(delay, e_dyn + 2 * e_clk + 2 * e_leak, 0.25 * e_dyn + e_clk + e_leak, e_dyn, e_clk, p_leak, tb,
                       {"t_channel_ps": t_ch, "t_resolve_ps": t_res, "strobe_cycle": k, "v_rx_max": m["v_rx_max"],
                        "e_strobe_static_pj": -v * m["q_sa_static"] * 1e12, "e_swing_rail_raw_pj": e_sw_raw})


def _hiraki_result(b: Bench, m: Dict[str, float], t: TechSpec) -> SpiceResult:
    v = b.vdd
    t_ch = m["t_ch"] * 1e12
    delay = t_ch + m["t_res"] * 1e12
    e_drv = v * abs(m["q_drv"]) * 1e12          # charge + drive + reset of one '1' bit (RZ), incl. leakage
    e_cmp = v * abs(m["q_rx"]) * 1e12           # comparator + strobe buffer, every bit
    tb = _t_bit(t, delay, v, 1000.0 / b.t_clk_ps)
    return SpiceResult(delay, e_drv + 2 * e_cmp, 0.5 * e_drv + e_cmp, e_drv, e_cmp, 0.0, tb,
                       {"t_channel_ps": t_ch, "t_resolve_ps": m["t_res"] * 1e12, "v_rx_max": m["v_rx_max"],
                        "bit_period_ps": b.plan["bit_ps"]})


def _zhang_result(b: Bench, m: Dict[str, float], t: TechSpec) -> SpiceResult:
    v, ph = b.vdd, b.plan["phase_ps"]
    delay = 0.5 * (m["t_r"] + m["t_f"]) * 1e12
    i_leak = -sum(m[f"i_{r}_{s}"] for r in ("rx", "sw", "tx") for s in ("lo", "hi"))
    e_dyn = -v * (m["q_rx"] + m["q_sw"] + m["q_tx"]) * 1e12 - v * i_leak * ph
    p_leak = v * 0.5 * i_leak * 1e6
    tb = _t_bit(t, delay, v, 1000.0 / b.t_clk_ps)
    e_leak = p_leak * tb * 1e-6
    return SpiceResult(delay, e_dyn + 2 * e_leak, 0.25 * e_dyn + e_leak, e_dyn, 0.0, p_leak, tb,
                       {"t_rise_ps": m["t_r"] * 1e12, "t_fall_ps": m["t_f"] * 1e12})


_RESULT = {"full_swing": _fullswing_result, "strongarm": _strongarm_result, "hiraki95_cs": _hiraki_result,
           "zhang98_pd": _zhang_result}


def simulate_bench(b: Bench, _retries: int = 3) -> SpiceResult:
    """Simulate; if the data was not held long enough for the measured delay (quiet windows must be quiet),
    rebuild with a longer hold based on the measured delay and simulate again."""
    from silicon.spice_gen import QUIET_TOLERANCE

    try:
        m = run_bench(b)
        r = _RESULT[b.kind](b, m, b.netlist.tech)
        too_short = "phase_ps" in b.plan and r.delay_ps > b.plan["phase_ps"] / 4.0
        # a quiet window whose current still decays is a line still settling, not leakage
        for qa, qb in b.plan.get("quiet_pairs", ()):
            ia, ib = abs(m[qa]), abs(m[qb])
            if abs(ia - ib) > QUIET_TOLERANCE * max(ia, ib):
                too_short = True
        est = max(r.delay_ps, 2.0 * b.plan.get("est_delay_ps", r.delay_ps)) if too_short else r.delay_ps
    except MeasureFailed:
        if b.rebuild is None or _retries <= 0:
            raise
        too_short, est = True, 2.0 * b.plan.get("phase_ps", b.t_clk_ps)
    if too_short and b.rebuild is not None and _retries > 0:
        return simulate_bench(b.rebuild(est), _retries - 1)
    return r


# --------------------------------------------------------------------------------------
# characterize_link(calibrate="spice")
# --------------------------------------------------------------------------------------

def _spice_only_cell_area(t: TechSpec, rx: str, p: Dict[str, Any], ch) -> float:
    """I/O cell area of the SPICE-only receivers from their circuit definitions (max of TX and RX die)."""
    ui = t.unit_inv
    if rx == "zhang98_pd":
        zh = t.circuit("zhang98_pd")
        f, d = zh["sizing"], zh["devices"]
        w_drv = max(f["drv_w_min_um"], min(f["drv_w_max_um"], f["drv_w_min_um"] + ch.c_total_ff * f["drv_w_um_per_ff"]))
        tx = 4 * w_drv
        rx_w = 2 * d["w_rx_um"] + 2 * d["w_keep_um"] + inverter_width_um(t, 1.0)
        return max(area_from_width(t, tx), area_from_width(t, rx_w))
    hk = t.circuit("hiraki95_cs")
    f = hk["sizing"]
    c_p = max(f["c_p_min_ff"], f["c_p_over_cwire"] * ch.c_total_ff)
    sw = max(1.0, min(f["sw_max"], (c_p / f["sw_ref_ff"]) ** f["sw_exp"]))
    n = int(hk["n_cs"])
    tx = n * (2 * sw * ui.wn_um + sw * (ui.wn_um + ui.wp_um)) + (n - 1) * sw * (ui.wn_um + ui.wp_um)
    return max(area_from_width(t, tx), area_from_width(t, strongarm_rx_width_um(t)))


def spice_characterize_link(tech: TechSpec, kind: str, p: Dict[str, Any]):
    """calibrate='spice': fit the tech's analytical model to its card, size the link with the fitted model,
    simulate that circuit and return (LinkDesign with SPICE numbers + error report, fitted TechSpec)."""
    from silicon.calibrate import calibrate_tech

    ngspice_binary()                          # raise early and clearly
    tc, rep = calibrate_tech(tech, "TT")
    vdd, a = float(p["vdd"]), float(p["activity"])
    rx = p["receiver"]
    corner = p["corner"]
    ch = link_channel(tc, kind, p)
    # sized at TT with the fitted analytical model (a design is sized once and must work at every corner)
    d_an = None if rx in ("hiraki95_cs", "zhang98_pd") else design_link(tc, kind, {**p, "corner": "TT"})
    b = link_bench(tc, kind, p, d_an)
    r = simulate_bench(b)
    mux = int(p["mux_ratio"]) if kind == "serdes" else 1
    line_clock = float(p["clock_ghz"]) * mux
    margin = float(p["clock_margin_ps"])
    link_rate = link_rate_gbps(tc, r.delay_ps, vdd, margin)          # measured delay: no guard band
    lane = min(link_rate, line_clock)
    tb = 1000.0 / lane
    e_clk, e_ff, p_leak = r.e_clk_pj, 0.0, r.p_leak_uw
    if rx == "hiraki95_cs":
        # return-to-zero: the drive energy is paid per '1' bit, not per toggle; at P(1) = 1/2 it is a fixed cost
        e_wire, e_toggle = 0.5 * r.e_dyn_cycle_pj, 0.0
        e_clk += e_wire
        e_wire = 0.0
    else:
        e_toggle = 0.5 * r.e_dyn_cycle_pj                             # one 0->1->0 cycle = two toggles
        e_wire = a * e_toggle
    if d_an is not None:
        # Flops (SerDes registers, boundary flops) are not re-simulated: they use the calibrated flop model,
        # exactly as in the analytical design. SPICE replaces the driver/channel/receiver part.
        mux_ff = 2 * (2 * mux) if kind == "serdes" else 0
        bnd_ff = 2 if p["include_boundary_ff"] else 0
        e_clk += d_an.e_clock_pj - _analytical_rx_clock(tc, d_an)
        e_ff = d_an.e_ff_pj
        n_ff = mux_ff + bnd_ff + (2 if kind == "serdes" else 0)         # + the parallel registers' data
        e_toggle += _boundary_ff(tc, vdd, 1.0, n_ff)[1] if n_ff else 0.0
        p_leak += tc.leak_power_uw((mux_ff + bnd_ff) * tc.circuit("boundary_ff")["leak_units"], vdd)
        cell, lane_area, lane_pitch, wires, n_rep, k, tp = (d_an.cell_area_um2, d_an.lane_area_um2, d_an.lane_pitch_um,
                                                           d_an.wires_per_bit, d_an.n_repeaters, d_an.repeater_size,
                                                           d_an.taper)
    else:
        cell = _spice_only_cell_area(tc, rx, p, ch)
        if p["include_boundary_ff"]:
            ff_clk, ff_dat, ff_leak, ff_area = _boundary_ff(tc, vdd, a, 2)
            e_clk += ff_clk
            e_ff += ff_dat
            e_toggle += _boundary_ff(tc, vdd, 1.0, 2)[1]
            p_leak += tc.leak_power_uw(ff_leak, vdd)
            cell += ff_area
        wires = 2 if rx == "zhang98_pd" else 1
        if kind in ("hybrid_bond_3d", "microbump_3d"):
            lane_area = max(p["pitch_um"] ** 2, cell)
            lane_pitch = math.sqrt(lane_area)
        elif kind == "interposer_25d":
            ip = tc.interposer
            lane_area = p["bump_pitch_um"] ** 2
            lane_pitch = max(ip.trace_pitch_um / ip.rdl_layers, p["bump_pitch_um"] ** 2 / ip.shoreline_depth_um)
        else:
            lane_pitch = tc.layer(p["layer"]).pitch_um or 0.0
            lane_area = lane_pitch * p["length_mm"] * 1000.0
        n_rep, k, tp = 1, 0.0, ()
    e_leak = p_leak * tb * 1e-6
    notes = ["SPICE switching energy covers driver+channel+receiver (in e_wire_pj)"]
    if rx == "hiraki95_cs":
        notes.append("return-to-zero signalling: drive energy per '1' bit at P(1) = 1/2, counted as fixed (e_clock_pj)")
    if kind == "serdes":
        from silicon.links import SERDES_CLOCK_NOTE

        notes.append(SERDES_CLOCK_NOTE)
    if corner != "TT":
        notes.append(f"sized at TT, simulated at {corner}")
    d = LinkDesign(kind=kind, receiver=rx, vdd=vdd, activity=a, delay_ps=r.delay_ps, link_rate_gbps=link_rate,
                   lane_rate_gbps=lane, e_wire_pj=e_wire, e_driver_pj=0.0, e_receiver_pj=0.0, e_clock_pj=e_clk,
                   e_ff_pj=e_ff, e_leak_pj=e_leak, p_leak_uw=p_leak, lane_area_um2=lane_area, lane_pitch_um=lane_pitch,
                   wires_per_bit=wires, e_toggle_pj=e_toggle, guard_frac=None, cell_area_um2=cell, n_repeaters=n_rep,
                   repeater_size=k, taper=tp, channel=ch.describe, notes=tuple(notes))
    info = {"simulator": rep["simulator"], "unit_fit_rms_rel": max(rep["alpha_power_fit_rms_rel"], rep["leak_fit_rms_rel"]),
            "fit_report": rep, "delay_ps": r.delay_ps, "e_dyn_cycle_pj": r.e_dyn_cycle_pj, "e_clk_pj": r.e_clk_pj,
            "p_leak_uw": r.p_leak_uw, "neighbors": b.plan.get("neighbor_mode", "quiet"), "corner": corner, **r.extra}
    if d_an is not None and corner == "TT":
        # model error only where the analytical model applies (TT); at other corners the TT design is just verified
        info.update(analytical_delay_ps=d_an.delay_ps, analytical_e_total_pj=d_an.e_total_pj,
                    delay_err_rel=d_an.delay_ps / r.delay_ps - 1.0, energy_err_rel=d_an.e_total_pj / d.e_total_pj - 1.0)
    return replace(d, spice=info), tc


def _analytical_rx_clock(t: TechSpec, d: LinkDesign) -> float:
    """The receiver's own clock energy inside an analytical LinkDesign (the part SPICE re-measures)."""
    return t.circuit("strongarm")["e_clk_pj"] * (d.vdd / t.vdd_nom) ** 2 if d.receiver == "strongarm" else 0.0


# --------------------------------------------------------------------------------------
# Legacy entry points (same names and arguments as before, plus `tech=`)
# --------------------------------------------------------------------------------------

def measure_fo4(vdd: float = 1.0, corner: CornerKind = "TT", tech: Any = None) -> Dict[str, float]:
    """FO4 delay, DUT switching energy, unit-inverter input charge and leakage of the card."""
    b = fo4_bench(tech, vdd, corner)
    m = run_bench(b)
    tp_hl, tp_lh = m["tp_hl"] * 1e12, m["tp_lh"] * 1e12
    i_leak = 0.5 * (abs(m["i_dut_lo"]) + abs(m["i_dut_hi"]))
    return {"tp_hl_ps": tp_hl, "tp_lh_ps": tp_lh, "fo4_ps": 0.5 * (tp_hl + tp_lh),
            "e_4x_cycle_pj": vdd * abs(m["q_dut"]) * 1e12 - vdd * i_leak * b.plan["per_ps"],
            "c_in_1x_ff": abs(m["q_in_rise"]) * 1e15 / vdd / b.plan["fanout"],
            "i_leak_4x_na": i_leak * 1e9}


def simulate_2d_wire(length_um: float, vdd: float = 1.0, layer_name: str = "M6", neighbor_mode: NeighborMode = "quiet",
                     corner: CornerKind = "TT", tech: Any = None, t_clk_ps: Optional[float] = None) -> SpiceResult:
    t = load_tech(tech or "45nm_legacy")
    return simulate_bench(_legacy_fs_bench(t, wire_channel(t, layer_name, length_um, t.link_defaults["miller"], corner), vdd, corner,
                                           neighbor_mode, t_clk_ps))


def simulate_3d_bond(pitch_um: float, vdd: float = 1.0, neighbor_mode: NeighborMode = "quiet", bond_scale: float = 1.0,
                     corner: CornerKind = "TT", tech: Any = None, t_clk_ps: Optional[float] = None) -> SpiceResult:
    t = load_tech(tech or "45nm_legacy")
    kind = "microbump" if pitch_um >= t.hybrid_bond.pitch_max_um else "hybrid_bond"
    return simulate_bench(_legacy_fs_bench(t, bond_channel(t, kind, pitch_um, t.link_defaults["miller"], bond_scale, corner), vdd, corner,
                                           neighbor_mode, t_clk_ps))


def simulate_25d_interposer(length_um: float, vdd: float = 1.0, corner: CornerKind = "TT", tech: Any = None) -> SpiceResult:
    t = load_tech(tech or "45nm_legacy")
    return simulate_bench(_legacy_fs_bench(t, interposer_channel(t, length_um, t.link_defaults["miller"], corner), vdd, corner, "quiet", None, 6))


def _with_circuit(t: TechSpec, block: str, **vals: Any) -> TechSpec:
    if not vals:
        return t
    circuits = {k: dict(v) for k, v in t.circuits.items()}
    circuits[block].update(vals)
    return replace(t, circuits=circuits, name=f"{t.name}+{block}:{vals}")


def simulate_low_swing_sa(kind: str, param_um: float, vdd: float = 1.0, v_offset_mv: Optional[float] = None,
                          layer_name: str = "M6", corner: CornerKind = "TT", tech: Any = None) -> SpiceResult:
    """Low-swing + StrongARM bench; the TX is sized like silicon.links (meet the tech clock at minimum energy)."""
    t = load_tech(tech or "45nm_legacy")
    if v_offset_mv is not None:
        t = _with_circuit(t, "strongarm", v_offset_mv=float(v_offset_mv))
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    return simulate_bench(legacy_strongarm_bench(t, ch, vdd, corner))


def simulate_hiraki95(kind: str, param_um: float, vdd: float = 1.0, n_cs_stages: Optional[int] = None,
                      layer_name: str = "M6", corner: CornerKind = "TT", tech: Any = None) -> SpiceResult:
    t = load_tech(tech or "45nm_legacy")
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    est = spice_only_estimate_ps(t, ch, vdd) * _corner_slowdown(t, corner, vdd)
    return simulate_bench(hiraki95_bench(t, ch, vdd, corner, None, n_cs_stages, est))


def simulate_zhang98(kind: str, param_um: float, vdd: float = 1.0, v_swing: Optional[float] = None,
                     layer_name: str = "M6", corner: CornerKind = "TT", tech: Any = None) -> SpiceResult:
    t = load_tech(tech or "45nm_legacy")
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    est = spice_only_estimate_ps(t, ch, vdd) * _corner_slowdown(t, corner, vdd)
    return simulate_bench(zhang98_bench(t, ch, vdd, corner, None, v_swing, est))


def _corner_slowdown(t: TechSpec, corner: str, vdd: float) -> float:
    from silicon.links import _device_r_scale

    return _device_r_scale(t, corner, vdd)


def simulate_domino_coupling(kind: str, param_um: float, vdd: float = 1.0, keeper_ratio: float = 0.15,
                             coupling_aggressors_opp: bool = True, layer_name: str = "M8", corner: CornerKind = "TT",
                             tech: Any = None, inject_dyn_coupling_ff: Optional[float] = None) -> Dict[str, float]:
    """Droop of a Domino receiver's dynamic node with the victim held low and the neighbour switching.
    `inject_dyn_coupling_ff` (default off) re-adds the legacy bench's injected capacitor as a what-if."""
    t = load_tech(tech or "45nm_legacy")
    ch = legacy_channel(t, kind, param_um, layer_name, corner)
    b = domino_bench(t, ch, vdd, keeper_ratio, coupling_aggressors_opp, corner, None, inject_dyn_coupling_ff)
    m = run_bench(b)
    return {"v_rx_glitch_max": m["v_rx_glitch_max"], "v_dyn_min": m["v_dyn_min"],
            "droop_frac": (vdd - m["v_dyn_min"]) / vdd, "v_out_glitch_max": m["v_out_glitch_max"],
            "false_eval": m["v_out_glitch_max"] > 0.5 * vdd,
            "e_cycle_hold0_pj": vdd * abs(m["q_dom"]) * 1e12}


# --------------------------------------------------------------------------------------
# PVT sweep: functional pass/fail and timing against the clock are reported separately
# --------------------------------------------------------------------------------------

def _summarize_failure(exc: Exception) -> str:
    msg = str(exc)
    return msg.splitlines()[0].strip() if msg else exc.__class__.__name__


def sweep_pvt_corners(kind: str = "3d_bond", param_um: float = 4.0, vdds: Sequence[float] = (1.0, 0.75, 0.65),
                      corners: Sequence[CornerKind] = ("FF_0C", "TT", "SS_85C"), layer_name: str = "M6",
                      sa_v_offset_mv: float = 35.0, tech: Any = None) -> Dict[str, Any]:
    """`passed` = the circuit produced a correct, measurable output (functional). `meets_clock` = its
    measured delay fits the tech clock (delay + t_cq + setup + skew <= T_clk)."""
    t = load_tech(tech or "45nm_legacy")
    topologies = ("full_swing", "low_swing_sa", "zhang98_pd", "hiraki95_cs")
    points: List[Dict[str, Any]] = []
    grid: Dict[str, Dict[float, Dict[str, Dict[str, Any]]]] = {tp: {float(v): {} for v in vdds} for tp in topologies}
    for topo in topologies:
        for vdd in vdds:
            vf = float(vdd)
            for corner in corners:
                entry: Dict[str, Any] = {"topology": topo, "kind": kind, "param_um": float(param_um), "vdd": vf,
                                         "corner": corner}
                try:
                    if topo == "full_swing":
                        res = (simulate_3d_bond(param_um, vf, "quiet", corner=corner, tech=t) if kind == "3d_bond"
                               else simulate_2d_wire(param_um, vf, layer_name, "quiet", corner, tech=t))
                    elif topo == "low_swing_sa":
                        res = simulate_low_swing_sa(kind, param_um, vf, sa_v_offset_mv, layer_name, corner, t)
                    elif topo == "zhang98_pd":
                        res = simulate_zhang98(kind, param_um, vf, None, layer_name, corner, t)
                    else:
                        res = simulate_hiraki95(kind, param_um, vf, None, layer_name, corner, t)
                    if not (math.isfinite(res.delay_ps) and res.delay_ps > 0 and res.e_dyn_cycle_pj > 0):
                        raise MeasureFailed(f"non-physical measurement delay={res.delay_ps}, e={res.e_dyn_cycle_pj}")
                    entry.update(passed=True, delay_ps=res.delay_ps, e_cycle_010_pj=res.e_cycle_010_pj,
                                 e_random_bit_pj=res.e_random_bit_pj,
                                 meets_clock=link_rate_gbps(t, res.delay_ps, vf) >= t.timing.clock_ghz, reason=None)
                except (MeasureFailed, RuntimeError) as exc:
                    if isinstance(exc, NgspiceNotFound):
                        raise
                    entry.update(passed=False, delay_ps=None, e_cycle_010_pj=None, e_random_bit_pj=None,
                                 meets_clock=False, reason=_summarize_failure(exc))
                points.append(entry)
                grid[topo][vf][corner] = entry
    summary = {}
    for topo in topologies:
        tp = [p for p in points if p["topology"] == topo]
        ok = [p for p in tp if p["passed"]]
        summary[topo] = {
            "n_passed": len(ok), "n_total": len(tp), "n_meets_clock": sum(p["meets_clock"] for p in tp),
            "worst_delay_ps": max((p["delay_ps"] for p in ok), default=None),
            "worst_e_random_bit_pj": max((p["e_random_bit_pj"] for p in ok), default=None),
            "failed_points": [(p["vdd"], p["corner"], p["reason"]) for p in tp if not p["passed"]],
        }
    return {"kind": kind, "param_um": float(param_um), "layer_name": layer_name, "sa_v_offset_mv": sa_v_offset_mv,
            "vdds": [float(v) for v in vdds], "corners": list(corners), "topologies": list(topologies),
            "f_clk_ghz": t.timing.clock_ghz, "points": points, "grid": grid,
            "failures": [p for p in points if not p["passed"]], "summary": summary}


# --------------------------------------------------------------------------------------
# Sequential capture
# --------------------------------------------------------------------------------------

def simulate_seq_capture(topo: SeqCaptureTopo, vdd: float = 1.0, lane_sharing: int = 1, load_ff: float = 2.0,
                         corner: CornerKind = "TT", tech: Any = None, f_clk_ghz: Optional[float] = None) -> Dict[str, Any]:
    """Clock-to-Q and energy of a capture cell at the tech clock. Leakage is measured on a rail
    whose clock is held, and removed from the clock and data energies (no double counting)."""
    t = load_tech(tech or "45nm_legacy")
    T = 1000.0 / f_clk_ghz if f_clk_ghz else t.timing.t_clk_ps
    b = seq_capture_bench(t, topo, vdd, lane_sharing, load_ff, corner, T)
    n = b.plan["n_lanes"]
    W = b.plan["window_ps"]
    base = {"topo": topo, "vdd": float(vdd), "corner": corner, "lane_sharing": n, "load_ff": float(load_ff),
            "f_clk_ghz": 1000.0 / T}
    try:
        m = run_bench(b)
    except (MeasureFailed, RuntimeError) as exc:
        if isinstance(exc, NgspiceNotFound):
            raise
        return {**base, "passed": False, "t_cq_ps": None, "e_random_bit_pj": None, "reason": _summarize_failure(exc)}
    p_leak_w = vdd * abs(m.get("i_leak", 0.0))     # tspc_ff: leakage stays inside the per-cycle energies
    e_leak_w = p_leak_w * W * 1e-12 * 1e12               # pJ over the 2-cycle window
    e_act = vdd * abs(m["q_act2"]) * 1e12 - e_leak_w
    e_id0 = (vdd * abs(m["q_id02"]) * 1e12 - e_leak_w) / 2.0
    e_id1 = (vdd * abs(m["q_id12"]) * 1e12 - e_leak_w) / 2.0
    if topo == "tspc_ff":
        e_clk = 0.5 * (e_id0 + e_id1)
        e_data = e_act - (e_id0 + e_id1)
    else:
        e_clk = e_id0
        e_data = e_act - 2.0 * e_id0
    e_pin = vdd * max(m["q_pin_a"], m["q_pin_b"]) * 1e12        # clock-pin charge, paid by the clock tree each cycle
    e_clk, e_data = (e_clk + e_pin) / n, e_data / n
    e_leak_cycle = p_leak_w * T * 1e-12 * 1e12 / n
    rail_ok = m["q_hi"] >= 0.85 * vdd and m["q_lo"] <= 0.15 * vdd and m["t_cq"] > 0
    return {**base, "passed": bool(rail_ok), "t_cq_ps": m["t_cq"] * 1e12, "q_hi_v": m["q_hi"], "q_lo_v": m["q_lo"],
            "t_setup_ps": m["t_d_mb"] * 1e12 if "t_d_mb" in m else None,
            "e_idle_clk_pj": e_clk, "e_clk_pin_pj": e_pin / n, "e_data_only_010_pj": e_data, "e_cycle_010_pj": e_data + 2 * e_clk,
            "e_leak_per_cycle_pj": e_leak_cycle, "p_leak_uw": p_leak_w * 1e6 / n,
            "e_random_bit_pj": 0.25 * e_data + e_clk + e_leak_cycle,
            "reason": None if rail_ok else f"capture failed: q_hi={m['q_hi']:.3f} V, q_lo={m['q_lo']:.3f} V"}


# --------------------------------------------------------------------------------------
# Receiver comparison with SPICE points (the analytical sweep lives in silicon/analytical.py)
# --------------------------------------------------------------------------------------

def sweep_receiver_crossover_spice(lengths_um: Sequence[float] = (200.0, 500.0, 1000.0, 2000.0, 5000.0),
                                   vdd: float = 1.0, layer_name: str = "M6", pitch_3d_um: float = 4.0,
                                   tech: Any = None) -> Dict[str, Any]:
    """ngspice random-bit energy and delay of the four receivers on 2D wires and one 3D bond."""
    t = load_tech(tech or "45nm_legacy")

    def row(kind: str, p: float) -> Dict[str, Dict[str, float]]:
        runs = {
            "full_swing": (simulate_2d_wire(p, vdd, layer_name, tech=t) if kind == "2d_wire"
                           else simulate_3d_bond(p, vdd, tech=t)),
            "low_swing_sa": simulate_low_swing_sa(kind, p, vdd, layer_name=layer_name, tech=t),
            "hiraki95_cs": simulate_hiraki95(kind, p, vdd, layer_name=layer_name, tech=t),
            "zhang98_pd": simulate_zhang98(kind, p, vdd, layer_name=layer_name, tech=t),
        }
        return {k: {"delay_ps": r.delay_ps, "e_random_bit_pj": r.e_random_bit_pj, "e_cycle_010_pj": r.e_cycle_010_pj}
                for k, r in runs.items()}

    return {"vdd": vdd, "layer_name": layer_name, "spice_2d": {float(L): row("2d_wire", float(L)) for L in lengths_um},
            "spice_3d": row("3d_bond", pitch_3d_um)}

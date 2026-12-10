"""Single-lane analytical models over the electrical primitives in silicon.links.

The transition probability ``alpha_01`` counts rising edges per bit. The
toggle probability passed to the electrical model is twice that value.
Full-swing drivers use delay-optimal sizing by default. The lane rate is the
channel limit, with 4:1 SerDes bounded by the serializer clock. Hiraki and
Zhang receiver approximations are available through these entry points.
Use transistor simulation for receiver characterization outside their scope.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Literal, Optional, Sequence

from silicon.links import LinkDesign, design_link, resolve_params
from silicon.tech import TechSpec, load_tech

from silicon.spice_gen import SeqCaptureTopo  # noqa: E402  (single definition)

SignalingMode = Literal["full_swing", "low_swing_sa", "serdes_4to1", "hiraki95_cs", "zhang98_pd"]

_SIGNALING = ("full_swing", "low_swing_sa", "serdes_4to1", "hiraki95_cs", "zhang98_pd")


@dataclass(frozen=True)
class LinkPoint:
    """Electrical properties of one bit-lane (legacy result type)."""

    topology: str            # "2d_metal", "3d_hybrid_bond", "3d_microbump", "25d_interposer"
    signaling: str
    length_or_pitch_um: float
    vdd_link: float
    delay_ps: float
    max_rate_gbps: float
    e_wire_or_bond_pj: float
    e_drv_rx_pj: float       # driver + repeaters + receiver + clock
    e_leak_pj: float         # leakage over one bit period at min(rate, tech clock)
    n_repeaters: int
    repeater_size_x: float
    io_area_um2: float       # I/O cell per bond site (3D) / repeater area (2D)
    wires_per_bit: int = 1

    @property
    def e_total_pj(self) -> float:
        return self.e_wire_or_bond_pj + self.e_drv_rx_pj + self.e_leak_pj


def _spec(tech: Any) -> TechSpec:
    return load_tech(tech if tech is not None else "45nm_legacy")


def r_eff_at_vdd(tech: Any, vdd: float) -> float:
    """Effective unit-inverter resistance at vdd (alpha-power law fitted to the card)."""
    return _spec(tech).r_unit_at(vdd)


def leakage_scale_at_vdd(tech: Any, vdd: float) -> float:
    return _spec(tech).leak_scale(vdd)


def _point(t: TechSpec, kind: str, params: Dict[str, Any], alpha_01: float, topology: str, signaling: str,
           param_um: float) -> LinkPoint:
    p = resolve_params(t, kind, {**params, "activity": 0.5})
    p["activity"] = 2.0 * alpha_01          # legacy alpha_01 = 1.0 means a full 0->1->0 cycle per bit
    if signaling in ("hiraki95_cs", "zhang98_pd"):
        return _legacy_fit_point(t, kind, p, alpha_01, topology, signaling, param_um)
    d: LinkDesign = design_link(t, kind, p)
    rate = d.lane_rate_gbps if kind == "serdes" else d.link_rate_gbps
    return LinkPoint(topology, signaling, param_um, d.vdd, d.delay_ps, rate, d.e_wire_pj,
                     d.e_driver_pj + d.e_receiver_pj + d.e_clock_pj + d.e_ff_pj, d.e_leak_pj, d.n_repeaters,
                     d.repeater_size, d.cell_area_um2, d.wires_per_bit)


def _receiver(signaling: str) -> Dict[str, Any]:
    if signaling not in _SIGNALING:
        raise ValueError(f"unknown signaling {signaling!r}; choose from {_SIGNALING}")
    return {"low_swing_sa": {"receiver": "strongarm"}}.get(signaling, {"receiver": "full_swing"})


def eval_2d_wire_analytical(length_um: float, vdd: float = 1.0, layer_name: str = "M6",
                            signaling: SignalingMode = "full_swing", alpha_01: float = 0.25,
                            coupling_miller: float = 1.0, tech: Any = None, sizing: str = "delay_optimal",
                            max_delay_penalty: Optional[float] = None) -> LinkPoint:
    """Repeated (full swing) or unrepeated (receivers) on-chip wire of `length_um` on `layer_name`."""
    t = _spec(tech)
    if signaling == "serdes_4to1":
        raise ValueError("serdes_4to1 is a 3D bond scheme; it is not defined on a 2D wire")
    params: Dict[str, Any] = {"length_mm": length_um / 1000.0, "layer": layer_name, "vdd": vdd,
                              "miller": coupling_miller, **_receiver(signaling)}
    if signaling in ("full_swing", "low_swing_sa"):
        params["sizing"] = sizing
        if max_delay_penalty is not None:
            params["max_delay_penalty"] = max_delay_penalty
    return _point(t, "wire_2d", params, alpha_01, "2d_metal", signaling, length_um)


def eval_3d_bond_analytical(pitch_um: float, vdd: float = 1.0, signaling: SignalingMode = "full_swing",
                            alpha_01: float = 0.25, coupling_miller: float = 1.0, bond_scale: float = 1.0,
                            tech: Any = None, sizing: str = "delay_optimal") -> LinkPoint:
    """Hybrid bond below the tech's hybrid-bond max pitch, microbump at or above it."""
    t = _spec(tech)
    micro = pitch_um >= t.hybrid_bond.pitch_max_um
    topology = "3d_microbump" if micro else "3d_hybrid_bond"
    base = {"pitch_um": pitch_um, "vdd": vdd, "miller": coupling_miller, "bond_scale": bond_scale}
    if signaling == "serdes_4to1":
        return _point(t, "serdes", {**base, "mux_ratio": 4, "medium": "microbump" if micro else "hybrid_bond",
                                    "sizing": sizing}, alpha_01, topology, signaling, pitch_um)
    params = {**base, **_receiver(signaling)}
    if signaling in ("full_swing", "low_swing_sa"):
        params["sizing"] = sizing
    return _point(t, "microbump_3d" if micro else "hybrid_bond_3d", params, alpha_01, topology, signaling, pitch_um)


def eval_25d_interposer_analytical(length_um: float, vdd: float = 1.0, alpha_01: float = 0.25,
                                   coupling_miller: float = 1.0, tech: Any = None,
                                   sizing: str = "delay_optimal") -> LinkPoint:
    """TX chain -> microbump -> passive RDL (unrepeated) -> microbump -> RX."""
    t = _spec(tech)
    return _point(t, "interposer_25d", {"length_mm": length_um / 1000.0, "vdd": vdd, "miller": coupling_miller,
                                        "receiver": "full_swing", "sizing": sizing},
                  alpha_01, "25d_interposer", "full_swing", length_um)


# --------------------------------------------------------------------------------------
# LEGACY curve fits for the switched-cap and dual-rail receivers (see module docstring)
# --------------------------------------------------------------------------------------

def _legacy_fit_point(t: TechSpec, kind: str, p: Dict[str, Any], alpha_01: float, topology: str, signaling: str,
                      param_um: float) -> LinkPoint:
    from silicon.links import link_channel, link_rate_gbps

    ch = link_channel(t, kind, p)
    vdd = float(p["vdd"])
    if signaling == "hiraki95_cs":
        delay, e_w, e_dr = _legacy_hiraki95_fit(t, ch.c_total_ff, ch.r_total_ohm, vdd, alpha_01)
        area, wires = 30.0, 1
    else:
        delay, e_w, e_dr = _legacy_zhang98_fit(t, ch.c_total_ff, ch.r_total_ohm, vdd, alpha_01)
        area, wires = 12.0, 2
    rate = link_rate_gbps(t, delay, vdd)
    return LinkPoint(topology, signaling, param_um, vdd, delay, rate, e_w, e_dr, 0.0, 1, 0.0, area, wires)


def _legacy_hiraki95_fit(t: TechSpec, c_wire_ff: float, r_wire_ohm: float, vdd: float, alpha_01: float, n_cs: int = 3):
    """Approximate charge-sharing receiver model with an assumed cell area of 30 um²."""
    r_inv = t.r_unit_at(vdd)
    v_swing = vdd / (n_cs + 1.0)
    c_p_ff = max(12.0, 1.15 * c_wire_ff)
    sw_mult = max(1.0, min(10.0, (c_p_ff / 50.0) ** 0.55))
    r_drv_eff = 0.36 * (r_inv / (n_cs * sw_mult))
    r_scale = r_inv / t.units.r_unit_ohm
    tau_rc_ps = (r_drv_eff * c_wire_ff + 0.5 * r_wire_ohm * c_wire_ff * (r_scale ** 1.25)) * 1e-3
    delay_ps = 1.05 * tau_rc_ps + 60.0 * (r_scale ** 1.15)
    cs_factor = 0.57 * (n_cs / (n_cs + 1.0))
    e_wire_pj = alpha_01 * cs_factor * (c_wire_ff * 1e-3) * vdd * v_swing
    e_drv_rx_pj = alpha_01 * (0.0130 * vdd ** 2) + (0.0245 + 0.004 * (c_wire_ff * 1e-3)) * vdd ** 2
    return delay_ps, e_wire_pj, e_drv_rx_pj


def _legacy_zhang98_fit(t: TechSpec, c_wire_ff: float, r_wire_ohm: float, vdd: float, alpha_01: float):
    """Approximate pseudo-differential receiver model with an assumed cell area of 12 um²."""
    r_inv = t.r_unit_at(vdd)
    v_swing = 0.30 * vdd
    drv_w_um = max(0.8, min(6.0, 0.8 + c_wire_ff / 150.0))
    r_drv = r_inv * (0.18 / drv_w_um) * 0.92
    tau_wire_ps = 0.5 * r_wire_ohm * c_wire_ff * 1e-3
    dv_sub = max(0.0, 0.30 - v_swing)
    t_rx_ps = 24.0 * math.exp(min(6.0, 318.0 * dv_sub * dv_sub))
    ramp_factor = min(1.5, max(0.0, (t_rx_ps / 24.0) ** 0.55 - 1.0))
    delay_ps = 1.10 * (r_drv * c_wire_ff * 1e-3 + tau_wire_ps) + t_rx_ps + 0.55 * tau_wire_ps * ramp_factor
    e_wire_pj = alpha_01 * 2.0 * (c_wire_ff * 1e-3) * vdd * v_swing
    e_rx_cyc_pj = (0.0165 + 0.000105 * tau_wire_ps) * vdd ** 2 + 0.035 * (vdd ** 1.5) * (t_rx_ps * 1e-3)
    return delay_ps, e_wire_pj, alpha_01 * e_rx_cyc_pj


# --------------------------------------------------------------------------------------
# Receiver comparison sweep
# --------------------------------------------------------------------------------------

def _find_crossover_um(xs: Sequence[float], ys_a: Sequence[float], ys_b: Sequence[float]) -> Optional[float]:
    """First x where ys_b crosses below ys_a (linear interpolation)."""
    for idx in range(len(xs) - 1):
        d0 = ys_a[idx] - ys_b[idx]
        d1 = ys_a[idx + 1] - ys_b[idx + 1]
        if d0 <= 0.0 and d1 >= 0.0 and (d1 - d0) > 1e-12:
            return xs[idx] + (-d0 / (d1 - d0)) * (xs[idx + 1] - xs[idx])
    return None


def sweep_receiver_crossover(
    lengths_um: Sequence[float] = (50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0,
                                   750.0, 1000.0, 1250.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0),
    vdd: float = 1.0, layer_name: str = "M6", alpha_01: float = 0.25, pitch_3d_um: float = 4.0, tech: Any = None,
    sizing: str = "delay_optimal",
) -> Dict[str, Any]:
    """Energy of the four receivers along 2D wire length and at one 3D pitch, with crossover lengths.
    hiraki95_cs / zhang98_pd use the LEGACY fits (see module docstring)."""
    modes = ("full_swing", "low_swing_sa", "hiraki95_cs", "zhang98_pd")
    xs = [float(x) for x in lengths_um]
    curves: Dict[str, list] = {m: [] for m in modes}
    e: Dict[str, list] = {m: [] for m in modes}
    for L in xs:
        for m in modes:
            pt = eval_2d_wire_analytical(L, vdd, layer_name, m, alpha_01, tech=tech, sizing=sizing)  # type: ignore[arg-type]
            curves[m].append({"length_um": L, "delay_ps": pt.delay_ps, "e_total_pj": pt.e_total_pj,
                              "e_wire_pj": pt.e_wire_or_bond_pj, "e_drv_rx_pj": pt.e_drv_rx_pj,
                              "max_rate_gbps": pt.max_rate_gbps})
            e[m].append(pt.e_total_pj)
    crossovers = {
        "repeated_fs_vs_low_swing_sa": _find_crossover_um(xs, e["full_swing"], e["low_swing_sa"]),
        "repeated_fs_vs_hiraki95_cs": _find_crossover_um(xs, e["full_swing"], e["hiraki95_cs"]),
        "repeated_fs_vs_zhang98_pd": _find_crossover_um(xs, e["full_swing"], e["zhang98_pd"]),
        "zhang98_pd_vs_hiraki95_cs": _find_crossover_um(xs, e["zhang98_pd"], e["hiraki95_cs"]),
        "zhang98_pd_vs_low_swing_sa": _find_crossover_um(xs, e["zhang98_pd"], e["low_swing_sa"]),
    }
    pts_3d = {m: eval_3d_bond_analytical(pitch_3d_um, vdd, m, alpha_01, tech=tech) for m in modes}  # type: ignore[arg-type]
    return {
        "vdd": vdd, "layer_name": layer_name, "alpha_01": alpha_01, "lengths_um": xs, "sizing": sizing,
        "curves_2d": curves, "crossovers_um": crossovers,
        "summary_3d": {"pitch_um": pitch_3d_um, "winner": min(modes, key=lambda m: pts_3d[m].e_total_pj),
                       "modes": {m: {"delay_ps": pts_3d[m].delay_ps, "e_total_pj": pts_3d[m].e_total_pj,
                                     "io_area_um2": pts_3d[m].io_area_um2, "max_rate_gbps": pts_3d[m].max_rate_gbps}
                                 for m in modes}},
    }


# --------------------------------------------------------------------------------------
# Sequential capture
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SeqCapturePoint:
    topo: str
    vdd: float
    lane_sharing: int
    load_ff: float
    alpha_01: float
    f_clk_ghz: float
    t_cq_ps: float
    e_idle_clk_pj: float
    e_data_only_010_pj: float
    e_cycle_010_pj: float
    e_random_bit_pj: float     # clock + data, leakage NOT included (it is e_leak_pj)
    e_leak_pj: float
    io_area_um2: float

    @property
    def e_total_per_bit_pj(self) -> float:
        return self.e_random_bit_pj + self.e_leak_pj


# Leakage-free capacitances measured with silicon.spice_runner.simulate_seq_capture on the LEGACY 45 nm card
# (TT, 1.0 V, 1.8 GHz, 2 fF load; clock energy includes the clock-pin charge; leakage measured on a clock-held copy
# and removed; leakage in units of the card's unit-inverter leakage). pulsed_latch constants are a + b/n fits to the
# n = 1 and n = 8 benches. tg_ff instead uses the tech's calibrated boundary flop. This is a look-up table for one
# card, not a model: use simulate_seq_capture for any other tech. tspc_ff leakage is inside its clock energy.
_SEQ_LEGACY_45NM = {
    "tspc_ff": {"t_cq_ps": 20.8, "c_clk_a_ff": 4.91, "c_clk_b_ff": 0.0, "c_data_ff": 3.50, "leak_a": 0.0, "leak_b": 0.0,
                "t_cq_per_lane_ps": 0.0, "area_cell": "tspc_io"},
    "pulsed_latch": {"t_cq_ps": 52.3, "c_clk_a_ff": 2.033, "c_clk_b_ff": 14.362, "c_data_ff": 5.6, "leak_a": 3.567,
                     "leak_b": 8.663, "t_cq_per_lane_ps": 1.5, "area_cell": "pulsed_latch_4x"},
    "saff_rx": {"t_cq_ps": 55.2, "c_clk_a_ff": 28.887, "c_clk_b_ff": 0.0, "c_data_ff": 8.69, "leak_a": 10.15, "leak_b": 0.0,
                "t_cq_per_lane_ps": 0.0, "area_cell": "strongarm_sa"},
}


def eval_seq_capture_analytical(topo: SeqCaptureTopo, vdd: float = 1.0, lane_sharing: int = 1, load_ff: float = 2.0,
                                alpha_01: float = 0.25, f_clk_ghz: Optional[float] = None, tech: Any = None
                                ) -> SeqCapturePoint:
    """C*V^2 capture-cell model with leakage counted once, over the real clock period."""
    t = _spec(tech)
    f = f_clk_ghz or t.timing.clock_ghz
    t_cycle_ps = 1000.0 / f
    n = max(1, int(lane_sharing)) if topo == "pulsed_latch" else 1
    r_scale = t.r_unit_at(vdd) / t.units.r_unit_ohm
    if topo == "tg_ff":
        ff = t.circuit("boundary_ff")
        t_cq = t.timing.t_cq_fo4 * t.units.fo4_ps * r_scale
        c_clk, c_data, leak_units, area = ff["c_clk_ff"], ff["c_data_ff"], ff["leak_units"], ff["area_um2"]
    elif topo in _SEQ_LEGACY_45NM:
        if t.name != "45nm_legacy":
            raise ValueError(f"{topo} has measured constants only for the legacy 45nm card; use "
                             "silicon.spice_runner.simulate_seq_capture for tech {t.name!r}")
        from silicon.tech_45nm import estimate_45nm_io_layout_area

        s = _SEQ_LEGACY_45NM[topo]
        t_cq = (s["t_cq_ps"] + s["t_cq_per_lane_ps"] * n) * r_scale
        c_clk = s["c_clk_a_ff"] + s["c_clk_b_ff"] / n
        c_data = s["c_data_ff"]
        leak_units = s["leak_a"] + s["leak_b"] / n
        est = estimate_45nm_io_layout_area(s["area_cell"])  # type: ignore[arg-type]
        area = est.cell_area_um2 / (4.0 if topo == "pulsed_latch" else 1.0)
    else:
        raise ValueError(f"unsupported sequential capture topology {topo!r}")
    e_clk = c_clk * 1e-3 * vdd ** 2
    e_data = (c_data + load_ff) * 1e-3 * vdd ** 2
    e_leak = t.leak_power_uw(leak_units, vdd) * t_cycle_ps * 1e-6
    return SeqCapturePoint(topo, vdd, n, load_ff, alpha_01, f, t_cq, e_clk, e_data, e_data + e_clk,
                           alpha_01 * e_data + e_clk, e_leak, area)


def eval_synchronous_3d_link_analytical(pitch_um: float = 4.0, vdd: float = 1.0, seq_topo: SeqCaptureTopo = "tg_ff",
                                        lane_sharing: int = 1, n_capture_stages: int = 1, alpha_01: float = 0.25,
                                        f_clk_ghz: Optional[float] = None, tech: Any = None) -> Dict[str, Any]:
    """Bare 3D bond link vs the synchronous link (bond + TX driver + capture cell(s)).
    For saff_rx the sense-amp flop replaces the link's receiver, but the TX driver is still paid.
    Area at the bond site is the link's I/O cell plus the capture cell."""
    t = _spec(tech)
    signaling: SignalingMode = "low_swing_sa" if seq_topo == "saff_rx" else "full_swing"
    link = eval_3d_bond_analytical(pitch_um, vdd, signaling, alpha_01, tech=t)
    seq = eval_seq_capture_analytical(seq_topo, vdd, lane_sharing, alpha_01=alpha_01, f_clk_ghz=f_clk_ghz, tech=t)
    e_seq = max(1, int(n_capture_stages)) * seq.e_total_per_bit_pj
    if seq_topo == "saff_rx":
        p = resolve_params(t, "hybrid_bond_3d", {"pitch_um": pitch_um, "vdd": vdd, "receiver": "strongarm",
                                                 "sizing": "delay_optimal"})
        p["activity"] = 2.0 * alpha_01
        d = design_link(t, "hybrid_bond_3d", p)
        e_link = d.e_wire_pj + d.e_driver_pj          # the SAFF replaces the StrongARM (and its clock)
    else:
        e_link = link.e_total_pj
    return {
        "pitch_um": pitch_um, "vdd": vdd, "seq_topo": seq_topo, "lane_sharing": seq.lane_sharing,
        "e_bond_cap_only_pj": link.e_wire_or_bond_pj, "e_comb_link_pj": link.e_total_pj, "e_seq_capture_pj": e_seq,
        "e_sync_total_pj": e_link + e_seq, "seq_fraction_of_sync": e_seq / max(e_link + e_seq, 1e-12),
        "seq_to_comb_link_ratio": e_seq / max(link.e_total_pj, 1e-12),
        "t_comb_plus_cq_ps": link.delay_ps + seq.t_cq_ps, "io_area_um2": link.io_area_um2 + seq.io_area_um2,
    }

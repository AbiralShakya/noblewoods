"""SerDes transceiver: equalized sampling receiver, clocking (forwarded clock or CDR) and clock generation.

Opt-in for ``silicon.links`` kind ``serdes`` through ``transceiver: {...}``; without it a SerDes link is exactly the
shift-register serializer over one bond that ``silicon.links`` has always modelled. Derivation: docs/INTERCONNECT.md
(section "SerDes"). Every quantity below is either measured on the tech's own card by ``silicon.calibrate``
(unit inverter R and C, flop clock energy and timing, StrongARM strobe energy), derived here, or a declared design
input with its default stated in ``TRANSCEIVER_DEFAULTS``.

What changes with a transceiver
-------------------------------
* Bits in flight. The plain SerDes is a synchronous single-bit-in-flight lane: the bit period must exceed the whole
  driver + channel delay. A transceiver samples the line with a recovered or forwarded clock, so several bits may
  be on the channel at once; the rate is set by inter-symbol interference (ISI), not latency.
* ISI. The driver (Thevenin resistance R_unit / k), the channel's RC network and the sampler's input capacitance are
  a linear RC network. Its step response is solved exactly (modal decomposition); the pulse response of one bit
  sampled every UI gives the cursors h_k, and the worst-case vertical eye is peak-distortion analysis
  (Casper, Haycock and Mooney, VLSI Circuits 2002): eye = h_0 - sum_{k != 0} |h_k|, taken as its minimum over the
  sampling window +/- the clock's peak jitter at the target BER.
* Equalization. A 2-tap transmit FIR (de-emphasis, post-cursor weight c) built by splitting the driver into a main
  (1 - c) and a post (c) segment: h'_k = (1 - c) h_k - c h_{k-1}. When the two segments disagree they short Vdd to
  ground through their series conductance c (1 - c) k / R_unit; that static current is charged. A 1-tap
  loop-unrolled DFE (two samplers at +/- h_1, the previous decision selects one) removes h_1.
* Clocking. ``forwarded``: one clock lane per ``lanes_per_clock`` data lanes, toggling every UI (a half-rate clock,
  both edges used), plus its distribution wire across those lanes on the receiving die. ``cdr``: a bang-bang
  (Alexander 1975) CDR per lane (an edge sampler, the phase-detector logic and a phase interpolator) and a receive
  PLL; the forwarded clock lane is not needed.
* Clock generation. A ring-VCO PLL on each die that needs one (TX always; RX for ``cdr``), shared by
  ``lanes_per_clock`` lanes. Its power is the larger of the ring's switching power at the line rate and the
  power the jitter budget needs at the thermal-noise bound of a ring oscillator (figure of merit ``pll_fom_db``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from silicon.tech import ELMORE, TechSpec

K_BOLTZMANN = 1.380649e-23          # J/K (SI exact, 2019 redefinition)

# Declared design inputs of the transceiver (each is a design choice, not a measured constant; the study reports the
# sensitivity of the result to every one of them).
TRANSCEIVER_DEFAULTS: Dict[str, Any] = {
    "clocking": "forwarded",        # forwarded (UCIe-style clock lane) | cdr (embedded clock, bang-bang CDR)
    "lanes_per_clock": 16,          # data lanes per forwarded clock lane, or per PLL with cdr
    "ber": 1e-12,                   # target bit-error ratio (sets Q for the jitter window)
    "rj_rms_ui": 0.01,              # random jitter of the sampling clock, rms, in UI (the PLL is sized to it)
    "ffe_post": 0.0,                # transmit de-emphasis weight c in [0, 0.5); "auto" picks the eye-optimal c
    "dfe_taps": 0,                  # 0 or 1 (loop-unrolled)
    "pll_fom_db": -165.2,           # ring-oscillator phase-noise figure of merit (dB); the default is the
                                    # thermal-noise bound 10 log10(7.33 k T / 1 mW) at 300 K (see pll_power_w)
    "loop_bw_over_ref": 0.1,        # PLL bandwidth / reference frequency (narrow-band, continuous-time loop)
    "pi_steps_per_ui": 64,          # CDR phase-interpolator resolution (bang-bang dither = 1 step each way)
    "eye_min_mv": None,             # sampler requirement; None = 2 x the tech's StrongARM worst-case offset
}
CLOCKINGS = ("forwarded", "cdr")
FFE_GRID = tuple(i / 40.0 for i in range(0, 20))       # c = 0 ... 0.475 in steps of 0.025 ("auto")
SECTIONS_PER_RC = 16                                   # pi sections per distributed RC element (numerical)
T_KELVIN = 300.0                                       # temperature of the jitter bound (the FOM default's)


def q_of_ber(ber: float) -> float:
    """Q with 1/2 erfc(Q / sqrt 2) = BER (Gaussian tail), by bisection."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid / math.sqrt(2.0)) > ber:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def resolve_transceiver(tech: TechSpec, t: Any) -> Dict[str, Any]:
    if not isinstance(t, dict):
        raise ValueError("transceiver: expected a mapping of transceiver settings")
    unknown = set(t) - set(TRANSCEIVER_DEFAULTS)
    if unknown:
        raise ValueError(f"transceiver: unknown settings {sorted(unknown)}; allowed {sorted(TRANSCEIVER_DEFAULTS)}")
    p = {**TRANSCEIVER_DEFAULTS, **t}
    if p["clocking"] not in CLOCKINGS:
        raise ValueError(f"transceiver.clocking: choose from {CLOCKINGS}")
    if int(p["lanes_per_clock"]) != p["lanes_per_clock"] or p["lanes_per_clock"] < 1:
        raise ValueError("transceiver.lanes_per_clock: a positive integer")
    if not 0.0 < float(p["ber"]) < 0.5:
        raise ValueError("transceiver.ber: in (0, 0.5)")
    if not 0.0 <= float(p["rj_rms_ui"]) < 0.1:
        raise ValueError("transceiver.rj_rms_ui: in [0, 0.1)")
    if p["ffe_post"] != "auto" and not 0.0 <= float(p["ffe_post"]) < 0.5:
        raise ValueError("transceiver.ffe_post: 'auto' or a weight in [0, 0.5)")
    if p["dfe_taps"] not in (0, 1):
        raise ValueError("transceiver.dfe_taps: 0 or 1")
    if not 0.0 < float(p["loop_bw_over_ref"]) <= 0.1:
        raise ValueError("transceiver.loop_bw_over_ref: in (0, 0.1] (a narrow-band loop: the continuous-time "
                         "approximation of Gardner, IEEE Trans. Commun. 28(11), 1980)")
    if int(p["pi_steps_per_ui"]) < 4:
        raise ValueError("transceiver.pi_steps_per_ui: at least 4")
    if p["eye_min_mv"] is None:
        p["eye_min_mv"] = 2.0 * float(tech.circuit("strongarm")["v_offset_mv"])
    return p


# ------------------------------------------------------------------------------------------------------------
# Linear channel: driver resistance -> channel elements -> sampler input capacitance
# ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RCNetwork:
    """Grounded RC network: node 0 is driven through r_drv from the source; c_ff per node; series resistors."""
    r_drv_ohm: float
    c_ff: Tuple[float, ...]
    r_series: Tuple[Tuple[int, int, float], ...]      # (node a, node b, ohm)
    far: int                                          # sampler node


def rc_network(ch: Any, r_drv_ohm: float, c_drv_ff: float, c_load_ff: float,
               sections: int = SECTIONS_PER_RC) -> RCNetwork:
    """The channel (silicon.links.Channel; coupling capacitance at its Miller factor) as a nodal RC network."""
    c = [c_drv_ff]
    rs: List[Tuple[int, int, float]] = []
    node = 0
    m = ch.miller
    for e in ch.elems:
        if e[0] == "C":
            c[node] += e[1] + m * e[2]
        elif e[0] == "R":
            c.append(0.0)
            rs.append((node, node + 1, e[1]))
            node += 1
        elif e[0] == "RC":
            r, cc = e[1] / sections, (e[2] + m * e[3]) / sections
            for _ in range(sections):
                c[node] += 0.5 * cc
                c.append(0.5 * cc)
                rs.append((node, node + 1, r))
                node += 1
        else:
            raise ValueError(f"bad channel element {e!r}")
    c[node] += c_load_ff
    c = [max(x, 1e-6) for x in c]                    # a node with no capacitance gets a numerical 1 aF
    return RCNetwork(r_drv_ohm, tuple(c), tuple(rs), node)


def step_response(net: RCNetwork, t_ps: np.ndarray) -> np.ndarray:
    """Far-node voltage (fraction of the source step) at times t_ps: exact solution of C dv/dt = -G v + g u."""
    n = len(net.c_ff)
    G = np.zeros((n, n))
    G[0, 0] += 1.0 / net.r_drv_ohm
    for a, b, r in net.r_series:
        g = 1.0 / max(r, 1e-6)
        G[a, a] += g
        G[b, b] += g
        G[a, b] -= g
        G[b, a] -= g
    c = np.array(net.c_ff) * 1e-15
    s = 1.0 / np.sqrt(c)
    M = G * s[:, None] * s[None, :]                 # C^-1/2 G C^-1/2, symmetric positive definite
    lam, Q = np.linalg.eigh(M)
    # v(t) = 1 - C^-1/2 Q exp(-lam t) Q^T C^1/2 1   (every node settles at the source level; v(0) = 0)
    w = Q.T @ np.sqrt(c)
    row = s[net.far] * Q[net.far, :]
    t = np.asarray(t_ps, dtype=float)[:, None] * 1e-12
    return 1.0 - (np.exp(-t * lam[None, :]) * (row * w)[None, :]).sum(axis=1)


def elmore_far_ps(net: RCNetwork) -> float:
    """Elmore delay (first moment) to the far node, ps: sum over series resistors of R x downstream C (a ladder)."""
    c = np.array(net.c_ff)
    tau = net.r_drv_ohm * c.sum()
    for a, b, r in net.r_series:
        tau += r * c[b:].sum()
    return tau * 1e-3


def pulse_response(net: RCNetwork, ui_ps: float, dt_ps: float, t_end_ps: float, ffe: float = 0.0) -> np.ndarray:
    """One bit (0 -> 1 -> 0 of width ui) at the far node, fraction of Vdd, on the grid t = 0, dt, ..., t_end. With
    de-emphasis weight c the driver sends (1 - c) b_n - c b_(n-1) (around the DC level c), so the pulse becomes
    (1 - c) p(t) - c p(t - ui)."""
    t = np.arange(0.0, t_end_ps + dt_ps, dt_ps)
    s = step_response(net, t)
    n_ui = int(round(ui_ps / dt_ps))

    def delayed(x: np.ndarray, n: int) -> np.ndarray:
        return np.concatenate((np.zeros(n), x[:-n])) if n else x

    p = s - delayed(s, n_ui)
    if ffe:
        p = (1.0 - ffe) * p - ffe * delayed(p, n_ui)
    return p


def eye_by_phase(p: np.ndarray, n_ui: int, dfe_taps: int = 0) -> np.ndarray:
    """Peak-distortion eye (fraction of Vdd) for every main-cursor sampling instant t_m = i dt on p's grid:
    eye(t_m) = p(t_m) - sum_(j != 0) |p(t_m + j ui)| over the samples inside the grid (an ideal DFE tap cancels
    j = 1). Instants whose main cursor is in the first UI also see no pre-cursor from earlier bits (they sit at t > 0)."""
    n = len(p)
    a = np.abs(p)
    eyes = p.copy()
    for j in range(1, (n - 1) // n_ui + 1):
        m = j * n_ui
        later = np.concatenate((a[m:], np.zeros(m)))       # |p(t_m + j ui)|, zero past the grid (settled)
        earlier = np.concatenate((np.zeros(m), a[:-m]))    # |p(t_m - j ui)|, zero before the bit (causal)
        eyes -= earlier + (later if not (dfe_taps and j == 1) else 0.0)
    return eyes


def best_eye(net: RCNetwork, ui_ps: float, jitter_pk_ui: float, ffe: float = 0.0, dfe_taps: int = 0,
             n_phase: int = 40) -> Tuple[float, float]:
    """(eye, t_m in UI after the bit's start): the main-cursor instant maximizing the eye's minimum over
    +/- jitter_pk_ui around it."""
    dt = ui_ps / n_phase
    t_end = 12.0 * elmore_far_ps(net) + 4.0 * ui_ps
    p = pulse_response(net, ui_ps, dt, t_end, ffe)
    eyes = eye_by_phase(p, n_phase, dfe_taps)
    w = int(math.ceil(jitter_pk_ui * n_phase))
    if w:
        padded = np.concatenate((np.full(w, -np.inf), eyes, np.full(w, -np.inf)))
        eyes = np.min(np.stack([padded[j:j + len(eyes)] for j in range(2 * w + 1)]), axis=0)
    i = int(np.argmax(eyes))
    return float(eyes[i]), float(i / n_phase)


def cursors(net: RCNetwork, ui_ps: float, t_main_ui: float, ffe: float = 0.0, n: int = 12) -> List[float]:
    """h_-1 ... h_(n-2): the pulse sampled every UI around the main cursor at t_main (UI after the bit's start)."""
    t = (t_main_ui + np.arange(-1, n - 1)) * ui_ps
    tt = np.maximum(t, 0.0)
    s1 = step_response(net, tt)
    s0 = step_response(net, np.maximum(tt - ui_ps, 0.0))
    s0[tt - ui_ps <= 0] = 0.0
    s1[t <= 0] = 0.0
    h = s1 - s0
    if ffe:
        h = (1.0 - ffe) * h - ffe * np.concatenate(([0.0], h[:-1]))
    return [float(x) for x in h]


# ------------------------------------------------------------------------------------------------------------
# Clock generation: ring-VCO PLL
# ------------------------------------------------------------------------------------------------------------

def ring_stage_delay_ps(tech: TechSpec, vdd: float) -> float:
    """50 % delay of an inverter driving one equal inverter: ln2 x R/s x (gamma s C + s C) (size-independent).
    At the tech's own calibration this is FO4 (1 + gamma) / (4 + gamma), i.e. the FO1 delay."""
    u = tech.units
    return ELMORE * tech.r_unit_at(vdd) * u.c_in_ff * (1.0 + u.gamma) * 1e-3


def ring_oscillator(tech: TechSpec, vdd: float, f_ghz: float, size: float = 1.0) -> Dict[str, float]:
    """Single-ended ring of N (odd, >= 3) inverters of `size`: f_osc = 1 / (2 N t_d); every stage's node charges
    and discharges once per period, so P = N (1 + gamma) size C_in Vdd^2 f. N is the largest odd count whose free-running
    frequency still reaches f (the ring is then slowed to f by its control; the switched capacitance per period is
    unchanged)."""
    td = ring_stage_delay_ps(tech, vdd)
    n_max = int(1000.0 / (2.0 * td * f_ghz))
    if n_max < 3:
        raise ValueError(f"a 3-stage ring at {vdd} V runs at {1000.0 / (6.0 * td):.3g} GHz < {f_ghz:.3g} GHz")
    n = n_max if n_max % 2 else n_max - 1
    u = tech.units
    e_period = n * (1.0 + u.gamma) * size * u.c_in_ff * 1e-15 * vdd ** 2
    return {"stages": n, "stage_delay_ps": td, "f_free_ghz": 1000.0 / (2.0 * n * td),
            "e_period_j": e_period, "p_w": e_period * f_ghz * 1e9}


def pll_power_w(tech: TechSpec, vdd: float, f_ghz: float, f_ref_ghz: float, sigma_ps: float, fom_db: float,
                loop_bw_over_ref: float) -> Dict[str, float]:
    """Power of a ring-VCO PLL at f with rms jitter sigma.

    Jitter bound. A free-running oscillator with phase noise L(df) = A / df^2 inside a loop of bandwidth f_L (first-order
    high-pass on the VCO noise) has S_phi(f) = 2 A / (f^2 + f_L^2), so sigma_phi^2 = int_0^inf S_phi df = pi A / f_L and
    sigma_t = sigma_phi / (2 pi f0). With the figure of merit FOM = L(df) - 20 log(f0/df) + 10 log(P / 1 mW),
    A = F f0^2 (1 mW / P), F = 10^(FOM/10), so P = F x 1 mW / (4 pi f_L sigma_t^2), independent of f0. The bound
    FOM = 10 log(7.33 k T / 1 mW) = -165.2 dB at 300 K is the ring-oscillator thermal-noise limit (docs/INTERCONNECT.md).
    The VCO's power is the larger of that and the ring's switching power; the divide-by-M chain (toggle flops at
    f, f/2, ...) adds sum_i c_clk V^2 f / 2^i < 2 c_clk V^2 f."""
    f_l = loop_bw_over_ref * f_ref_ghz * 1e9
    F = 10.0 ** (fom_db / 10.0)
    p_jit = F * 1e-3 / (4.0 * math.pi * f_l * (sigma_ps * 1e-12) ** 2) if sigma_ps > 0 else math.inf
    ring = ring_oscillator(tech, vdd, f_ghz)
    size = max(1.0, p_jit / ring["p_w"])
    p_vco = ring["p_w"] * size
    ff = tech.circuit("boundary_ff")
    p_div = 2.0 * ff["c_clk_ff"] * 1e-15 * vdd ** 2 * f_ghz * 1e9
    return {"p_w": p_vco + p_div, "p_vco_w": p_vco, "p_div_w": p_div, "p_jitter_bound_w": p_jit,
            "p_switch_min_w": ring["p_w"], "ring_size": size, "stages": ring["stages"],
            "jitter_limited": p_jit > ring["p_w"], "loop_bw_hz": f_l}


def fom_bound_db(temp_k: float = T_KELVIN) -> float:
    """10 log10(7.33 k T / 1 mW): the ring-oscillator figure-of-merit bound."""
    return 10.0 * math.log10(7.33 * K_BOLTZMANN * temp_k / 1e-3)


# ------------------------------------------------------------------------------------------------------------
# The transceiver link design
# ------------------------------------------------------------------------------------------------------------

SIZE_POINTS = 28                     # driver sizes searched (geometric grid; optimizer setting)
RATE_BISECTIONS = 30                 # bisection steps on the lane rate when the target rate has no open eye


def sampler_input_ff(tech: TechSpec) -> float:
    """StrongARM input-pair gate on the line (the same expression as silicon.links.strongarm_point)."""
    u, ui = tech.units, tech.unit_inv
    return tech.circuit("strongarm")["devices"]["w_in_um"] * u.c_in_ff / (ui.wn_um + ui.wp_um)


def _far_crossing_ps(net: RCNetwork, frac: float = 0.5) -> float:
    lo, hi = 0.0, max(1.0, 20.0 * elmore_far_ps(net))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if step_response(net, np.array([mid]))[0] < frac:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clock_wire_toggle_pj(tech: TechSpec, vdd: float, length_um: float) -> float:
    """Energy of one transition of a clock spine of `length_um` on the semi-global layer: the minimum-energy repeated
    wire that still meets the tech's max-transition rule (silicon.links wire_2d sized at a clock it always meets)."""
    from silicon.links import design_link, resolve_params

    if length_um <= 0.0:
        return 0.0
    p = resolve_params(tech, "wire_2d", {"length_mm": length_um * 1e-3, "vdd": vdd, "clock_ghz": 0.05})
    return design_link(tech, "wire_2d", p).e_toggle_pj


def design_transceiver(tech: TechSpec, kind: str, p: Dict[str, Any], ch: Any, esd: Any, lane_pitch_um: float,
                       lane_area_um2: float) -> Dict[str, Any]:
    """Size and characterize a SerDes lane with an equalized StrongARM sampling receiver (see the module docstring).
    Returns the fields silicon.links.LinkDesign needs plus a `transceiver` breakdown."""
    from silicon.links import (_boundary_ff, area_from_width, inverter_width_um, strongarm_rx_width_um, taper,
                               _geom)

    tr = p["transceiver"]
    vdd, a = float(p["vdd"]), float(p["activity"])
    u, ff = tech.units, tech.circuit("boundary_ff")
    sa = tech.circuit("strongarm")
    mux = int(p["mux_ratio"])
    f_clk = float(p["clock_ghz"])
    margin = float(p["clock_margin_ps"])
    R = tech.r_unit_at(vdd)
    fo4 = tech.fo4_at(vdd)
    c_sa = sampler_input_ff(tech)
    eye_min = float(tr["eye_min_mv"]) * 1e-3 / vdd                  # fraction of Vdd
    q = q_of_ber(float(tr["ber"]))
    cdr = tr["clocking"] == "cdr"
    dj_pk = (1.0 / tr["pi_steps_per_ui"]) if cdr else 0.0           # bang-bang dither: one PI step each way
    jit_pk = q * float(tr["rj_rms_ui"]) + dj_pk                     # one-sided window, UI
    dfe = int(tr["dfe_taps"])

    # Rate limits of the digital parts: shift-register flop to flop, and the StrongARM resolving into the first
    # deserializer flop (both measured on the tech's own cells).
    t_ser = (tech.timing.t_cq_fo4 + tech.timing.t_setup_fo4) * fo4 + margin
    t_res = sa["t_resolve_ps"] * R / u.r_unit_ohm
    t_sa = t_res + tech.timing.t_setup_fo4 * fo4 + margin
    limits = {"line_clock": mux * f_clk, "serializer": 1000.0 / t_ser, "sampler": 1000.0 / t_sa}

    def net_for(k: float) -> RCNetwork:
        return rc_network(ch, R / k, u.gamma * k * u.c_in_ff, c_sa)

    ffe_grid = FFE_GRID if tr["ffe_post"] == "auto" else (float(tr["ffe_post"]),)

    def opening(k: float, rate: float) -> Tuple[float, float, float]:
        """(eye, ffe weight, phase) at this size and rate: the smallest grid weight that opens the eye, else the
        weight with the largest eye."""
        ui = 1000.0 / rate
        net = net_for(k)
        best = (-1e9, 0.0, 0.0)
        for c in ffe_grid:
            e, ph = best_eye(net, ui, jit_pk, c, dfe)
            if e >= eye_min:
                return e, c, ph
            if e > best[0]:
                best = (e, c, ph)
        return best

    k_hi = max(4.0, 4.0 * (ch.c_total_ff + c_sa) / u.c_in_ff)
    ks = _geom(1.0, k_hi, SIZE_POINTS)
    target = min(limits.values())

    def e_toggle_drv(k: float) -> float:
        tp = taper(k, u.gamma)
        return 0.5 * (1.0 + u.short_circuit_frac) * ((1.0 + u.gamma) * sum(tp) + k) * u.c_in_ff * 1e-3 * vdd ** 2

    def e_line(k: float) -> float:
        return 0.5 * (ch.c_total_ff + u.gamma * k * u.c_in_ff + c_sa) * 1e-3 * vdd ** 2

    def e_ffe_fight(k: float, c: float, rate: float) -> float:
        # main and post segments disagree when b_n = b_(n-1) (probability 1 - a): Vdd^2 c (1 - c) k / R for one UI
        return vdd ** 2 * c * (1.0 - c) * (k / R) * (1000.0 / rate) * 1e-12 * 1e12   # pJ

    ffe_flop = _boundary_ff(tech, vdd, a, 1)                       # the post tap's one-UI delay flop

    def lane_energy(k: float, c: float, rate: float) -> float:
        """What the size and FIR weight change: driver, line, segment fight and (with c > 0) the post-tap flop."""
        e = a * (e_toggle_drv(k) + e_line(k)) + (1.0 - a) * e_ffe_fight(k, c, rate)
        return e + (ffe_flop[0] + ffe_flop[1] if c else 0.0)

    def feasible_at(rate: float):
        pts = []
        for k in ks:
            e, c, ph = opening(k, rate)
            if e >= eye_min:
                pts.append((lane_energy(k, c, rate), k, c, ph, e))
        return min(pts) if pts else None

    rate = target
    sol = feasible_at(rate)
    rate_limit = "eye" if sol is None else min(limits, key=limits.get)
    if sol is None:
        lo, hi = 0.0, target
        for _ in range(RATE_BISECTIONS):
            mid = 0.5 * (lo + hi)
            if mid <= 0.0:
                break
            if feasible_at(mid) is not None:
                lo = mid
            else:
                hi = mid
        if lo <= 0.0:
            raise ValueError("transceiver: no driver size opens the eye at any rate on this channel")
        rate = lo
        sol = feasible_at(rate)
    _, k, c_ffe, phase, eye = sol
    ui = 1000.0 / rate
    net = net_for(k)
    h = cursors(net, ui, phase, c_ffe)
    tp = taper(k, u.gamma)

    # ---------------- energies (pJ per bit; fixed = per UI regardless of data, toggle = per data toggle) ----------
    e_sa = sa["e_clk_pj"] * (vdd / tech.vdd_nom) ** 2
    n_samplers = 1 + dfe + (1 if cdr else 0)
    fixed: Dict[str, float] = {}
    toggle: Dict[str, float] = {}
    toggle["driver"] = e_toggle_drv(k)
    toggle["line"] = e_line(k)
    fight = e_ffe_fight(k, c_ffe, rate)
    if c_ffe:
        fixed["ffe_fight"] = fight                      # (1 - a) fight = fight - a fight: linear in a
        toggle["ffe_fight"] = -fight
        f_clk_e, f_dat, _, _ = _boundary_ff(tech, vdd, 1.0, 1)
        fixed["ffe_flop"] = f_clk_e
        toggle["ffe_flop"] = f_dat
    fixed["samplers"] = n_samplers * e_sa
    if dfe:
        # the 2:1 selection mux: a unit transmission gate pair switching with the data
        toggle["dfe_mux"] = 0.5 * 2.0 * (1.0 + u.gamma) * u.c_in_ff * 1e-3 * vdd ** 2
    ser_clk, _, _, ser_area = _boundary_ff(tech, vdd, 1.0, 2 * mux)
    par_clk, _, _, _ = _boundary_ff(tech, vdd, 1.0, 2)
    fixed["ser_des_flops"] = ser_clk + par_clk
    toggle["ser_des_flops"] = _boundary_ff(tech, vdd, 1.0, 2 * mux)[1] + _boundary_ff(tech, vdd, 1.0, 2)[1]

    n_l = int(tr["lanes_per_clock"])
    span_um = n_l * lane_pitch_um                       # clock spine across the lanes one clock serves
    e_spine = clock_wire_toggle_pj(tech, vdd, span_um)
    f_line = rate                                       # full-rate line clock, GHz
    sigma_ps = float(tr["rj_rms_ui"]) * ui
    pll = pll_power_w(tech, vdd, f_line, f_clk, sigma_ps, float(tr["pll_fom_db"]), float(tr["loop_bw_over_ref"]))
    e_pll = pll["p_w"] / (n_l * rate * 1e9) * 1e12      # pJ per bit
    fixed["tx_pll"] = e_pll
    fixed["tx_clock_spine"] = 2.0 * e_spine / n_l       # full-rate clock: two transitions per UI
    if cdr:
        fixed["rx_pll"] = e_pll
        fixed["rx_clock_spine"] = 2.0 * e_spine / n_l
        s_pi = float(sa["devices"]["clk_buf_mult"])
        c_pi = (2.0 * s_pi * (1.0 + u.gamma) + n_samplers * s_pi) * u.c_in_ff
        fixed["phase_interpolator"] = c_pi * 1e-3 * vdd ** 2
        toggle["bang_bang_pd"] = 0.5 * 2.0 * 2.0 * (1.0 + u.gamma) * u.c_in_ff * 1e-3 * vdd ** 2
        fixed["cdr_loop_filter"] = 8.0 * ff["c_clk_ff"] * 1e-3 * vdd ** 2 / mux
    else:
        # one forwarded half-rate clock lane per n_l data lanes: one transition per UI, then its RX spine
        fixed["fwd_clock_lane"] = (toggle["driver"] + toggle["line"]) / n_l
        fixed["rx_clock_spine"] = e_spine / n_l

    e_fixed = sum(fixed.values())
    e_toggle = sum(toggle.values())

    # ---------------- latency, leakage, area ----------------
    t_taper = 0.0
    sizes = [1.0] + list(tp) + [k]
    for i in range(1, len(sizes)):
        t_taper += ELMORE * (R / sizes[i - 1]) * (u.gamma * sizes[i - 1] + sizes[i]) * u.c_in_ff * 1e-3
    t_line = _far_crossing_ps(net)
    delay = t_taper + t_line + t_res
    leak_units = (sum(tp) + k + 2 * (2 * mux) * ff["leak_units"] + n_samplers * 2.0
                  + pll["stages"] * pll["ring_size"] * (2 if cdr else 1) / n_l)
    p_leak = tech.leak_power_uw(leak_units, vdd)
    tx_area = area_from_width(tech, inverter_width_um(tech, sum(tp) + k)) + (ff["area_um2"] if c_ffe else 0.0)
    rx_area = n_samplers * area_from_width(tech, strongarm_rx_width_um(tech))
    if cdr:
        rx_area += area_from_width(tech, inverter_width_um(tech, 2.0 * float(sa["devices"]["clk_buf_mult"])))
    cell = max(tx_area, rx_area) + 2 * mux * ser_area
    esd_area = esd.footprint_um2 if esd else 0.0
    cell += esd_area
    return {
        "rate": rate, "delay": delay, "k": k, "taper": tuple(tp), "fixed": fixed, "toggle": toggle,
        "e_fixed": e_fixed, "e_toggle": e_toggle, "p_leak_uw": p_leak, "cell_area": cell, "esd_area": esd_area,
        "lane_area": max(lane_area_um2, cell), "transceiver": {
            "settings": {k_: tr[k_] for k_ in TRANSCEIVER_DEFAULTS}, "rate_limits_gbps": limits,
            "rate_limited_by": rate_limit, "eye_v": eye * vdd, "eye_min_v": eye_min * vdd, "ffe_post": c_ffe,
            "dfe_taps": dfe, "main_cursor_ui": phase, "jitter_window_ui": jit_pk, "q": q,
            "cursors_h-1..": h, "elmore_ps": elmore_far_ps(net), "t_line_ps": t_line,
            "t_taper_ps": t_taper, "t_resolve_ps": t_res, "driver_size": k, "pll": pll,
            "clock_spine_um": span_um, "energy_fixed_pj": fixed, "energy_toggle_pj": toggle},
    }


def transceiver_link_fields(tech: TechSpec, kind: str, p: Dict[str, Any], ch: Any, esd: Any, lane_pitch: float,
                            m_d: float, m_e: float) -> Dict[str, Any]:
    """silicon.links.LinkDesign fields of a SerDes lane with the transceiver. The lane area is one pad site (a bond, or
    one microbump of the interposer's bump field) or the I/O cell, whichever is larger."""
    vdd, a = float(p["vdd"]), float(p["activity"])
    r = design_transceiver(tech, kind, p, ch, esd, lane_pitch, p["pitch_um"] ** 2)
    e_coup = 0.5 * ch.c_coup_ff * 1e-3 * vdd * vdd
    e_toggle = r["e_toggle"]
    tr = r["transceiver"]
    notes = [f"{p['mux_ratio']}:1 SerDes with transceiver ({tr['settings']['clocking']} clocking); lane rate "
             f"{r['rate']:.3g} Gb/s limited by {tr['rate_limited_by']}"]
    if m_d != m_e:
        e_toggle += (m_e - m_d) * e_coup
        notes.append(f"driver sized and eye at Miller factor {m_d:g}; coupling energy at {m_e:g}")
    tg = r["toggle"]
    flops = sum(tg[k] for k in ("ser_des_flops", "ffe_flop") if k in tg)
    rx = sum(tg[k] for k in ("dfe_mux", "bang_bang_pd") if k in tg)
    t_bit = 1000.0 / r["rate"]
    out = dict(
        kind=kind, receiver="serdes", vdd=vdd, activity=a, delay_ps=r["delay"], link_rate_gbps=r["rate"],
        lane_rate_gbps=r["rate"], e_wire_pj=a * (e_toggle - tg["driver"] - flops - rx), e_driver_pj=a * tg["driver"],
        e_receiver_pj=a * rx, e_clock_pj=r["e_fixed"], e_ff_pj=a * flops,
        e_leak_pj=r["p_leak_uw"] * t_bit * 1e-6, p_leak_uw=r["p_leak_uw"], lane_area_um2=r["lane_area"],
        lane_pitch_um=(lane_pitch if p.get("medium") == "interposer" else math.sqrt(r["lane_area"])),
        wires_per_bit=1, e_toggle_pj=e_toggle, guard_frac=None, cell_area_um2=r["cell_area"], n_repeaters=1,
        repeater_size=r["k"], taper=r["taper"], channel=ch.describe, notes=tuple(notes), e_coupling_pj=e_coup,
        transceiver=tr,
    )
    if esd:
        out.update(c_esd_ff=esd.c_eff_ff, esd_area_um2=r["esd_area"], c_channel_ff=ch.c_gnd_ff + ch.c_coup_ff)
    return out

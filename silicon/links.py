"""Derive a link (`noblewoods.spec.LinkModel`) from technology physics.

``characterize_link(name, tech, kind, **params)`` is what a hardware YAML's
``links: {x: {derive: {kind: ..., ...}}}`` calls. It sizes the driver/repeaters for the
channel, computes delay, the rate the lane can run at, and the energy per bit including
driver, wire/bond, receiver (clocked receivers pay their clock every cycle), optional
boundary flops and leakage over the real bit period.

``calibrate="spice"`` re-fits the tech's analytical device model to its own card with ngspice
(silicon.calibrate, cached), re-sizes the link with the fitted model, simulates that exact
circuit, returns the SPICE-measured delay/energy, and reports the analytical-vs-SPICE error in
``source`` and in the detailed result. Missing ngspice raises; it never falls back.

This layer derives interconnect and packaging physics only. SRAM-array and MAC energies are NOT
derived here; they come from the hardware YAML (with their own sources).

Kinds and their parameters (defaults in brackets; every resolved value is recorded in ``derived_from``):

  wire_2d          length_mm, layer [tech roles.semi_global]
  interposer_25d   length_mm, bump_pitch_um [tech interposer]
  hybrid_bond_3d   pitch_um, bond_scale [tech link_defaults: 1 = as modelled]
  microbump_3d     pitch_um, bond_scale
  serdes           pitch_um, mux_ratio (M:1 shift-register serializer), medium ["hybrid_bond" | "microbump"]

Common: vdd [tech vdd_nom], receiver ["full_swing" | "strongarm" | "hiraki95_cs" | "zhang98_pd"],
activity [tech link_defaults: i.i.d. random bits toggle with probability 1/2], include_boundary_ff [False]
(a launch and a capture flop), clock_ghz [tech timing], clock_margin_ps [tech timing],
miller [tech link_defaults: quiet or uncorrelated neighbours], corner ["TT"], calibrate [None | "spice"],
sizing ["meet_clock": minimum energy that still runs at the clock, else minimum energy x delay |
"delay_optimal" | "energy_optimal" (needs max_delay_penalty)], lanes (passed through).

``hiraki95_cs`` and ``zhang98_pd`` have no validated analytical model (their legacy curve fits
live in silicon/analytical.py with their fit range and error); with this API they need
``calibrate="spice"``.

Energy accounting per bit at toggle probability ``a``:
  dynamic  a/2 * C_switched * V^2 * (1 + short-circuit fraction measured on the card) + slow-edge crowbar
           low-swing wires: a/2 * C * Vdd * Vswing (the swing rail is an LDO from Vdd)
  clocked  receiver / serializer / flop clock energy per bit slot, NOT scaled by a
  leakage  P_leak per lane (W), charged by the evaluator over the time the lane exists (busy or idle)
LinkModel carries the split (noblewoods.spec contract): ``energy_pj_per_bit = fixed_pj_per_bit +
activity * switching_pj_per_toggle`` (fixed = clocked energy, switching = dynamic energy per data toggle;
leakage is NOT in it) and ``leakage_w_per_lane``. LinkDesign.e_total_pj (the validation's figure) adds the
leakage over one bit period at the lane rate.

Timing closure (``meet_clock``, lane rate) uses the analytical delay times (1 + the tech's validated guard band
``timing.delay_guard``); SPICE-measured delays are used as they are. Corners other than TT need
``calibrate="spice"`` (sized at TT, simulated at the corner): the analytical model is TT only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from silicon.tech import ELMORE, Corner, TechSpec, load_tech

KINDS = ("wire_2d", "interposer_25d", "hybrid_bond_3d", "microbump_3d", "serdes")
RECEIVERS = ("full_swing", "strongarm", "hiraki95_cs", "zhang98_pd")
SPICE_ONLY_RECEIVERS = ("hiraki95_cs", "zhang98_pd")
SIZINGS = ("meet_clock", "delay_optimal", "energy_optimal")

# Sizing search (an optimizer setting, not a physical constant): geometric grid of driver sizes;
# the grid is widened automatically when the optimum lands on its upper edge.
SIZE_GRID_POINTS = 48

# What the SerDes model leaves out (declared on every SerDes LinkModel under `assumptions`).
SERDES_CLOCK_NOTE = ("SerDes clock generation is not modelled: the M x f_clk line clock (PLL/DLL or clock "
                     "multiplier), its distribution to the shift registers and any clock forwarding or CDR across the "
                     "bond are not in the energy, area or timing; only the 2M shift-register flops and the parallel "
                     "registers are. No published 45 nm design gives that cost for this serializer; add it from a "
                     "SPICE or measured PLL/DLL when one is chosen.")

# Channel element (shared by the analytical model and the SPICE ladder builder):
#   ("C", c_gnd_ff, c_coup_ff)          lumped node capacitance (coupling part goes to neighbours)
#   ("R", r_ohm)                        series resistance
#   ("RC", r_ohm, c_gnd_ff, c_coup_ff)  distributed line
Elem = Tuple[Any, ...]


# --------------------------------------------------------------------------------------
# Channels (the passive part). silicon/spice_gen.py builds its RC ladder from the same object.
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Channel:
    kind: str                       # "wire", "bond", "interposer"
    elems: Tuple[Elem, ...]
    miller: float                   # Miller factor on coupling capacitance (0 same, 1 quiet, 2 opposite)
    describe: str
    repeatable: bool = False        # repeaters may be inserted (on-die wires only)

    @property
    def c_gnd_ff(self) -> float:
        return sum(e[-2] for e in self.elems if e[0] in ("C", "RC"))

    @property
    def c_coup_ff(self) -> float:
        return sum(e[-1] for e in self.elems if e[0] in ("C", "RC"))

    @property
    def c_total_ff(self) -> float:
        return self.c_gnd_ff + self.miller * self.c_coup_ff

    @property
    def r_total_ohm(self) -> float:
        return sum(e[1] for e in self.elems if e[0] in ("R", "RC"))

    def scaled(self, f: float) -> "Channel":
        """A fraction f of the channel (one repeater segment)."""
        el = tuple((e[0], *(x * f for x in e[1:])) for e in self.elems)
        return Channel(self.kind, el, self.miller, self.describe, self.repeatable)


def _r_temp_scale(corner: Corner, tcr_per_k: float, tnom_c: float) -> float:
    return 1.0 + tcr_per_k * (corner.temp_c - tnom_c)


def wire_channel(tech: TechSpec, layer: str, length_um: float, miller: float, corner: str = "TT") -> Channel:
    lay = tech.layer(layer)
    cor = tech.corner(corner)
    rs = _r_temp_scale(cor, lay.tcr_per_k, tech.corner("TT").temp_c)
    cs = cor.wire_c_scale
    el = (("RC", lay.r_ohm_per_um * length_um * rs, lay.c_gnd_ff_per_um * length_um * cs,
           2.0 * lay.c_coup_each_ff_per_um * length_um * cs),)
    return Channel("wire", el, miller, f"{layer} {length_um:.0f} um", repeatable=True)


def bond_channel(tech: TechSpec, kind: str, pitch_um: float, miller: float, bond_scale: float,
                 corner: str = "TT") -> Channel:
    """Driver -> landing-metal stub -> bond -> far pad (with 4 axial + 4 diagonal neighbours)."""
    model = tech.bond_model(kind)
    b = model.parasitics(pitch_um, scale=bond_scale)
    lay = tech.layer(model.landing_layer)
    cor = tech.corner(corner)
    rs = _r_temp_scale(cor, lay.tcr_per_k, tech.corner("TT").temp_c)
    c_stub = lay.c_total_ff_per_um * b.stub_len_um * cor.wire_c_scale
    r_stub = lay.r_ohm_per_um * b.stub_len_um * rs
    c_coup = 4.0 * (b.c_coup_axial_ff + b.c_coup_diag_ff)
    el = (("C", 0.5 * c_stub, 0.0), ("R", r_stub), ("C", 0.5 * c_stub, 0.0), ("R", b.r_bond_ohm),
          ("C", b.c_self_ff, c_coup))
    return Channel("bond", el, miller,
                   f"{b.kind} p={pitch_um} um (+{b.stub_len_um:.1f} um {model.landing_layer} stub)")


def interposer_bump(tech: TechSpec, bump_pitch_um: Optional[float] = None) -> Tuple[float, float]:
    """(C to ground with quiet neighbours, R) of one microbump at each end of an interposer line: the
    interposer's own numbers if it gives them, else the tech's microbump model at the bump pitch."""
    ip = tech.interposer
    if ip.bump_c_ff is not None and ip.bump_r_ohm is not None:
        return ip.bump_c_ff, ip.bump_r_ohm
    b = tech.microbump.parasitics(bump_pitch_um or ip.bump_pitch_um)
    return b.c_total_quiet_ff, b.r_bond_ohm


def interposer_channel(tech: TechSpec, length_um: float, miller: float, corner: str = "TT",
                       bump_pitch_um: Optional[float] = None) -> Channel:
    ip = tech.interposer
    cor = tech.corner(corner)
    rs = _r_temp_scale(cor, ip.tcr_per_k, tech.corner("TT").temp_c)
    c = ip.c_ff_per_um * length_um * cor.wire_c_scale
    c_b, r_b = interposer_bump(tech, bump_pitch_um)
    el = (("C", c_b, 0.0), ("R", r_b),
          ("RC", ip.r_ohm_per_um * length_um * rs, c * (1.0 - ip.coupling_fraction), c * ip.coupling_fraction),
          ("R", r_b), ("C", c_b, 0.0))
    return Channel("interposer", el, miller, f"interposer RDL {length_um:.0f} um + 2 microbumps")


def elmore_ps(r_drv_ohm: float, ch: Channel, c_load_ff: float) -> float:
    """Elmore time constant (ps, NOT multiplied by ELMORE) from a driver through the channel into c_load."""
    c_down = c_load_ff
    tau = 0.0
    m = ch.miller
    for e in reversed(ch.elems):
        if e[0] == "C":
            c_down += e[1] + m * e[2]
        elif e[0] == "R":
            tau += e[1] * c_down
        elif e[0] == "RC":
            c = e[2] + m * e[3]
            tau += e[1] * (0.5 * c + c_down)
            c_down += c
        else:
            raise ValueError(f"bad channel element {e!r}")
    tau += r_drv_ohm * c_down
    return tau * 1e-3


# --------------------------------------------------------------------------------------
# Areas: from total transistor width with the tech's sourced area rule
# --------------------------------------------------------------------------------------

def area_from_width(tech: TechSpec, w_total_um: float) -> float:
    a = tech.circuit("area")
    return a["a_um2"] + a["b_um2_per_um"] * w_total_um


def inverter_width_um(tech: TechSpec, size: float) -> float:
    return size * (tech.unit_inv.wn_um + tech.unit_inv.wp_um)


# --------------------------------------------------------------------------------------
# Full-swing driver chain + repeaters
# --------------------------------------------------------------------------------------

def optimal_stage_effort(gamma: float) -> float:
    """Logical-effort optimum stage effort rho solving rho (ln rho - 1) = gamma (Sutherland, Sproull & Harris)."""
    rho = math.e + gamma          # Newton from a point right of the root
    for _ in range(50):
        f = rho * (math.log(rho) - 1.0) - gamma
        rho -= f / math.log(rho)
    return rho


def taper(k: float, gamma: float) -> List[float]:
    """Pre-driver sizes from a 1x source up to (excluding) a driver of size k at the optimal stage effort."""
    rho = optimal_stage_effort(gamma)
    m = max(0, int(round(math.log(max(k, 1.0)) / math.log(rho))) - 1)
    return [k ** (i / (m + 1.0)) for i in range(1, m + 1)]


@dataclass(frozen=True)
class FullSwingDesign:
    n_rep: int
    k: float
    taper: Tuple[float, ...]
    delay_ps: float
    c_dev_ff: float                 # gate + diffusion switched per 0->1 (drivers, repeaters, rx)
    c_wire_ff: float
    c_load_ff: float                # rx output load
    unit_sizes: float               # total inverter sizes (leakage, area)
    max_tau_ps: float               # largest node time constant (sets the slowest transition)
    stage_inputs: Tuple[Tuple[float, float], ...]   # (stage size, time constant of the node driving it)
    stage_outputs: Tuple[float, ...]                # time constant of each stage's own output node (near end)


def full_swing_design(tech: TechSpec, ch: Channel, vdd: float, n_rep: int, k: float, rx_mult: float,
                      rx_load_ff: float, r_scale: float = 1.0) -> FullSwingDesign:
    """Delay and switched capacitance of: 1x source -> taper -> n_rep x [size-k driver -> channel/n] -> rx.
    Delay runs from the source's input to the receiver output; energy counts every node the link owns,
    including the gate of the first stage (charged by the source)."""
    u = tech.units
    R = tech.r_unit_at(vdd) * r_scale
    c, g = u.c_in_ff, u.gamma
    tp = taper(k, g)
    sizes = tp + [k]
    # The 1x source driving the first stage is part of the link delay (else a "delay-optimal"
    # first stage would grow without bound).
    taus = [R * (g * c + sizes[0] * c) * 1e-3]
    for i in range(len(tp)):
        taus.append((R / sizes[i]) * (g * sizes[i] * c + sizes[i + 1] * c) * 1e-3)
    outs = list(taus[1:])                                # lumped stages: output node = the next stage's input
    seg = ch.scaled(1.0 / n_rep)
    for s in range(n_rep):
        c_next = k * c if s < n_rep - 1 else rx_mult * c
        taus.append(elmore_ps(R / k, seg, c_next) + (R / k) * g * k * c * 1e-3)
        # the driver's own (near-end) node sees the whole segment as a lumped load; the far end adds the wire's RC
        outs.append((R / k) * (g * k * c + seg.c_total_ff + c_next) * 1e-3)
    taus.append((R / rx_mult) * (g * rx_mult * c + rx_load_ff) * 1e-3)
    outs.append(taus[-1])
    delay = ELMORE * sum(taus)
    c_dev = (1.0 + g) * c * (sum(tp) + n_rep * k + rx_mult)
    stages = list(tp) + [k] * n_rep + [rx_mult]          # stage j is driven by node j (taus[j])
    return FullSwingDesign(n_rep, k, tuple(tp), delay, c_dev, ch.c_total_ff, rx_load_ff,
                           sum(tp) + n_rep * k + rx_mult, max(taus[1:]), tuple(zip(stages, taus)), tuple(outs))


def _geom(lo: float, hi: float, n: int) -> List[float]:
    if hi <= lo:
        return [lo]
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def _choose(designs: Sequence[Any], delay_of: Callable[[Any], float], energy_of: Callable[[Any], float],
            sizing: str, penalty: Optional[float], meets_clock: Callable[[float], bool]) -> Any:
    best = min(designs, key=delay_of)
    if sizing == "delay_optimal":
        return best
    if sizing == "energy_optimal":
        limit = delay_of(best) * (1.0 + penalty)
        return min((d for d in designs if delay_of(d) <= limit + 1e-9), key=energy_of)
    ok = [d for d in designs if meets_clock(delay_of(d))]
    if ok:
        return min(ok, key=energy_of)
    # The clock cannot be met at any size, so the lane rate is set by the delay: take the minimum
    # energy-delay product (parameter-free) rather than the fastest design, whose drivers grow without bound.
    return min(designs, key=lambda d: energy_of(d) * delay_of(d))


def max_tau_ps(tech: TechSpec) -> Optional[float]:
    """Largest node time constant allowed by the tech's max-transition rule (None = no rule).
    For a single-pole edge the low%-high% transition is tau * ln((1 - low) / (1 - high))."""
    sl = tech.circuits.get("slew") or {}
    if sl.get("max_transition_ps") is None:
        return None
    lo, hi = sl["low_fraction"], sl["high_fraction"]
    return sl["max_transition_ps"] / math.log((1.0 - lo) / (1.0 - hi))


def size_full_swing(tech: TechSpec, ch: Channel, vdd: float, sizing: str, max_delay_penalty: Optional[float],
                    rx_mult: float, rx_load_ff: float, energy_of, meets_clock, r_scale: float = 1.0) -> FullSwingDesign:
    """Search repeater count and size. Length-dependent because the driver is tapered up from a 1x source
    and the far end is a small receiver. Designs whose slowest edge breaks the tech's max-transition rule
    (standard-cell library limit) are excluded when any design meets it: slow edges also cost short-circuit
    energy that the analytical model does not capture."""
    u = tech.units
    R = tech.r_unit_at(vdd) * r_scale
    if ch.repeatable:
        r_w, c_w = ch.r_total_ohm, ch.c_total_ff
        k_b = math.sqrt(R * c_w / (r_w * u.c_in_ff)) if r_w > 0 else 1.0
        n_b = math.sqrt(r_w * c_w / (2.0 * R * u.c_in_ff * (1.0 + u.gamma)))
        n_grid = list(range(1, max(2, int(math.ceil(2.0 * n_b)) + 2)))
        k_hi = max(2.0, 2.0 * k_b)
    else:
        n_grid = [1]
        k_hi = max(2.0, 2.0 * ch.c_total_ff / u.c_in_ff)
    for _ in range(4):
        k_grid = _geom(1.0, k_hi, SIZE_GRID_POINTS)
        designs = [full_swing_design(tech, ch, vdd, n, k, rx_mult, rx_load_ff, r_scale) for n in n_grid for k in k_grid]
        tau_max = max_tau_ps(tech)
        if tau_max is not None and any(x.max_tau_ps <= tau_max for x in designs):
            designs = [x for x in designs if x.max_tau_ps <= tau_max]
        d = _choose(designs, lambda x: x.delay_ps, energy_of, sizing, max_delay_penalty, meets_clock)
        k_edge = d.k == k_grid[-1]
        n_edge = ch.repeatable and d.n_rep == n_grid[-1]
        if not (k_edge or n_edge):
            return d
        if k_edge:
            k_hi *= 2.0
        if n_edge:
            n_grid = list(range(1, 2 * n_grid[-1] + 1))
    return d


# --------------------------------------------------------------------------------------
# Result of an analytical characterization (richer than LinkModel)
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LinkDesign:
    kind: str
    receiver: str
    vdd: float
    activity: float
    delay_ps: float
    link_rate_gbps: float           # what the channel + circuits could run at
    lane_rate_gbps: float           # min(link, clock * mux)
    e_wire_pj: float
    e_driver_pj: float
    e_receiver_pj: float
    e_clock_pj: float               # clocked receiver / serializer, per bit, not activity-scaled
    e_ff_pj: float
    e_leak_pj: float
    p_leak_uw: float
    lane_area_um2: float
    lane_pitch_um: float
    wires_per_bit: int
    e_toggle_pj: float              # dynamic energy per data toggle (driver+channel+receiver+flop data); a x this =
                                    # e_wire + e_driver + e_receiver + e_ff
    guard_frac: Optional[float]     # analytical-delay guard band used for the lane rate (None: SPICE delay)
    cell_area_um2: float = 0.0      # I/O cell at one bond site (max(TX, RX) [+ flop]); wires: repeater area
    n_repeaters: int = 1
    repeater_size: float = 0.0
    taper: Tuple[float, ...] = ()
    channel: str = ""
    notes: Tuple[str, ...] = ()
    spice: Optional[Dict[str, Any]] = None

    @property
    def e_total_pj(self) -> float:
        return (self.e_wire_pj + self.e_driver_pj + self.e_receiver_pj + self.e_clock_pj
                + self.e_ff_pj + self.e_leak_pj)

    @property
    def e_per_bit_no_leak_pj(self) -> float:
        """fixed + activity x switching: the LinkModel.energy_pj_per_bit contract (leakage is charged per lane)."""
        return self.e_clock_pj + self.activity * self.e_toggle_pj

    def breakdown(self) -> Dict[str, Any]:
        out = {k: getattr(self, k) for k in (
            "delay_ps", "link_rate_gbps", "lane_rate_gbps", "e_wire_pj", "e_driver_pj", "e_receiver_pj",
            "e_clock_pj", "e_ff_pj", "e_leak_pj", "p_leak_uw", "e_toggle_pj", "guard_frac", "lane_area_um2",
            "lane_pitch_um", "cell_area_um2", "wires_per_bit", "n_repeaters", "repeater_size", "taper", "channel")}
        out["e_total_pj"] = self.e_total_pj
        return out


# --------------------------------------------------------------------------------------
# Rate model shared by every kind
# --------------------------------------------------------------------------------------

def link_rate_gbps(tech: TechSpec, delay_ps: float, vdd: float, clock_margin_ps: Optional[float] = None,
                   guard_frac: Optional[float] = None) -> float:
    """Synchronous single-bit-in-flight lane: T >= delay * (1 + guard) + t_cq + t_setup + margin (measured flop
    timing). `guard_frac` is the tech's validated guard band for an analytical delay (timing.delay_guard); a
    SPICE-measured delay is used as it is (guard None)."""
    t = tech.timing
    fo4 = tech.fo4_at(vdd)
    margin = t.clock_margin_ps if clock_margin_ps is None else clock_margin_ps
    d = delay_ps if guard_frac is None else delay_ps * (1.0 + guard_frac)
    return 1000.0 / (d + (t.t_cq_fo4 + t.t_setup_fo4) * fo4 + margin)


def _device_r_scale(tech: TechSpec, corner: str, vdd: float) -> float:
    """Analytical corner on drive strength: alpha-power law with |Vth| shift and mobility multiplier."""
    cor = tech.corner(corner)
    if cor.dvth_n_v == 0.0 and cor.mulu0_n == 1.0:
        return 1.0
    u = tech.units
    v_ov, v_ov_c = vdd - u.vth_n, vdd - u.vth_n - cor.dvth_n_v
    if v_ov_c <= 0.0:
        raise ValueError(f"corner {corner}: Vdd {vdd} V is below the shifted threshold; the alpha-power model does not apply")
    return (1.0 / cor.mulu0_n) * (v_ov / v_ov_c) ** u.alpha


# --------------------------------------------------------------------------------------
# Circuits on a channel
# --------------------------------------------------------------------------------------

def _boundary_ff(tech: TechSpec, vdd: float, activity: float, n_ff: int):
    """(e_clock_pj, e_data_pj, leak_units, area_um2 of one flop) for n_ff tg flops each clocked once per bit."""
    ff = tech.circuit("boundary_ff")
    e_clk = n_ff * ff["c_clk_ff"] * 1e-3 * vdd ** 2
    e_dat = n_ff * 0.5 * activity * ff["c_data_ff"] * 1e-3 * vdd ** 2
    return e_clk, e_dat, n_ff * ff["leak_units"], ff["area_um2"]


def stage_crowbar_fj(tech: TechSpec, d: "FullSwingDesign", vdd: float) -> List[float]:
    """Slow-edge short-circuit excess of every stage of a design (fJ per toggle), from each stage's input-edge and
    output-node time constants."""
    return [tech.crowbar_fj(s, t_in, vdd, t_out) for (s, t_in), t_out in zip(d.stage_inputs, d.stage_outputs)]


def crowbar_pj(tech: TechSpec, d: "FullSwingDesign", vdd: float) -> float:
    """Short-circuit excess of one data toggle through every stage."""
    return sum(stage_crowbar_fj(tech, d, vdd)) * 1e-3


def full_swing_toggle_energy(tech: TechSpec, d: "FullSwingDesign", vdd: float) -> Tuple[float, float, float]:
    """(driver, receiver, wire) energy in pJ per data toggle of a sized full-swing design at `vdd` (a toggle in either
    direction costs C V^2 / 2 from the supply on average): device capacitance x (1 + measured short-circuit
    fraction), the slow-edge crowbar excess of every stage (>= 0 per stage), the receiver's load, the channel."""
    u, fs = tech.units, tech.circuit("full_swing")
    sc = u.short_circuit_frac
    c_rx = (1.0 + u.gamma) * u.c_in_ff * fs["rx_mult"]
    per_stage = stage_crowbar_fj(tech, d, vdd)
    cb_rx, cb_all = per_stage[-1] * 1e-3, sum(per_stage) * 1e-3
    e_drv_t = 0.5 * (1.0 + sc) * (d.c_dev_ff - c_rx) * 1e-3 * vdd ** 2 + (cb_all - cb_rx)
    e_rx_t = 0.5 * ((1.0 + sc) * c_rx + d.c_load_ff) * 1e-3 * vdd ** 2 + cb_rx
    e_wire_t = 0.5 * d.c_wire_ff * 1e-3 * vdd ** 2
    return e_drv_t, e_rx_t, e_wire_t


def _full_swing(tech, ch, vdd, activity, sizing, penalty, r_scale, t_bit_of, meets_clock):
    fs = tech.circuit("full_swing")

    def e_dyn(d: FullSwingDesign) -> float:
        return activity * sum(full_swing_toggle_energy(tech, d, vdd))

    def e_tot(d: FullSwingDesign) -> float:
        return e_dyn(d) + tech.leak_power_uw(d.unit_sizes, vdd) * t_bit_of(d.delay_ps) * 1e-3 * 1e-3

    d = size_full_swing(tech, ch, vdd, sizing, penalty, fs["rx_mult"], fs["rx_load_ff"], e_tot, meets_clock, r_scale)
    tau_max = max_tau_ps(tech)
    slew_ok = tau_max is None or d.max_tau_ps <= tau_max
    e_drv_t, e_rx_t, e_wire_t = full_swing_toggle_energy(tech, d, vdd)
    tx_w = inverter_width_um(tech, sum(d.taper) + d.k)
    return dict(delay=d.delay_ps, e_wire=activity * e_wire_t, e_drv=activity * e_drv_t, e_rx=activity * e_rx_t,
                e_toggle=e_wire_t + e_drv_t + e_rx_t, e_clk=0.0, leak_units=d.unit_sizes,
                tx_area=area_from_width(tech, tx_w), rx_area=area_from_width(tech, inverter_width_um(tech, fs["rx_mult"])),
                n_rep=d.n_rep, k=d.k, taper=d.taper, wires=1, slew_ok=slew_ok,
                rep_area=d.n_rep * area_from_width(tech, inverter_width_um(tech, d.k)))


def strongarm_rx_width_um(tech: TechSpec) -> float:
    sa = tech.circuit("strongarm")
    d, n = sa["devices"], sa["device_counts"]
    return sum(n[k] * d[k] for k in n) + inverter_width_um(tech, d["clk_buf_mult"])


def strongarm_swing(tech: TechSpec, vdd: float) -> Tuple[float, float]:
    sa = tech.circuit("strongarm")
    v_sw = max(sa["v_swing_min_v"], sa["v_swing_frac"] * vdd)
    return v_sw, 0.5 * v_sw + sa["v_offset_mv"] * 1e-3


def strongarm_point(tech: TechSpec, ch: Channel, vdd: float, k: float, activity: float, r_scale: float = 1.0):
    """Low-swing NMOS push-pull driver of size k (unit-NMOS widths) from an LDO'd Vswing rail + StrongARM."""
    sa = tech.circuit("strongarm")
    u, ui = tech.units, tech.unit_inv
    R = tech.r_unit_at(vdd) * r_scale
    v_sw, v_ref = strongarm_swing(tech, vdd)
    s_g = max(1.0, k * (ui.wn_um / (ui.wn_um + ui.wp_um)) / optimal_stage_effort(u.gamma))   # gate driver at rho
    c_per_um = u.c_in_ff / (ui.wn_um + ui.wp_um)
    c_rx = sa["devices"]["w_in_um"] * c_per_um                     # PMOS input-pair gate on the line
    n_frac = ui.wn_um / (ui.wn_um + ui.wp_um)
    c_diff = 2.0 * k * n_frac * u.gamma * u.c_in_ff                # pull-up + pull-down drains on the line
    # Low-swing NMOS drive: an NMOS pulling a line up to Vswing << Vdd works in the linear region with a large
    # gate overdrive, so its effective resistance differs from the unit inverter's; r_drive_factor is fitted to the
    # tech's own StrongARM bench by silicon.calibrate (fit point and residual in the calibration report).
    r_drv = sa["r_drive_factor"] * R / k
    tau = elmore_ps(r_drv, ch, c_rx) + r_drv * c_diff * 1e-3
    x = v_ref / v_sw                                               # far end must cross v_ref (offset included)
    if x >= 1.0:
        raise ValueError(f"StrongARM reference {v_ref:.3f} V is not below the swing {v_sw:.3f} V")
    # 1x source -> gate driver (s_g) -> TX NMOS gate (k * n_frac unit gates), then the line to v_ref
    t_gate = ELMORE * (R * (u.gamma * u.c_in_ff + s_g * u.c_in_ff)
                       + (R / s_g) * (u.gamma * s_g * u.c_in_ff + k * n_frac * u.c_in_ff)) * 1e-3
    t_channel = t_gate + tau * math.log(1.0 / (1.0 - x))
    t_res = sa["t_resolve_ps"] * tech.r_unit_at(vdd) * r_scale / u.r_unit_ohm
    e_wire = 0.5 * activity * (ch.c_total_ff + c_rx + c_diff) * 1e-3 * vdd * v_sw
    e_drv = activity * (k * n_frac + u.gamma * s_g) * u.c_in_ff * 1e-3 * vdd ** 2   # one gate charged per toggle
    e_clk = sa["e_clk_pj"] * (vdd / tech.vdd_nom) ** 2
    return dict(delay=t_channel + t_res, t_channel=t_channel, t_resolve=t_res, t_gate=t_gate,
                t_line=t_channel - t_gate, e_wire=e_wire, e_drv=e_drv,
                e_clk=e_clk, s_g=s_g, v_swing=v_sw, leak_units=2.0 * s_g + k * n_frac)


def _strongarm(tech, ch, vdd, activity, r_scale, sizing, penalty, t_bit_of, meets_clock):
    k_hi = max(2.0, 2.0 * ch.c_total_ff / tech.units.c_in_ff)
    for _ in range(4):
        pts = [(k, strongarm_point(tech, ch, vdd, k, activity, r_scale)) for k in _geom(1.0, k_hi, SIZE_GRID_POINTS)]

        def e_tot(kp):
            p = kp[1]
            return p["e_wire"] + p["e_drv"] + p["e_clk"] + tech.leak_power_uw(p["leak_units"], vdd) * t_bit_of(p["delay"]) * 1e-6

        k, p = _choose(pts, lambda kp: kp[1]["delay"], e_tot, sizing, penalty, meets_clock)
        if k != pts[-1][0]:
            break
        k_hi *= 2.0
    ui = tech.unit_inv
    tx_w = 2.0 * k * ui.wn_um + 2.0 * inverter_width_um(tech, p["s_g"])
    p1 = strongarm_point(tech, ch, vdd, k, 1.0, r_scale)                 # the same design at one toggle per bit
    return dict(delay=p["delay"], e_wire=p["e_wire"], e_drv=p["e_drv"], e_rx=0.0, e_clk=p["e_clk"],
                e_toggle=p1["e_wire"] + p1["e_drv"],
                leak_units=p["leak_units"], tx_area=area_from_width(tech, tx_w),
                rx_area=area_from_width(tech, strongarm_rx_width_um(tech)), n_rep=1, k=k, taper=(),
                wires=1, rep_area=0.0, v_swing=p["v_swing"], t_channel=p["t_channel"], t_resolve=p["t_resolve"])


def spice_only_estimate_ps(tech: TechSpec, ch: Channel, vdd: float) -> float:
    """Elmore estimate (unit driver) used only to size SPICE windows for the SPICE-only receivers."""
    return ELMORE * elmore_ps(tech.r_unit_at(vdd), ch, tech.units.c_in_ff)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------

_COMMON = {"vdd", "receiver", "activity", "include_boundary_ff", "clock_ghz", "clock_margin_ps", "corner",
           "calibrate", "miller", "sizing", "max_delay_penalty"}
_PER_KIND = {
    "wire_2d": {"length_mm", "layer"},
    "interposer_25d": {"length_mm", "bump_pitch_um"},
    "hybrid_bond_3d": {"pitch_um", "bond_scale"},
    "microbump_3d": {"pitch_um", "bond_scale"},
    "serdes": {"pitch_um", "mux_ratio", "medium", "bond_scale"},
}
_REQUIRED = {"wire_2d": ("length_mm",), "interposer_25d": ("length_mm",), "hybrid_bond_3d": ("pitch_um",),
             "microbump_3d": ("pitch_um",), "serdes": ("pitch_um", "mux_ratio")}
_PASSTHROUGH = {"lanes", "source"}          # LinkModel fields a YAML may set beside `derive:`


def resolve_params(tech: TechSpec, kind: str, params: Dict[str, Any], max_activity: float = 1.0) -> Dict[str, Any]:
    """Validate and fill defaults. Unknown or misplaced parameters raise."""
    if kind not in KINDS:
        raise ValueError(f"unknown link kind {kind!r}; derivable kinds: {KINDS}")
    allowed = _COMMON | _PER_KIND[kind]
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"link kind {kind!r}: unknown parameters {sorted(unknown)}; allowed {sorted(allowed)}")
    for r in _REQUIRED[kind]:
        if r not in params:
            raise ValueError(f"link kind {kind!r} needs {r!r}")
    p = dict(params)
    p.setdefault("vdd", tech.vdd_nom)
    p.setdefault("activity", tech.link_defaults["activity"])
    p.setdefault("include_boundary_ff", False)
    p.setdefault("clock_ghz", tech.timing.clock_ghz)
    p.setdefault("clock_margin_ps", tech.timing.clock_margin_ps)
    p.setdefault("corner", "TT")
    p.setdefault("calibrate", None)
    p.setdefault("miller", tech.link_defaults["miller"])
    if kind == "serdes":
        if p.get("receiver", "serdes") != "serdes":
            raise ValueError("serdes links have their own sampler; do not set `receiver`")
        p["receiver"] = "serdes"
        p.setdefault("medium", "hybrid_bond")
        p.setdefault("bond_scale", tech.link_defaults["bond_scale"])
        if p["medium"] not in ("hybrid_bond", "microbump"):
            raise ValueError(f"serdes medium must be 'hybrid_bond' or 'microbump', got {p['medium']!r}")
        if int(p["mux_ratio"]) < 2:
            raise ValueError("serdes mux_ratio must be >= 2")
    else:
        p.setdefault("receiver", "full_swing")
        if p["receiver"] not in RECEIVERS:
            raise ValueError(f"unknown receiver {p['receiver']!r}; choose from {RECEIVERS}")
    if p["receiver"] in SPICE_ONLY_RECEIVERS:
        if p["calibrate"] != "spice":
            raise ValueError(f"receiver {p['receiver']!r} has no validated analytical model (its legacy curve fit is "
                             "in silicon/analytical.py with its fit range and error); use calibrate='spice'")
        if "sizing" in p or "max_delay_penalty" in p:
            raise ValueError(f"receiver {p['receiver']!r} is sized by its circuit definition; `sizing` does not apply")
    else:
        p.setdefault("sizing", "meet_clock")
        if p["sizing"] not in SIZINGS:
            raise ValueError(f"unknown sizing {p['sizing']!r}; choose from {SIZINGS}")
        if p["sizing"] == "energy_optimal":
            if "max_delay_penalty" not in p:
                raise ValueError("sizing 'energy_optimal' needs max_delay_penalty (allowed fractional delay increase "
                                 "over the delay-optimal design); there is no default")
        elif "max_delay_penalty" in p:
            raise ValueError("max_delay_penalty applies to sizing 'energy_optimal' only")
    if kind == "wire_2d":
        if "layer" not in p:
            if "semi_global" not in tech.roles:
                raise ValueError(f"tech {tech.name!r} has no roles.semi_global; give `layer`")
            p["layer"] = tech.roles["semi_global"]
        tech.layer(p["layer"])
    if kind == "interposer_25d":
        p.setdefault("bump_pitch_um", tech.interposer.bump_pitch_um)
    if kind in ("hybrid_bond_3d", "microbump_3d"):
        p.setdefault("bond_scale", tech.link_defaults["bond_scale"])
    if p["calibrate"] not in (None, "spice"):
        raise ValueError(f"calibrate must be None or 'spice', got {p['calibrate']!r}")
    if not (0 <= p["activity"] <= max_activity):
        raise ValueError(f"activity must be a toggle probability in [0, 1], got {p['activity']}")
    tech.corner(p["corner"])
    if p["calibrate"] != "spice":
        check_analytical_corner(tech, p["corner"])
    else:
        spice_neighbor_mode(p)                     # raises if the bench cannot represent this Miller factor
    tech.check_vdd(float(p["vdd"]))
    return p


# What the SPICE bench drives on the coupled neighbour ladder, indexed by the channel's Miller factor (0, 1, 2).
_NEIGHBOR_MODES = ("same", "quiet", "opposite")


def spice_neighbor_mode(p: Dict[str, Any]) -> str:
    """calibrate='spice': the aggressor drive that reproduces `miller` in the bench (0 = neighbours switch with
    the victim, 1 = quiet neighbours, 2 = neighbours switch against it). Other values have no deterministic
    bench equivalent and raise; so does a Miller factor other than 1 on receivers whose bench has no
    aggressor ladder (StrongARM, hiraki95_cs, zhang98_pd)."""
    m = float(p["miller"])
    if not (m.is_integer() and 0 <= m < len(_NEIGHBOR_MODES)):
        raise ValueError(f"calibrate='spice' supports miller 0 (neighbours switch the same way), 1 (quiet) or 2 "
                         f"(opposite), got {m}; an expected value such as 1.0 for random neighbours is simulated "
                         "as quiet neighbours")
    if m != 1.0 and p.get("receiver", "full_swing") not in ("full_swing", "serdes"):
        raise ValueError(f"calibrate='spice' with receiver {p['receiver']!r} simulates quiet neighbours only "
                         f"(miller 1); miller={m} is not supported for it")
    return _NEIGHBOR_MODES[int(m)]


def link_channel(tech: TechSpec, kind: str, p: Dict[str, Any]) -> Channel:
    if kind == "wire_2d":
        return wire_channel(tech, p["layer"], p["length_mm"] * 1000.0, p["miller"], p["corner"])
    if kind == "interposer_25d":
        return interposer_channel(tech, p["length_mm"] * 1000.0, p["miller"], p["corner"])
    bkind = p.get("medium", "hybrid_bond") if kind == "serdes" else kind
    return bond_channel(tech, bkind, p["pitch_um"], p["miller"], p["bond_scale"], p["corner"])


def check_analytical_corner(tech: TechSpec, corner: str) -> None:
    """The analytical model is fitted at TT only: any other corner needs calibrate='spice'."""
    if tech.corner(corner).name != "TT":
        raise ValueError(f"corner {corner!r}: the analytical model covers TT only (its device fit, flop timing and "
                         "short-circuit terms are measured at TT); use calibrate='spice', which sizes the link at TT "
                         "and simulates it at the corner")


def design_link(tech: TechSpec, kind: str, p: Dict[str, Any]) -> LinkDesign:
    """Analytical characterization (no SPICE) at TT. `p` must come from resolve_params."""
    vdd, a, rx = float(p["vdd"]), float(p["activity"]), p["receiver"]
    if rx in SPICE_ONLY_RECEIVERS:
        raise ValueError(f"receiver {rx!r} has no analytical model in silicon.links; use calibrate='spice'")
    corner = p["corner"]
    check_analytical_corner(tech, corner)
    r_scale = _device_r_scale(tech, corner, vdd)          # identity at TT (the only corner allowed here)
    clock = float(p["clock_ghz"])
    margin = float(p["clock_margin_ps"])
    mux = int(p["mux_ratio"]) if kind == "serdes" else 1
    line_clock = clock * mux
    guard = tech.timing.guard_frac(rx)
    notes: List[str] = []
    ch = link_channel(tech, kind, p)
    if kind == "wire_2d":
        lane_pitch = tech.layer(p["layer"]).pitch_um or 0.0
        if not lane_pitch:
            notes.append(f"layer {p['layer']} has no pitch in tech {tech.name}: lane_pitch_um/lane_area_um2 left at 0")
    elif kind == "interposer_25d":
        ip = tech.interposer
        lane_pitch = max(ip.trace_pitch_um / ip.rdl_layers, p["bump_pitch_um"] ** 2 / ip.shoreline_depth_um)
    else:
        lane_pitch = p["pitch_um"]

    def rate(delay: float) -> float:
        return link_rate_gbps(tech, delay, vdd, margin, guard)

    def t_bit_ps(delay: float) -> float:
        return 1000.0 / min(rate(delay), line_clock)

    def meets_clock(delay: float) -> bool:
        return rate(delay) >= line_clock

    sizing, pen = p.get("sizing"), p.get("max_delay_penalty")
    if rx in ("full_swing", "serdes"):
        r = _full_swing(tech, ch, vdd, a, sizing, pen, r_scale, t_bit_ps, meets_clock)
    elif rx == "strongarm":
        r = _strongarm(tech, ch, vdd, a, r_scale, sizing, pen, t_bit_ps, meets_clock)
    else:  # resolve_params already rejects anything else
        raise ValueError(rx)

    delay = r["delay"]
    if not r.get("slew_ok", True):
        notes.append("no sizing meets the tech's max-transition rule on this channel; slow edges add short-circuit "
                     "energy the analytical model does not include (use calibrate='spice')")
    link_rate = rate(delay)
    lane_rate = min(link_rate, line_clock)
    e_clk = r["e_clk"]
    e_toggle = r["e_toggle"]
    cell = max(r["tx_area"], r["rx_area"])
    leak_units = r["leak_units"]
    e_ff = 0.0
    if kind == "serdes":
        # M:1 shift-register serializer at M*f_clk plus an M-bit parallel register at f_clk, and the
        # mirror deserializer. Per bit: 2M flops clocked each UI (ser + des shift registers) and
        # 2 flops' worth of parallel-register clocking (2M flops clocked once per M bits).
        ff_clk, ff_dat, ff_leak, ff_area = _boundary_ff(tech, vdd, a, 2 * mux)
        par_clk, par_dat, _, _ = _boundary_ff(tech, vdd, a, 2)
        e_clk += ff_clk + par_clk
        e_ff += ff_dat + par_dat
        e_toggle += _boundary_ff(tech, vdd, 1.0, 2 * mux)[1] + _boundary_ff(tech, vdd, 1.0, 2)[1]
        leak_units += 2 * (2 * mux) * tech.circuit("boundary_ff")["leak_units"]
        cell += 2 * mux * ff_area                       # one die holds the serializer, the other the deserializer
        notes.append(f"{mux}:1 shift-register SerDes; lane = one physical bond at {lane_rate:.2f} Gb/s")
        notes.append(SERDES_CLOCK_NOTE)
    if p["include_boundary_ff"]:
        ff_clk, ff_dat, ff_leak, ff_area = _boundary_ff(tech, vdd, a, 2)
        e_clk += ff_clk
        e_ff += ff_dat
        e_toggle += _boundary_ff(tech, vdd, 1.0, 2)[1]
        leak_units += ff_leak
        cell += ff_area                                 # launch flop on one die, capture flop on the other
    t_bit = 1000.0 / lane_rate
    p_leak = tech.leak_power_uw(leak_units, vdd)
    e_leak = p_leak * t_bit * 1e-6                      # uW * ps -> pJ
    if kind in ("hybrid_bond_3d", "microbump_3d", "serdes"):
        lane_area = max(p["pitch_um"] ** 2, cell)       # per physical bond: bond site or I/O cell
        lane_pitch = math.sqrt(lane_area)
    elif kind == "interposer_25d":
        lane_area = p["bump_pitch_um"] ** 2             # per physical microbump
    else:
        lane_area = lane_pitch * p["length_mm"] * 1000.0  # routing-track footprint of one wire
    return LinkDesign(
        kind=kind, receiver=rx, vdd=vdd, activity=a, delay_ps=delay, link_rate_gbps=link_rate,
        lane_rate_gbps=lane_rate, e_wire_pj=r["e_wire"], e_driver_pj=r["e_drv"], e_receiver_pj=r["e_rx"],
        e_clock_pj=e_clk, e_ff_pj=e_ff, e_leak_pj=e_leak, p_leak_uw=p_leak, lane_area_um2=lane_area,
        lane_pitch_um=lane_pitch, wires_per_bit=int(r["wires"]), e_toggle_pj=e_toggle, guard_frac=guard,
        cell_area_um2=(r["rep_area"] if kind == "wire_2d" else cell), n_repeaters=r["n_rep"],
        repeater_size=r["k"], taper=tuple(r["taper"]), channel=ch.describe, notes=tuple(notes),
    )


def _source(tech: TechSpec, kind: str, p: Dict[str, Any], d: LinkDesign) -> str:
    sizing = f", {p['sizing']} sizing" if "sizing" in p else ""
    model = {
        "full_swing": "Elmore/alpha-power full-swing driver chain" + (" + repeaters" if kind == "wire_2d" else ""),
        "strongarm": "low-swing driver + StrongARM (resolve/clock energy fitted to SPICE by silicon.calibrate)",
        "hiraki95_cs": "switched-cap driver + comparator", "zhang98_pd": "dual-rail pseudo-differential",
        "serdes": "M:1 shift-register SerDes over one bond",
    }[d.receiver]
    if d.spice:
        s = d.spice
        cal = (f"SPICE-calibrated: {s['simulator']} on {tech.card.label} ({p['corner']}); device fit rms "
               f"{s['unit_fit_rms_rel']:.1%}")
        if s.get("analytical_delay_ps"):
            cal += (f"; analytical (re-fitted) vs SPICE on this link: delay {s['delay_err_rel']:+.1%}, "
                    f"energy {s['energy_err_rel']:+.1%}")
    else:
        cal = "analytical, not SPICE-calibrated"
    return (f"silicon.links {kind}: {model}{sizing}; tech {tech.name} [{tech.card.label}; FO4 {tech.units.fo4_ps:.4g} ps "
            f"({tech.units.source.split(':')[0] if tech.units.source else 'given'})]; {cal}")


def tech_assumptions_used(tech: TechSpec, kind: str, p: Dict[str, Any]) -> Dict[str, str]:
    """The tech's declared (unsourced, justified) assumptions that this link's numbers depend on, keyed
    `tech.<record>.<field>` so a report can list them next to the link."""
    records = []
    if kind == "wire_2d":
        records.append(f"metal.{p['layer']}")
    elif kind == "interposer_25d":
        records.append("interposer")
        if tech.interposer.bump_c_ff is None:               # its end bumps are the microbump model
            records.append("vertical.microbump")
    else:
        vk = "microbump" if (kind == "microbump_3d" or p.get("medium") == "microbump") else "hybrid_bond"
        records.append(f"vertical.{vk}")
        if tech.bond_model(vk).stub_len_over_pitch:         # a landing-metal stub is part of the channel
            records.append(f"metal.{tech.bond_model(vk).landing_layer}")
    if p.get("corner", "TT") not in ("TT", "TT_27C"):
        records.append(f"corners.{p['corner']}")
    out: Dict[str, str] = {}
    for rec in records:
        for fld, why in tech.assumptions.get(rec, {}).items():
            out[f"tech.{rec}.{fld}"] = why
    return out


def characterize_link_detailed(name: str, tech: Any, kind: str, **params: Any):
    """Like characterize_link but also returns the LinkDesign breakdown."""
    from noblewoods.spec import LinkModel

    ts = load_tech(tech)
    passthrough = {k: params.pop(k) for k in list(params) if k in _PASSTHROUGH}
    p = resolve_params(ts, kind, params)
    if p["calibrate"] == "spice":
        from silicon.spice_runner import spice_characterize_link   # raises if ngspice is missing

        d, ts = spice_characterize_link(ts, kind, p)
    else:
        d = design_link(ts, kind, p)
    src = _source(ts, kind, p, d)
    if passthrough.get("source"):
        src = f"{passthrough['source']} | {src}"
    derived = {"kind": kind, "tech": tech if isinstance(tech, str) else (ts.path or ts.name), **p}
    fields_ = LinkModel.__dataclass_fields__
    extra: Dict[str, Any] = {"lane_pitch_um": d.lane_pitch_um} if "lane_pitch_um" in fields_ else {}
    if "assumptions" in fields_:
        extra["assumptions"] = tech_assumptions_used(ts, kind, p)
        if kind == "serdes":
            extra["assumptions"]["silicon.serdes.clock_generation"] = SERDES_CLOCK_NOTE
    # Contract (noblewoods.spec.LinkModel): energy_pj_per_bit = fixed + activity * switching; leakage per lane.
    split = {"fixed_pj_per_bit": d.e_clock_pj, "switching_pj_per_toggle": d.e_toggle_pj,
             "leakage_w_per_lane": d.p_leak_uw * 1e-6 / d.wires_per_bit}
    extra.update({k: v for k, v in split.items() if k in fields_})
    energy = d.e_per_bit_no_leak_pj if "fixed_pj_per_bit" in fields_ else d.e_total_pj
    lm = LinkModel(
        name=name, kind=kind, energy_pj_per_bit=energy, activity=d.activity,
        lane_rate_gbps=d.lane_rate_gbps, lanes=int(passthrough.get("lanes", 0)), lane_area_um2=d.lane_area_um2,
        wires_per_bit=float(d.wires_per_bit), latency_ns=d.delay_ps * 1e-3, vdd=d.vdd, derived_from=derived,
        source=src, **extra,
    )
    return lm, d


def characterize_link(name: str, tech: Any, kind: str, **params: Any):
    """Derive a ``noblewoods.spec.LinkModel`` for one link from technology physics.

    ``energy_pj_per_bit = fixed_pj_per_bit + activity * switching_pj_per_toggle`` (leakage excluded; it is
    ``leakage_w_per_lane``), ``lane_rate_gbps`` from the guarded analytical (or SPICE-measured) delay.

    Example (hardware YAML)::

        tech: 45nm_ptm
        links:
          sram_bus: {derive: {kind: wire_2d, layer: M6, length_mm: 3.0}}
          bond:     {derive: {kind: hybrid_bond_3d, pitch_um: 4.0, vdd: 0.65, include_boundary_ff: true}}
    """
    return characterize_link_detailed(name, tech, kind, **params)[0]

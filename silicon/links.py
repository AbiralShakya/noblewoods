"""Derive a link (`vlsr.spec.LinkModel`) from technology physics.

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
  serdes           pitch_um, mux_ratio (M:1 shift-register serializer), medium ["hybrid_bond" | "microbump" |
                   "interposer" (then pitch_um is the bump pitch and length_mm the RDL length)],
                   transceiver [absent: the plain shift-register lane] (opt-in: an equalized StrongARM sampling
                   receiver with forwarded-clock or CDR clocking and its PLL, silicon.serdes; docs/INTERCONNECT.md)

ESD (opt-in, interposer_25d / hybrid_bond_3d / microbump_3d / serdes): esd {model: hbm | cdm | none, target_v,
cdm_die, it2_ma_per_um, ipeak_ma / c_esd_ff as asserted {value, source, scope}}: a dual diode on each pad sized for the
target, its junction capacitance from the device card (silicon.esd; derivation docs/ESD.md). Without `esd` the link
is exactly as without this feature.

Common: vdd [tech vdd_nom], receiver ["full_swing" | "strongarm" | "hiraki95_cs" | "zhang98_pd"],
activity [tech link_defaults: i.i.d. random bits toggle with probability 1/2], include_boundary_ff [False]
(a launch and a capture flop), clock_ghz [tech timing], clock_margin_ps [tech timing],
miller [tech link_defaults: quiet or uncorrelated neighbours], miller_delay [miller: the factor the drivers are
sized to and the delay is computed at; opt-in, e.g. the worst case of vlsr.derivations.link_coupling],
corner ["TT"], calibrate [None | "spice"],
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
LinkModel carries the split (vlsr.spec contract): ``energy_pj_per_bit = fixed_pj_per_bit +
activity * switching_pj_per_toggle`` (fixed = clocked energy, switching = dynamic energy per data toggle;
leakage is NOT in it) and ``leakage_w_per_lane``. LinkDesign.e_total_pj (the validation's figure) adds the
leakage over one bit period at the lane rate.

Timing closure (``meet_clock``, lane rate) uses the analytical delay times (1 + the tech's validated guard band
``timing.delay_guard``); SPICE-measured delays are used as they are. Corners other than TT need
``calibrate="spice"`` (sized at TT, simulated at the corner): the analytical model is TT only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from silicon.tech import ELMORE, Corner, TechSpec, load_tech

KINDS = ("wire_2d", "interposer_25d", "hybrid_bond_3d", "microbump_3d", "serdes")
RECEIVERS = ("full_swing", "strongarm", "hiraki95_cs", "zhang98_pd")
SPICE_ONLY_RECEIVERS = ("hiraki95_cs", "zhang98_pd")
SIZINGS = ("meet_clock", "delay_optimal", "energy_optimal")

# Sizing search (an optimizer setting, not a physical constant): geometric grid of driver sizes;
# the grid is widened automatically when the optimum lands on its upper edge.
SIZE_GRID_POINTS = 48
_SIZING_DELAY_TOLERANCE_PS = 1e-9

# What the SerDes model leaves out (declared on every SerDes LinkModel under `assumptions`).
SERDES_CLOCK_NOTE = ("SerDes clock generation is not modelled: the M x f_clk line clock (PLL/DLL or clock "
                     "multiplier), its distribution to the shift registers and any clock forwarding or CDR across the "
                     "bond are not in the energy, area or timing; only the 2M shift-register flops and the parallel "
                     "registers are. No published 45 nm design gives that cost for this serializer; add it from a "
                     "SPICE or measured PLL/DLL when one is chosen.")

TRANSCEIVER_NOTE = ("SerDes transceiver (silicon.serdes): ring-VCO PLL sized to the jitter budget at the ring "
                    "oscillator figure-of-merit bound, clock spines, forwarded clock lane or bang-bang CDR with a "
                    "phase interpolator, StrongARM samplers, 2-tap TX FIR and 1-tap DFE are modelled; the PLL loop "
                    "filter, phase detector and charge pump, bias generation and the PLL's area are not.")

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
                 corner: str = "TT", c_esd_ff: float = 0.0) -> Channel:
    """Driver -> landing-metal stub -> bond -> far pad (with 4 axial + 4 diagonal neighbours). `c_esd_ff` is the ESD
    capacitance on each pad (the near pad after the stub and the far pad)."""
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
    esd = ""
    if c_esd_ff:
        el = (el[0], el[1], ("C", 0.5 * c_stub + c_esd_ff, 0.0), el[3], ("C", b.c_self_ff + c_esd_ff, c_coup))
        esd = f" + ESD {c_esd_ff:.3g} fF per pad"
    return Channel("bond", el, miller,
                   f"{b.kind} p={pitch_um} um (+{b.stub_len_um:.1f} um {model.landing_layer} stub){esd}")


def interposer_bump(tech: TechSpec, bump_pitch_um: Optional[float] = None) -> Tuple[float, float]:
    """(C to ground with quiet neighbours, R) of one microbump at each end of an interposer line: the
    interposer's own numbers if it gives them, else the tech's microbump model at the bump pitch."""
    ip = tech.interposer
    if ip.bump_c_ff is not None and ip.bump_r_ohm is not None:
        return ip.bump_c_ff, ip.bump_r_ohm
    b = tech.microbump.parasitics(bump_pitch_um or ip.bump_pitch_um)
    return b.c_total_quiet_ff, b.r_bond_ohm


def interposer_rdl_resistance(tech: TechSpec, resistivity_ohm_m: Optional[float] = None) -> float:
    """Resistance per micrometre. Bulk resistivity and the RDL cross-section give R = ρL/A."""
    ip = tech.interposer
    if resistivity_ohm_m is None:
        return ip.r_ohm_per_um
    if not ip.rdl:
        raise ValueError("rdl_resistivity_ohm_m requires a technology with RDL width and thickness")
    return resistivity_ohm_m * 1e6 / (ip.rdl["width_um"] * ip.rdl["thickness_um"])


def interposer_channel(tech: TechSpec, length_um: float, miller: float, corner: str = "TT",
                       bump_pitch_um: Optional[float] = None, c_esd_ff: float = 0.0,
                       rdl_resistivity_ohm_m: Optional[float] = None) -> Channel:
    ip = tech.interposer
    cor = tech.corner(corner)
    rs = _r_temp_scale(cor, ip.tcr_per_k, tech.corner("TT").temp_c)
    c = ip.c_ff_per_um * length_um * cor.wire_c_scale
    c_b, r_b = interposer_bump(tech, bump_pitch_um)
    el = (("C", c_b, 0.0), ("R", r_b),
          ("RC", interposer_rdl_resistance(tech, rdl_resistivity_ohm_m) * length_um * rs, c * (1.0 - ip.coupling_fraction), c * ip.coupling_fraction),
          ("R", r_b), ("C", c_b, 0.0))
    esd = ""
    if c_esd_ff:                                    # ESD on the die side of each end bump
        el = (("C", c_b + c_esd_ff, 0.0), *el[1:-1], ("C", c_b + c_esd_ff, 0.0))
        esd = f" + ESD {c_esd_ff:.3g} fF per pad"
    return Channel("interposer", el, miller, f"interposer RDL {length_um:.0f} um + 2 microbumps{esd}")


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
    stage_repetitions: Tuple[int, ...] = ()


def full_swing_design(tech: TechSpec, ch: Channel, vdd: float, n_rep: int, k: float, rx_mult: float,
                      rx_load_ff: float, r_scale: float = 1.0, *, compact=False) -> FullSwingDesign:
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
    if compact and n_rep >= 2:
        def segment_load(next_size):
            gate = next_size * c
            delay = elmore_ps(R / k, seg, gate) + (R / k) * g * k * c * 1e-3
            output = (R / k) * (g * k * c + seg.c_total_ff + gate) * 1e-3
            return delay, output

        regular, near = segment_load(k)
        last, last_near = segment_load(rx_mult)
        receiver = (R / rx_mult) * (g * rx_mult * c + rx_load_ff) * 1e-3
        delay = ELMORE * (sum(taus) + (n_rep - 1) * regular + last + receiver)
        devices = sum(tp) + n_rep * k + rx_mult
        return FullSwingDesign(
            n_rep, k, tuple(tp), delay, (1.0 + g) * c * devices, ch.c_total_ff, rx_load_ff, devices,
            max(*taus[1:], regular, last, receiver),
            (*zip(tp, taus), (k, taus[-1]), (k, regular), (k, regular), (rx_mult, last)),
            (*outs, near, near, last_near, receiver), (*([1] * len(tp)), 1, n_rep - 2, 1, 1),
        )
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
        return min((d for d in designs if delay_of(d) <= limit + _SIZING_DELAY_TOLERANCE_PS), key=energy_of)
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
                    rx_mult: float, rx_load_ff: float, energy_of, meets_clock, r_scale: float = 1.0,
                    *, compact=False) -> FullSwingDesign:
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
        n_grid = range(1, max(2, int(math.ceil(2.0 * n_b)) + 2))
        k_hi = max(2.0, 2.0 * k_b)
    else:
        n_grid = [1]
        k_hi = max(2.0, 2.0 * ch.c_total_ff / u.c_in_ff)
    def point(n, k):
        return full_swing_design(tech, ch, vdd, n, k, rx_mult, rx_load_ff, r_scale, compact=compact)

    for _ in range(4):
        k_grid = _geom(1.0, k_hi, SIZE_GRID_POINTS)
        tau_max = max_tau_ps(tech)
        best_slew, best_delay, best_clock, best_edp = True, None, None, None
        for n in n_grid:
            for k in k_grid:
                candidate = point(n, k)
                slow = tau_max is not None and candidate.max_tau_ps > tau_max
                if not best_slew and slow:
                    continue
                if slow != best_slew:
                    best_slew, best_delay, best_clock, best_edp = slow, None, None, None
                if best_delay is None or candidate.delay_ps < best_delay.delay_ps:
                    best_delay = candidate
                if sizing != "meet_clock":
                    continue
                if meets_clock(candidate.delay_ps):
                    energy = energy_of(candidate)
                    if best_clock is None or energy < best_clock[0]:
                        best_clock = energy, candidate
                elif best_clock is None:
                    edp = energy_of(candidate) * candidate.delay_ps
                    if best_edp is None or edp < best_edp[0]:
                        best_edp = edp, candidate
        d = best_delay
        if sizing == "meet_clock":
            d = (best_clock or best_edp)[1]
        elif sizing == "energy_optimal":
            limit = best_delay.delay_ps * (1.0 + max_delay_penalty) + _SIZING_DELAY_TOLERANCE_PS
            d = min((candidate for n in n_grid for k in k_grid
                     if (candidate := point(n, k)).delay_ps <= limit
                     and (tau_max is None or (candidate.max_tau_ps > tau_max) == best_slew)), key=energy_of)
        k_edge = d.k == k_grid[-1]
        n_edge = ch.repeatable and d.n_rep == n_grid[-1]
        if not (k_edge or n_edge):
            break
        if k_edge:
            k_hi *= 2.0
        if n_edge:
            n_grid = range(1, 2 * n_grid[-1] + 1)
    return full_swing_design(tech, ch, vdd, d.n_rep, d.k, rx_mult, rx_load_ff, r_scale) if compact else d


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
    e_coupling_pj: Optional[float] = None   # d e_toggle_pj / d miller: the channel's coupling capacitance charged
                                            # per toggle per unit Miller factor (C_c V^2 / 2; C_c V Vswing / 2 for
                                            # low-swing lines); None = not stated (a SPICE-measured design)
    c_esd_ff: float = 0.0           # ESD capacitance per pad (0 = no ESD modelled)
    esd_area_um2: float = 0.0       # ESD footprint per pad, included in cell_area_um2
    c_channel_ff: float = 0.0       # channel capacitance with quiet neighbours, ESD included
    c_ground_ff: Optional[float] = None
    c_coupling_ff: Optional[float] = None
    transceiver: Optional[Dict[str, Any]] = None    # SerDes transceiver breakdown (silicon.serdes), when opted in
    passive_channel: Optional[Channel] = None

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
        if self.c_esd_ff:
            out.update(c_esd_ff=self.c_esd_ff, esd_area_um2=self.esd_area_um2, c_channel_ff=self.c_channel_ff)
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
    stage_energy = (tech.crowbar_fj(s, t_in, vdd, t_out)
                    for (s, t_in), t_out in zip(d.stage_inputs, d.stage_outputs))
    if d.stage_repetitions:
        return [energy * count for energy, count in zip(stage_energy, d.stage_repetitions)]
    return list(stage_energy)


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


def _full_swing(tech, ch, vdd, activity, sizing, penalty, r_scale, t_bit_of, meets_clock, *, compact=False, installed=None):
    fs = tech.circuit("full_swing")

    def e_dyn(d: FullSwingDesign) -> float:
        return activity * sum(full_swing_toggle_energy(tech, d, vdd))

    def e_tot(d: FullSwingDesign) -> float:
        return e_dyn(d) + tech.leak_power_uw(d.unit_sizes, vdd) * t_bit_of(d.delay_ps) * 1e-3 * 1e-3

    if installed is None:
        d = size_full_swing(tech, ch, vdd, sizing, penalty, fs["rx_mult"], fs["rx_load_ff"], e_tot, meets_clock, r_scale,
                            compact=compact)
    else:
        d = full_swing_design(tech, ch, vdd, installed.n_repeaters, installed.repeater_size,
                              fs["rx_mult"], fs["rx_load_ff"], r_scale, compact=compact)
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
           "calibrate", "miller", "miller_delay", "sizing", "max_delay_penalty"}
_PER_KIND = {
    "wire_2d": {"length_mm", "layer"},
    "interposer_25d": {"length_mm", "bump_pitch_um", "rdl_resistivity_ohm_m", "esd"},
    "hybrid_bond_3d": {"pitch_um", "bond_scale", "esd"},
    "microbump_3d": {"pitch_um", "bond_scale", "esd"},
    "serdes": {"pitch_um", "mux_ratio", "medium", "bond_scale", "esd", "length_mm", "transceiver"},
}
_REQUIRED = {"wire_2d": ("length_mm",), "interposer_25d": ("length_mm",), "hybrid_bond_3d": ("pitch_um",),
             "microbump_3d": ("pitch_um",), "serdes": ("pitch_um", "mux_ratio")}
_PASSTHROUGH = {"lanes", "source"}          # LinkModel fields a YAML may set beside `derive:`


def validate_link_inputs(record, path, *, deferred=()):
    """Validate authored inputs, deferring required fields supplied by the compiled route."""
    from vlsr.rate_schema import _number, _shape, mapping, text

    row = mapping(record, path)
    kind = row.get("kind")
    if not isinstance(kind, str) or kind not in _PER_KIND:
        raise ValueError(f"{path}.kind: choose a derivable link kind from {KINDS}")
    required = tuple(key for key in _REQUIRED[kind] if key not in deferred)
    _shape(row, path, ("kind", *required), _COMMON | _PER_KIND[kind])
    for key, value in row.items():
        field = f"{path}.{key}"
        if key in {"kind", "receiver", "corner", "sizing", "layer", "medium"}:
            text(value, field)
        elif key == "calibrate":
            if value not in (None, "spice"):
                raise ValueError(f"{field}: choose spice or omit calibration")
        elif key == "esd":
            from silicon.esd import validate_esd

            validate_esd(value, field)
        elif key == "transceiver":
            if not isinstance(value, dict):
                raise ValueError(f"{field}: expected a mapping of transceiver settings (silicon.serdes)")
        elif key == "include_boundary_ff":
            if type(value) is not bool:
                raise ValueError(f"{field}: expected a Boolean")
        else:
            nonnegative = {"activity", "miller", "miller_delay", "clock_margin_ps", "max_delay_penalty"}
            _number(value, field, positive=key not in nonnegative, integer=key == "mux_ratio")
            if (value < 0 or (key == "activity" and value > 1) or (key in ("miller", "miller_delay") and value > 2)
                    or (key == "mux_ratio" and value < 2)):
                raise ValueError(f"{field}: value is outside the link characterization domain")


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
        if p["medium"] not in ("hybrid_bond", "microbump", "interposer"):
            raise ValueError(f"serdes medium must be 'hybrid_bond', 'microbump' or 'interposer', got {p['medium']!r}")
        if (p["medium"] == "interposer") != ("length_mm" in p):
            raise ValueError("serdes: length_mm is the interposer RDL length; give it with medium 'interposer' only")
        if "transceiver" in p:
            from silicon.serdes import resolve_transceiver

            p["transceiver"] = resolve_transceiver(tech, p["transceiver"])
            if p["calibrate"] == "spice":
                raise ValueError("transceiver: analytical only; its ngspice check is the eye bench of "
                                 "vlsr.derivations.interconnect")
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
        if "rdl_resistivity_ohm_m" in p:
            from vlsr.rate_schema import _number

            _number(p["rdl_resistivity_ohm_m"], "rdl_resistivity_ohm_m", positive=True)
    if kind in ("hybrid_bond_3d", "microbump_3d"):
        p.setdefault("bond_scale", tech.link_defaults["bond_scale"])
    if p["calibrate"] not in (None, "spice"):
        raise ValueError(f"calibrate must be None or 'spice', got {p['calibrate']!r}")
    if "esd" in p:
        from silicon.esd import validate_esd

        p["esd"] = validate_esd(p["esd"], "esd")
        if p["calibrate"] == "spice":
            raise ValueError("esd: the SPICE-calibrated path does not model the ESD diodes; use the analytical model "
                             "(vlsr.derivations.esd_links.spice_check simulates them)")
    if not (0 <= p["activity"] <= max_activity):
        raise ValueError(f"activity must be a toggle probability in [0, 1], got {p['activity']}")
    if "miller_delay" in p:
        if not 0.0 <= float(p["miller_delay"]) <= 2.0 or not 0.0 <= float(p["miller"]) <= 2.0:
            raise ValueError("miller and miller_delay are Miller factors in [0, 2]")
        if p["calibrate"] == "spice":
            raise ValueError("miller_delay is analytical only: calibrate='spice' simulates one neighbour drive "
                             "(set miller to 0, 1 or 2 instead)")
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


def link_esd(tech: TechSpec, p: Dict[str, Any], esd_scale: float = 1.0):
    """The ESD cell on each pad of this link (silicon.esd.EsdCell), or None."""
    if "esd" not in p:
        return None
    from silicon.esd import esd_cell

    return esd_cell(tech, p["esd"], float(p["vdd"]), esd_scale)


def link_channel(tech: TechSpec, kind: str, p: Dict[str, Any], esd_scale: float = 1.0, *,
                 miller: Optional[float] = None) -> Channel:
    """The passive channel; `miller` overrides p["miller"] (silicon.links sizes at miller_delay when given)."""
    m = p["miller"] if miller is None else miller
    if kind == "wire_2d":
        return wire_channel(tech, p["layer"], p["length_mm"] * 1000.0, m, p["corner"])
    cell = link_esd(tech, p, esd_scale)
    c_esd = cell.c_eff_ff if cell else 0.0
    if kind == "interposer_25d":
        return interposer_channel(tech, p["length_mm"] * 1000.0, m, p["corner"],
                                  bump_pitch_um=p.get("bump_pitch_um"), c_esd_ff=c_esd,
                                  rdl_resistivity_ohm_m=p.get("rdl_resistivity_ohm_m"))
    bkind = p.get("medium", "hybrid_bond") if kind == "serdes" else kind
    if bkind == "interposer":
        return interposer_channel(tech, p["length_mm"] * 1000.0, m, p["corner"], bump_pitch_um=p["pitch_um"],
                                  c_esd_ff=c_esd)
    if c_esd:
        return bond_channel(tech, bkind, p["pitch_um"], m, p["bond_scale"], p["corner"], c_esd_ff=c_esd)
    return bond_channel(tech, bkind, p["pitch_um"], m, p["bond_scale"], p["corner"])


def check_analytical_corner(tech: TechSpec, corner: str) -> None:
    """The analytical model is fitted at TT only: any other corner needs calibrate='spice'."""
    if tech.corner(corner).name != "TT":
        raise ValueError(f"corner {corner!r}: the analytical model covers TT only (its device fit, flop timing and "
                         "short-circuit terms are measured at TT); use calibrate='spice', which sizes the link at TT "
                         "and simulates it at the corner")


def design_link(tech: TechSpec, kind: str, p: Dict[str, Any], *, compact_sizing=False, esd_scale: float = 1.0,
                copper_r_scale=1.0, lumped_r_scale=(), installed=None) -> LinkDesign:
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
    # Sizing and delay at miller_delay when given (else miller); the channel's coupling energy is moved to `miller`
    # below (docs/derivations/link_coupling.md: the energy and delay Miller factors of real data differ).
    m_e = float(p["miller"])
    m_d = float(p.get("miller_delay", m_e))
    ch = link_channel(tech, kind, p, esd_scale, miller=m_d)
    if copper_r_scale != 1.0:
        ch = replace(ch, elems=tuple(("RC", element[1] * copper_r_scale, *element[2:])
                                     if element[0] == "RC" else element for element in ch.elems))
    if lumped_r_scale:
        lumped = iter(lumped_r_scale)
        ch = replace(ch, elems=tuple(("R", element[1] * next(lumped)) if element[0] == "R" else element
                                     for element in ch.elems))
    esd = link_esd(tech, p, esd_scale)
    if kind == "wire_2d":
        lane_pitch = tech.layer(p["layer"]).pitch_um or 0.0
        if not lane_pitch:
            notes.append(f"layer {p['layer']} has no pitch in tech {tech.name}: lane_pitch_um/lane_area_um2 left at 0")
    elif kind == "interposer_25d":
        ip = tech.interposer
        lane_pitch = max(ip.trace_pitch_um / ip.rdl_layers, p["bump_pitch_um"] ** 2 / ip.shoreline_depth_um)
    elif kind == "serdes" and p.get("medium") == "interposer":
        ip = tech.interposer
        lane_pitch = max(ip.trace_pitch_um / ip.rdl_layers, p["pitch_um"] ** 2 / ip.shoreline_depth_um)
    else:
        lane_pitch = p["pitch_um"]
    if kind == "serdes" and "transceiver" in p:
        return _transceiver_design(tech, kind, p, ch, esd, lane_pitch, m_d, m_e)

    def rate(delay: float) -> float:
        return link_rate_gbps(tech, delay, vdd, margin, guard)

    def t_bit_ps(delay: float) -> float:
        return 1000.0 / min(rate(delay), line_clock)

    def meets_clock(delay: float) -> bool:
        return rate(delay) >= line_clock

    sizing, pen = p.get("sizing"), p.get("max_delay_penalty")
    if rx in ("full_swing", "serdes"):
        r = _full_swing(tech, ch, vdd, a, sizing, pen, r_scale, t_bit_ps, meets_clock, compact=compact_sizing,
                        installed=installed)
    elif rx == "strongarm":
        r = _strongarm(tech, ch, vdd, a, r_scale, sizing, pen, t_bit_ps, meets_clock)
    else:  # resolve_params already rejects anything else
        raise ValueError(rx)

    # coupling capacitance charged per toggle per unit Miller factor (full swing V^2/2; low swing V Vswing/2)
    e_coup = 0.5 * ch.c_coup_ff * 1e-3 * vdd * r.get("v_swing", vdd)
    if m_d != m_e:
        dw = (m_e - m_d) * e_coup
        r = {**r, "e_wire": r["e_wire"] + a * dw, "e_toggle": r["e_toggle"] + dw}
        notes.append(f"drivers sized and delay at Miller factor {m_d:g}; coupling energy at {m_e:g}")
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
    esd_area = esd.footprint_um2 if esd else 0.0
    if esd:
        cell += esd_area                                # each die's pad carries its own ESD cell
        notes.append(f"ESD {esd.describe()}")
    t_bit = 1000.0 / lane_rate
    p_leak = tech.leak_power_uw(leak_units, vdd)
    e_leak = p_leak * t_bit * 1e-6                      # uW * ps -> pJ
    if kind in ("hybrid_bond_3d", "microbump_3d", "serdes"):
        lane_area = max(p["pitch_um"] ** 2, cell)       # per physical bond: bond site or I/O cell
        lane_pitch = math.sqrt(lane_area)
    elif kind == "interposer_25d":
        lane_area = p["bump_pitch_um"] ** 2             # per physical microbump
        if esd:
            lane_area = max(lane_area, cell)
    else:
        lane_area = lane_pitch * p["length_mm"] * 1000.0  # routing-track footprint of one wire
    return LinkDesign(
        kind=kind, receiver=rx, vdd=vdd, activity=a, delay_ps=delay, link_rate_gbps=link_rate,
        lane_rate_gbps=lane_rate, e_wire_pj=r["e_wire"], e_driver_pj=r["e_drv"], e_receiver_pj=r["e_rx"],
        e_clock_pj=e_clk, e_ff_pj=e_ff, e_leak_pj=e_leak, p_leak_uw=p_leak, lane_area_um2=lane_area,
        lane_pitch_um=lane_pitch, wires_per_bit=int(r["wires"]), e_toggle_pj=e_toggle, guard_frac=guard,
        cell_area_um2=(r["rep_area"] if kind == "wire_2d" else cell), n_repeaters=r["n_rep"],
        repeater_size=r["k"], taper=tuple(r["taper"]), channel=ch.describe, notes=tuple(notes),
        e_coupling_pj=e_coup, c_ground_ff=ch.c_gnd_ff, c_coupling_ff=ch.c_coup_ff,
        passive_channel=ch if kind == "interposer_25d" else None,
        **({"c_esd_ff": esd.c_eff_ff, "esd_area_um2": esd_area, "c_channel_ff": ch.c_gnd_ff + ch.c_coup_ff}
           if esd else {}),
    )


def _transceiver_design(tech: TechSpec, kind: str, p: Dict[str, Any], ch: Channel, esd: Any, lane_pitch: float,
                        m_d: float, m_e: float) -> LinkDesign:
    """A SerDes lane with the opt-in transceiver (silicon.serdes)."""
    from silicon.serdes import transceiver_link_fields

    return LinkDesign(**transceiver_link_fields(tech, kind, p, ch, esd, lane_pitch, m_d, m_e))


def _source(tech: TechSpec, kind: str, p: Dict[str, Any], d: LinkDesign) -> str:
    sizing = f", {p['sizing']} sizing" if "sizing" in p else ""
    model = {
        "full_swing": "Elmore/alpha-power full-swing driver chain" + (" + repeaters" if kind == "wire_2d" else ""),
        "strongarm": "low-swing driver + StrongARM (resolve/clock energy fitted to SPICE by silicon.calibrate)",
        "hiraki95_cs": "switched-cap driver + comparator", "zhang98_pd": "dual-rail pseudo-differential",
        "serdes": ("M:1 SerDes, equalized StrongARM receiver, PLL and " + p["transceiver"]["clocking"] + " clocking"
                   if "transceiver" in p else "M:1 shift-register SerDes over one bond"),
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
    elif kind == "interposer_25d" or p.get("medium") == "interposer":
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


def esd_statement(tech: TechSpec, kind: str, p: Dict[str, Any], d: LinkDesign, compact_sizing=False) -> str:
    """What the link's ESD term is, its basis, its label and its sensitivity line (energy and lane rate with the
    ESD capacitance halved and doubled)."""
    from silicon.esd import basis

    cell = link_esd(tech, p)
    lo, hi = (design_link(tech, kind, p, compact_sizing=compact_sizing, esd_scale=f) for f in (0.5, 2.0))
    out = (f"{cell.describe()}; ESD share of the channel capacitance {2.0 * d.c_esd_ff / d.c_channel_ff:.1%}; "
           f"basis: {basis(p['esd'])}")
    for k, a in cell.asserted.items():
        out += (f"; {k} {a['classification']}: {a['value']:g} ({a['source']}; scope {a['scope']})"
                + (f", derived value {a['derived_value']:.4g}" if "derived_value" in a else ""))
    out += (f"; sensitivity: C_ESD x0.5 / x1 / x2 -> {lo.e_per_bit_no_leak_pj:.4g} / {d.e_per_bit_no_leak_pj:.4g} / "
            f"{hi.e_per_bit_no_leak_pj:.4g} pJ/bit, lane {lo.lane_rate_gbps:.4g} / {d.lane_rate_gbps:.4g} / "
            f"{hi.lane_rate_gbps:.4g} Gb/s")
    return out


def characterize_link_detailed(name: str, tech: Any, kind: str, *, compact_sizing=False, **params: Any):
    """Like characterize_link but also returns the LinkDesign breakdown."""
    from vlsr.spec import LinkModel

    from vlsr.process_nodes import registered_wire_process

    if isinstance(tech, str) and registered_wire_process(tech):
        from vlsr.process_wires import characterize_registered_link

        return characterize_registered_link(name, tech, kind, params)
    ts = load_tech(tech)
    passthrough = {k: params.pop(k) for k in list(params) if k in _PASSTHROUGH}
    p = resolve_params(ts, kind, params)
    if p["calibrate"] == "spice":
        from silicon.spice_runner import spice_characterize_link   # raises if ngspice is missing

        d, ts = spice_characterize_link(ts, kind, p)
    else:
        d = design_link(ts, kind, p, compact_sizing=compact_sizing)
    src = _source(ts, kind, p, d)
    if passthrough.get("source"):
        src = f"{passthrough['source']} | {src}"
    derived = {"kind": kind, "tech": tech if isinstance(tech, str) else (ts.path or ts.name), **p}
    fields_ = LinkModel.__dataclass_fields__
    extra: Dict[str, Any] = {"lane_pitch_um": d.lane_pitch_um} if "lane_pitch_um" in fields_ else {}
    if "assumptions" in fields_:
        extra["assumptions"] = tech_assumptions_used(ts, kind, p)
        if kind == "serdes" and "transceiver" in p:
            extra["assumptions"]["silicon.serdes.transceiver"] = TRANSCEIVER_NOTE
        elif kind == "serdes":
            extra["assumptions"]["silicon.serdes.clock_generation"] = SERDES_CLOCK_NOTE
        if d.c_esd_ff:
            extra["assumptions"]["silicon.esd"] = esd_statement(ts, kind, p, d, compact_sizing)
    # Contract (vlsr.spec.LinkModel): energy_pj_per_bit = fixed + activity * switching; leakage per lane.
    split = {"fixed_pj_per_bit": d.e_clock_pj, "switching_pj_per_toggle": d.e_toggle_pj,
             "leakage_w_per_lane": d.p_leak_uw * 1e-6 / d.wires_per_bit}
    extra.update({k: v for k, v in split.items() if k in fields_})
    if "coupling_pj_per_toggle" in fields_ and not d.spice and d.e_coupling_pj:
        extra.update(coupling_pj_per_toggle=d.e_coupling_pj, miller=float(p["miller"]),
                     coupling_topology="line" if kind in ("wire_2d", "interposer_25d") else "grid")
    energy = d.e_per_bit_no_leak_pj if "fixed_pj_per_bit" in fields_ else d.e_total_pj
    lm = LinkModel(
        name=name, kind=kind, energy_pj_per_bit=energy, activity=d.activity,
        lane_rate_gbps=d.lane_rate_gbps, lanes=int(passthrough.get("lanes", 0)), lane_area_um2=d.lane_area_um2,
        wires_per_bit=float(d.wires_per_bit), latency_ns=d.delay_ps * 1e-3, vdd=d.vdd, derived_from=derived,
        source=src, **extra,
    )
    return lm, d


def characterize_link(name: str, tech: Any, kind: str, **params: Any):
    """Derive a ``vlsr.spec.LinkModel`` for one link from technology physics.

    ``energy_pj_per_bit = fixed_pj_per_bit + activity * switching_pj_per_toggle`` (leakage excluded; it is
    ``leakage_w_per_lane``), ``lane_rate_gbps`` from the guarded analytical (or SPICE-measured) delay.

    Example (hardware YAML)::

        tech: 45nm_ptm
        links:
          sram_bus: {derive: {kind: wire_2d, layer: M6, length_mm: 3.0}}
          bond:     {derive: {kind: hybrid_bond_3d, pitch_um: 4.0, vdd: 0.65, include_boundary_ff: true}}
    """
    return characterize_link_detailed(name, tech, kind, **params)[0]


def resize_link_miller(link, miller):
    """Re-run analytical sizing at the same clock target for a changed coupling load."""
    recipe = link.derived_from
    if (miller is None or miller == link.miller or not link.coupling_pj_per_toggle
            or not recipe or "tech" not in recipe or "kind" not in recipe):
        return link, None
    # An aggregate route can publish energy without describing a single lane to resize.
    if any(key in recipe and recipe[key] is None for key in ("length_mm", "layer")):
        return link, None
    tech, kind = recipe["tech"], recipe["kind"]
    params = {key: value for key, value in recipe.items() if key not in ("tech", "kind")}
    if link.package_wire_budget:
        from vlsr.package_wires import design_link_technology

        _, tech = design_link_technology(link.name, tech, kind, params)
    tech = load_tech(tech)
    reference = design_link(tech, kind, params)
    design = design_link(tech, kind, {**params, "miller": miller}, copper_r_scale=link.copper_r_scale)
    # Preserve the link's energy normalization, including any per-payload-bit conversion.
    scale = link.coupling_pj_per_toggle / reference.e_coupling_pj
    host_share = link.read_host_share
    if host_share is None and design.e_per_bit_no_leak_pj:
        host_share = (design.e_clock_pj + design.e_receiver_pj + design.e_ff_pj) / design.e_per_bit_no_leak_pj
    resized = replace(link, miller=miller, fixed_pj_per_bit=design.e_clock_pj * scale,
                      switching_pj_per_toggle=design.e_toggle_pj * scale,
                      energy_pj_per_bit=design.e_per_bit_no_leak_pj * scale, read_host_share=host_share,
                      coupling_pj_per_toggle=design.e_coupling_pj * scale)
    return resized, design


# --------------------------------------------------------------------------------------------------------
# Power delivery: static IR drop of the on-die grid and the power/ground pads a packaging option needs
# --------------------------------------------------------------------------------------------------------
# Derivation: docs/POWER_DELIVERY.md. The grid of one supply net is a set of parallel stripe layers; each
# layer conducts only along its stripes, so per net it is a sheet of resistance RPERSQ x pitch / width in its
# direction. Layers of one direction add in parallel, giving an anisotropic sheet (r_x, r_y). Power pads repeat
# on a rectangular sub-lattice, so one pad's unit cell with periodic boundaries is exact for an interior cell.
# Scaling y by s = sqrt(r_y / r_x) makes the sheet isotropic with r = sqrt(r_x r_y) and current density J / s.
# The cell is solved on a square lattice in the scaled frame with an FFT Green's function; the pad's lattice
# nodes are one equipotential contact. VSS mirrors VDD, so the supply collapses by twice the one-net drop.

PDN_GRID_PATH = ("data", "pdn", "nangate45_orfs_grid.yaml")
PDN_MAX_NODES = 1 << 21          # lattice size cap (numerical; ~100 MB of FFT work arrays at the cap)
PDN_MIN_CELL_NODES = 16          # lattice nodes along the shorter cell side at least (numerical)
PDN_SUBLATTICE_MIN = 2           # every other site: the densest square sub-lattices holding both VDD and VSS
PDN_SUBLATTICE_MAX = 4096        # search ceiling on the P/G pad spacing in sites (numerical)
PDN_PAD_NODES = 9                # lattice nodes across the pad's smaller scaled dimension (numerical; 3 -> 9 moves the drop 6 %, 9 -> 18 0.3 %)


@dataclass(frozen=True)
class PowerGrid:
    """One supply net's stripes [(layer, width_um, pitch_um, direction)] and pad footprints by bond kind."""
    name: str
    stripes: Tuple[Tuple[str, float, float, str, bool], ...]     # (layer, width, pitch, direction, followpins)
    pads: Dict[str, Dict[str, Any]]
    source: str
    raw: Dict[str, Any]

    def landing(self, pitch_scale: float = 1.0) -> Tuple[float, float]:
        """(pitch, width) of the top stripe layer the power pads land on (the grid's ``pad_layer``)."""
        s = next(s for s in self.stripes if s[0] == self.raw["pad_layer"])
        if s[3] != "x":
            raise ValueError(f"power grid {self.name}: pad_layer {s[0]} must run in x")
        return s[2] * (1.0 if s[4] else pitch_scale), s[1]


def load_power_grid(path: Optional[str] = None) -> PowerGrid:
    import yaml
    from vlsr._resources import resource_path

    p = path or resource_path(*PDN_GRID_PATH)
    with open(p) as fh:
        d = yaml.safe_load(fh)
    stripes = tuple((s["layer"], float(s["width_um"]), float(s["pitch_um"]), s["direction"], bool(s.get("followpins")))
                    for s in d["stripes"])
    for layer, w, pitch, direction, _ in stripes:
        if direction not in ("x", "y") or not 0 < w < pitch:
            raise ValueError(f"power grid {d['name']}: stripe {layer} needs direction x|y and 0 < width < pitch")
    return PowerGrid(d["name"], stripes, d["pads"], d["source"], d)


def grid_sheet_resistance(tech: TechSpec, grid: PowerGrid, temp_c: Optional[float] = None,
                          pitch_scale: float = 1.0) -> Tuple[float, float]:
    """(r_x, r_y) ohm/sq of one net's grid at ``temp_c`` (default the TT corner). RPERSQ = r_ohm_per_um x width_um
    of the tech layer; ``pitch_scale`` multiplies every stripe pitch above the followpin rails (sensitivity)."""
    g: Dict[str, List[float]] = {"x": [], "y": []}
    t_nom = tech.corner("TT").temp_c
    explicit = {s["layer"]: s for s in grid.raw.get("stripes", ()) if "rsq_ohm" in s}
    for layer, w, pitch, direction, followpins in grid.stripes:
        if layer in explicit:
            # A layer above the process stack (a package-side thick redistribution or AP layer): its sheet
            # resistance is declared with its source, copper temperature coefficient.
            row = explicit[layer]
            rsq = float(row["rsq_ohm"]) * (1.0 + float(row["tcr_per_k"]) * ((t_nom if temp_c is None else temp_c) - t_nom))
            p = pitch * (1.0 if followpins else pitch_scale)
            g[direction].append(w / (rsq * p))
            continue
        lay = tech.layer(layer)
        if lay.width_um is None:
            raise ValueError(f"tech {tech.name} layer {layer} has no width: RPERSQ cannot be derived")
        rsq = lay.r_ohm_per_um * lay.width_um * (1.0 + lay.tcr_per_k * ((t_nom if temp_c is None else temp_c) - t_nom))
        p = pitch * (1.0 if followpins else pitch_scale)
        g[direction].append(w / (rsq * p))
    if not g["x"] or not g["y"]:
        raise ValueError(f"power grid {grid.name} needs stripes in both directions")
    return 1 / sum(g["x"]), 1 / sum(g["y"])


def _pad_mask(shape: str, size_um: float, xs, ys):
    import numpy as np

    if shape == "disk":
        return xs ** 2 + ys ** 2 <= (size_um / 2.0) ** 2
    if shape == "square":
        return (np.abs(xs) <= size_um / 2.0) & (np.abs(ys) <= size_um / 2.0)
    raise ValueError(f"pad shape {shape!r}: disk or square")


def cell_ir_drop(r_x: float, r_y: float, cell_x_um: float, cell_y_um: float, pad_shape: str, pad_um: float,
                 j_a_per_um2: float, *, landing: Optional[Tuple[float, float]] = None, refine: float = 1.0,
                 max_nodes: int = PDN_MAX_NODES) -> Dict[str, Any]:
    """Static drop of one net in a periodic pad cell: the pad (centred at the origin) feeds a uniform load of
    ``j_a_per_um2``. ``landing`` = (pitch_um, width_um) of the x-direction stripes the pad lands on, one of them
    through the pad centre: the pad then contacts the sheet only along those stripes' chords (without it, over its
    whole footprint). Returns the drop map (V, scaled-frame lattice, pad at index [0, 0]), its max and mean, the
    grid's resistive loss (W) and the lattice used. Exact for the discretised sheet; ``refine`` multiplies the
    lattice density (convergence checks)."""
    import numpy as np

    s = math.sqrt(r_y / r_x)                       # y' = s y
    r = math.sqrt(r_x * r_y)
    lx, ly = cell_x_um, cell_y_um * s               # scaled cell
    pad_min_scaled = pad_um * min(1.0, s)
    h = min(pad_min_scaled / PDN_PAD_NODES, min(lx, ly) / PDN_MIN_CELL_NODES) / refine
    if (lx / h) * (ly / h) > max_nodes:
        h = math.sqrt(lx * ly / max_nodes)
    nx, ny = max(PDN_MIN_CELL_NODES, int(round(lx / h))), max(PDN_MIN_CELL_NODES, int(round(ly / h)))
    hx, hy = lx / nx, ly / ny
    gx, gy = (hy / hx) / r, (hx / hy) / r          # edge conductances of the scaled lattice
    kx = 2.0 * (1.0 - np.cos(2.0 * np.pi * np.arange(nx) / nx))
    ky = 2.0 * (1.0 - np.cos(2.0 * np.pi * np.arange(ny) / ny))
    lam = gx * kx[:, None] + gy * ky[None, :]
    lam[0, 0] = np.inf
    ghat = 1.0 / lam                                 # Green's function (zero-mean) in Fourier space
    ix = np.arange(nx); ix = np.where(ix > nx // 2, ix - nx, ix) * hx
    iy = np.arange(ny); iy = np.where(iy > ny // 2, iy - ny, iy) * hy
    X, Y = np.meshgrid(ix, iy / s, indexing="ij")   # physical coordinates of every node
    mask = _pad_mask(pad_shape, pad_um, X, Y)
    if landing is not None:
        pitch, width = landing
        d = np.abs((Y + pitch / 2.0) % pitch - pitch / 2.0)
        mask &= d <= max(width, hy / s) / 2.0 + 1e-9
    if not mask.any():
        mask[0, 0] = True
    cidx = np.argwhere(mask)
    i_cell = j_a_per_um2 * cell_x_um * cell_y_um
    gfield = np.fft.ifft2(ghat).real                 # g(n) for a unit source at node 0
    dx = (cidx[:, 0][:, None] - cidx[:, 0][None, :]) % nx
    dy = (cidx[:, 1][:, None] - cidx[:, 1][None, :]) % ny
    m = len(cidx)
    a = np.zeros((m + 1, m + 1))
    a[:m, :m] = gfield[dx, dy]
    a[:m, m] = -np.ones(m)
    a[m, :m] = np.ones(m)
    rhs = np.zeros(m + 1)
    rhs[m] = i_cell
    sol = np.linalg.solve(a, rhs)
    q = np.zeros((nx, ny))
    q[cidx[:, 0], cidx[:, 1]] = sol[:m]
    v = np.fft.ifft2(np.fft.fft2(q) * ghat).real     # potential (up to a constant) of the pad currents
    drop = sol[m] - v                                # contact potential minus node potential
    drop[mask] = 0.0
    i_node = i_cell / (nx * ny)
    return {"drop_map_v": drop, "max_v": float(drop.max()), "mean_v": float(drop.mean()),
            "loss_w": float(i_node * drop.sum()), "i_cell_a": i_cell, "nodes": [nx, ny], "pad_nodes": int(m),
            "r_eff_ohm_sq": r, "anisotropy_s": s, "lattice_um": [hx, hy / s]}


def cell_ir_drop_closed_form(r_x: float, r_y: float, cell_x_um: float, cell_y_um: float, pad_shape: str,
                             pad_um: float, j_a_per_um2: float) -> float:
    """Hand formula (docs/POWER_DELIVERY.md), in the scaled frame (sheet r = sqrt(r_x r_y), density J / s): radial
    spreading from the pad (conformal radius a) into a strip as wide as the shorter cell side L1, then 1-D flow
    along the longer side L2 to the cell's far edge:
        dV_max = r I / (2 pi) ln(L1 / (2 pi a)) + r_x J L2^2 / 8,   I = J x cell area."""
    s = math.sqrt(r_y / r_x)
    l1, l2 = sorted((cell_x_um, cell_y_um * s))
    if pad_shape == "disk":
        a = pad_um / 2.0 * (1.0 + s) / 2.0          # ellipse (a, a s): conformal radius (A + B) / 2
    else:
        a = math.gamma(0.25) ** 2 / (4.0 * math.pi ** 1.5) * pad_um * (1.0 + s) / 2.0   # square, stretched alike
    i_cell = j_a_per_um2 * cell_x_um * cell_y_um
    return math.sqrt(r_x * r_y) * i_cell / (2.0 * math.pi) * math.log(l1 / (2.0 * math.pi * a)) \
        + r_x * j_a_per_um2 * l2 * l2 / 8.0


def bond_resistance_ohm(tech: TechSpec, kind: str, pitch_um: float, temp_c: Optional[float] = None) -> float:
    """One power bond or bump: the tech's vertical model, with its landing layer's copper tcr at ``temp_c``."""
    model = tech.bond_model(kind)
    r = model.parasitics(pitch_um).r_bond_ohm
    if temp_c is None:
        return r
    return r * _r_temp_scale(Corner("T", temp_c), tech.layer(model.landing_layer).tcr_per_k, tech.corner("TT").temp_c)


def power_pad_budget(tech: TechSpec, kind: str, pitch_um: float, power_density_w_mm2: float, *,
                     ir_budget_frac: float, vdd: Optional[float] = None, grid: Optional[PowerGrid] = None,
                     temp_c: Optional[float] = None, pitch_scale: float = 1.0) -> Dict[str, Any]:
    """Fewest power and ground pads, on a square sub-lattice of a ``kind`` pad array at ``pitch_um``, that hold the
    static supply collapse (VDD drop + VSS rise: grid spreading + pad resistance) within ``ir_budget_frac`` x vdd
    at a uniform ``power_density_w_mm2``. Returns the pad spacing, the P/G share of pad sites (the signal sites
    lost) and the resistive loss split by where it dissipates. Static only: first-droop L di/dt, electromigration
    and clock or repair lanes are not deducted, so the signal share is an upper bound."""
    grid = grid or load_power_grid()
    vdd = tech.vdd_nom if vdd is None else vdd
    if kind not in grid.pads:
        raise ValueError(f"power grid {grid.name} has no pad footprint for {kind!r}")
    pad = grid.pads[kind]
    pad_um = pad["size_over_pitch"] * pitch_um
    r_x, r_y = grid_sheet_resistance(tech, grid, temp_c, pitch_scale)
    j = power_density_w_mm2 / vdd * 1e-6            # A per um^2
    r_bond = bond_resistance_ohm(tech, kind, pitch_um, temp_c)
    budget = ir_budget_frac * vdd
    landing = grid.landing(pitch_scale)

    def collapse(k: int) -> Tuple[float, Dict[str, Any]]:
        cell = k * pitch_um
        c = cell_ir_drop(r_x, r_y, cell, cell, pad["shape"], pad_um, j, landing=landing)
        return 2.0 * (c["max_v"] + c["i_cell_a"] * r_bond), c

    # Each net's pads every k sites in x and y (VDD and VSS sub-lattices interleaved): P/G share 2 / k^2.
    lo = hi = PDN_SUBLATTICE_MIN
    if collapse(lo)[0] > budget:
        return {"feasible": False, "reason": f"even every other site as VDD/VSS leaves {collapse(lo)[0] * 1e3:.3g} mV "
                f"static collapse > budget {budget * 1e3:.3g} mV", "pitch_um": pitch_um, "kind": kind}
    while collapse(hi * 2)[0] <= budget and hi < PDN_SUBLATTICE_MAX:
        lo, hi = hi * 2, hi * 2
    hi = hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if collapse(mid)[0] <= budget else (lo, mid)
    v, c = collapse(lo)
    cell_mm2 = (lo * pitch_um) ** 2 * 1e-6
    loss_grid = 2.0 * c["loss_w"]
    loss_bond = 2.0 * c["i_cell_a"] ** 2 * r_bond
    p_cell = power_density_w_mm2 * cell_mm2
    return {
        "feasible": True, "kind": kind, "pitch_um": pitch_um, "pad_um": pad_um, "pad_shape": pad["shape"],
        "sites_per_pad_cell": lo, "pad_spacing_um": lo * pitch_um, "pg_site_fraction": 2.0 / lo ** 2,
        "signal_site_fraction_max": 1.0 - 2.0 / lo ** 2, "static_collapse_v": v, "budget_v": budget,
        "grid_drop_v": c["max_v"], "bond_drop_v": c["i_cell_a"] * r_bond, "r_bond_ohm": r_bond,
        "sheet_ohm_sq": [r_x, r_y], "current_per_pad_a": c["i_cell_a"],
        "loss_w_per_mm2": {"die_grid": loss_grid / cell_mm2, "bond": loss_bond / cell_mm2},
        "loss_fraction": (loss_grid + loss_bond) / p_cell if p_cell else 0.0,
        "lattice": {"nodes": c["nodes"], "pad_nodes": c["pad_nodes"]},
        "scope": ("static IR only (no first-droop L di/dt, no electromigration limit, no clock or repair lanes): "
                  "the P/G share is a lower bound and the signal share an upper bound"),
    }

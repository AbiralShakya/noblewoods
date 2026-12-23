"""Any wire or interface, from driver to receiver, as a linear network that is solved and not estimated.

    from vlsr.ideas.links import Line, Driver, Receiver, solve, wire_on_die, devices

    pair = Line(mm=10, ohm_per_mm=200, ff_per_mm=280)                           # one wire of a 90 nm pair, Mensink et al., JSSC 2010
    seen = solve(pair, Driver(ohm=100, volts=1.2, series_ff=311), Receiver(ff=10), gbps=1.25, wires=2)
    seen.eye_mv, seen.eye_ui, seen.arrival_ps, seen.toggle_pj                   # worst case over all bit patterns; energy drawn from the supply

A line is N sections of R, L and C, with half of the coupling to a neighbour on each side. The state equations x' = A x + B u are stepped with the exact exponential, so nothing
depends on a time step. ``link`` puts a solved line, its serializer and its clock into a Part for ``swap``.

``solve`` prices what it is given: a wire, its driver, a receiver. The circuits of a whole interface (serializer, sampler, clock, deskew) are 6 to 30 times that. ``interface`` has them as others measured them:

    phy = interface("ucie_a_3nm"); print(phy)                                   # 0.29 pJ a bit, what is in it and what is not
    swap(chip, "hbm_phy", as_is(interface("hbm3_4nm").part(), "hbm_phy", "why it may stand here"))
    machine("mine", parts=[..., interface("ucie_a_3nm").link("d2d", "1TB/s")], ...)

Not in it: skin effect and dielectric loss (use vlsr.stack.steps.interposer and .copper for centimetres above 10 Gb/s), and drivers that are not a resistance. Against ngspice with
real transistors: docs/results/ideas_circuits.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

_BITS = 256                                      # length of the random stream that prices a bit
_PER_BIT = 64                                    # points a bit at which the eye is looked at


@dataclass(frozen=True)
class Line:
    """One wire. ``ff_per_mm`` is all of its capacitance with quiet neighbours, ``coupling`` the share of it that goes to the two neighbours (half each)."""
    mm: float
    ohm_per_mm: float
    ff_per_mm: float
    coupling: float = 0.0
    eps_r: Optional[float] = None                # give it to have inductance: L = eps_r / (c^2 C), the wave travels at c / sqrt(eps_r)
    near_ff: float = 0.0                         # pad, bump, bond or ESD at the driver's end
    far_ff: float = 0.0                          # and at the receiver's


@dataclass(frozen=True)
class Driver:
    """A resistance between two rails. ``series_ff`` puts a capacitor behind it (a capacitive driver); ``supply`` is the rail the charge is drawn from where it is not ``volts``."""
    ohm: float
    volts: float                                 # swing at the driver's output, open circuit
    own_ff: float = 0.0                          # its diffusion
    series_ff: Optional[float] = None
    supply: Optional[float] = None               # e.g. an NMOS driver on 0.8 V that stops at 0.35: volts=0.35, supply=0.8
    gate_pj: float = 0.0                         # switching the driver's own gate and the stages before it, for each transition


@dataclass(frozen=True)
class Receiver:
    ff: float
    ohm: Optional[float] = None                  # to ground: a termination, or a current-sensing input
    needs_mv: float = 0.0                        # eye it must see: offset, noise and hysteresis
    needs_ui: float = 0.0                        # aperture and jitter, as a share of a bit
    pj: float = 0.0                              # each bit, data or not: a clocked sense amplifier
    toggle_pj: float = 0.0


@dataclass(frozen=True)
class Seen:
    gbps: float
    arrival_ps: float                            # half of the settled swing at the receiver, from the driver's switching
    eye_mv: float                                # worst case: every other bit and both neighbours at their worst
    eye_ui: float                                # width over which the eye is above the receiver's need
    swing_mv: float                              # settled swing at the receiver
    fixed_pj: float                              # a bit, whatever the data: static current and the receiver
    toggle_pj: float                             # for a transition
    parts_pj: Dict[str, float] = field(default_factory=dict)      # a random bit, by origin
    open: bool = True
    covers: str = "the wire, its driver and the receiver it was given; no serializer, sampling clock, deskew or clock recovery (whole interfaces: links.INTERFACES)"

    @property
    def random_pj(self) -> float:
        return self.fixed_pj + 0.5 * self.toggle_pj


def _expm(a: np.ndarray) -> np.ndarray:
    norm = max(np.abs(a).sum(axis=1).max(), 1e-300)
    k = max(0, int(math.ceil(math.log2(norm))) + 3)
    a, out, term = a / 2.0 ** k, np.eye(len(a)), np.eye(len(a))
    for n in range(1, 14):
        term = term @ a / n
        out += term
    for _ in range(k):
        out = out @ out
    return out


def _network(line: Line, driver: Driver, receiver: Receiver, sections: int):
    """x' = A x + B u for u = (own driver, both neighbours' drivers). Units ps, fF, kohm, V. States: node voltages of the wire, of one neighbour (the other is its mirror image), currents
    where there is inductance. Returns A, B, index of the driver node and of the far end."""
    n = sections
    two = line.coupling > 0
    first = 1 if driver.series_ff is not None else 0                      # node 0 is before the series capacitor
    nodes = first + n + 1
    width = nodes * (2 if two else 1)
    c, g, b = np.zeros((width, width)), np.zeros((width, width)), np.zeros((width, 2))
    each = line.ff_per_mm * line.mm / n
    share = np.full(n + 1, each)
    share[[0, -1]] /= 2
    for w in range(2 if two else 1):
        base = w * nodes
        for k in range(n + 1):
            i = base + first + k
            c[i, i] += share[k] + (line.near_ff if k == 0 else 0) + (line.far_ff + receiver.ff if k == n else 0)
            if two:                                                       # the wire sees two neighbours; a neighbour sees the wire and a quiet one beyond
                c[i, (1 - w) * nodes + first + k] -= share[k] * line.coupling * (1.0 if w == 0 else 0.5)
        if first:
            c[base, base] += driver.series_ff + max(driver.own_ff, 1e-3)
            c[base + 1, base + 1] += driver.series_ff
            c[base, base + 1] -= driver.series_ff
            c[base + 1, base] -= driver.series_ff
        else:
            c[base, base] += driver.own_ff
        g[base, base] += 1e3 / driver.ohm
        b[base, w] += 1e3 / driver.ohm
        if receiver.ohm is not None:
            g[base + nodes - 1, base + nodes - 1] += 1e3 / receiver.ohm
    r = line.ohm_per_mm * line.mm / n / 1e3
    pairs = [(base + first + k, base + first + k + 1) for base in ((0, nodes) if two else (0,)) for k in range(n)]
    if line.eps_r is None:
        for i, j in pairs:
            g[i, i] += 1 / r; g[j, j] += 1 / r; g[i, j] -= 1 / r; g[j, i] -= 1 / r
        inv = np.linalg.inv(c)
        return -inv @ g, inv @ b, 0, nodes - 1, nodes
    m = len(pairs)
    a, bb = np.zeros((width + m, width + m)), np.zeros((width + m, 2))
    inc = np.zeros((width, m))
    for q, (i, j) in enumerate(pairs):
        inc[i, q], inc[j, q] = -1, 1
    inv = np.linalg.inv(c)
    a[:width, :width], a[:width, width:], bb[:width] = -inv @ g, inv @ inc, inv @ b
    # L = (eps_r / c^2) C^-1 for each length of line: 1 / c^2 = 11.1265 ps^2 / mm^2. The two-line C is not symmetric after folding the mirror image, and need not be.
    per_mm = line.ff_per_mm * (np.array([[1, -line.coupling], [-line.coupling / 2, 1]]) if two else np.eye(1))
    l_inv = np.linalg.inv(11.1265 * line.eps_r * np.linalg.inv(per_mm)) / (line.mm / n)
    lines = 2 if two else 1
    big = np.kron(l_inv, np.eye(n))
    a[width:, :width] = -big @ inc.T
    a[width:, width:] = -r * big
    return a, bb, 0, nodes - 1, nodes


def _sections(line: Line, gbps: float) -> int:
    n = 24
    if line.eps_r is not None:                                            # five sections in the length a wave covers in a tenth of a bit
        n = max(48, int(math.ceil(line.mm * math.sqrt(line.eps_r) * 3.3356 / (100.0 / gbps) * 5)))
    return min(n, 160)


def solve(line: Line, driver: Driver, receiver: Receiver, gbps: float, *, wires: int = 1, dfe: int = 0, neighbours: str = "worst", bits: Optional[Sequence[int]] = None,
          price: bool = True) -> Seen:
    """The link at one rate. ``wires=2``: a differential pair, both wires driven, the receiver sees the difference. ``dfe`` later bits are subtracted by the receiver.
    ``neighbours``: worst (they switch against the wire), quiet (shielded, or twisted pairs). ``bits``: price this stream and not a random one. ``price=False``: the eye only, energies are 0."""
    if neighbours not in ("worst", "quiet"):
        raise ValueError("neighbours: worst or quiet")
    if wires not in (1, 2):
        raise ValueError("wires: 1 (single-ended) or 2 (differential)")
    if min(line.mm, line.ohm_per_mm, line.ff_per_mm, driver.ohm, driver.volts, gbps) <= 0 or not 0 <= line.coupling < 1:
        raise ValueError("a link needs positive length, resistance, capacitance, drive, swing and rate, and coupling in [0, 1)")
    ui, supply = 1e3 / gbps, driver.supply or driver.volts
    a, b, near, far, _ = _network(line, driver, receiver, _sections(line, gbps))
    size = len(a)
    # Add the integral of the driver node's voltage as a state, so the charge drawn in a step is exact, and the inputs as constant states.
    h = ui / _PER_BIT
    big = np.zeros((size + 3, size + 3))
    big[:size, :size], big[:size, size + 1:] = a, b
    big[size, near] = 1.0
    step = _expm(big * h)
    fine, inp = step[:size, :size], step[:size, size + 1:]
    charge_x, charge_u = step[size, :size], step[size, size + 1:]
    settled = np.linalg.solve(a, -b)                                      # what the nodes go to for a constant input
    if not np.all(np.isfinite(settled)) or driver.series_ff is not None and receiver.ohm is None:
        settled = np.zeros_like(b)                                        # through a capacitor the line holds what it was given
        settled[:, :] = _held(a, b)
    swing = settled[far, 0] * driver.volts

    def step_response(source, points):
        x, out = np.zeros(size), np.empty(points)
        for k in range(points):
            x = fine @ x + inp[:, source] * driver.volts
            out[k] = x[far]
        return out
    # Long enough for the slowest mode, at least 12 bits.
    modes = np.linalg.eigvals(a).real
    slow = -1 / modes[modes < -1e-9].max()
    count = int(min(max(12, math.ceil(8 * slow / ui) + 4), 400))
    s = step_response(0, count * _PER_BIT)
    pulse = s - np.concatenate([np.zeros(_PER_BIT), s[:-_PER_BIT]])
    arrival = _cross(big, size, far, driver.volts, s, swing / 2, h)
    cross = None
    if line.coupling > 0 and neighbours == "worst" and wires == 1:
        t = step_response(1, count * _PER_BIT)
        cross = t - np.concatenate([np.zeros(_PER_BIT), t[:-_PER_BIT]])
    heights = np.empty(_PER_BIT)
    table = pulse.reshape(count, _PER_BIT)                                # rows are bits, columns phases
    best = np.abs(table).argmax(axis=0)
    for phase in range(_PER_BIT):
        column, main = table[:, phase], best[phase]
        rest = np.abs(np.delete(column, range(main, min(main + 1 + dfe, count)))).sum()
        noise = np.abs(cross.reshape(count, _PER_BIT)[:, phase]).sum() if cross is not None else 0.0
        heights[phase] = column[main] - rest - noise
    heights = heights * 1e3 * wires
    eye, need = float(heights.max()), max(receiver.needs_mv, 0.0)
    width = float((heights > need).mean()) if eye > need else 0.0

    def drawn(stream):
        """pJ drawn from the supply over a stream, by the wire's driver, after one pass to settle."""
        x, total = np.zeros(size), 0.0
        for lap in range(2 if price else 0):
            total = 0.0
            for bit in stream:
                u = np.array([bit * driver.volts, 0.0])
                for _ in range(_PER_BIT):
                    if bit:
                        total += (driver.volts * h - charge_x @ x - charge_u @ u) / driver.ohm * 1e3 * supply      # V ps / ohm = 1e-12 C, in fC after the 1e3
                    x = fine @ x + inp @ u
        return total * 1e-3
    fixed = 0.5 * drawn([1] * 16) / 16 if receiver.ohm is not None else 0.0      # a held 1 draws, a held 0 does not
    if bits is not None:
        stream = [int(v) for v in bits]
        if not stream or set(stream) - {0, 1}:
            raise ValueError("bits: a sequence of 0 and 1")
    else:
        stream = list(np.random.default_rng(7).integers(0, 2, _BITS))
    toggles = sum(x != y for x, y in zip(stream, stream[1:] + stream[:1])) or 1
    # The complement wire of a pair draws for the opposite stream; over whole cycles the switching energy is the same.
    wire = max(drawn(stream) - 2 * fixed * sum(stream), 0.0) / toggles * wires
    toggle = wire + driver.gate_pj * wires + receiver.toggle_pj
    a_random = 0.5
    return Seen(gbps, float(arrival), eye, width, float(swing * 1e3 * wires), float(fixed * wires + receiver.pj), float(toggle),
                {"line": float(a_random * wire), "static": float(fixed * wires), "driver gates": a_random * driver.gate_pj * wires, "receiver": receiver.pj + a_random * receiver.toggle_pj},
                open=eye > need and width >= receiver.needs_ui)


def _held(a, b):
    """Voltages a floating line goes to after a unit step through a capacitor: the null space of A keeps the charge."""
    x, m = np.zeros((len(a), b.shape[1])), a
    slow = np.abs(np.linalg.eigvals(m).real)
    t = 40 / max(slow[slow > 1e-9].min(), 1e-9)
    big = np.zeros((len(a) + b.shape[1],) * 2)
    big[:len(a), :len(a)], big[:len(a), len(a):] = a, b
    x[:, :] = _expm(big * t)[:len(a), len(a):]
    return x


def _cross(big, size, far, volts, s, level, h):
    """When the step response passes ``level``: the interval from the coarse steps, then 64 fine ones inside it."""
    k = int(np.argmax(s >= level))
    if s[k] < level:
        return math.inf
    coarse, fine, u = _expm(big * h), _expm(big * h / 64), np.array([volts, 0.0])
    x = np.zeros(size)
    for _ in range(k):
        x = coarse[:size, :size] @ x + coarse[:size, size + 1:] @ u
    before = x[far]
    for j in range(64):
        x = fine[:size, :size] @ x + fine[:size, size + 1:] @ u
        if x[far] >= level:
            return (k + (j + (level - before) / (x[far] - before)) / 64) * h
        before = x[far]
    return (k + 1) * h


def fastest(line: Line, driver: Driver, receiver: Receiver, *, most: float = 100.0, least: float = 0.01, **how) -> float:
    """The highest rate in Gb/s at which the receiver still sees what it needs, by bisection. 0 if none."""
    works = lambda gbps: solve(line, driver, receiver, gbps, price=False, **how).open
    if not works(least):
        return 0.0
    lo, hi = least, most
    if works(hi):
        return hi
    while hi / lo > 1.01:
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if works(mid) else (lo, mid)
    return lo


# Devices ------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Devices:
    """What a link needs to know of a transistor technology: an inverter of size 1, a flip-flop, and the supply."""
    name: str
    node: float
    library: str
    volts: float
    ohm: float                                   # unit inverter, average of rise and fall, for 0.69 R C to be its delay
    in_ff: float
    own_ff: float
    flop_clock_pj: float                         # one flip-flop, one clock
    flop_data_pj: float                          # one flip-flop, one data transition
    flop_ps: float                               # clock to output plus setup
    leak_w: float                                # unit inverter
    um2: float = 0.8                             # layout area of a unit inverter
    flop_um2: float = 4.5
    source: str = ""
    crowbar_fj: Optional[Callable[..., float]] = field(default=None, repr=False)          # (size, input time constant ps, volts, output time constant ps): both transistors on while a slow edge passes

    @property
    def fo4_ps(self) -> float:
        return 0.69 * self.ohm * (self.own_ff + 4 * self.in_ff) * 1e-3


def devices(tech: str = "45nm_freepdk45_vtl", volts: Optional[float] = None, slow: float = 1.0) -> Devices:
    """Our characterized transistors. ``slow`` multiplies resistance: the corner's delay over typical (1.92 for these cards, docs/results/one_corner.md)."""
    from silicon.tech import load_tech
    t = load_tech(tech)
    v, u, ff = volts or t.vdd_nom, t.units, t.circuit("boundary_ff")
    return Devices(t.name, t.node_nm, "freepdk45_vtl" if t.name == "45nm_freepdk45_vtl" else t.name, v, t.r_unit_at(v) * slow, u.c_in_ff, u.gamma * u.c_in_ff,
                   ff["c_clk_ff"] * 1e-3 * v ** 2, 0.5 * ff["c_data_ff"] * 1e-3 * v ** 2, (t.timing.t_cq_fo4 + t.timing.t_setup_fo4) * t.fo4_at(v) * slow,
                   t.leak_power_uw(1.0, v) * 1e-6, ff["area_um2"] / 6 if ff.get("area_um2") else 0.8, ff.get("area_um2") or 4.5, t.source,
                   t.crowbar_fj)


def inverter(d: Devices, size: float, volts: Optional[float] = None, supply: Optional[float] = None) -> Driver:
    """An inverter of ``size`` units as a line driver, with the taper that drives it (effort 4: a third again of its gate). ``volts`` below the supply is a reduced-swing output."""
    v = d.volts
    return Driver(ohm=d.ohm / size, volts=volts or v, own_ff=d.own_ff * size, supply=supply or volts or v,
                  gate_pj=0.5 * size * (4 / 3 * d.in_ff + d.own_ff / 3) * 1e-3 * v ** 2)


def serializer(d: Devices, ratio: int, lanes_per_clock: float = 1.0, clock_ff: float = 0.0) -> Tuple[float, float]:
    """(pJ a bit whatever the data, pJ a transition) for turning ``ratio`` slow bits into one lane's and back: a tree of 2:1 stages at each end, one flip-flop a bit a stage and one to
    launch and capture, and a clock forwarded for every ``lanes_per_clock`` lanes on a wire of ``clock_ff`` that toggles at the bit rate (two edges a bit pair: C V^2 a bit pair)."""
    if ratio < 1 or 2 ** round(math.log2(ratio)) != ratio:
        raise ValueError("serializer ratio: a power of two")
    stages = round(math.log2(ratio)) + 1
    return 2 * stages * d.flop_clock_pj + 0.5 * clock_ff * 1e-3 * d.volts ** 2 / lanes_per_clock, 2 * stages * d.flop_data_pj


# A wire with repeaters ------------------------------------------------------------------------------------------------------------------------------------

def repeated(line: Line, d: Devices, size: float, every_mm: float, *, volts: Optional[float] = None, supply: Optional[float] = None, neighbours: str = "worst") -> Dict[str, float]:
    """A line cut into equal segments, an inverter of ``size`` before each. ``delay_ps`` is the whole line's, ``segment_ps`` one piece's: bits may follow each other, so the rate is that of
    one piece. ``toggle_pj``: wire, repeaters and their crowbar current for a transition with quiet neighbours. ``volts`` and ``supply``: a repeater between other rails than the devices' own."""
    n = max(1, math.ceil(line.mm / every_mm - 1e-9))
    piece = replace(line, mm=line.mm / n, near_ff=0.0, far_ff=0.0)
    drive, load = replace(inverter(d, size, volts, supply), gate_pj=0.0), Receiver(ff=d.in_ff * size)
    quiet, near = _segment_delay(piece, drive, load, "quiet"), _segment_delay(piece, drive, load, "quiet", far=False)
    delay = _segment_delay(piece, drive, load, neighbours) if neighbours != "quiet" else quiet
    v = drive.supply
    wire = 0.5 * (piece.ff_per_mm * piece.mm + load.ff + drive.own_ff) * 1e-3 * drive.volts * v          # settled between transitions
    crowbar = d.crowbar_fj(size, quiet / 0.69, drive.volts, near / 0.69) * 1e-3 if d.crowbar_fj else 0.0  # the edge arrives with the far end's time constant and the driver's own node leads it
    out = {"segments": n, "delay_ps": n * delay, "segment_ps": delay, "toggle_pj": n * (wire + crowbar) + 0.5 * size * d.in_ff / 3 * 1e-3 * d.volts ** 2, "crowbar_pj": n * crowbar,
           "leak_w": n * size * d.leak_w, "um2": n * size * d.um2}
    return {k: float(v) for k, v in out.items()}


def _segment_delay(line, driver, receiver, neighbours, far=True):
    """50% to 50% with both neighbours switching the other way at the same moment, or quiet. ``far=False``: at the driver's own end of the line."""
    a, b, start, end, _ = _network(line, driver, receiver, 24)
    far = end if far else start
    rate = np.abs(np.linalg.eigvals(a).real)
    h = 0.005 / max(rate[rate > 0].min(), 1e-12)
    big = np.zeros((len(a) + 2, len(a) + 2))
    big[:len(a), :len(a)], big[:len(a), len(a):] = a, b
    m, x = _expm(big * h), np.zeros(len(a))
    settle = np.linalg.solve(a, -b)
    own = settle[far, 0]
    if neighbours == "worst" and line.coupling > 0:
        x = settle[:, 1].copy()                                           # the neighbours start high and fall while the wire rises
    last, t = x[far], 0.0
    target = 0.5 * own
    for _ in range(20000):
        x = m[:len(a), :len(a)] @ x + m[:len(a), len(a):] @ np.array([1.0, 0.0])
        if x[far] >= target:
            return t + h * (target - last) / (x[far] - last)
        last, t = x[far], t + h
    raise ValueError("a segment that never reaches half its swing")


# To a part ------------------------------------------------------------------------------------------------------------------------------------------------

def link(name: str, line: Line, driver: Mapping[str, Driver], receiver: Mapping[str, Receiver], *, node: float, library: str, source: str, pitch_um: float, activity: float = 0.5,
         wires: int = 1, dfe: int = 0, neighbours: str = "worst", rate: Optional[float] = None, serializing: Tuple[float, float] = (0.0, 0.0), margin: float = 1.0, area_um2: float = 0.0,
         leakage_w: float = 0.0, flop_ps: float = 0.0, error: Optional[Mapping[str, float]] = None, assumes: Sequence[str] = (), synchronous: bool = False, bits_a_clock: Optional[int] = None):
    """A solved link as a Part for ``swap(chip, "bus" | "hbm_phy", ...)``.

    ``driver`` and ``receiver`` at ``typical`` and ``slow``. ``pitch_um``: edge or tracks one data lane takes, shields and complement included. ``rate``: price the energy at this rate (default:
    the slow corner's fastest). ``margin`` divides the fastest rate. ``synchronous``: one bit in flight, so arrival plus ``flop_ps`` must fit in a bit. ``bits_a_clock``
    (bus): what the serializer is built for; the arrays' clock then waits for the lane if it has to. Without it the lane carries as many whole bits a clock as its rate allows."""
    from vlsr.ideas.circuits import Part
    fastest_at = {}
    for corner in driver:
        f = fastest(line, driver[corner], receiver[corner], wires=wires, dfe=dfe, neighbours=neighbours)
        if f == 0:
            raise ValueError(f"{name}: at the {corner} corner no rate gives the receiver the {receiver[corner].needs_mv:g} mV it needs")
        if synchronous:
            f = min(f, 1e3 / (solve(line, driver[corner], receiver[corner], f, wires=wires, dfe=dfe, neighbours=neighbours).arrival_ps + flop_ps))
        fastest_at[corner] = f / margin
    seen = solve(line, driver["typical"], receiver["typical"], rate or min(fastest_at.values()), wires=wires, dfe=dfe, neighbours=neighbours)
    priced = "its wire, its driver, its receiver" + (" and the serializer it was given" if any(serializing) else "")
    left_out = ("" if any(serializing) else "serializer, ") + "sampling clock, deskew and clock recovery"
    return Part(name=name, node=node, library=library, source=source, assumes=(*assumes, f"the energy of {name} is {priced}; {left_out} are not in it"), error=dict(error or {}),
                values={"fixed_pj": seen.fixed_pj + serializing[0], "toggle_pj": seen.toggle_pj + serializing[1], "coupling_pj": 2 * seen.parts_pj["line"] * line.coupling, "activity": activity, "gbps": fastest_at, "pitch_um": pitch_um, "length_mm": line.mm,
                        "area_um2": area_um2, "leakage_w": leakage_w, "latency_ns": seen.arrival_ps / 1e3, "repeated": False, **({"bits_a_clock": bits_a_clock} if bits_a_clock else {})})


def wire_on_die(layer: str = "M8", mm: float = 7.25, tech: str = "45nm_freepdk45_vtl", tracks_apart: int = 1) -> Line:
    """One wire of our 45 nm metal, C from the field solution at the layer's own width and space. ``tracks_apart=2`` leaves a track free (or a shield) on each side."""
    from silicon.tech import load_tech
    m = load_tech(tech).metal[layer]
    ground, side = m.c_gnd_ff_per_um * 1e3, m.c_coup_each_ff_per_um * 1e3
    if tracks_apart == 1:
        return Line(mm, m.r_ohm_per_um * 1e3, ground + 2 * side, 2 * side / (ground + 2 * side))
    if tracks_apart != 2:
        raise ValueError("tracks_apart: 1 (neighbours on the next track) or 2 (a grounded shield between)")
    return Line(mm, m.r_ohm_per_um * 1e3, ground + 2 * side, 0.0)          # a shield is where the neighbour was: the same capacitance, to a quiet wire


# Whole interfaces, measured ---------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Interface:
    """An interface as somebody built and measured it: pJ for each bit that crosses, at full rate."""
    name: str
    kind: str                                    # hbm, die to die, bond
    pj: float
    gbps: Optional[float]                        # a wire, one direction
    mm: Optional[float]                          # of the channel it was measured over
    channel: str
    process: str
    node: float
    includes: str                                # as far as the source says
    leaves_out: str
    source: str
    evidence: str = "measured"                   # or vendor: a number on a slide, conditions not given
    error: float = 0.1

    def __str__(self) -> str:
        reach = f"{self.mm:g} mm of {self.channel}" if self.mm else self.channel
        rate = f" at {self.gbps:g} Gb/s a wire" if self.gbps else ""
        return (f"{self.name}: {self.pj:g} pJ a bit{rate}, {reach}, {self.process} ({self.evidence})\n  in it: {self.includes}\n  not in it: {self.leaves_out}\n  {self.source}")

    def part(self):
        """For ``swap(chip, "hbm_phy" | "bond", as_is(this, ...))``. The same energy whatever the data: sources give one number, mostly for random bits."""
        from vlsr.ideas.circuits import Part
        return Part(self.name, self.node, self.process, self.source, {"fixed_pj": self.pj, "toggle_pj": 0.0, "activity": 0.5}, {"fixed_pj": self.error},
                    (f"in it: {self.includes}; not in it: {self.leaves_out}",))

    def link(self, name: str, bandwidth, latency_ns: float = 0.0) -> Dict[str, Any]:
        """For the parts of ``machine``."""
        from vlsr.ideas.machine import link as wires
        return wires(name, bandwidth, pj_per_bit=self.pj, source=f"{self.name}: {self.source}", latency_ns=latency_ns)


_GRS = "Poulton et al., JSSC 54(1), 2019, doi 10.1109/jssc.2018.2875092, Table I"
_HC34 = "Gomes, Meteor Lake, Hot Chips 34, 2022, slide 9"
INTERFACES: Dict[str, Interface] = {i.name: i for i in (
    Interface("hbm3_4nm", "hbm", 0.29, 9.0, None, "HBM3 channel", "4 nm FinFET", 4, "the host's all-digital interface, supplies of 0.66 and 0.30 V", "the DRAM's end and the controller",
              "JSSC 2023, doi 10.1109/jssc.2023.3330485, abstract"),
    Interface("hbm3_intel4", "hbm", 0.5, 7.2, None, "embedded bridge", "Intel 4", 4, "the host's PHY: low-swing drivers without termination, receivers, deskew, clocks on a regulator of their own",
              "the DRAM's end and the controller", "IEEE Xplore 10900678, title and abstract"),
    Interface("parallel_32nm", "hbm", 1.4, 12.0, 19.0, "board", "32 nm SOI", 32, "both ends of 16 lanes with their clocking", "controller", "Dickson et al., JSSC 2015, doi 10.1109/JSSC.2015.2412688"),
    Interface("parallel_45nm", "hbm", 5.3, 10.0, 40.0, "silicon interposer", "45 nm SOI", 45, "both ends of 8 lanes, equalizers and clocking", "controller", "Dickson et al., JSSC 2012, doi 10.1109/jssc.2012.2185184"),
    Interface("lipincon_7nm", "die to die", 0.56, 8.0, 0.5, "silicon interposer", "7 nm", 7, "a parallel interface with forwarded clock, 0.3 V swing, no termination; the abstract does not itemize", "bus protocol",
              "Lin et al., JSSC 55(4), 2020, doi 10.1109/jssc.2019.2960207, abstract"),
    Interface("sbd_5nm", "die to die", 0.297, 25.2, 1.2, "on-chip wire built like an interposer's", "5 nm", 5, "a PHY with forwarded clock, both directions on one wire at a time, 0.75 V; the abstract does not itemize", "bus protocol",
              "Nishi et al., JSSC 58(4), 2023, abstract (research.nvidia.com)"),
    Interface("ucie_a_3nm", "die to die", 0.29, 16.0, None, "silicon interposer (CoWoS)", "3 nm", 3, "the UCIe advanced package link under full traffic; the abstract does not itemize", "protocol layer",
              "Melek et al., JSSC 2026, doi 10.1109/jssc.2026.3651425, abstract"),
    Interface("ucie_s_3nm", "die to die", 0.52, 16.0, None, "organic substrate, 5 to 25 mm", "3 nm", 3, "the UCIe standard package link; the abstract does not itemize", "protocol layer", "Melek et al., JSSC 2026, title"),
    Interface("ucie_32g_3nm", "die to die", 0.6, 32.0, None, "advanced package", "3 nm", 3, "a UCIe-compliant interface with clock gating", "protocol layer", "Lin et al., ISSCC 2025, 36.1, title"),
    Interface("grs_16nm", "die to die", 1.17, 25.0, 80.0, "package and board, 8.5 dB", "16 nm", 16, "all clocks, regulators and serializer logic of both ends (section I)", "bus protocol", _GRS),
    Interface("grs_28nm", "die to die", 0.54, 20.0, 4.5, "organic package", "28 nm", 28, "both ends, forwarded clock", "bus protocol", _GRS + ", column 12"),
    Interface("cnrz_28nm", "die to die", 0.94, 20.83, 12.0, "organic package", "28 nm", 28, "both ends, five bits on six wires", "bus protocol", _GRS + ", column 11"),
    Interface("emib", "die to die", 0.5, None, None, "embedded bridge, 45 to 55 um bumps", "Intel, process not given", 10, "not said", "not said", _HC34, "vendor", 0.5),
    Interface("foveros", "bond", 0.15, None, None, "microbumps, 25 to 50 um, face to face", "Intel, process not given", 10, "not said", "not said", _HC34, "vendor", 0.5),
    Interface("hybrid_12nm", "bond", 0.02, 2.4, None, "hybrid bond, 5.76 um", "12 nm", 12, "the 3D path of a mesh interconnect between two dies on one clock", "the mesh itself",
              "Sinha et al., IEDM 2020, doi 10.1109/iedm13553.2020.9372120, abstract"),
)}


def interface(name: str) -> Interface:
    """A measured interface by name."""
    if name not in INTERFACES:
        raise KeyError(f"no interface {name!r}; have " + "; ".join(f"{k}: {', '.join(i.name for i in INTERFACES.values() if i.kind == k)}" for k in ("hbm", "die to die", "bond")))
    return INTERFACES[name]

"""A circuit you characterized, put in place of one of ours, and followed to tokens per second and joules per token.

    from vlsr.ideas import Idea
    from vlsr.ideas.circuits import Part, follow, inside, installed, swap

    chip = "nw45_vlsr_realistic"
    ours = installed(chip)["mac:bf16"]                      # what the chip has: period, energy, clock, leakage, area of one cell, and where they come from
    mine = ours.but("my cell", source="my SPICE, run 12", period_ns={"typical": 2.6}, energy_pj=8.1, error={"energy_pj": 0.1, "period_ns": 0.05})
    print(follow(Idea("my cell", chip=lambda c: swap(c, "mac:bf16", mine)), "qwen3_0p6b", chip, phase="train_bwd", batch=1))

``follow`` says which block sets the clock before and after, what changed in the step, and how far the parts' own errors move the answer. ``ceiling`` says what the best imaginable
circuit in each place would bring: read it before you design one. The blocks and their units are in ``vlsr.circuit_parts.BLOCKS``.
"""
from __future__ import annotations

import copy
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vlsr.circuit_parts import BLOCKS, CORNERS, PartError
from vlsr.ideas import Comparison, Idea, applied, compare

BOLTZMANN_V = 8.617e-5                          # per kelvin


@dataclass(frozen=True)
class Part:
    """One copy of a circuit. ``values`` in the units of ``BLOCKS``; ``error`` one-sigma relative errors of any of them; ``library`` the transistor flavour or cell library it was
    characterized in. ``volts`` and ``law`` are needed only to move it to another supply."""
    name: str
    node: float
    library: str
    source: str
    values: Mapping[str, Any]
    error: Mapping[str, float] = field(default_factory=dict)
    assumes: Tuple[str, ...] = ()
    volts: Optional[float] = None
    celsius: Optional[float] = None
    law: Optional["Law"] = None

    def __getitem__(self, quantity: str) -> Any:
        if quantity not in self.values:
            raise KeyError(f"{self.name} states no {quantity} (has {', '.join(self.values)})")
        return self.values[quantity]

    def but(self, name: str, *, source: str, error: Optional[Mapping[str, float]] = None, assumes: Sequence[str] = (), **values: Any) -> "Part":
        """This part with some numbers changed. The rest are kept, and said to be."""
        kept = [k for k in self.values if k not in values]
        return replace(self, name=name, source=f"{source}. From {self.name}: {', '.join(kept)}" if kept else source, values={**self.values, **values},
                       error={**{k: v for k, v in self.error.items() if k in kept}, **(error or {})}, assumes=(*self.assumes, *assumes))

    def scaled(self, name: str, *, source: str, error: Optional[Mapping[str, float]] = None, assumes: Sequence[str] = (), **factors: float) -> "Part":
        """The same, by factors: ``ours.scaled("half", source=..., energy_pj=0.5)``."""
        return self.but(name, source=source, error=error, assumes=assumes, **{k: _times(self[k], f) for k, f in factors.items()})

    def busy_pj(self, corner: str = "typical", *, used: float = 1, standing: float = 1) -> float:
        """pJ of one period in which ``used`` copies work and ``standing`` copies leak: energy and clock of the first, leakage of the second over the period. For an SRAM, bits of a word and
        bits of the macro. A lower supply saves energy and lengthens the time everything leaks, so only this sum says whether it pays."""
        period = self["period_ns"][corner] if isinstance(self["period_ns"], Mapping) else self["period_ns"]
        if isinstance(self["energy_pj"], Mapping):
            raise ValueError(f"{self.name} states an energy for each operation ({', '.join(self['energy_pj'])}); busy_pj needs a part with one")
        return used * (self["energy_pj"] + self.values.get("idle_pj", 0.0)) + standing * self.values.get("leakage_w", 0.0) * period * 1e3

    def section(self) -> Dict[str, Any]:
        """As the chip file takes it."""
        plain = lambda v: {k: plain(x) for k, x in v.items()} if isinstance(v, Mapping) else v
        about = {"name": self.name, "node": self.node, "library": self.library, "source": self.source, "assumes": list(self.assumes), "error": dict(self.error)}
        about.update({k: v for k, v in (("volts", self.volts), ("celsius", self.celsius)) if v is not None})
        return {**about, **{k: plain(v) for k, v in self.values.items() if v is not None}}


def _times(value, factor):
    return {k: v * factor for k, v in value.items()} if isinstance(value, Mapping) else value * factor


def _plus(value, more, block):
    if isinstance(value, Mapping) != isinstance(more, Mapping):
        raise PartError(f"{block}: one of the two is stated by corner or operation and the other is not")
    if isinstance(value, Mapping):
        if missing := sorted(set(value) - set(more)):
            raise PartError(f"{block}: the cells are not characterized at {missing[0]!r}")
        return {k: v + more[k] for k, v in value.items()}
    return value + more


# Into a chip --------------------------------------------------------------------------------------------------------------------------------------------------

def swap(chip: Mapping[str, Any], block: str, part: Part, *, die: Optional[str] = None) -> Dict[str, Any]:
    """The chip file with ``part`` in place of ``block``. ``die``: fixed keeps the outline (blocks that no longer fit are refused), fit lets it follow the blocks, and the wires across it."""
    if not isinstance(part, Part):
        raise TypeError(f"swap takes a Part, not {type(part).__name__}")
    chip = copy.deepcopy(dict(chip))
    if "hardware" in chip and "chip" not in chip:                   # a published preset, by name or whole
        from vlsr.circuit_parts import check, on_a_published_chip
        from vlsr.design import _hardware
        from pathlib import Path
        hw = chip["hardware"]
        hw = _hardware(copy.deepcopy(hw), Path.cwd()) if "extends" in hw else hw
        on_a_published_chip(hw, check({"die": die or "fixed", "parts": {block: part.section()}}))
        return {**chip, "hardware": hw}
    section = chip.setdefault("circuits", {})
    section["parts"] = {**(section.get("parts") or {}), block: part.section()}
    if die:
        section["die"] = die
    from vlsr.circuit_parts import check
    check(section)                                                 # a wrong name or unit is an error here, not ten seconds later
    return chip


def _spec(chip: Any) -> Dict[str, Any]:
    import yaml
    from vlsr import api, bundled
    data = api._read(bundled.chip(chip) if isinstance(chip, str) else chip)[0]
    if data is None or not api._is_chip_spec(data):
        raise PartError(f"{chip!r} is a published chip: which of its blocks sets the clock, and what each has, is not published. swap can change what a multiply-add (mac:<format>) or the "
                        "HBM interface (hbm_phy) costs there; the blocks of our own designs can be read")
    return yaml.safe_load(yaml.safe_dump(dict(data)))


def compiled(chip: Any) -> Dict[str, Any]:
    """The blocks of a design as the engine compiled them, their periods at the chip's corner, and what the parts did to the die. A few seconds, no model needed."""
    from vlsr import bundled, circuit_parts, cli_input
    from vlsr.chipspec import compile_chip, runner
    spec = _spec(chip)
    spec["circuits"] = {**(spec.get("circuits") or {})}
    links = runner.inspect(compile_chip(spec), cli_input.check_model(bundled.model("smollm2_135m")))["links"]
    record = circuit_parts.last()
    if (bus := record["blocks"].get("bus")) and (row := next((v for k, v in _named(links) if k.endswith("controller_to_bank")), None)):
        bus.update(fixed_pj=row["fixed_pj_per_bit"], toggle_pj=row["switching_pj_per_toggle"], coupling_pj=row["coupling_pj_per_toggle"], activity=row["activity"], latency_ns=row["latency_ns"])
    return record


def _named(rows):
    return rows.items() if isinstance(rows, Mapping) else ((r["name"], r) for r in rows)


def installed(chip: Any) -> Dict[str, Part]:
    """The blocks a chip has now, each as a Part that ``swap`` would put back unchanged."""
    from vlsr.array_corrections import CORNER, LIBRARY_NS
    record, out = compiled(chip), {}
    corner = record["corner"]
    for block, own in record["blocks"].items():
        values = {k: own[k] for k in BLOCKS[block][2] if own.get(k) is not None}
        if "period_ns" in values:
            values["period_ns"] = {"slow": own["period_ns"]} if corner in LIBRARY_NS else {"typical": own["period_ns"] / CORNER.get(corner, 1.0)}
        values.pop("gbps", None)
        if isinstance(values.get("energy_pj"), Mapping):             # an operation measured a hair below the idle clock stays the engine's
            values["energy_pj"] = {op: pj for op, pj in values["energy_pj"].items() if pj >= 0}
        library = BLOCKS[block][1]
        out[block] = Part(f"ours, {block}", record["node"], "asap7" if record["node"] == 7 and library != "any" else library, f"{BLOCKS[block][0]}, as compiled in this chip", values)
        if row := record["parts"].get(block):                        # a part already there: its numbers, and ours for what it does not state
            out[block] = Part(row["name"], row["node"], row["library"], row["source"], {**values, **{k: v for k, v in row.items() if k in BLOCKS[block][2]}}, row["error"], tuple(row["assumes"]),
                              row.get("volts"), row.get("celsius"))
    return out


@dataclass(frozen=True)
class Clock:
    """What must fit in one clock of the arrays, longest first, at the corner the chip is clocked at."""
    corner: str
    periods_ns: Tuple[Tuple[str, float], ...]

    @property
    def set_by(self) -> str:
        return self.periods_ns[0][0]

    @property
    def period_ns(self) -> float:
        return self.periods_ns[0][1]

    def __str__(self) -> str:
        return f"{self.period_ns:.3f} ns, set by {self.set_by}; then " + ", ".join(f"{name} {ns:.3f}" for name, ns in self.periods_ns[1:]) + f" (corner: {self.corner})"


NOT_TIMED = "weight loader, accumulators and controllers were not timed on their own, so they are not in the list"


def clock(chip: Any) -> Clock:
    record = compiled(chip)
    return Clock(record["corner"], tuple(sorted(record["domain_ns"].items(), key=lambda kv: -kv[1])))


# Parts from parts ---------------------------------------------------------------------------------------------------------------------------------------------

def inside(block: Part, old: Part, new: Part, *, count: float, on_path: float, count_error: float = 0.0, name: Optional[str] = None) -> Part:
    """``block`` with ``count`` cells ``old`` exchanged for ``new``, ``on_path`` of them in series on its longest path (0.5 for half a cell's delay). By difference: what is not in the
    cells stays. Both cells must come from the block's library and state the same quantities at the same corners. ``count_error``: how well you know the count, relative, one sigma."""
    for cell in (old, new):
        if (cell.node, cell.library) != (block.node, block.library):
            raise PartError(f"{cell.name} is characterized in {cell.library} at {cell.node:g} nm and {block.name} in {block.library} at {block.node:g} nm: carry it over first (carried)")
    if count <= 0 or on_path < 0:
        raise ValueError("count is the number of cells exchanged, on_path how many of them the longest path goes through")
    values = dict(block.values)
    if set(new.values) != set(old.values):
        raise PartError(f"{old.name} and {new.name} must state the same quantities: {sorted(set(new.values) ^ set(old.values))}")
    error = dict(block.error)
    for key in new.values:
        if key not in values:
            raise PartError(f"{block.name} states no {key} to change")
        times = on_path if key == "period_ns" else count
        a, b = _times(new[key], times), _times(old[key], -times)
        if key == "period_ns":
            a, b = ({c: v for c, v in x.items() if c in values[key]} for x in (a, b))
        if isinstance(values[key], Mapping) and not isinstance(a, Mapping):     # the lane: every operation of the multiply-add
            from vlsr.circuit_parts import FMA_OPS
            a, b = ({op: x if op in FMA_OPS else 0.0 for op in values[key]} for x in (a, b))
        was = values[key]
        values[key] = _plus(_plus(was, a, block.name), b, block.name)
        low = min(values[key].values()) if isinstance(values[key], Mapping) else values[key]
        if low <= 0:
            raise PartError(f"{block.name}: exchanging {count:g} cells leaves {low:.3g} for {key}: it cannot hold that many")
        size = lambda v: v.get("fma", max(v.values())) if isinstance(v, Mapping) else v
        spread = math.hypot(size(a) * new.error.get(key, 0.0), size(b) * old.error.get(key, 0.0), size(was) * block.error.get(key, 0.0),
                            (size(a) + size(b)) * (0.0 if key == "period_ns" else count_error)) / size(values[key])
        if spread:
            error[key] = spread
    return replace(block, name=name or f"{block.name} with {new.name}", values=values, error=error, assumes=(*block.assumes, *old.assumes, *new.assumes),
                   source=f"{block.source}; {count:g} cells {old.name} ({old.source}) exchanged for {new.name} ({new.source}), {on_path:g} on the longest path")


def carried(part: Part, *, here: Part, there: Part, spread: float = 0.0) -> Part:
    """``part``, characterized where ``there`` was, as it would be where ``here`` was. ``here`` and ``there`` are the same yardstick circuit characterized in both places; each quantity
    moves by their ratio. ``spread``: how much that ratio differs from circuit to circuit (one sigma), if you measured it with more than one."""
    if (part.node, part.library) != (there.node, there.library):
        raise PartError(f"{part.name} is from {part.library} at {part.node:g} nm; the yardstick there is from {there.library} at {there.node:g} nm")
    values, error = {}, {}
    for key, value in part.values.items():
        if key in ("registers", "activity", "repeated", "bits_a_clock"):
            values[key] = value
            continue
        if key not in here.values or key not in there.values:
            raise PartError(f"the yardstick {here.name} states no {key}: characterize it in both places, or leave {key} out of the part")
        if isinstance(value, Mapping):
            if missing := sorted(set(value) - (set(here[key]) & set(there[key]) if isinstance(here[key], Mapping) else set(value))):
                raise PartError(f"the yardstick {here.name} is not characterized at {missing[0]!r}")
            ratio = {c: here[key][c] / there[key][c] if isinstance(here[key], Mapping) else here[key] / there[key] for c in value}
            values[key] = {c: v * ratio[c] for c, v in value.items()}
        else:
            values[key] = value * here[key] / there[key]
        error[key] = math.sqrt(sum(e ** 2 for e in (part.error.get(key, 0.0), here.error.get(key, 0.0), there.error.get(key, 0.0), spread)))
    return replace(part, node=here.node, library=here.library, values=values, error={k: v for k, v in error.items() if v}, volts=here.volts, celsius=here.celsius, law=here.law,
                   assumes=(*part.assumes, f"{part.name} was carried from {part.library}, {part.node:g} nm, by the ratio of {there.name} there to {here.name} here"),
                   source=f"{part.source}; carried with the yardstick {here.source} over {there.source}")


def by_pitch(part: Part, *, node: float, library: str, gate_nm: float, metal_nm: float, volts: float, from_gate_nm: float = 190.0, from_metal_nm: float = 140.0) -> Part:
    """Where no yardstick exists: capacitance with sqrt(gate pitch x metal pitch), energy with that and V^2, area with the product. The rule of vlsr.node_scaling, for any node. Delay and leakage
    do not follow from pitch, so they are left out. Checked on two measured FP32 multiply-adds, it was 4% high at 28 nm and 30% low at 32 (docs/results/ideas_circuits.md); that is its error."""
    if part.volts is None and "volts" not in part.__dict__:
        raise PartError(f"{part.name}: give volts")
    c = math.sqrt(gate_nm * metal_nm / (from_gate_nm * from_metal_nm))
    v = (volts / (part.volts or 1.1)) ** 2
    factor = {**{k: c * v for k in ("energy_pj", "write_pj", "idle_pj")}, "area_um2": c * c}
    values = {k: _times(x, factor[k]) for k, x in part.values.items() if k in factor and x is not None}
    values.update({k: x for k, x in part.values.items() if k == "registers"})
    return replace(part, node=node, library=library, values=values, volts=volts, error={k: math.hypot(part.error.get(k, 0.0), 0.3) for k in values if k in factor}, law=None,
                   assumes=(*part.assumes, f"{part.name} moved from {part.node:g} to {node:g} nm by pitch and supply: a rule, not a characterization"),
                   source=f"{part.source}; {part.node:g} to {node:g} nm by pitch: C x {c:.3f}, V^2 x {v:.3f}")


def on_real_data(part: Part, block: str) -> Part:
    """A multiply-add whose energy was taken with random operands, as it would be with a model's own: by the ratio our routed cell of the same format showed (BF16 +1.5%, INT8 -6.6%)."""
    from vlsr.backends import openroad
    fmt = block.removeprefix("mac:")
    routed = next((b for b in openroad.block_library()["blocks"] if b["format"] == fmt), None)
    if not block.startswith("mac:") or routed is None:
        raise PartError(f"{block}: random and real operands were compared for mac:int8 and mac:bf16")
    ratio = routed["measured"]["real"]["energy_pj_per_mac"] / routed["measured"]["random"]["energy_pj_per_mac"]
    return replace(part, values={**part.values, "energy_pj": part["energy_pj"] * ratio}, source=f"{part.source}; random to real operands x {ratio:.3f}, as our routed {fmt} cell")


def as_is(part: Part, block: str, why: str, *, node: float = 45) -> Part:
    """``part`` in a chip of another library or node, unchanged, because you say it may. The reason is printed with every result."""
    if not why.strip():
        raise ValueError("as_is needs the reason")
    library = BLOCKS[block][1] if block in BLOCKS else None
    if library is None:
        raise PartError(f"no block {block!r} (have {', '.join(BLOCKS)})")
    return replace(part, node=node, library=part.library if library == "any" else library if node == 45 else "asap7",
                   assumes=(*part.assumes, f"{part.name}, from {part.library} at {part.node:g} nm, stands in a {node:g} nm chip as it is: {why}"))


def among(part: Part, copies: float, sigma: float, good: float = 0.99) -> Part:
    """The slowest of ``copies`` whose delay spreads by ``sigma`` (relative, random from copy to copy) must still make the clock, in a share ``good`` of the chips."""
    if copies < 1 or sigma < 0 or not 0 < good < 1:
        raise ValueError("copies >= 1, sigma >= 0 and good between 0 and 1")
    z = tail(copies, good)
    return replace(part, values={**part.values, "period_ns": _times(part["period_ns"], 1 + z * sigma)},
                   source=f"{part.source}; slowest of {copies:,.0f} at {good:.0%} yield: {z:.2f} sigma of {sigma:.2%}")


def tail(copies: float, good: float = 0.99) -> float:
    """How many sigma the worst of ``copies`` independent copies is out, with probability ``good`` that none is worse (one side)."""
    miss = -math.expm1(math.log(good) / copies)                    # 1 - good^(1/copies), without losing digits
    return -NormalDist().inv_cdf(miss)


# Supply -------------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Law:
    """Delay, energy and leakage of a circuit against its supply. Drive current ln^a(1 + exp((V - vt) / (a n kT/q))): exponential below threshold, (V - vt)^a above it."""
    vt: float
    a: float
    n: float
    dibl: float                                 # threshold lowered per volt of drain voltage
    celsius: float = 25.0
    source: str = ""
    error: float = 0.0                          # relative, one sigma, of delay at the far end of the fitted range
    low: float = 0.3                            # volts the law was fitted over
    high: float = 1.1

    @property
    def nkt(self) -> float:
        return self.n * BOLTZMANN_V * (self.celsius + 273.15)

    def current(self, volts: float) -> float:
        x = (volts - self.vt) / (self.a * self.nkt)
        return (x if x > 40 else math.log1p(math.exp(x))) ** self.a

    def delay(self, volts: float, nominal: float) -> float:
        """Over the delay at ``nominal``."""
        return volts / nominal * self.current(nominal) / self.current(volts)

    def leakage(self, volts: float, nominal: float) -> float:
        """Power, over that at ``nominal``."""
        return volts / nominal * math.exp(self.dibl * (volts - nominal) / self.nkt)

    def worst_of(self, copies: float, sigma_mv: float, good: float = 0.99) -> "Law":
        """An array waits for its weakest cell: the threshold ``tail`` sigma up."""
        z = tail(copies, good)
        return replace(self, vt=self.vt + z * sigma_mv / 1e3, source=f"{self.source}; weakest of {copies:,.0f} cells, {z:.2f} sigma of {sigma_mv:g} mV")


def fit_law(points: Sequence[Tuple[float, float]], *, celsius: float = 25.0, dibl: float = 0.1, n: Optional[float] = None, source: str = "") -> Law:
    """A law through measured (volts, delay) points: ``vt`` and ``a``, and ``n`` where the points go within 0.15 V of threshold. Two points fix ``a`` = 1.3 and fit ``vt``."""
    import numpy as np
    pts = sorted((float(v), float(d)) for v, d in points)
    if len(pts) < 2 or min(min(p) for p in pts) <= 0:
        raise ValueError("fit_law needs at least two (volts, delay) points, both positive")
    nominal, best = pts[-1], None
    exponents = np.arange(1.0, 2.01, 0.02) if len(pts) > 2 else [1.3]
    slopes = [n] if n else np.arange(1.1, 2.41, 0.05) if len(pts) > 3 else [1.5]
    for a in exponents:
        for slope in slopes:
            for vt in np.arange(0.1, pts[0][0] + 0.3, 0.005):
                law = Law(float(vt), float(a), float(slope), dibl, celsius)
                miss = [math.log(law.delay(v, nominal[0]) / (d / nominal[1])) for v, d in pts]
                rms = math.sqrt(sum(m * m for m in miss) / len(miss))
                if best is None or rms < best[0]:
                    best = rms, law
    rms, law = best
    return replace(law, source=source or f"fitted to {len(pts)} points", error=rms, low=pts[0][0], high=nominal[0])


# Our 45 nm low-threshold transistors: 11 points from 0.3 to 1.1 V, 0.8% rms, 25 C (repro/ideas_circuits/supply_law.py).
VTL = Law(0.35, 1.12, 1.85, 0.131, source="ngspice, FreePDK45 low-threshold cards, inverter at fanout 4", error=0.008)
SHIFTER = {"pj": 0.0066, "ns": {"typical": 0.034, "slow": 0.066}}       # cross-coupled, 1.0 to 1.1 V, a transition (docs/results/one_corner.md, section 4)


def supply(part: Part, volts: float, *, law: Optional[Law] = None, shifted: float = 0.0) -> Part:
    """``part`` on its own supply: slower by its law, energy and clock by V^2, leakage by its law. ``shifted``: bits that cross a level shifter for each operation."""
    law = law or part.law
    if law is None or part.volts is None:
        raise PartError(f"{part.name}: give volts and a law (Law, fit_law), or the points to fit one")
    if not law.low - 1e-9 <= volts <= law.high * 1.1 + 1e-9:
        raise PartError(f"{part.name}: the law holds from {law.low:g} to {law.high:g} V, not at {volts:g}")
    slower, energy = law.delay(volts, part.volts), (volts / part.volts) ** 2
    values = dict(part.values)
    for key in values:
        if key == "period_ns":
            values[key] = {c: v * slower + (SHIFTER["ns"][c] if shifted else 0.0) for c, v in values[key].items()}
        elif key in ("energy_pj", "write_pj", "idle_pj", "fixed_pj", "toggle_pj", "coupling_pj"):
            values[key] = _times(values[key], energy)
        elif key == "leakage_w":
            values[key] *= law.leakage(volts, part.volts)
        elif key == "gbps":
            values[key] = _times(values[key], 1 / slower)
    if shifted:
        more = 0.5 * shifted * SHIFTER["pj"]
        values["energy_pj"] = {op: v + more for op, v in values["energy_pj"].items()} if isinstance(values["energy_pj"], Mapping) else values["energy_pj"] + more
    error = {**part.error, "period_ns": math.hypot(part.error.get("period_ns", 0.0), law.error)} if law.error and "period_ns" in values else part.error
    return replace(part, name=f"{part.name} at {volts:g} V", volts=volts, law=law, values=values, error=error,
                   source=f"{part.source}; from {part.volts:g} to {volts:g} V: delay x {slower:.3f}, energy x {energy:.3f} ({law.source})")


def slowed_to(part: Part, period_ns: float, corner: str = "typical", **how: Any) -> Part:
    """``part`` at the lowest supply that still makes ``period_ns`` at ``corner``: a block that is not the slowest, traded along its own energy-delay curve."""
    law = how.get("law") or part.law
    if law is None or part.volts is None:
        raise PartError(f"{part.name}: give volts and a law")
    fits = lambda v: supply(part, v, **how)["period_ns"][corner] <= period_ns
    if not fits(part.volts):
        raise PartError(f"{part.name} needs {part['period_ns'][corner]:.4g} ns at {part.volts:g} V already; it cannot be slowed to {period_ns:.4g}")
    lo, hi = law.low, part.volts
    if fits(lo):
        return supply(part, lo, **how)
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
    return supply(part, hi, **how)


# The answer ---------------------------------------------------------------------------------------------------------------------------------------------------

@contextmanager
def _without_ranges():
    """Leave out the replays that price every default at both ends: they do not touch the step, and take most of a run."""
    from vlsr import estimate_range
    saved = estimate_range.estimate_range
    estimate_range.estimate_range = lambda *a, **k: {}
    try:
        yield
    finally:
        estimate_range.estimate_range = saved


_jobs: List[Any] = []


def _run_job(k):
    model, chip, step, point = _jobs[k]
    from vlsr import export
    try:
        with _without_ranges(), applied(*((step,) if step else ())):
            from vlsr.same_traffic import idle_w
            report = export.capture(model, chip, **point)[0]
            return {**report["summary"], "idle_w": idle_w(report["background"].get("by_component_w"))}, None
    except Exception as e:                      # a part that no longer fits at one end is an answer, not a crash
        return None, f"{type(e).__name__}: {e}"


def runs(jobs: Sequence[Tuple[str, Any, Any, Mapping[str, Any]]], workers: Optional[int] = None, told=None) -> List[Tuple[Optional[Dict[str, Any]], Optional[str]]]:
    """Steps on several chips at once: (summary, None) or (None, why it was refused), in order. ``told(done, all)`` is called as they finish."""
    import multiprocessing
    global _jobs
    told = told or (lambda done, all: None)
    _jobs = list(jobs)
    n = min(len(_jobs), workers or os.cpu_count() or 1)
    try:
        if n <= 1:
            return [(_run_job(k), told(k + 1, len(_jobs)))[0] for k in range(len(_jobs))]
        with multiprocessing.get_context("fork").Pool(n) as pool:
            return [(x, told(k + 1, len(_jobs)))[0] for k, x in enumerate(pool.imap(_run_job, range(len(_jobs)), chunksize=1))]
    finally:
        _jobs = []


def _resolved(model, chip):
    from vlsr import bundled, cli_input
    return cli_input.check_model(bundled.model(str(model))), bundled.chip(chip) if isinstance(chip, str) else chip


@dataclass
class Answer:
    comparison: Comparison
    before: Optional[Clock]
    after: Optional[Clock]
    parts: Dict[str, Dict[str, Any]]
    errors: List[Dict[str, Any]]                # one row for each quantity of each part, at minus and plus one sigma

    def rows(self) -> List[Dict[str, Any]]:
        return self.comparison.rows()

    def between(self, what: str) -> Tuple[float, float]:
        """The after value one sigma down and up: the moves of all quantities, each side added in squares."""
        value = next(r["after"] for r in self.rows() if r["part"] == "step" and r["what"] == what)
        down = up = 0.0
        for row in self.errors:
            moves = [row[side][what] - value for side in ("low", "high") if row[side]]
            down, up = down + min(0.0, *moves, 0.0) ** 2, up + max(0.0, *moves, 0.0) ** 2
        return value - math.sqrt(down), value + math.sqrt(up)

    def __str__(self) -> str:
        lines = [str(self.comparison)]
        if self.before:
            lines += [f"clock before: {self.before}", f"clock after:  {self.after}", f"  ({NOT_TIMED})"]
        if self.errors:
            for what in ("tokens_per_s", "j_per_token"):
                row = next(r for r in self.rows() if r["part"] == "step" and r["what"] == what)
                lo, hi = self.between(what)
                lines.append(f"{what}: {row['before']:.4g} before; after {row['after']:.4g}, one sigma of the parts' own errors {lo:.4g} to {hi:.4g}")
                if abs(row["ratio"] - 1) < 1e-6:
                    lines.append("  nothing changes: the step does not wait for this circuit" if what == "tokens_per_s" else "  nothing changes")
                elif lo <= row["before"] <= hi:
                    lines.append("  the change is inside the error of the parts: this does not show that the circuit helps")
        for refused in (r for r in self.errors if not (r["low"] and r["high"])):
            lines.append(f"  {refused['block']} {refused['quantity']}: refused at one end of its error: {refused['why']}")
        return "\n".join(lines + [f"assumes: {a}" for p in self.parts.values() for a in p["assumes"]])


def follow(idea: Idea, model: str, chip: Any, *, phase: str = "decode", batch: int = 1, context: int = 4096, errors: bool = True, workers: Optional[int] = None) -> Answer:
    """``compare``, with the clock's limits before and after and the parts' errors carried to the step."""
    model, chip = _resolved(model, chip)
    point = dict(phase=phase, batch=batch, context=context)
    if idea.chip is None:
        raise ValueError("follow is for ideas that change the chip; use compare for one that only changes the step")
    with _without_ranges():
        found = compare(idea, model, chip, **point)
    try:
        spec = _spec(chip)
    except PartError:
        return Answer(found, None, None, {}, [])
    edited = idea.chip(copy.deepcopy(spec))
    parts = (edited.get("circuits") or {}).get("parts") or {}
    rows = [{"block": b, "part": p["name"], "quantity": q, "sigma": e} for b, p in parts.items() for q, e in (p.get("error") or {}).items() if e] if errors else []
    jobs = []
    for row in rows:
        for sign in (-1, 1):
            moved = copy.deepcopy(edited)
            part = moved["circuits"]["parts"][row["block"]]
            part[row["quantity"]] = _times(part[row["quantity"]], max(1 + sign * row["sigma"], 1e-3))
            jobs.append((model, moved, idea.step, point))
    seen = runs(jobs, workers)
    for k, row in enumerate(rows):
        (row["low"], why), (row["high"], other) = seen[2 * k:2 * k + 2]
        row["why"] = why or other
    return Answer(found, clock(spec), clock(edited), parts, rows)


# How well our own blocks are known: relative, one sigma, from what they were compared with (docs/results/ideas_circuits.md, objection 3).
OURS = {
    "mac:bf16": {"energy_pj": 0.3, "idle_pj": 0.2, "leakage_w": 0.5}, "mac:int8": {"energy_pj": 0.3, "idle_pj": 0.2, "leakage_w": 0.5}, "lane": {"energy_pj": 0.3, "idle_pj": 0.2, "leakage_w": 0.5},
    "sram": {"energy_pj": 0.3, "leakage_w": 0.5}, "bus": {"toggle_pj": 0.2}, "hbm_phy": {"toggle_pj": 1.0},
}


def robust(idea: Idea, model: str, chip: Any, *, phase: str = "decode", batch: int = 1, context: int = 4096, ours: Mapping[str, Mapping[str, float]] = OURS, workers: Optional[int] = None) -> Dict[str, Any]:
    """Does the idea's gain survive our own errors? Every quantity of the blocks the idea leaves alone is moved by a sigma, in the chip before and after, and the ratio of the two is taken again.
    ``speed`` and ``energy``: the ratio, its two ends with all moves added in squares, and the quantity that moves it most."""
    model, chip = _resolved(model, chip)
    before, have, record, point = _spec(chip), installed(chip), compiled(chip), dict(phase=phase, batch=batch, context=context)
    after = idea.chip(copy.deepcopy(before))
    touched = set((after.get("circuits") or {}).get("parts") or {})
    parts = {b: _bus_as_it_is(p, record) if b == "bus" else p for b, p in have.items() if b in ours and b not in touched}
    moves = [(b, q, e * sign) for b in parts for q, e in ours[b].items() for sign in (-1, 1)]
    jobs = [(model, before, None, point), (model, after, idea.step, point)]
    for b, q, e in moves:
        moved = parts[b].scaled(f"{b}, {q} {e:+.0%}", source="our own error", **{q: max(1 + e, 1e-6)}, **({"coupling_pj": max(1 + e, 1e-6)} if q == "toggle_pj" and "coupling_pj" in parts[b].values else {}))
        jobs += [(model, swap(before, b, moved), None, point), (model, swap(after, b, moved), idea.step, point)]
    seen = runs(jobs, workers)
    if why := next((w for _, w in seen if w), None):
        raise ValueError(why)
    ratio = lambda k, key: seen[k + 1][0][key] / seen[k][0][key]
    out: Dict[str, Any] = {"idea": idea.name}
    for name, key in (("speed", "tokens_per_s"), ("energy", "j_per_token")):
        base, down, up, worst = ratio(0, key), 0.0, 0.0, (0.0, "")
        for k, (b, q, e) in enumerate(moves):
            d = ratio(2 + 2 * k, key) - base
            down, up = down + min(d, 0.0) ** 2, up + max(d, 0.0) ** 2
            worst = max(worst, (abs(d), f"{b} {q}"))
        out[name] = {"ratio": base, "low": base - math.sqrt(down), "high": base + math.sqrt(up), "most_from": worst[1]}
    return out


def ceiling(model: str, chip: Any, *, phase: str = "decode", batch: int = 1, context: int = 4096, blocks: Optional[Sequence[str]] = None, workers: Optional[int] = None) -> List[Dict[str, Any]]:
    """What the best imaginable circuit in each place would bring: the block without energy, clock power and leakage; then without delay. No idea about a block can do better on this chip,
    model and step, so a small number here says: work on something else."""
    model, chip = _resolved(model, chip)
    spec, have, point = _spec(chip), installed(chip), dict(phase=phase, batch=batch, context=context)
    free, jobs, names = 1e-6, [(model, spec, None, point)], [("as it is", "")]
    if blocks is None:                                              # every period at once: what the wires and memories leave of a faster chip
        fast = spec
        for block in ("mac:int8", "mac:bf16", "lane"):
            fast = swap(fast, block, have[block].scaled(f"{block} that takes no time", source="a limit, not a circuit", period_ns=free))
        jobs.append((model, fast, None, point))
        names.append(("all logic", "takes no time"))
    for block in blocks or [b for b in have if b != "bus"]:
        own = have[block]
        costs = {k: free for k in ("energy_pj", "write_pj", "idle_pj", "leakage_w", "fixed_pj", "toggle_pj", "coupling_pj") if k in own.values}
        for what, factors in (("costs nothing", costs), ("takes no time", {"period_ns": free} if "period_ns" in own.values else {})):
            if factors:
                jobs.append((model, swap(spec, block, own.scaled(f"{block} that {what}", source="a limit, not a circuit", **factors)), None, point))
                names.append((block, what))
    if blocks is None or "bus" in blocks:
        jobs.append((model, swap(spec, "bus", _bus_as_it_is(have["bus"], compiled(spec), 0.0)), None, point))
        names.append(("bus", "costs nothing"))
    seen = runs(jobs, workers)
    base = seen[0][0]
    if base is None:
        raise ValueError(seen[0][1])
    out = []
    for (block, what), (row, why) in list(zip(names, seen))[1:]:
        out.append({"block": block, "limit": what, "tokens_per_s": row and row["tokens_per_s"], "j_per_token": row and row["j_per_token"], "refused": why,
                    "speed": row and row["tokens_per_s"] / base["tokens_per_s"], "energy": row and row["j_per_token"] / base["j_per_token"]})
    return out


def _bus_as_it_is(own: Part, record: Mapping[str, Any], energy: float = 1.0) -> Part:
    """Our bus lane stated as a part, at the rate and pitch it has."""
    row = record["blocks"]["bus"]
    from vlsr.array_corrections import CORNER
    rate, limit = row["gbps"] * CORNER.get(record["corner"], 1.0), record["domain_ns"].get("bus")
    return replace(own, name="our bus lane" + ("" if energy == 1.0 else f", energy x {energy:g}"),
                   values={"fixed_pj": row["fixed_pj"] * energy, "toggle_pj": row["toggle_pj"] * energy, "coupling_pj": row["coupling_pj"] * energy, "activity": row["activity"], "gbps": {"typical": rate, "slow": 2 / limit if limit else row["gbps"]}, **({"bits_a_clock": 2} if limit else {}), "pitch_um": row["pitch_um"], "length_mm": row["length_mm"],
                           "repeated": True, "area_um2": row["area_um2"], "leakage_w": row["leakage_w"] * (energy or 1e-6), "latency_ns": row["latency_ns"]})

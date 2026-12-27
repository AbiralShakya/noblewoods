"""Which SRAM a product's partial sums may live in: chip spec ``compute: {arrays: {sums_in: beside | shared}}``.

A weight-stationary array reads and writes a 4-byte sum a column and clock. ``beside``: only in the nearest SRAM, the one beside the arrays, as in this repository's RTL and layouts.
``shared``: also in the next SRAM out, whose ports a design may have more of. Nobody has built or routed that path here, so what it costs is stated with it:

    sums_in: {memory: shared, clocks: 4, pj_per_bit: 0.2, bytes_per_clock: 512}

``clocks``: added to the wait before a sum can be read back (docs/results/attention_rtl.md); ``pj_per_bit``: wires, beyond the SRAM's own energy; ``bytes_per_clock``: what one array's path carries,
read and written together (left out: as much as the SRAM's ports give). The analytic mapper keeps sums beside the arrays always.

A chip file that does not state it is priced as before: AccelForge takes whichever SRAM is faster, and the way to the shared one costs nothing. Every published number of ours is priced so."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class SumHome:
    memory: str = "beside"
    clocks: int = 0
    pj_per_bit: float = 0.0
    bytes_per_clock: Optional[float] = None


_home: ContextVar[Optional[SumHome]] = ContextVar("sums_in", default=None)
NEVER_BUILT = "no RTL or layout here has that path"


def parse(stated: Any, refuse) -> SumHome:
    """A ``sums_in`` of a chip file. ``refuse(where, value, words)`` raises."""
    where = "compute.arrays.sums_in"
    if isinstance(stated, str):
        stated = {"memory": stated}
    if not isinstance(stated, Mapping) or set(stated) - {"memory", "clocks", "pj_per_bit", "bytes_per_clock"}:
        refuse(where, f"{stated!r}", "beside, shared, or {memory: shared, clocks, pj_per_bit, bytes_per_clock}")
    memory, clocks, energy, rate = stated.get("memory"), stated.get("clocks", 0), stated.get("pj_per_bit", 0.0), stated.get("bytes_per_clock")
    if memory not in ("beside", "shared"):
        refuse(f"{where}.memory", f"{memory!r}", "beside or shared")
    if memory == "beside" and len(stated) > 1:
        refuse(where, f"{dict(stated)!r}", "a path only with memory: shared")
    if type(clocks) is not int or not 0 <= clocks <= 1000:
        refuse(f"{where}.clocks", f"{clocks!r}", "a whole number of clocks, 0 or more")
    if type(energy) not in (int, float) or not 0 <= energy < 1000:
        refuse(f"{where}.pj_per_bit", f"{energy!r}", "picojoules a bit, 0 or more")
    if rate is not None and (type(rate) not in (int, float) or not 0 < rate < 1e9):
        refuse(f"{where}.bytes_per_clock", f"{rate!r}", "bytes a clock for one array, above 0")
    return SumHome(memory, clocks, float(energy), rate)


@contextmanager
def scope(home: Optional[SumHome]):
    token = _home.set(home)
    try:
        yield
    finally:
        _home.reset(token)


def stated() -> Optional[SumHome]:
    """What the chip file says, or None."""
    return _home.get()


def allowed(hw, levels):
    """Of the memories that could hold sums, nearest first, those that may. A published chip keeps what its mapper finds."""
    from vlsr.hardware_coverage import reserves_scratch
    home = stated()
    return list(levels)[:1] if home and home.memory == "beside" and reserves_scratch(hw) else list(levels)


def path(hw, level) -> Optional[SumHome]:
    """The stated path when ``level`` is not the SRAM beside the arrays."""
    from vlsr.hardware_coverage import reserves_scratch
    return stated() if stated() and level is not None and reserves_scratch(hw) and level.name != hw.memory[0].name else None


def account(hw, report) -> None:
    """Say in the report where the sums are and when their ports are what a product waits for, when the chip file states where they may be."""
    from vlsr.hardware_coverage import reserves_scratch
    if stated() is None or not reserves_scratch(hw) or not report.step_time_s:
        return
    home, near = stated(), hw.memory[0].name
    where = {}
    for op in report.ops:
        tiers = {life.level for plan in (op.tile_plans or {}).values() for life in plan.lifetimes if str(life.operand).startswith("Z")}
        for tier in tiers:
            row = where.setdefault(tier, {"products": 0, "time_s": 0.0, "waiting_for_its_ports_s": 0.0})
            row["products"] += 1
            row["time_s"] += op.time_s
            row["waiting_for_its_ports_s"] += op.time_s if str(op.bound_by).startswith(f"memory:{tier}") else 0.0
    if not where:
        return
    report.provenance["partial_sums"] = {"may_live_in": home.memory, "path_clocks": home.clocks, "path_pj_per_bit": home.pj_per_bit, "path_bytes_per_clock": home.bytes_per_clock, "by_memory": where}
    for tier, row in where.items():
        share = row["waiting_for_its_ports_s"] / report.step_time_s
        if tier != near:
            free = home.clocks == 0 and home.pj_per_bit == 0
            report.warnings.append(f"Partial sums of {row['products']} products are in {tier}, not beside the arrays (compute.arrays.sums_in: shared)"
                                   + (f", over a path that costs nothing here: {NEVER_BUILT}" if free else f", over a path of {home.clocks} clocks and {home.pj_per_bit:g} pJ a bit") + ".")
        elif share > 0.05:
            report.warnings.append(f"Products wait for the ports of {tier}, which hold their partial sums, during {100 * share:.0f}% of the step (compute.arrays.sums_in: {home.memory}).")

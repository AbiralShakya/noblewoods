"""Memory service a vendor does not publish, priced from the memory's own organization instead of refused.

Some presets leave out how fast the chip serves a short random read (the embedding lookup, the sampler's reads of the
scores) or how fast its scratchpad is, because the vendor publishes neither. A step that needs one of them used to be
refused, so TPU v4, v5p, v6e and Trainium2 ran no model at all, and the H100 refused any model whose embedding row is
2,048 bytes. A lookup for 16 users is 16 rows, a few tens of kilobytes in a step that moves gigabytes.

The first evaluation is unchanged. Only when it is refused for such a value is the step evaluated again with every
missing value filled in at the slow end of its range (``fill``), and the result lists each one with its range and its
source, and the tokens/s at both ends (``results.bounded_inputs`` and warnings). A value the preset states is never replaced.

DRAM
    A read opens whole pages. Each page is opened, read and closed before the next one on its channel, with no overlap
    between banks and with every burst at the same-bank spacing:

        t_page = max(tRC, tRCD + (n - 1) tCCD_L + tRTP + tRP),   n = page / burst

    against ``n`` bursts back to back at the pins. The fast end is Ramulator 2.1 with rows spread over all banks. The
    timings are those of the JEDEC device model behind each (vlsr/backends/ramulator_data/<technology>.json).
Scratchpad (SRAM)
    Bandwidth: the TPU book gives a scratchpad 7 times HBM on TPU7x and, in an earlier edition's worked example, 22 times
    on v5e; the slow end is used on every TPU. For another chip only a floor is known: every byte from HBM is written
    into the scratchpad and read out again, so it carries twice HBM's published rate. An accumulator reads and writes one
    32-bit partial sum per array column each cycle, or the array could not reach its published peak.
    Short reads: one whole vector register tile (8 x 128 x 4 bytes) each on a TPU, one 64-byte line elsewhere.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "backends" / "ramulator_data"
SCALING_BOOK = "https://jax-ml.github.io/scaling-book/tpus/"
TPU_SCRATCHPAD = (7.0, 22.0)            # times HBM bandwidth: TPU7x, and the worked example for v5e
TPU_TILE_BYTES = 8 * 128 * 4            # one vector register, docs.jax.dev/en/latest/pallas/tpu/hardware.html
LINE_BYTES = 64
SERVICE = ("access_granularity_bytes", "random_access_efficiency", "indexed_read_issue_ns", "indexed_consumer_intake",
           "controller_pipeline", "bandwidth_bytes_per_s")

_filled: ContextVar[dict | None] = ContextVar("lookup_bound", default=None)      # path -> row while the bound is on
_fast: ContextVar[bool] = ContextVar("lookup_bound_fast", default=False)         # the other end of every range
UNLIMITED = 1000                        # times the slow end, where no upper figure is published


def active() -> bool:
    return _filled.get() is not None


@contextmanager
def bounding(fast=False):
    """Fill unpublished service values in every hardware compiled inside; yields the rows filled, by path."""
    rows: dict = {}
    tokens = _filled.set(rows), _fast.set(fast)
    try:
        yield rows
    finally:
        _filled.reset(tokens[0])
        _fast.reset(tokens[1])


@lru_cache(maxsize=None)
def dram(technology: str) -> dict:
    """Bytes in a page and the share of the pins' rate that page-sized random reads keep: slow end, fast end."""
    data = json.loads((DATA / f"{technology}.json").read_text())
    org, t = data["resolved_org"], data["resolved_timing"]
    burst = org["dq"] * round(t["rate"] * t["tCK_ps"] * 1e-6 * t["nBL"]) // 8       # transfers while one burst holds the pins
    page = org["column"] * org["dq"] // 8
    n = page // burst
    held = max(t["nRC"], t["nRCDRD"] + (n - 1) * t["nCCDL"] + t.get("nRTPL", t.get("nRTP", 0)) + t["nRP"])
    fast = max(row["bandwidth_fraction"] for row in data["results"]
               if row["pattern"].get("kind") == "gather" and row["pattern"].get("row_bytes") == page)
    return {"page_bytes": page, "slow": n * t["nBL"] / held, "fast": fast, "page_ns": held * t["tCK_ps"] / 1e3}


GENERATIONS = {"hbm3e": "hbm3", "hbm": None}        # the same device model; a generation the vendor does not name


def _dram(technology):
    if technology not in GENERATIONS:
        return dram(technology), technology
    if name := GENERATIONS[technology]:
        return dram(name), technology
    slowest = min(("hbm2", "hbm2e", "hbm3"), key=lambda name: dram(name)["slow"])
    return ({**dram(slowest), "fast": max(dram(name)["fast"] for name in ("hbm2", "hbm2e", "hbm3"))},
            f"{slowest}, the slowest of HBM2, HBM2e and HBM3")


def fill(hw):
    """``hw`` with every unpublished service value of its memories filled at the slow end, each recorded in
    ``meta.bounded_inputs``; ``hw`` itself when nothing is missing or the bound is off."""
    from vlsr.unpublished import unavailable

    if not active():
        return hw
    gaps = {path for path in unavailable(hw) if path.startswith("memory.") and path.split(".")[2] in SERVICE}
    dram_levels = [m for m in hw.memory if (m.technology or "").startswith("hbm")]
    supply = max((m.bandwidth_bytes_per_s or 0.0 for m in dram_levels), default=0.0)
    tpu = str(hw.meta.get("chip", "")).lower().startswith("tpu") or "tpu" in hw.name.lower()
    bounded, memory, closed = [], [], set()
    for m in hw.memory:
        here = f"memory.{m.name}."
        missing = {path[len(here):] for path in gaps if path.startswith(here)}
        change = {}

        def bound(field, value, low, high, unit, source):
            fast = low if field == "access_granularity_bytes" else high
            change[field] = value if not _fast.get() else UNLIMITED * value if fast is None else fast
            bounded.append({"path": here + field, "value": value, "low": low, "high": high, "unit": unit, "source": source})
        if m in dram_levels and not m.dram_timing:
            d, name = _dram(m.technology)
            source = f"{name} device timing, vlsr/backends/ramulator_data (JEDEC values as Ramulator 2.1 states them)"
            if m.access_granularity_bytes is None:
                bound("access_granularity_bytes", d["page_bytes"], 32, d["page_bytes"], "B", "one DRAM page; a burst is 32 B")
            if (scope := m.random_access_efficiency_row_bytes) is not None and m.random_access_efficiency is not None:
                # Stated for one row size: a shorter row takes no longer than that row, a longer one is several of them.
                change.update(access_granularity_bytes=scope, random_access_efficiency_row_bytes=None)
                bound("random_access_efficiency", m.random_access_efficiency, m.random_access_efficiency, d["fast"], "of peak",
                      f"the preset states it for {scope}-byte rows only: every other row is charged in whole {scope}-byte rows; {source}")
            if m.random_access_efficiency is None and m.indexed_read_issue_ns is None:
                bound("random_access_efficiency", d["slow"], d["slow"], d["fast"], "of peak",
                      f"one page at a time, {d['page_ns']:.0f} ns each, to all banks at once; {source}")
            elif "indexed_consumer_intake" in missing and m.random_access_efficiency is not None:
                # The preset prices this row already; only the rate at which the reader takes it in is unpublished.
                if _fast.get():
                    change["random_access_efficiency"] = d["fast"]
                bounded.append({"path": here + "indexed_consumer_intake", "value": m.random_access_efficiency,
                                "low": m.random_access_efficiency, "high": d["fast"], "unit": "of peak",
                                "source": f"no limit beyond the preset's own random-read efficiency; {source}"})
        elif m.technology == "sram" and (missing or m.bandwidth_bytes_per_s is None):
            if m.bandwidth_bytes_per_s is None and supply:
                per = _instances(hw, m)
                array = next((u for u in hw.compute if u.kind == "systolic" and len(u.shape) == 2), None)
                if tuple(m.holds) == ("psum",) and array is not None and m.scope == "per_unit":
                    wide = max(array.macs_per_pe_per_cycle.values(), default=1)     # narrow formats finish more sums a cycle
                    rate, high = 2 * 4 * array.shape[1] * wide * array.freq_ghz * 1e9 * array.count / per, None
                    why = "one 32-bit partial sum read and one written per array column each cycle, what the array's peak needs"
                elif tpu:
                    rate, high = (times * supply / per for times in TPU_SCRATCHPAD)
                    why = f"7 to 22 times HBM, {SCALING_BOOK}"
                else:
                    rate, high = 2 * supply / per, None
                    why = "twice HBM's rate, since every byte from HBM is written into it and read out; no upper figure is published"
                bound("bandwidth_bytes_per_s", rate, rate, high, "B/s", why)
                if m.stream_efficiency is None:
                    change["stream_efficiency"] = 1.0       # the bound is on the achieved rate
            if m.access_granularity_bytes is None:
                line = TPU_TILE_BYTES if tpu else LINE_BYTES
                bound("access_granularity_bytes", line, 4, line, "B", "one vector register tile, JAX Pallas TPU hardware "
                      "reference" if tpu else "one 64-byte line (assumption)")
            if m.random_access_efficiency is None:
                bound("random_access_efficiency", 1.0, 1.0, 1.0, "of peak", "each short read already pays a whole tile or line")
        # A controller nobody describes stays unavailable: the step's first-beat latency goes on saying so.
        closed |= {here + field for field in missing
                   if field in change or (m in dram_levels and field in ("indexed_read_issue_ns", "indexed_consumer_intake"))}
        memory.append(replace(m, **change) if change else m)
    _filled.get().update({row["path"]: row for row in bounded})
    rows = hw.meta.get("unpublished_inputs", {})
    ranges = {row["path"]: _range(row) for row in bounded}
    rows = {path: {**row, "status": "estimated", "estimate": ranges.get(path, "the memory's own timing (vlsr.lookup_bound)")}
            if path in closed else row for path, row in rows.items()}
    return replace(hw, memory=memory, meta={**hw.meta, "unpublished_inputs": rows, "bounded_inputs": bounded})


def crossing(level, row, granule):
    """Bytes read for one packed row whose address nobody states: its worst start against ``granule``-byte lines (the
    lines a row touches at best, at the fast end). Rows are packed, so a start is a multiple of the common divisor."""
    row, granule = int(row), int(granule)
    best = -(-row // granule) * granule
    worst = -(-(row + granule - math.gcd(row, granule)) // granule) * granule
    path = f"memory.{level}.row_address"
    _filled.get()[path] = {"path": path, "value": worst, "low": best, "high": worst, "unit": "B", "source":
                           f"a packed {row}-byte row can touch one more {granule}-byte line than it fills"}
    return best if _fast.get() else worst


def _instances(hw, level):
    from vlsr.mappers.base import _scope_multiplier

    return _scope_multiplier(hw, level)


def _range(row):
    high = "no published upper figure" if row["high"] is None else f"{row['high']:.4g}"
    return f"{row['value']:.4g} {row['unit']}, the slow end of {row['low']:.4g} to {high} ({row['source']})"


def lines(bounded):
    """One sentence on the range of the answer and one per filled value, for a report's warnings."""
    if not bounded:
        return
    slow, fast = bounded["tokens_per_s"]
    if slow and fast:
        yield (f"{slow:,.0f} tokens/s is the slow end: {fast:,.0f} with every value below at its fast end "
               f"({fast / slow - 1:+.1%})")
    for row in bounded["inputs"]:
        yield f"{row['path']} is not published: priced at {_range(row)}"


def answered(evaluate, is_refusal=lambda result: False, rate=lambda result: None):
    """``(evaluate(), None)``, or, when that is refused for a memory service nobody published, ``evaluate()`` again with
    the bound on, beside what was filled in and the rate at both ends of every range: ``{"inputs": [...],
    "tokens_per_s": [slow, fast]}``. A step that is answered the first time never reaches the bound."""
    from vlsr.mappers.base import CapacityError, EvaluationError

    if active():
        return evaluate(), None
    refused = None
    try:
        result = evaluate()
        if not is_refusal(result):
            return result, None
    except CapacityError:
        raise
    except EvaluationError as error:        # a missing efficiency or bandwidth is refused in several places, each in its words
        refused = error
    with bounding() as filled:
        try:
            result = evaluate()
        except EvaluationError as error:
            raise (error if filled or refused is None else refused) from None
    if not filled or is_refusal(result):
        return result, None
    with bounding(fast=True):
        try:
            fast = rate(evaluate())
        except ValueError:              # the slow end stands alone
            fast = None
    return result, {"inputs": list(filled.values()), "tokens_per_s": [rate(result), fast]}

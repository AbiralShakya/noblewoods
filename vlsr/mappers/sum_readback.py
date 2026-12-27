"""Waiting for a sum: chip spec ``accuracy: {sum_readback: counted}`` and ``compute: {arrays: {sums_per_block: N}}``.

A weight-stationary array takes a product in folds of R rows. Each fold but the first reads the block's partial sums back
and adds to them, so it cannot start before the fold before it has left the array and been written:

    D = h R + 2 clocks,   h = clocks a sum takes to pass one row: 1 for INT8, 3 for BF16 (its adder has three stages)

Tiles of other blocks can fill the wait. When B blocks take turns, P clocks a tile, and D > B P, they do not fill it all.
Without the option the engine starts folds of one block P clocks apart and never waits.

With S separate sums for each block, folds take the sums in turn and the S parts are added at the end. F folds then take

    max( F B P,  (ceil(F / S) - 1) D' + ((F - 1) mod S + 1) B P ),   D' = D rounded up to whole tiles

which reproduces the RTL of one array to 4.3% (docs/results/attention_rtl.md). Holding B blocks with S sums takes B S stripes of
local SRAM, one 32-bit sum for each query row and column; they are charged against its capacity. The last additions,
S - 1 for each output, run on the vector lanes.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

MOST = 8                                            # sums a block tried for ``best``
ROW_CLOCKS = {"bf16": 3, "fp16": 3}                 # other formats pass a row a clock
_sums: ContextVar = ContextVar("sums_per_block", default=1)


@contextmanager
def sums(choice):
    """Price products with ``choice`` sums a block (None: one; "best": as few as reach the shortest time)."""
    token = _sums.set(choice or 1)
    try:
        yield
    finally:
        _sums.reset(token)


def stated():
    """The separate sums a block may use here: a number, or ``best``."""
    return _sums.get()


def counted() -> bool:
    from vlsr.accuracy import choice

    return choice("sum_readback") == "counted"


def delay(rows: int, fmt) -> int:
    """Clocks from the start of one fold to the start of the next that adds to the same sums."""
    return ROW_CLOCKS.get(fmt, 1) * rows + 2


def chain(folds: int, separate: int, blocks: int, tile: int, wait: int) -> int:
    """Clocks in which ``blocks`` blocks taking turns can finish ``folds`` folds each, one tile every ``tile`` clocks."""
    wait = math.ceil(wait / tile) * tile
    return (math.ceil(folds / separate) - 1) * wait + ((folds - 1) % separate + 1) * blocks * tile


@dataclass(frozen=True)
class Turns:
    cycles: int             # all blocks, waits included, no final drain
    stripes: int            # partial-sum stripes held at once
    sums: int               # separate sums a block
    additions: int = 0      # block-wise additions at the end, times one stripe's elements


def turns(folds: int, blocks: int, tile: int, rows: int, fmt, stripes: int, filler: int = 0, path: int = 0) -> Turns:
    """The shortest schedule of ``blocks`` blocks of ``folds`` folds with room for ``stripes`` stripes. ``filler``: clocks of
    another product, ready at the same time, whose tiles can go into the gaps. ``path``: clocks a sum needs beyond the SRAM beside the array."""
    wait, found = delay(rows, fmt) + path, None
    stated = _sums.get()
    for separate in (range(1, MOST + 1) if stated == "best" else (stated,)):
        separate = max(1, min(separate, folds))
        room = max(1, stripes // separate)
        if separate > 1 and stripes < separate:
            continue
        # As many blocks take turns as cover the wait, or as many as fit; the blocks are dealt out evenly.
        together = min(blocks, room, max(1, math.ceil(wait / (tile * separate))) if folds > 1 else blocks)
        rounds = max(1, blocks // together)
        if math.ceil(blocks / rounds) > room:
            rounds = math.ceil(blocks / room)
        small, large = blocks // rounds, blocks % rounds
        cycles = 0
        for size, count in ((small + 1, large), (small, rounds - large)):
            if count and size:
                cycles += count * max(folds * size * tile, chain(folds, separate, size, tile, wait) - filler // rounds)
        held = (small + bool(large)) * separate
        if found is None or cycles < found.cycles:
            found = Turns(cycles, held, separate, (separate - 1) * blocks)
        if stated != "best" or cycles <= folds * blocks * tile:
            break
    if found is None:                               # not even one stripe a sum fits: one sum, one block at a time
        found = Turns(blocks * max(folds * tile, chain(folds, 1, 1, tile, wait) - filler // max(1, blocks)), 1, 1)
    return found


def per_array(folds, blocks, tile, rows, fmt, stripe_bytes, held, room, *, filler=0, path=0):
    """(``turns`` of the blocks one array holds, stripes to add to the ``held`` ones). ``room``: free bytes a bank."""
    found = turns(folds, max(1, math.ceil(blocks)), tile, rows, fmt, held + max(0, int(room // stripe_bytes)), filler, path)
    return found, max(0, found.stripes - held)


def tried(candidates):
    """``candidates()``: (plans, reason) of a kernel. For ``best``, with every number of sums in turn, so that the kernel's own
    time chooses. The number that suits one product can take the local SRAM a second wave needs."""
    if not counted() or _sums.get() != "best":
        return candidates()
    from vlsr.mappers.base import CapacityError

    found, reasons, refusal = [], [], None
    for choice in ("best", *range(1, MOST + 1)):            # first each product's own shortest, which may mix numbers
        with sums(choice):
            try:
                plans, reason = candidates()
            except CapacityError as error:
                refusal = error
                continue
        found += [plan for plan in plans if plan not in found]
        reasons += [reason] if reason else []
    if not found and refusal is not None and not reasons:
        raise refusal
    return tuple(found), None if found else "; ".join(dict.fromkeys(reasons))


def area_mm2(rows_columns, separate) -> float:
    """Local SRAM for the added sums of one array: four queries, four output blocks, as attention needs."""
    extra = (MOST if separate == "best" else int(separate)) - 1
    if extra <= 0:
        return 0.0
    from vlsr.presets import tile_derivations as td

    macros = 8
    pool = td.sram(False, capacity_bytes=macros * td.SRAM_MACRO_KB * 1024, port_bits_per_cycle=macros * td.SRAM_WORD_BITS)
    return extra * 4 * 4 * (rows_columns[1] // 2) * 4 * pool["fields"]["area_mm2"] / (macros * td.SRAM_MACRO_KB * 1024)

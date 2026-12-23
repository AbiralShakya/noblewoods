"""Overlapped key blocks in long-context attention on a systolic array: chip spec ``choices: {attention_folds: overlapped}``.

Decode attention has two plans. While the scores of every cached key fit an array's local SRAM, the whole-row plan runs and
keeps one partial-sum stripe for each output fold still draining, so folds follow each other (vlsr/mappers/attention.py).
Beyond that the online plan takes the keys in blocks. It keeps a single stripe and lets the array drain, rows + columns - 2
cycles at least, before the next 64 keys: at one or four queries a fold the array then mostly waits.

A stripe is a few hundred bytes. With the choice made, the online plan keeps as many as the free local SRAM holds, by the
whole-row plan's rule, and charges their bytes. Nothing else changes, and without it neither does anything.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

from vlsr.weight_arrival import load_cycles
from vlsr.mappers.base import BufferLifetime

_folds: ContextVar[str] = ContextVar("online_attention_folds", default="single_stripe")


@contextmanager
def folds(choice):
    """Price long-context attention with ``choice`` (None: the default, one stripe) inside the block."""
    token = _folds.set(choice or "single_stripe")
    try:
        yield
    finally:
        _folds.reset(token)


def enabled(unit) -> bool:
    return _folds.get() == "overlapped" and unit.fold_pipelining == "pipelined"


def _shape(unit, queries, cols, inner, rows, columns, fmt):
    load = load_cycles(unit, rows, fmt)
    col_folds, red_folds = math.ceil(cols / columns), math.ceil(inner / rows)
    return col_folds, red_folds, red_folds * max(queries, load)


def reserve(unit, local, budget, reservations, products, queries, rows, columns):
    """``{op name: stripes}`` and the buffers of the added ones. ``products``: (op, partial-sum bits, output columns,
    reduction length) of the score and the value product over one key block."""
    held, added = {}, []
    for op, bits, cols, inner in products:
        col_folds, red_folds, period = _shape(unit, queries, cols, inner, rows, columns, op.compute_fmt)
        extra = 0
        if col_folds > 1 and red_folds > 1:
            stripe = math.ceil(queries * min(cols, columns) * bits / (8 * budget.granule_bytes)) * budget.granule_bytes
            room = budget.bytes_per_bank - sum(b.bytes_per_bank for b in (*reservations, *added))
            extra = max(0, min(col_folds - 1, math.ceil(unit.fill_drain_cycles(op.compute_fmt) / period), int(room // stripe)))
            if extra:
                added.append(BufferLifetime(local.name, op.name + ".stripes_inflight", extra * stripe,
                                            "concurrent output-column folds through retirement"))
        held[op.name] = 1 + extra
    return held, tuple(added)


def service(unit, queries, cols, inner, rows, columns, fmt, stripes):
    """(cycles, stationary loads, drains waited for) of one product over one key block."""
    col_folds, red_folds, period = _shape(unit, queries, cols, inner, rows, columns, fmt)
    fill = unit.fill_drain_cycles(fmt)
    needed = min(col_folds, 1 + math.ceil(fill / period))
    drains = 1 if red_folds == 1 or stripes >= needed else math.ceil(col_folds / stripes)
    return col_folds * period + drains * fill, col_folds * red_folds, drains

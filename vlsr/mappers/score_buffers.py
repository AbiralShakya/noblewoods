"""Where decode attention keeps its scores on a systolic array: chip spec ``choices: {score_buffers: in_place}``.

A wave of attention holds one 32-bit value for each query and key in local SRAM. Three stages rewrite it: the masked,
scaled score, its exponential, then the probability. By default each stage has a buffer of its own, so a wave needs three.
Each result has the width of what it replaces, at the same address, and nothing reads the old value again, so one buffer
is enough (``in_place``).

It matters because two waves overlap only when both fit. With three buffers a chip can have room for one wave of its best
plan; the arrays then stand still during the softmax, or the mapper falls back to a plan that loads every key twice.
Only the bytes held change. Every read, write and drain is charged as before.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_choice: ContextVar[str] = ContextVar("attention_score_buffers", default="separate")
STAGES = ("S", "Scaled", "E", "P")      # the roles that hold one value for each query and key


@contextmanager
def buffers(choice):
    """Hold scores by ``choice`` (None: the default, a buffer for each stage) inside the block."""
    token = _choice.set(choice or "separate")
    try:
        yield
    finally:
        _choice.reset(token)


def shared(live):
    """``live`` with the stages' buffers merged into one of the largest one's size, when the choice is made."""
    if _choice.get() != "in_place":
        return live
    from dataclasses import replace

    stages = [buffer for buffer in live if buffer.operand in STAGES]
    if not stages:
        return live
    one = replace(max(stages, key=lambda b: b.bytes_per_bank), operand="S", scope="score, exponential, then probability, in place")
    return type(live)((one, *(buffer for buffer in live if buffer.operand not in STAGES)))

"""Blocks on supplies of their own: whatever is faster than the slowest block is given less voltage until it is not."""
from __future__ import annotations

from dataclasses import replace

from vlsr.ideas import Idea
from vlsr.ideas.circuits import VTL, compiled, installed, slowed_to, swap


def no_faster_than_needed(*blocks: str, margin: float = 1.0) -> Idea:
    """Each of ``blocks`` at the lowest supply that still makes the chip's clock, with level shifters where its operands come in."""
    # NanGate's typical corner is at 1.1 V. Its cells slow more with supply than these transistors (0.95 V alone: 1.28 against 1.10 for the high- and low-threshold cards), hence the error.
    law = replace(VTL, error=0.1)
    bits = {"mac:int8": 1.0, "mac:bf16": 1.5, "lane": 96.0}                  # operand bits that enter a block's supply for each operation: array edges shared by a row, three FP32 for a lane

    def chip(spec):
        record, have = compiled(spec), installed(spec)
        period = max(record["domain_ns"].values()) / margin
        for block in blocks:
            corner = next(iter(have[block]["period_ns"]))
            factor = record["domain_ns"][block] / have[block]["period_ns"][corner]          # the chip's derating of a typical period
            part = replace(have[block], volts=1.1, law=law)
            spec = swap(spec, block, slowed_to(part, period / factor, corner, shifted=bits[block]))
        return spec
    return Idea(f"own supplies: {', '.join(blocks)}", chip=chip, assumes=("a regulator or package rail for each supply, whose loss is not priced",))

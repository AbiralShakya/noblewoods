"""Says so when half-stated number formats make a GPU widen its weights in kernels of their own, every step (docs/NUMBER_FORMATS.md)."""
from __future__ import annotations

from typing import Any, Iterable, Optional


def note(ops: Iterable[Any]) -> Optional[str]:
    ops = list(ops)
    if not any("tensor" in unit for op in ops for unit in op.units):
        return None
    mine = [op for op in ops if op.name.endswith(".dequant")]
    if not mine:
        return None
    share = sum(op.time_s for op in mine) / (sum(op.time_s for op in ops) or 1.0)
    return (f"{len(mine)} kernels only widen weights from their stored format, {share:.0%} of the step, because the roles were stated singly and the products use a wider one. No serving library runs "
            "it so. Name the whole combination instead: --format nvfp4, fp8, int8 or int4-awq (docs/NUMBER_FORMATS.md)")

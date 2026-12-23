"""Says so when the token sampler, not the model, sets a GPU's decode step.

The default sampler (``sampling_implementation: streaming``) is a tree of small reductions for a chip with little memory. A serving stack on a GPU launches one or two kernels:
vLLM a partial maximum over the row and a combine (greedy_argmax, or gumbel_sample when it draws), SGLang one argmax, or a softmax and a Gumbel draw. That is
``sampling_implementation: gumbel_max``, with ``sampling_policy: greedy`` for temperature 0. The default is unchanged; this module only reports. Sources: docs/GPU_SAMPLER.md."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

DOMINATES = 0.2        # of the step
USE = "--build sampling_implementation=gumbel_max"


def note(ops: Iterable[Any], time_by_component: Mapping[str, float], *, use: str = USE) -> Optional[str]:
    """A line when sampler kernels take at least a fifth of a GPU decode step, by their own time or by their share of the launches, else None."""
    ops = list(ops)
    if not any("tensor" in unit for op in ops for unit in op.units):
        return None
    mine = [op for op in ops if op.name.startswith("sample.")]
    total, launch = sum(time_by_component.values()), time_by_component.get("launch", 0.0)
    if len(mine) < 10 or not total:
        return None
    share = max(sum(op.time_s for op in mine) / (sum(op.time_s for op in ops) or 1.0) * (1 - launch / total) + launch / total * len(mine) / len(ops), 0.0)
    if share < DOMINATES:
        return None
    return (f"the token sampler is about {share:.0%} of this step: {len(mine):,} of its {len(ops):,} kernels are the default streaming sampler, made for a chip with little memory. "
            f"vLLM and SGLang launch one or two. For a GPU use {use} (docs/GPU_SAMPLER.md)")

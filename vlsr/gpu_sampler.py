"""Says so when the token sampler, not the model, sets a GPU's decode step.

The other sampler (``sampling_implementation: streaming``), the default everywhere else, is a tree of small reductions for a chip with little memory. A serving stack on a GPU launches one or two kernels:
vLLM a partial maximum over the row and a combine (greedy_argmax, or gumbel_sample when it draws), SGLang one argmax, or a softmax and a Gumbel draw. That is
``sampling_implementation: gumbel_max``, with ``sampling_policy: greedy`` for temperature 0, and the default when a GPU preset decodes. Sources: docs/GPU_SAMPLER.md."""
from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

DOMINATES = 0.2        # of the step
USE = "--build sampling_implementation=gumbel_max"


def _dominates(ops: Iterable[Any], time_by_component: Mapping[str, float]) -> Optional[Tuple[float, int, int]]:
    """(share of the step, sampler kernels, all kernels) when the sampler takes at least a fifth of a GPU decode step, by its own time or by its share of the launches."""
    ops = list(ops)
    if not any("tensor" in unit for op in ops for unit in op.units):
        return None
    mine = [op for op in ops if op.name.startswith("sample.")]
    total, launch = sum(time_by_component.values()), time_by_component.get("launch", 0.0)
    if len(mine) < 10 or not total:
        return None
    share = max(sum(op.time_s for op in mine) / (sum(op.time_s for op in ops) or 1.0) * (1 - launch / total) + launch / total * len(mine) / len(ops), 0.0)
    return (share, len(mine), len(ops)) if share >= DOMINATES else None


def short(ops: Iterable[Any], time_by_component: Mapping[str, float]) -> Optional[str]:
    """The same finding in one sentence, for a table's row."""
    found = _dominates(ops, time_by_component)
    return found and (f"Too slow as shown: {found[0]:.0%} of this step is the default token sampler, {found[1]:,} small kernels made for a chip with little memory. "
                      "vLLM launches two (docs/GPU_SAMPLER.md)")


def note(ops: Iterable[Any], time_by_component: Mapping[str, float], *, use: str = USE) -> Optional[str]:
    """The line `vlsr run` prints, or None."""
    found = _dominates(ops, time_by_component)
    if not found:
        return None
    share, mine, total = found
    return (f"the token sampler is about {share:.0%} of this step: {mine:,} of its {total:,} kernels are the default streaming sampler, made for a chip with little memory. "
            f"vLLM and SGLang launch one or two. For a GPU use {use} (docs/GPU_SAMPLER.md)")


GPU_UNITS = frozenset({"sm_tensor", "tensor_core", "cu_matrix"})        # NVIDIA Tensor Cores, by either preset name, and AMD matrix cores


def launches_kernels(hardware: Any) -> bool:
    """A GPU, which runs a step as separate kernels. TPUs, array chips and our own designs compile the sampler into the step."""
    return any(unit.name in GPU_UNITS for unit in hardware.compute)


def serving_source(source: Any, scenario: Any, hardware: Any) -> Any:
    """``source`` as the chip's kernel library decodes it: a serving stack's sampler on a GPU, and a recurrent update in one kernel where the chip declares one.
    What the caller stated is kept. ``source`` itself where nothing changes."""
    stated = dict(source.build or {})
    if source.is_fixed or getattr(scenario, "phase", None) != "decode":
        return source
    build = {**fused_recurrence(stated, hardware), **stated}
    if launches_kernels(hardware):
        build.setdefault("sampling_implementation", "gumbel_max")
    if build == stated:
        return source
    out = copy.copy(source)                      # with the config already read, which may be widened for this chip (vlsr.released_formats)
    out.build, out._options = build, None
    return out


# Fusion kind of the linear-attention recurrent decode ops (workloads.builders). A hardware preset lists it in
# fusion.patterns when its kernel library (a GPU's) or its compiler (an accelerator's, presets/fabric/execution.yaml)
# runs the whole recurrent-state decode update as one kernel; decode is then built with
# BuildOptions.gdn_fused_decode (state read once, written once) when one value column of a head, with q and k, fits the local SRAM.
RECURRENT_DECODE_FUSION = "gdn_recurrent"


def fused_recurrence(build: Any, hardware: Any) -> Dict[str, Any]:
    """The build options that lower a recurrent decode update as one kernel, when the hardware's fusion declaration, not the model, says so and nobody stated otherwise."""
    if "gdn_fused_decode" in build or RECURRENT_DECODE_FUSION not in (hardware.fusion.patterns or ()):
        return {}
    out: Dict[str, Any] = {"gdn_fused_decode": True}
    if "recurrent_tile_capacity_bytes" not in build and hardware.memory:
        local = hardware.memory[0]               # the tile must fit in the innermost memory level of one compute engine
        regions = 1 if local.scope == "per_unit" else (local.addressable_regions or 1)
        out["recurrent_tile_capacity_bytes"] = float(local.capacity_bytes) / regions
    return out

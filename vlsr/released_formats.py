"""A checkpoint released in formats a chip does not multiply: its weights are widened to the model's own 16-bit format before each product, as the reference code does.

An unstated format is the checkpoint's own (docs/NUMBER_FORMATS.md). DeepSeek ships MXFP4 and FP8 weights, Inkling NVFP4 and MXFP8. An A100 multiplies none of these. Refusing would
leave most chips without an answer, and pretending that the chip multiplies them would be wrong. The weights stay stored and read as released, and the widening has its own operations."""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, List, Optional, Tuple


def _unsupported(cfg: Any, hardware: Any) -> List[str]:
    """The formats the checkpoint asks its products to be done in and no matrix unit does, by itself or by emulation."""
    from vlsr.evaluate import MATRIX_KINDS, _multiplies_in
    wanted = {*cfg.checkpoint_compute_formats.values(), *([cfg.fp8_linear["fmt"]] if cfg.fp8_linear else [])}
    units = [unit for unit in hardware.compute if unit.kind in MATRIX_KINDS]
    if not units:
        return []
    return sorted(fmt for fmt in wanted if not any(_multiplies_in(unit, fmt) or fmt in (unit.emulates or {}) for unit in units))


def for_chip(source: Any, scenario: Any, hardware: Any) -> Tuple[Any, Optional[str]]:
    """``source`` as ``hardware`` can run it, and what to say about it. ``source`` itself where a format is stated, or nothing has to change."""
    if source.is_fixed or scenario is None or scenario.phase not in ("decode", "prefill"):
        return source, None
    if scenario.precision.weights not in (None, "checkpoint") or scenario.precision.compute is not None or (source.build or {}).get("format_recipe") not in (None, "checkpoint"):
        return source, None
    from vlsr.split_step import current
    if current() is not None:                    # a split step's rank does the same by itself
        return source, None
    cfg = source.model_config()
    missing = _unsupported(cfg, hardware)
    if not missing:
        return source, None
    compute = {part: fmt for part, fmt in cfg.checkpoint_compute_formats.items() if fmt not in missing}
    linear = None if cfg.fp8_linear and cfg.fp8_linear["fmt"] in missing else cfg.fp8_linear
    out = copy.copy(source)
    out.build, out._options, out.widened = dict(source.build), None, tuple(missing)
    out.cfg = replace(cfg, checkpoint_compute_formats=compute, fp8_linear=linear)
    return out, (f"{hardware.name} does not multiply {' or '.join(missing)}, the released format of some weights: they are widened to "
                 f"{cfg.weight_dtype} before each product. State a format to run otherwise (--format bf16).")

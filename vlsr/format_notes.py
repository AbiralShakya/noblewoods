"""The number formats of a step in words, and a note when half-stated ones make a GPU widen its weights in kernels of their own (docs/NUMBER_FORMATS.md)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Optional

ROLES = (("weights", "weights"), ("activations", "activations"), ("kv_cache", "cache"), ("compute", "products"))


def stored(residency: Iterable[Any]) -> str:
    """The formats a step's weights are stored in, largest first, leaving out what is under 1% of them: "bf16", or "mxfp4+fp8_e4m3+bf16"."""
    held: Counter = Counter()
    for record in residency:
        if record.cls == "weight":
            held[record.fmt] += record.bytes
    return "+".join(fmt for fmt, size in held.most_common() if size >= 0.01 * sum(held.values())) or "checkpoint"


def effective(meta: Mapping[str, Any], residency: Iterable[Any]) -> dict:
    """Role to format from a workload's ``meta["precision"]``, with the checkpoint's own weights named by what they are."""
    out = {role: value for role, entry in meta.items() if (value := entry["value"] if isinstance(entry, Mapping) else entry) is not None}
    if out.get("weights") == "checkpoint":
        out["weights"] = stored(residency)
    return out


def said(precision: Optional[Mapping[str, Any]]) -> str:
    """"bf16", or "int8 weights, int8 activations, bf16 cache, int8 products". Empty when nothing is known."""
    found = [(name, str(precision[role])) for role, name in ROLES if (precision or {}).get(role)]
    if found and len({fmt for _, fmt in found}) == 1:
        return found[0][1]
    return ", ".join(f"{fmt} {name}" for name, fmt in found)


def note(ops: Iterable[Any]) -> Optional[str]:
    ops = list(ops)
    if not any("tensor" in unit for op in ops for unit in op.units):
        return None
    mine = [op for op in ops if op.name.endswith(".dequant")]
    if not mine:
        return None
    share = sum(op.time_s for op in mine) / (sum(op.time_s for op in ops) or 1.0)
    return (f"{len(mine)} kernels only widen weights from their stored format, {share:.0%} of the step, because the roles were stated singly and the products use a wider one. No serving library runs "
            "it so. Name the whole combination instead: --format nvfp4, fp8, int8, int8-weights or int4-awq (docs/NUMBER_FORMATS.md)")

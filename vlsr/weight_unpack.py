"""Native weight unpack in the matrix unit's weight-load path (opt-in, ``options.weight_unpack``).

Without it, a weight stored narrower than the GEMM's compute format is widened by a vector op on every read
(workloads.builders ``matmul``: one ``convert`` element op per weight element, ``projection_operand='B'``). For
integer pairs such as int4 -> int8 the widening is a sign extension: the four high bits of each int8 weight
register copy the int4 sign bit. That is wiring in the broadcast write path into each PE, not arithmetic, so a die
whose arrays load int4 does not spend vector lanes on it.

With ``options.weight_unpack: [[int4, int8]]`` the evaluator removes every weight-widening vector op whose
conversions are all among the declared pairs. The GEMM keeps its access (the narrow bytes cross HBM, the bus and
the local SRAM), its compute format (int8) and its stationary-write energy per weight.

Assumptions: the weights are symmetric per output channel (one scale per output column, applied in the GEMM's
epilogue as int8 per-channel weights already are); group-wise scales (e.g. one per 128 inputs) would need K/group
rescales per output and are not covered. The unpack wires' energy and area are not charged (a sign-extension fan-out
of 4 wires per weight on the write path). Only structure is read (kind, projection operand, conversions), never names.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable, List, Sequence, Tuple


def parse(value: Any) -> Tuple[Tuple[str, str], ...]:
    if not value:
        return ()
    pairs = []
    for item in value:
        if not (isinstance(item, (list, tuple)) and len(item) == 2 and all(isinstance(x, str) for x in item)):
            raise ValueError("options.weight_unpack: expected a list of [stored_format, compute_format] pairs")
        src, dst = item
        if not (src.startswith("int") and dst.startswith("int")):
            raise ValueError(f"options.weight_unpack: {src}->{dst} is not an integer widening (sign extension)")
        pairs.append((src, dst))
    return tuple(pairs)


def removable(op, pairs: Sequence[Tuple[str, str]]) -> bool:
    conv = getattr(op, "vector_conversions", None) or ()
    vops = dict(getattr(op, "vector_ops", None) or {})
    return (op.kind == "vector" and getattr(op, "projection_operand", None) == "B" and bool(conv)
            and all((c[0], c[1]) in pairs for c in conv) and set(vops) <= {"convert"})


def apply(wl, value) -> Tuple[Any, List[str]]:
    """Return the workload without the removable ops; dependents inherit the removed op's dependencies."""
    pairs = parse(value)
    if not pairs:
        return wl, []
    drop = {op.name: op for op in wl.ops if removable(op, pairs)}
    if not drop:
        return wl, []

    def resolve(names: Iterable[str]) -> Tuple[str, ...]:
        out: List[str] = []
        for n in names:
            for m in (resolve(drop[n].deps) if n in drop else (n,)):
                if m not in out:
                    out.append(m)
        return tuple(out)

    ops, widens = [], False
    for op in wl.ops:
        if op.name in drop:
            widens = True               # the builder puts a weight's widening just before the product that reads it
            continue
        if any(d in drop for d in op.deps):
            op = dataclasses.replace(op, deps=resolve(op.deps))
        if widens and op.kind == "matmul":
            # The product now widens its own weights. Saying so on the op lets the tile mapper keep the schedule it gives
            # INT8 weights; without it a fused kernel fell back to the coarse bound (docs/results/number_formats.md).
            op, widens = dataclasses.replace(op, projection_operand="B"), False
        ops.append(op)
    return dataclasses.replace(wl, ops=ops), sorted(drop)

"""The edits most ideas are made of. Each keeps the books: bytes that leave one operation arrive in another or are said to stay on the chip."""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Callable, List, Union

from vlsr.ir import Op, Workload


def each(step: Workload, change: Callable[[Op], Union[Op, List[Op], None]]) -> Workload:
    """``change`` on every operation: return it, several in its place, or None to drop it."""
    out: List[Op] = []
    for op in step.ops:
        new = change(op)
        out += new if isinstance(new, list) else [] if new is None else [new]
    return replace(step, ops=out)


def touch(op: Op, tensor: str, *, read: float = 1.0, write: float = 1.0) -> Op:
    """The operation with the bytes of the tensors whose name matches ``tensor`` (a regular expression) scaled."""
    return replace(op, accesses=tuple(replace(a, read_bytes=a.read_bytes * read, write_bytes=a.write_bytes * write) if re.search(tensor, a.tensor.name) else a
                                      for a in op.accesses))


def fuse(step: Workload, first: str, *then: str) -> Workload:
    """In every layer, run ``then`` inside the kernel of ``first``. A tensor only they use stays on the chip; one that others read too is still written once.

    A forward training step does not show what the backward pass will read, so there every tensor is still written and only the reads are saved.
    This edits bytes and groups. Whether the machine then runs one kernel or several is its preset's fusion rule: on the A100 preset these stay separate."""
    unseen = step.phase == "train_fwd"
    ops = {op.name: op for op in step.ops}
    starts = [m.group(1) for name in ops if (m := re.fullmatch(r"(L\d+\.)" + re.escape(first), name))]
    if not starts:
        raise ValueError(f"no layer has an operation {first!r}")
    for layer in starts:
        names = [layer + n for n in (first, *then)]
        if missing := [n for n in names if n not in ops]:
            raise ValueError(f"no operation {missing[0]!r}")
        for tensor in {a.tensor.name for n in names for a in ops[n].accesses if a.write_bytes and a.tensor.cls != "weight"}:
            outside = unseen or any(a.tensor.name == tensor and a.read_bytes for op in step.ops if op.name not in names for a in op.accesses)
            for n in names:
                ops[n] = touch(ops[n], f"^{re.escape(tensor)}$", read=0, write=1 if outside else 0)
        for n in names:
            ops[n] = replace(ops[n], fusion_group=ops[names[0]].fusion_group or names[0], fusion_kind=ops[names[0]].fusion_kind)
    return replace(step, ops=[ops[op.name] for op in step.ops])

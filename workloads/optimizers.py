"""SGD with momentum and Lion, as the fused AdamW kernel of the builder with one state tensor fewer.

Per parameter, reading the gradient g and the momentum m and writing the parameter p and m back (20 bytes in fp32; AdamW's second moment makes it 28):

    sgdm   g = g + wd p;  m = mu m + g;  p = p - lr m              torch.optim.SGD(momentum=, fused=True), aten/src/ATen/native/cuda/FusedSgdKernel.cu
    lion   u = sign(b1 m + (1 - b1) g);  p = p - lr u - lr wd p;  m = b2 m + (1 - b2) g      Chen et al., arXiv:2302.06675, Algorithm 2

PyTorch ships no Lion: that it runs as one fused kernel like the other two is an assumption."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Sequence

from vlsr.ir import Op

# Element operations a parameter, by class. The sign is a compare.
STEPS: Dict[str, Dict[str, int]] = {"sgdm": {"fma": 3}, "lion": {"mul": 3, "fma": 4, "compare": 1}}
STATE_FMT = ("fp32", "fp32 master weights, gradients and momentum, as for AdamW")
MUON_STEPS = 5     # torch.optim.Muon(ns_steps=5), the default there and in Jordan's reference
ALL = ("adamw", "muon", *STEPS)


def retarget(ops: Sequence[Op], optimizer: str) -> List[Op]:
    """Every AdamW update in ``ops`` as ``optimizer``'s: the same parameter, gradient and momentum tensors, no second moment."""
    out = []
    for op in ops:
        stem, _, kind = op.name.rpartition(".")
        if op.phase != "optimizer" or kind not in ("adamw", "adamw_rows"):
            out.append(op)
            continue
        keep = [i for i, a in enumerate(op.accesses) if not a.tensor.name.endswith(".exp_avg_sq")]
        n = float((op.m or 1) * (op.n or 1))
        work = {k: v * n for k, v in STEPS[optimizer].items()}
        if "convert" in op.vector_ops:
            work["convert"] = op.vector_ops["convert"]
        bindings = tuple(replace(b, index=keep.index(b.index)) for b in op.vector_accesses if b.index in keep)
        out.append(replace(op, name=f"{stem}.{optimizer}{'_rows' if kind.endswith('_rows') else ''}", vector_ops=work,
                           flops=float(sum(v * (2 if k == "fma" else 1) for k, v in work.items())), accesses=tuple(op.accesses[i] for i in keep),
                           vector_accesses=bindings))
    return out

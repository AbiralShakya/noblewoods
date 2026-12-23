"""The memory rate of eager PyTorch's element-wise kernels (hardware meta ``eager_kernels: {stream_fraction, source}``).

They reach less of the memory's bandwidth than a STREAM copy does. The share applies only to the kernels workloads/eager.py adds, so it does nothing
unless the workload asks for execution_style="eager"."""
from __future__ import annotations

FIELDS = {"stream_fraction", "source"}


def apply(hw, wl, kernels) -> None:
    names, spec = wl.meta.get("eager_kernels"), hw.meta.get("eager_kernels")
    if not names or not spec:
        return
    share = spec.get("stream_fraction")
    if set(spec) != FIELDS or isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
        raise ValueError("hardware.meta.eager_kernels: give a source and a stream_fraction above 0 and at most 1")
    for k in kernels:
        if len(k.ops) == 1 and wl.ops[k.ops[0]].name in names:
            k.bw_fraction = float(share)

"""Times of a layer's calls on one A100 in eager PyTorch, for ``vlsr layer --time``. Rough: docs/predictions/layer_ssm_bench.md has the misses."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, List

from vlsr.layer_price import operations

# The chip file has 7.7 us for a matrix product, fitted on products 12,288 wide, where a launch is a few percent. The same published file (LLMCompass, ae/figure5/ab/real_hardware/matmul_A100.csv)
# times 8,192 x 64 x 64 at 29.6 us, 128 at 31.0 and 256 at 35.6, which no fit used. Less 7.7, 10.6 and 14.0 us for the kernels themselves, that is 21 us a call.
PRODUCT_LAUNCH_US = 21.0
CHIP = "examples/systems/calibrated/a100_train_eager.yaml"


def hardware() -> Any:
    from vlsr._resources import resource_path
    from vlsr.spec import load_hardware
    if not hasattr(hardware, "kept"):
        hw = load_hardware(str(resource_path(*CHIP.split("/"))))
        hardware.kept = replace(hw, compute=[replace(u, launch_overhead_us=PRODUCT_LAUNCH_US) if u.name == "sm_tensor" else u for u in hw.compute],
                                fusion=replace(hw.fusion, patterns=(*hw.fusion.patterns, "softmax"), overlap={**hw.fusion.overlap, "softmax": False}))
    return hardware.kept


def _softmax(op: Any) -> Any:
    """PyTorch's softmax over a row (aten/src/ATen/native/cuda/SoftMax.cu at v2.14.0, cunn_SoftMaxForwardSmem). A block of threads loads its row, finds the maximum, sums the exponentials,
    then takes every exponential again, divides it by the sum, converts and stores it. The blocks of an SM do this in step, so loads, arithmetic and stores add up and do not overlap."""
    n = op.vector_ops["exp"]
    return replace(op, vector_ops={"compare": n, "add": 3 * n, "exp": 2 * n, "div": n, **({"convert": n} if op.accesses[0].tensor.fmt != "fp32" else {})}, fusion_group=op.name, fusion_kind="softmax")


def run(ops: List[Any], step: str, batch: int, hw: Any = None) -> float:
    """Seconds. Each kernel carries the launch time the A100 file states for a PyTorch call from the host."""
    from vlsr.evaluate import evaluate, without_assertion_replays
    from vlsr.ir import Workload
    ops = [_softmax(o) if o.name.endswith(".softmax") and o.fusion_group is None else o for o in ops]
    names = {o.name: "layer" for o in ops if o.kind == "vector"}
    with without_assertion_replays():
        return evaluate(hw or hardware(), Workload("layer", step, batch, 1, 1, ops, meta={"eager_kernels": names}), mapper="analytic", exclude_terms=("thermal",)).step_time_s


def seconds(layer: Any, step: str, batch: int, length: int) -> float:
    """A pass that loops over its tokens is timed at 24 and 48 of them, and a line drawn through the two."""
    phase = "backward" if step == "train_bwd" else "forward"
    once = lambda n: run(operations(layer.trace(step, batch, n), phase, step), step, batch)
    if step in layer.loops and length > 64:
        few, more = once(24), once(48)
        return few + (more - few) / 24 * (length - 24)
    return once(length)

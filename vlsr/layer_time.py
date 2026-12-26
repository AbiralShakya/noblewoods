"""Times of a layer's calls on one A100 in eager PyTorch, for ``vlsr layer --time``. Rough: docs/predictions/layer_ssm_bench.md has the misses."""
from __future__ import annotations

from typing import Any, List

from vlsr.layer_price import operations

CHIP = "examples/systems/calibrated/a100_train_eager.yaml"


def hardware() -> Any:
    from vlsr._resources import resource_path
    from vlsr.spec import load_hardware
    if not hasattr(hardware, "kept"):
        hardware.kept = load_hardware(str(resource_path(*CHIP.split("/"))))
    return hardware.kept


def run(ops: List[Any], step: str, batch: int, hw: Any = None) -> float:
    """Seconds. Each kernel carries the launch time the A100 file states for a PyTorch call from the host."""
    from vlsr.evaluate import evaluate, without_assertion_replays
    from vlsr.ir import Workload
    names = {o.name: "layer" for o in ops if o.kind == "vector"}
    with without_assertion_replays():
        return evaluate(hw or hardware(), Workload("layer", step, batch, 1, 1, ops, meta={"eager_kernels": names}), mapper="analytic", exclude_terms=("thermal",)).step_time_s


def seconds(layer: Any, step: str, batch: int, length: int) -> float:
    """A pass that loops over its tokens is timed at 24 and 48 of them, and a line drawn through the two."""
    phase = "backward" if step == "train_bwd" else "forward"
    once = lambda n: run(operations(layer.trace(step, batch, n), phase, step), step, batch)
    if step != "decode" and length > 128 and any("loops over its tokens" in note and STEP[step] in note for note in layer.notes):
        few, more = once(24), once(48)
        return few + (more - few) / 24 * (length - 24)
    return once(length)


STEP = {"train_fwd": "forward pass", "train_bwd": "backward pass"}

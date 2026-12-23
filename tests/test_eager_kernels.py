"""workloads/eager.py against the recorded traces of PyTorch itself, and the option's off state."""
import collections
import json
from pathlib import Path

import pytest

from vlsr.ir import Precision, Scenario
from workloads import eager
from workloads.builders import BuildOptions, build_workload
from workloads.hf import config_from_dict, load_config

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"qwen3_0p6b": ROOT / "data/models/qwen3_0p6b", "smollm2_360m": ROOT / "data/eager_trace/smollm2_360m",
          "smollm2_135m": ROOT / "data/models/smollm2_135m",
          "llama3_2_1b": ROOT / "data/models/llama3_2_1b"}
WIDTH = {"float32": 4, "bfloat16": 2, "int64": 8, "bool": 1}
# Counted by hand in workloads/eager.py from the CUDA source, where one traced call is not one plain kernel.
SPECIAL = {"_log_softmax", "_log_softmax_backward_data", "nll_loss_forward", "nll_loss_backward", "slice_backward", "embedding", "embedding_dense_backward"}
PRODUCTS = {"mm", "flash_fwd", "flash_bwd"}


def workload(name, layers, phase, batch=7, tokens=11, style="eager", **options):
    raw = json.loads((MODELS[name] / "config.json").read_text())
    cfg = config_from_dict({**raw, "num_hidden_layers": layers, "max_window_layers": layers})
    precision = {"weights": "bf16", "activations": "bf16", "kv_cache": "bf16", "compute": "bf16", "optimizer": "fp32"}
    return build_workload(cfg, Scenario(phase=phase, batch=batch, seq_len=tokens, optimizer=options.pop("optimizer", "adamw"),
                                        precision=Precision(**precision)),
                          BuildOptions(hybrid_training=True, execution_style=style, **options))


def traced(name, layers, phase):
    """(bytes read, bytes written) of each plain kernel, without the 17 that make position ids and the rotary table once a step."""
    rows = [r for r in json.loads((ROOT / f"data/eager_trace/{name}_l{layers}.json").read_text())["rows"] if r["phase"] == phase]
    first = next(i for i, r in enumerate(rows) if r["op"] == "pow") if phase == "forward" else 1
    size = lambda ts: sum(n * WIDTH[t] for t, _, n in ts)  # noqa: E731
    return collections.Counter((size(r["reads"]), size(r["writes"])) for r in rows[first:] if r["op"] not in SPECIAL | PRODUCTS)


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("name", list(MODELS))
def test_every_kernel_and_its_bytes_match_pytorch(name, layers):
    for phase, ours in (("forward", "train_fwd"), ("backward", "train_bwd")):
        wl = workload(name, layers, ours)
        special = ("embed.", "log_softmax", "nll", "_high", "_low", "scatter_add", "embed.bwd_scatter_add.zero")
        got = collections.Counter()
        for op in wl.ops:
            if op.name in wl.meta["eager_kernels"] and not (any(s in op.name for s in special) and "tied" not in op.name):
                got[sum(a.read_bytes for a in op.accesses), sum(a.write_bytes for a in op.accesses)] += 1
        want = traced(name, layers, phase)
        assert got == want, (phase, "ours only", got - want, "PyTorch only", want - got)


def test_the_option_off_changes_nothing_and_unknown_shapes_are_refused():
    for phase in ("train_fwd", "train_bwd"):
        default, compiled = workload("qwen3_0p6b", 2, phase, style=None), workload("qwen3_0p6b", 2, phase, style="compiled")
        assert default == compiled and "eager_kernels" not in default.meta and "execution_style" not in str(default.meta)
        products = [o for o in default.ops if o.kind == "matmul"]
        assert [o for o in workload("qwen3_0p6b", 2, phase).ops if o.kind == "matmul"] == products
    with pytest.raises(ValueError, match="execution_style"):
        workload("qwen3_0p6b", 2, "train_fwd", style="fused")
    cfg = load_config(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
    with pytest.raises(ValueError, match="layer 0"):
        eager.check(cfg, 1, 1)


def test_muon_is_pytorchs_polynomial_and_its_kernels():
    """X <- aX + (bA + cA^2)X with A = XX^T: 4 m^2 n + 2 m^3 operations an iteration, in three products a matrix."""
    wl = workload("qwen3_0p6b", 1, "optimizer", optimizer="muon", muon_ns_iterations=5)
    products = [o for o in wl.ops if o.kind == "matmul"]
    shapes = [(1024, 2048)] * 2 + [(1024, 1024)] * 2 + [(1024, 3072)] * 3
    assert sum(o.flops for o in products) == 5 * sum(4 * m * m * n + 2 * m**3 for m, n in shapes)
    assert len(products) == 5 * 3 * len(shapes) and {o.count for o in products} == {1}
    # torch/optim/_muon.py: lerp_, lerp, the cast, norm, clamp, div_, mul_, add_; and one copy for each of q_proj, gate and up, which are tall
    vectors = [o for o in wl.ops if o.name in wl.meta["eager_kernels"]]
    assert len(vectors) == 8 * len(shapes) + 3 and sum("addmm_copy" in o.name for o in vectors) == 3
    fused = [o for o in wl.ops if o.name.endswith(".adamw")]
    assert all(sum(a.read_bytes + a.write_bytes for a in o.accesses) == 28 * o.m * o.n for o in fused)


@pytest.mark.parametrize("optimizer", ["sgdm", "lion"])
def test_one_state_tensor_optimizers_move_20_bytes_a_parameter(optimizer):
    wl = workload("smollm2_135m", 1, "optimizer", optimizer=optimizer)
    assert wl.ops and all(o.name.endswith(f".{optimizer}") for o in wl.ops)
    assert all(sum(a.read_bytes + a.write_bytes for a in o.accesses) == 20 * o.m * o.n for o in wl.ops)
    assert not any(t.endswith(".exp_avg_sq") for t in wl.tensors())


def test_the_rate_applies_only_to_the_kernels_eager_adds():
    from types import SimpleNamespace as N

    from vlsr import eager_rate
    kernels = [N(ops=[0], bw_fraction=None), N(ops=[1], bw_fraction=None)]
    wl = N(meta={"eager_kernels": {"a": "add"}}, ops=[N(name="a"), N(name="b")])
    eager_rate.apply(N(meta={"eager_kernels": {"stream_fraction": 0.9, "source": "s"}}), wl, kernels)
    assert [k.bw_fraction for k in kernels] == [0.9, None]
    with pytest.raises(ValueError, match="stream_fraction"):
        eager_rate.apply(N(meta={"eager_kernels": {"stream_fraction": 1.5, "source": "s"}}), wl, kernels)

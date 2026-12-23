"""The note that a GPU step is mostly the default token sampler (vlsr/gpu_sampler.py)."""
from types import SimpleNamespace

from vlsr.gpu_sampler import note


def op(name, time_s=1e-6, units=("sm_tensor",)):
    return SimpleNamespace(name=name, time_s=time_s, units=units)


MODEL = [op(f"L{i}.mlp.down", 1e-4) for i in range(36)]
TREE = [op(f"sample.sum.{i}", 1e-6, ("sm_fp32",)) for i in range(5000)]


def test_it_speaks_when_launches_are_mostly_the_sampler():
    text = note(MODEL + TREE, {"launch": 0.09, "memory:hbm": 0.01})
    assert "5,000 of its 5,036" in text and "gumbel_max" in text


def test_it_is_silent_for_the_one_pass_sampler_other_chips_and_a_small_share():
    assert note(MODEL + [op("sample.gumbel")], {"memory:hbm": 0.01}) is None
    assert note([op("L0.mlp", units=("mxu",)), *(op(o.name, units=("vpu",)) for o in TREE)], {"launch": 1.0}) is None
    assert note([op(f"L{i}.mlp", 1e-2) for i in range(36)] + TREE[:50], {"memory:hbm": 1.0}) is None


def test_only_gpus_get_the_serving_sampler_by_default():
    from pathlib import Path

    from vlsr.gpu_sampler import launches_kernels
    from vlsr.spec import load_hardware
    presets = Path(__file__).resolve().parents[1] / "vlsr/presets/hw"
    gpu = {"nvidia_h100_sxm", "nvidia_a100_sxm4_80gb", "nvidia_b200", "amd_mi300x"}
    files = [f for f in [*presets.glob("*.yaml"), *(presets / "real").glob("*.yaml")]]
    assert {f.stem for f in files if launches_kernels(load_hardware(str(f)))} == gpu

"""The traffic study of four chips: D's file is the design it is said to be, a cap and a pace do to a step what the page says."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def parts():
    paths = [str(ROOT / "repro" / d) for d in ("chip_choice", "fixed_area")]
    sys.path[:0] = paths
    kept = {name: sys.modules.pop(name) for name in ("run", "study") if name in sys.modules}      # another study's, already loaded
    try:
        yield __import__("run"), __import__("study")
    finally:
        for p in paths:
            sys.path.remove(p)
        for name in ("run", "study"):
            sys.modules.pop(name, None)
        sys.modules.update(kept)


def test_d_is_the_split_of_the_fixed_area_study(parts):
    _, study = parts
    chip = yaml.safe_load((ROOT / "repro/chip_choice/nw45_split_d.yaml").read_text())
    assert chip == {**study.design(load=16, ports=512, shared=2, vector=20), "chip": "nw45_split_d"}


def test_a_cap_stretches_a_step_until_it_draws_the_cap(parts):
    run, _ = parts
    held = {f"m|c|decode|{b}|{n}": {"s": 1.0, "j": 60.0, "static_w": 30.0} for b in (1, 8) for n in (256, 8192)}
    held |= {f"m|c|prefill|1|{n}": {"s": 1.0, "j": 40.0, "static_w": 30.0} for n in (128, 2048, 4096)}
    s, j = run.steps(held, "m", "c", cap=45).decode(8, 256)
    assert (s, j) == pytest.approx((2.0, 90.0))             # 30 J that move, at 15 W; 60 J of static for the two seconds
    assert run.steps(held, "m", "c", cap=60).decode(8, 256) == pytest.approx((1.0, 60.0))


def test_a_pace_charges_idle_power_for_the_wait(parts):
    run, _ = parts

    class One:
        def decode(self, batch, context):
            return 0.02, 1.0
    assert run.Paced(One(), 0.05, 30.0).decode(1, 256) == pytest.approx((0.05, 1.9))
    assert run.Paced(One(), 0.01, 30.0).decode(1, 256) == pytest.approx((0.02, 1.0))


def test_the_mix_is_the_one_on_the_page(parts):
    run, _ = parts
    mix = run.MIXES["mixed"]
    assert (sum(p for p, _ in mix) / len(mix), sum(o for _, o in mix) / len(mix)) == pytest.approx((1177.6, 300.8))

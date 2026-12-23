"""vlsr.arch_scale: off, it is vlsr.rack; on, each rank runs the builder's own graph and the published times are the paper's."""
import json
import math
from pathlib import Path

import pytest

from vlsr import arch_scale as a, design, rack
from vlsr.run import ModelSource, make_scenario

ROOT = Path(__file__).resolve().parents[1]
QWEN4 = str(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
STEPS = json.loads((ROOT / "data/rack/arch_scale_steps.json").read_text())


def _graph(strategy=None, n=1, batch=16):
    source, scenario = ModelSource(QWEN4), make_scenario("decode", batch, 4096)
    if strategy is None:
        return design._workload(source, scenario)
    with a._rank_graph(strategy, n):
        return design._workload(source, scenario)


@pytest.mark.parametrize("strategy,n", [("tp", 8), ("ep", 64), ("pp", 8), ("dp", 72)])
def test_options_off_is_rack_unchanged(strategy, n):
    shape, one = rack.model_shape(QWEN4), STEPS["qwen4"]
    plain = rack.rack(shape, one, n, "nvl72", strategy, "switch")
    ours = a.scale(shape, one, n, strategy=strategy)
    for key in ("step_s", "comm_s", "compute_s", "tokens_per_s", "energy_j_per_step", "j_per_token", "rack_power_w", "assumptions"):
        assert ours[key] == plain[key], key
    assert ours["scaling_efficiency"] == pytest.approx(plain["scaling_efficiency"], rel=1e-12)


def test_patches_are_removed_even_after_an_error():
    flat, load = rack.flat, design._workload
    with pytest.raises(RuntimeError):
        with a.collective_times("gb200"), a._rank_graph("tp", 8):
            raise RuntimeError
    assert rack.flat is flat and design._workload is load


def test_rank_graph_has_no_collectives_and_reads_each_expert_once():
    one, rank = _graph(), _graph("ep", 64)
    assert not [op for op in rank.ops if op.kind == "collective"]
    assert rank.tokens_per_step == one.tokens_per_step == 16

    def expert_bytes(graph):
        return sum(op.read_bytes() for op in graph.ops if op.name.endswith("experts.select")) if callable(
            getattr(graph.ops[0], "read_bytes", None)) else sum(
            x.read_bytes for op in graph.ops if op.name.endswith("experts.select") for x in op.accesses)
    miss = 31 / 32
    assert expert_bytes(rank) / expert_bytes(one) == pytest.approx(4 * (1 - miss ** 1024) / (256 * (1 - miss ** 16)), rel=1e-6)


def test_one_rank_is_the_one_chip_graph():
    one, rank = _graph(), _graph("tp", 1)
    assert [(op.name, op.flops) for op in one.ops] == [(op.name, op.flops) for op in rank.ops]


def test_published_times_match_what_the_paper_prints():
    printed = {2: 16, 4: 23, 8: 29, 16: 35, 32: 50, 64: 68}      # Fig. 11 bottom, one-shot MC (LL), % over 1.404 us at 128 B
    for g, over in printed.items():
        assert a._curve("one-shot MC", 128, g) == pytest.approx(1.404 * (1 + over / 100), rel=0.01)
    assert a._curve("ring", 4096, 4) == pytest.approx(11.0, rel=0.03)      # Sec. I


def test_our_ring_keeps_its_shape_to_64_gpus():
    level = rack.scaleup_level("nvl72", 72)
    ratio = [rack.flat("all_reduce", 65536, g, level, "ring")["seconds"] / a.published_seconds("all_reduce", 65536, g, "ring")
             for g in (2, 4, 8, 16, 32, 64)]
    assert 2.2 < min(ratio) and max(ratio) < 2.5


def test_smaller_port_never_speeds_a_published_collective():
    for kind, size in (("all_reduce", 65536), ("all_to_all", 524288), ("all_reduce", 1e9)):
        times = []
        for f in (1, 0.5, 0.125, 0.0625):
            with a.collective_times("gb200"):
                times.append(rack.flat(kind, size, 8, rack.scaleup_level("nvl72", 8, f), "switch")["seconds"])
        assert times == sorted(times)


def test_crossover_solves_its_own_equation():
    C, r, L, a0, a1 = 25.64e-3, 0.12, 80, 7e-6, 6.76e-6
    n = a.crossover(C, r, L, a0, a1)
    assert L * (a0 + a1 * (n - 1)) == pytest.approx(C * (r + (1 - r) / n))
    n = a.crossover(C, 0.01, L, 13.7e-6)
    assert L * 13.7e-6 == pytest.approx(C * (0.01 + 0.99 / n))
    assert a.crossover(C, 0.12, L, 13.7e-6) is None               # 3.1 ms repeated on every chip, 1.1 ms of network


def test_copper_reach_agrees_with_rack_and_falls_with_rate():
    assert a.copper_reach(200) == pytest.approx(rack.copper_reach_m()[0], rel=0.01)
    assert a.copper_reach(100) > a.copper_reach(200) > a.copper_reach(400)
    assert "EXTRAPOLATED" in a.cable(400)["basis"]


def test_rank_of_another_split_is_refused():
    with pytest.raises(ValueError, match="rank"):
        a.scale(rack.model_shape(QWEN4), STEPS["qwen4"], 8, strategy="tp", rank=STEPS["qwen4/ep8"])


def test_range_is_the_held_out_error():
    low, high = a.network_range()
    assert 0.8 < low < 1 < high < 1.8 and math.isfinite(high)

"""How many tokens each expert gets: the average, the binomial number, the busiest chip. Off by default."""
import math
from pathlib import Path

import pytest

from vlsr import accuracy
from vlsr.run import make_scenario
from workloads.builders import BuildOptions, build_workload
from workloads.expert_routing import Law, busiest_rank, token_histogram, whole_experts, whole_rank
from workloads.hf import load_config

CONFIG = Path(__file__).resolve().parents[1] / "data" / "models" / "qwen4_35b_a3b" / "config.json"


def graph(users, ranks=1, **build):
    mesh = {"dp": ranks, "ep": ranks} if ranks > 1 else {}
    return build_workload(load_config(str(CONFIG)), make_scenario("decode", users * ranks, 4096, None, mesh), BuildOptions(**build))


def test_histogram_by_hand():
    # Three tokens, an expert chosen by a quarter of them: C(3, m) (1/4)^m (3/4)^(3 - m) = 27, 27, 9, 1 of 64.
    assert token_histogram([0.25], 3) == pytest.approx({1: 27 / 64, 2: 9 / 64, 3: 1 / 64})
    assert token_histogram([1.0, 0.0], 5) == {5: 1.0}


def test_histogram_against_every_outcome():
    # Four experts, two a token, three tokens: all 6^3 outcomes of the joint law.
    law, found = Law("uniform_subsets", 4, 2), {}
    for groups, p in law.exact(3, 1):
        for expert in range(4):
            m = sum(expert in ids for tokens in groups for ids in tokens)
            if m:
                found[m] = found.get(m, 0) + p
    assert token_histogram([0.5] * 4, 3) == pytest.approx(found)


@pytest.mark.parametrize("users", [1, 2, 7, 16, 33, 64, 128, 256])
@pytest.mark.parametrize("floor", [4, 8])
def test_whole_experts_keep_the_tokens_and_the_time(users, floor):
    exact = token_histogram([8 / 256] * 256, users)
    distinct = math.fsum(exact.values())
    rows = whole_experts(exact, distinct, 8 * users)
    assert sum(m * n for m, n in rows) == 8 * users and sum(n for _, n in rows) == round(distinct)
    want = math.fsum(n * max(m, floor) for m, n in exact.items())
    assert sum(n * max(m, floor) for m, n in rows) == pytest.approx(want, rel=0.02)


def test_audited_ratio():
    exact = token_histogram([8 / 256] * 256, 128)
    cost = {floor: math.fsum(n * max(m, floor) for m, n in exact.items()) for floor in (4, 8)}
    assert 2 * cost[4] / cost[8] == pytest.approx(1.19111, abs=1e-5)


def test_busiest_rank():
    peak = busiest_rank((8 / 256,) * 256, 8, 1024, 64)
    assert abs(peak["assignments"] - 154.93) < 4 * math.hypot(peak["standard_error"], 0.066)      # an independent sample of 6,400 layers
    assert sum(m * n for m, n in whole_rank(peak["tokens_by_expert"])) == round(peak["assignments"])
    # Two experts, one a token, two tokens, two ranks: both tokens meet half of the time, so the peak is 1.5.
    small = busiest_rank((0.5, 0.5), 1, 2, 2)
    assert small["assignments"] == pytest.approx(1.5, abs=4 * small["standard_error"])


def test_default_is_the_average():
    plain = graph(64)
    assert plain.ops == graph(64, expert_tokens="mean").ops
    names = [op.name for op in plain.ops if op.name.startswith("L0.experts.gate_up")]
    assert names == ["L0.experts.gate_up", "L0.experts.gate_up.rest"]


def test_option_keeps_the_work():
    plain, spread = graph(64), graph(64, expert_tokens="distribution")
    for kind in ("flops", "weights"):
        total = [sum(op.flops if kind == "flops" else sum(a.read_bytes for a in op.accesses if a.tensor.cls == "weight") for op in g.ops) for g in (plain, spread)]
        assert total[0] == pytest.approx(total[1])
    with accuracy.scope({"expert_tokens": "distribution"}):
        assert graph(64).ops == spread.ops


def test_busiest_chip_only_adds_expert_work():
    even, most = graph(16, 64), graph(16, 64, expert_tokens="busiest_rank")
    gemm = lambda g: sum(op.flops for op in g.ops if ".experts." in op.name and op.kind == "matmul")
    other = lambda g: [op.flops for op in g.ops if ".experts." not in op.name]
    assert gemm(most) / gemm(even) == pytest.approx(155 / 128)
    assert other(most) == other(even)


def test_refusals():
    with pytest.raises(ValueError, match="expert_tokens"):
        graph(1, expert_tokens="median")
    with pytest.raises(ValueError, match="leave one"):
        graph(1, expert_tokens="distribution", expert_routing={"law": "uniform_subsets"})

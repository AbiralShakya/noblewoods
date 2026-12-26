"""vlsr follow: the arithmetic between one simulated chip and many, checked by hand; the simulations behind it have their own tests."""
import json

import pytest

from vlsr import follow, rack
from vlsr.bundled import model

QWEN = str(model("qwen3_8b"))
QWEN = QWEN if QWEN.endswith(".json") else QWEN + "/config.json"
STEP = {"one": {"chip": "x", "feasible": True, "infeasible": None, "phase": "train_fwd", "step_s": 0.1, "tokens_per_step": 4096, "energy_j_per_step": 50.0, "static_w": 100.0, "power_w": 500.0,
                "activation_format": "bf16", "formats": None, "training": None, "memory": None},
        "idle_w": 100.0, "operations": [{"name": "attention", "count": 36, "time_s": 0.04, "energy_j": 20.0, "bound_by": "memory:hbm"}, {"name": "mlp.down", "count": 36, "time_s": 0.05, "energy_j": 25.0, "bound_by": "compute:mxu"},
                       {"name": "attn_residual_add", "count": 36, "time_s": 0.01, "energy_j": 5.0, "bound_by": "compute:vpu"}]}


@pytest.fixture
def one(monkeypatch):
    monkeypatch.setattr(follow, "_simulate_all", lambda jobs, workers=None: [json.loads(json.dumps(STEP)) for _ in jobs])


def level(found, chips, split="tp"):
    return next(r for r in found["levels"] if (r["chips"], r["split"]) == (chips, split))


def test_an_assumed_gain_shortens_its_operations_and_saves_standing_power_only(one):
    found = follow.answer("attention", faster="100%", chip="nvidia_b200", chips=[1, 8])
    alone = level(found, 1)
    assert found["change"]["share"] == pytest.approx(0.4)
    assert alone["step_s_after"] == pytest.approx(0.08) and alone["faster"] == pytest.approx(1.25)
    assert alone["j_per_token_after"] == pytest.approx((50.0 - 100.0 * 0.02) / 4096)
    assert alone["energy_same_traffic"] == pytest.approx(1), "the time it saves it spends waiting"


def test_on_many_chips_the_network_keeps_its_time(one):
    found = follow.answer("attention", faster="2x", chip="nvidia_b200", chips=[8, 32], splits=["tp"])
    shape = rack.model_shape(QWEN, "bf16")
    network = rack.rack(shape, STEP["one"], 8, "nvl72", "tp")["comm_s"]
    eight = level(found, 8)
    assert eight["step_s_before"] == pytest.approx(0.1 / 8 + network) and eight["step_s_after"] == pytest.approx(0.08 / 8 + network)
    assert 1 < level(found, 32)["faster"] < eight["faster"] < 1.25


def test_a_faster_network_changes_nothing_on_one_chip(one):
    found = follow.answer("network", faster="2x", chip="nvidia_b200", chips=[1, 8], splits=["tp"])
    eight = level(found, 8)
    assert level(found, 1)["faster"] == 1
    assert eight["step_s_before"] - eight["step_s_after"] == pytest.approx(eight["network_share"] * eight["step_s_before"] / 2)
    assert eight["energy"] < 1


def test_the_most_a_part_can_give_is_the_step_without_it(one):
    found = follow.answer(chip="nvidia_b200", chips=[1, 8], splits=["tp"])
    most = {p["part"]: p["most"] for p in found["parts"]}
    assert most["attention"]["tp:1"] == pytest.approx(1 / 0.6, rel=1e-4) and most["feed-forward"]["tp:1"] == pytest.approx(2, rel=1e-4)
    assert most["norms and sums"]["tp:1"] == pytest.approx(1 / 0.9, rel=1e-4), "a residual sum beside attention is a sum"
    assert most["network"]["tp:1"] == 1 < most["network"]["tp:8"]
    for part in ("attention", "feed-forward"):         # any gain stays below the most
        assert level(follow.answer(part, faster="1000x", chip="nvidia_b200", chips=[8], splits=["tp"]), 8)["faster"] < most[part]["tp:8"]


@pytest.mark.parametrize("arguments, said", [
    (dict(what="attention"), "how much faster"), (dict(what="banana", faster="20%"), "no operation called"), (dict(what="attention", faster="-5%"), "give a share"), (dict(what="attention", faster="1x"), "must be faster"),
    (dict(what="mac:bf16", faster="20%"), "is a circuit"), (dict(what="attention", given={"period": "x0.8"}), "describe a circuit"), (dict(what="attention", faster="20%", splits=["zz"]), "--split zz"),
    (dict(what="attention", faster="20%", topology="foo"), "--topology foo")])
def test_what_it_cannot_do_it_says(one, arguments, said):
    arguments = dict(arguments)
    with pytest.raises(ValueError, match=said):
        follow.answer(arguments.pop("what"), arguments.pop("given", None), chip="nvidia_b200", **arguments)


def test_a_split_that_does_not_exist_is_refused_and_the_others_stay(one):
    found = follow.answer("attention", faster="20%", chip="nvidia_b200", chips=[576])
    assert "attention heads" in level(found, 576)["skipped"] and level(found, 576, "dp")["faster"] > 1
    assert "cannot: tp: 576 chips > 32 attention heads" in follow.text(found)


def test_a_circuit_goes_through_the_whole_chip():
    """The same change by `vlsr circuit` gives the same step."""
    from vlsr import circuit_answer
    given = {"period": "x0.8", "energy": "-30%"}
    found = follow.answer("mac:bf16", given, chips=[8], splits=["tp"], context=512)
    alone = circuit_answer.answer("mac:bf16", given, steps=[("forward", {"phase": "train_fwd", "batch": 1, "context": 512})])["steps"][0]
    assert level(found, 1)["faster"] == pytest.approx(alone["speed"], rel=1e-6) and level(found, 1)["energy"] == pytest.approx(alone["energy"], rel=1e-3)
    assert found["change"]["clock"]["before_by"] == "mac:bf16" and found["change"]["clock"]["after_by"] == "lane"
    assert "because lane sets it now" in follow.text(found)

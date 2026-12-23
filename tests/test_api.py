"""vlsr.run: the Python way in returns the simulator's numbers for one point as a Card."""
import math
from pathlib import Path

import pytest

import vlsr as nw

MODEL = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "smollm2_135m" / "config.json"


@pytest.fixture(scope="module")
def card():
    return nw.run(str(MODEL), "fabric_hbm", batch=4, context=1024)


def test_card_matches_the_simulator(card):
    res = card.result["results"]
    assert card.feasible and card.chip == "fabric_hbm" and (card.batch, card.context, card.phase) == (4, 1024, "decode")
    assert card.tokens_per_s == res["tokens_per_s"] > 0
    # One of the preset's four chips runs the step: the card is that chip's, and the idle three are said in a note.
    assert res["j_per_token"] > card.energy_j_per_token > 0 and math.isclose(card.power_w, res["power_w"], rel_tol=1e-12)
    assert math.isclose(sum(v for _, v in card.energy_split), sum(res["energy_by_component"].values()) / 4, rel_tol=1e-12)
    assert math.isclose(sum(v for _, v in card.energy_split), card.energy_j_per_token, rel_tol=1e-9)
    assert any("installs 4 chips; with the 3 idle ones" in note for note in card.notes)
    assert card.limits[0][1] == max(res["time_by_component"].values())
    assert card.process is None          # the default process pack adds nothing


def test_card_prints_and_serializes(card):
    text = str(card)
    assert "tokens/s" in text and "J/token" in text and "fabric_hbm" in text
    d = card.to_dict()
    assert "result" not in d and d["tokens_per_s"] == card.tokens_per_s
    assert card.points[0]["batch"] == 4 and "energy_split" in card.points[0]


def test_run_is_callable_after_the_run_module_is_imported():
    import vlsr.run  # noqa: F401  (the `vlsr run` command's module shares the name)

    assert callable(nw.run)


def test_bad_inputs_fail_before_simulating(tmp_path):
    with pytest.raises(ValueError, match="positive integers"):
        nw.run(str(MODEL), "fabric_hbm", batch=0)
    with pytest.raises(ValueError, match="phase"):
        nw.run(str(MODEL), "fabric_hbm", phase="train")
    with pytest.raises(ValueError, match="give a chip spec"):
        nw.run(str(MODEL), "no_such_chip")
    with pytest.raises(FileNotFoundError):
        nw.run(str(tmp_path / "missing.json"), "fabric_hbm")


def test_unsupported_point_is_an_answer_not_a_crash():
    c = nw.run(str(MODEL), "groq_tsp", batch=1, context=128)        # one chip holds 230 MB; this model needs more
    assert not c.feasible and c.infeasible and "infeasible" in str(c)

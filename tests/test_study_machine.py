"""A machine of somebody's own tables: every number asked for, none of ours in it, and the conclusions of examples/experiments/phone_sram_or_array.py."""
import copy
import sys

import pytest

import vlsr
from vlsr.study_machine import tables

sys.path.insert(0, str(vlsr.ROOT / "examples/experiments"))
import phone_sram_or_array as phone  # noqa: E402


def test_what_is_missing_is_asked_for_by_name():
    given = {k: {x: y for x, y in v.items() if x not in ("assumed", "given_ghz", "more_clocks")} for k, v in copy.deepcopy(phone.PHONE["tables"]).items()}
    assert tables("again", **given)["tables"]["array"] == phone.PHONE["tables"]["array"]
    del given["memory"]["standby_w"], given["lanes"]["rate"]["exp"]
    with pytest.raises(ValueError, match="rate.exp"):
        tables("again", **given)
    given["lanes"]["rate"]["exp"] = 0.25
    with pytest.raises(ValueError, match="standby_w"):
        tables("again", **given)


def test_no_number_of_ours_is_in_it():
    base, *_ = phone.pair("llama3_2_1b", "generate", 512)
    rows = base.run().sources
    assert {r["source"] for r in rows} == {"invented for this example", "the engine", "VLSR", "64 bits, one access at a time, no corner to add"} and base.run().used_mm2 == pytest.approx(1.3 + 128 * 0.004 + 64 * 0.0203 + 1.5)


def test_more_sram_for_generation_and_ports_with_an_array_for_prompts():
    base, sram, array, both = phone.pair("llama3_1_8b", "prompt", 512)
    now = base.run().tokens_per_s
    assert array.run().tokens_per_s / now == pytest.approx(1, abs=0.01) and both.run().tokens_per_s / now > 1.3
    base, sram, *_ = phone.pair("llama3_2_1b", "generate", 512)
    assert [c.tensor for c in sram.why(base).crossed] == ["kv"] and 1 < sram.run().tokens_per_s / base.run().tokens_per_s < 1.01


def test_a_machine_that_does_not_fit_names_one_that_does():
    base, *_ = phone.pair("llama3_2_1b", "generate", 512)
    with pytest.raises(vlsr.StudyError) as refused:
        base.change(chip={"arrays": 9}).run()
    assert refused.value.fixes[0].changes["chip"]["arrays"] == 3

"""accuracy: {sum_readback: counted} and compute.arrays.sums_per_block, against the RTL of one array (docs/results/attention_rtl.md)."""
import pytest

from vlsr.accuracy import corrected, scope
from vlsr.chipspec import compile_chip
from vlsr.mappers import sum_readback
from vlsr.mappers.sum_readback import chain, counted, delay, sums, turns

# Attention's value product, BF16, 4,096 keys: clocks of one wave in RTL, by rows and sums a block.
RTL = {64: {1: 12632, 2: 6264, 3: 4232, 4: 4248, 5: 4112, 6: 4112},
       128: {1: 12184, 2: 5944, 3: 3984, 4: 2872, 5: 2416, 6: 2048}}
WAVES = [(rows, separate, clocks) for rows, row in RTL.items() for separate, clocks in row.items()]


@pytest.mark.parametrize("rows, separate, clocks", WAVES)
def test_every_row_of_the_rtl_table_within_5_percent(rows, separate, clocks):
    folds, scores = 4096 // rows, 4096 // rows * 4 * 8          # the next head's score product: as many tiles, no wait
    with sums(separate):
        taken = turns(folds, 4, 8, rows, "bf16", stripes=64, filler=scores)
    assert taken.cycles + scores == pytest.approx(clocks, rel=0.05)
    assert taken.stripes == 4 * separate and taken.additions == (separate - 1) * 4


def test_the_delay_is_three_clocks_a_row_for_bf16_and_one_for_int8():
    assert [delay(64, "bf16"), delay(128, "bf16"), delay(64, "int8"), delay(128, "int8")] == [194, 386, 66, 130]


@pytest.mark.parametrize("rows, blocks", [(64, 25), (128, 49)])
def test_blocks_a_dense_product_needs(rows, blocks):
    """The RTL document: at 8 clocks a tile, 25 blocks taking turns hide the wait on 64 rows and 49 on 128."""
    free = 16 * blocks * 8
    assert turns(16, blocks, 8, rows, "bf16", 1000).cycles == free
    assert turns(16, blocks - 1, 8, rows, "bf16", 1000).cycles > 16 * (blocks - 1) * 8


def test_too_little_sram_takes_the_blocks_in_rounds():
    roomy, tight = (turns(16, 48, 8, 64, "bf16", stripes).cycles for stripes in (48, 12))
    assert roomy == 16 * 48 * 8 and tight == 4 * chain(16, 1, 12, 8, 194)


def test_best_takes_no_more_sums_than_it_needs():
    with sums("best"):
        assert turns(64, 4, 8, 64, "bf16", 64, filler=2048).sums == 4
        assert turns(64, 32, 8, 64, "bf16", 64).sums == 1


def test_off_unless_asked_for():
    spec = {"chip": "t", "base": "design:interposer_25d", "compute": {"arrays": {"count": 8}}}
    plain = compile_chip(spec)
    chosen = compile_chip({**spec, "accuracy": {"sum_readback": "counted"}, "compute": {"arrays": {"count": 8, "sums_per_block": 2}}})
    assert "sums_per_block" not in plain.design_edits and chosen.design_edits["sums_per_block"] == 2
    assert not counted()
    with scope({"sum_readback": "counted"}):
        assert counted()
    with pytest.raises(ValueError, match="sums_per_block"):
        compile_chip({**spec, "compute": {"arrays": {"sums_per_block": 9}}})


def test_the_added_sums_are_in_the_area():
    """2 KB an array for a second sum on 32 BF16 columns, 6 KB for a fourth, at the density of the local SRAM."""
    two, four = sum_readback.area_mm2((64, 64), 2), sum_readback.area_mm2((128, 64), 4)
    assert sum_readback.area_mm2((64, 64), 1) == 0 and four == pytest.approx(3 * two) and 0.005 < two < 0.1


@pytest.fixture(scope="module")
def attention(tmp_path_factory):
    """Attention in one layer of Qwen3-8B at 16 users, as priced on a chip with this many sums a block (None: not counted)."""
    import json
    from functools import lru_cache
    from pathlib import Path

    import yaml

    from vlsr import roofline

    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "data/models/qwen3_8b/config.json").read_text())
    path = tmp_path_factory.mktemp("one") / "config.json"
    path.write_text(json.dumps({**config, "num_hidden_layers": 1}))

    @lru_cache(None)
    def price(name, separate):
        chip = yaml.safe_load((root / f"examples/chips/{name}.yaml").read_text())
        chip["choices"]["attention_folds"] = "overlapped"
        chip["accuracy"] = {name: value for name, value in corrected(45).items() if name != "sum_readback"}        # what the chip files name with one word
        chip["compute"]["arrays"].pop("sums_per_block", None)
        if separate:
            chip["accuracy"]["sum_readback"] = "counted"
            chip["compute"]["arrays"]["sums_per_block"] = separate
        result = roofline._evaluate_one(str(path), chip, "decode", 16, 4096, None, None, None)[1]
        return next(op for op in roofline._ops(result) if op["name"].endswith(".attention"))

    return price


def test_a_chip_with_one_sum_waits_and_with_four_does_not(attention):
    free, one, four = (attention("nw45_vlsr_realistic_128", n)["terms_s"]["compute:mxu"] for n in (None, 1, 4))
    assert one > 3 * free
    assert four == pytest.approx(free, rel=0.01)


def test_best_is_chosen_by_the_kernel_and_not_by_the_product(attention, monkeypatch):
    """Five arrays share 2 MiB. The number that is fastest for the value product alone leaves no room for a second wave."""
    from vlsr.chipspec import arrays_in_use

    monkeypatch.setattr(arrays_in_use, "counts", lambda installed: [installed])        # all five, one region each
    assert attention("nw45_vlsr2", "best")["time_s"] <= attention("nw45_vlsr2", 4)["time_s"] * (1 + 1e-9)


def test_every_number_is_tried_and_a_refusal_of_one_is_not_the_answer():
    from vlsr.mappers.base import CapacityError

    def candidates():
        n = sum_readback._sums.get()
        if n == "best" or n > 4:
            raise CapacityError("too many")
        return (f"plan {min(n, 3)}",), None

    with sums("best"):
        assert sum_readback.tried(lambda: (("one call",), None)) == (("one call",), None)       # not counted: as before
        with scope({"sum_readback": "counted"}):
            assert sum_readback.tried(candidates) == (("plan 1", "plan 2", "plan 3"), None)

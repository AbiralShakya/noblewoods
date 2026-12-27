"""vlsr/estimate.py: the same numbers as the spreadsheet's own scripts give through the engine's unshortened compile, and no field of a chip file ignored."""
import copy
import importlib.util
import json
import random
import time
from pathlib import Path

import pytest
import yaml

from vlsr import array_corrections, estimate

ROOT = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text())
QWEN4 = "qwen4_35b_a3b"


def script(path):
    spec = importlib.util.spec_from_file_location("estimate_against_" + Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def buffer_as_it_was():
    held = array_corrections.REQUESTS
    yield
    array_corrections.REQUESTS = held


def changed(**fields):
    """The published chip with fields changed: ``compute__arrays__count=4``; ``ov`` for overrides, ``acc`` for accuracy."""
    spec = copy.deepcopy(BASE)
    for path, value in fields.items():
        if path in ("ov", "acc"):
            spec["overrides" if path == "ov" else "accuracy"] = {**({"use": "corrected"} if path == "acc" else {}), **value}
            continue
        *heads, last = path.split("__")
        at = spec
        for head in heads:
            at = at.setdefault(head, {})
        at[last] = value
    return spec


STUDY = script("repro/fixed_area/study.py")


def drawn(seed):
    """A random chip file and its number of sums a block; about half of them fit the die."""
    r = random.Random(seed)
    rows, columns = r.choice(((64, 64), (128, 64), (128, 32), (64, 32)))
    sums = r.choice((1, 2, "best"))
    acc = {k: v for k, v in (("hbm_refresh_gap", "counted_512k"), ("corner", "library"), ("array_feeding", "laid_out"), ("sram_cell", "wide"), ("hbm_phy", "soi32"), ("bus_cross_section", "m8"), ("sram_leakage", "high_threshold"))
           if r.random() < 0.25}
    if "sram_cell" in acc:
        acc.pop("sram_leakage", None)                         # the engine takes one of the two
    spec = STUDY.design(rows, columns, r.choice((16384, 24576, 32768, 40960)) // (rows * columns), r.choice((4, 8, 16)), r.choice((256, 384, 512)), sums, r.choice((2, 3, 4)), r.choice((2, 4, 8, 14)), r.choice((4, 6, 8, 12, 16)), **acc)
    spec["accuracy"] = {"use": "corrected", **acc}
    spec["floorplan"]["bus_clock_ratio"], spec["memory"]["hbm"]["stacks"] = r.choice((1, 2, 3)), r.choice((1, 2, 2))
    if r.random() < 0.25:
        spec["overrides"] = {**spec.get("overrides", {}), "workload.precision.weights": "bf16"}
    return spec, 8 if sums == "best" else sums


@pytest.mark.parametrize("seed", range(12))
def test_12_random_chips_give_what_the_scripts_give_to_the_digit(seed):
    run = script("repro/what_vlsr_adds/sheet_or_engine.py")
    model, phase, users = random.Random(100 + seed).choice(((QWEN4, "decode", 16), (QWEN4, "decode", 3), ("qwen3_8b", "decode", 16), ("qwen3_5_2b", "decode", 64), ("qwen3_5_2b", "prefill", 1)))
    for again in range(20):                                   # the next draw that fits its die and holds its model
        spec, sums = drawn(seed + 100 * again)
        if got := run.inputs(spec, model, phase, users):
            break
    seconds, joules, rows = run.fitted.total(run.sheet.chip(got[0], sums), got[1])
    mine = estimate.estimate(spec, model, {"prefill": "prompt"}.get(phase, phase), users, 4096)
    assert mine["step_s"] == pytest.approx(seconds, rel=1e-11) and mine["energy_j"] == pytest.approx(joules, rel=1e-11) and mine["tokens"] == got[2]
    assert sum(o["count"] for o in mine["ops"]) == len(rows)


def test_the_die_of_20_random_chips_against_a_compile_that_keeps_nothing():
    fits = 0
    for seed in range(20):
        spec, _ = drawn(1000 + seed)
        plain = STUDY.area(spec)
        try:
            die = estimate._hardware(spec)["die"]
        except estimate.DieTooSmall as small:
            assert small.used_mm2 == pytest.approx(plain["used"], abs=0.06) and small.of_mm2 == 840 and "error" in plain
            continue
        fits += 1
        assert die["used_mm2"] == pytest.approx(plain["used"], abs=1e-6) and sum(die["parts"].values()) == pytest.approx(die["used_mm2"])
        assert (die["parts"]["arrays"], die["parts"]["shared_sram"]) == pytest.approx((plain["mxu"], plain["sram"]))
    assert fits >= 8


@pytest.mark.parametrize("model, phase, scale, name", [(QWEN4, "decode", "ep 64", "D"), (QWEN4, "decode", "tp 8", "E"), ("qwen3_8b", "decode", "pp 8", "A"), (QWEN4, "train_bwd", "1 chip", "D"), ("qwen3_8b", "train_fwd", "tp 8", "A")])
def test_splits_and_passes_give_what_split_by_scale_stored(model, phase, scale, name):
    run = script("repro/split_by_scale/scale_splits.py")
    split, chips, users = (run.SCALES if phase == "decode" else run.PASSES)[scale]
    run.area.set_buffer(run.SPLITS[name])
    estimate._chips.rows.clear()                              # the refresh buffer above is a number of the module, not of the chip file
    with run.area.arrays_at(1):
        mine = estimate.estimate(run.area.chip(run.SPLITS[name]), model, phase, users, 4096, split=split if chips > 1 else None, chips=chips)
    estimate._chips.rows.clear()
    kept, network = (json.loads((ROOT / f"repro/split_by_scale/{f}.json").read_text())[k] for f, k in (("equation", f"{model} | {phase} | {scale} | {name}"), ("network", f"{model} | {phase} | {scale}")))
    assert mine["chip_s"] == pytest.approx(kept["chip_s"], rel=1e-9)
    if split in ("tp", "ep") and chips > 1:                   # a pipeline's slowest stage is its last, which sends nothing on
        assert mine["network_s"] == pytest.approx(network["a100_ring_s"]) and mine["networks"]["gb200_switch"]["seconds"] == pytest.approx(network["gb200_switch_s"])


def test_all_sum_ports_move_the_dense_tile_from_32_clocks_to_16_and_leave_the_expert():
    tiles = {}
    for banks in (32, 64):
        ops = estimate.estimate(changed(ov={"hardware.tiers.local.active_banks_per_region": banks}), QWEN4)["ops"]
        tiles[banks] = {o["name"]: o for o in ops}
    dense, expert = "in_proj_qkv", "experts.gate_up.rest"
    assert [(tiles[b][dense]["tile"]["clocks"], tiles[b][dense]["limit"]) for b in (32, 64)] == [(32, "sum_ports"), (16, "tokens")]
    assert [(tiles[b][expert]["tile"]["clocks"], tiles[b][expert]["limit"]) for b in (32, 64)] == [(8, "loader"), (8, "loader")]
    assert tiles[32][dense]["runner_up"] == "tokens" and tiles[32][dense]["runner_up_ratio"] == pytest.approx(2)


@pytest.mark.parametrize("fields, knob", [
    ({"thermal__junction_c": 60}, "thermal.junction_c"), ({"power__clock_gating": "off"}, "power.clock_gating"), ({"compute__arrays__dataflow": "output_stationary"}, "compute.arrays.dataflow"),
    ({"compute__special_units__exp_unit": "measured"}, "compute.special_units.exp_unit"), ({"memory__hbm__timing": "ramulator_gap_2"}, "memory.hbm.timing"), ({"acc": {"clock_search": "fine"}}, "accuracy.clock_search"),
    ({"acc": {"fused_stages": None}}, "accuracy.fused_stages"), ({"ov": {"hardware.tiers.hbm.instances": 3}}, "overrides.hardware.tiers.hbm.instances"), ({"blocks": [{"x": 1}]}, "blocks"),
    ({"choices__weight_prefetch": "off"}, "choices.weight_prefetch"), ({"base": "preset:nvidia_h100_sxm5_80gb"}, "base"), ({"options__exclude_terms": ["thermal"]}, "options.exclude_terms"), ({"power__made_up": 1}, "power.made_up")])
def test_a_field_it_cannot_read_is_refused_with_its_name(fields, knob):
    with pytest.raises(estimate.UnreadKnob) as refused:
        estimate.estimate(changed(**fields), QWEN4)
    assert refused.value.knob == knob and knob in str(refused.value)


def test_a_field_left_out_that_the_sheet_has_written_in_is_refused_too():
    spec = copy.deepcopy(BASE)
    del spec["thermal"]
    with pytest.raises(estimate.UnreadKnob, match="thermal.mode"):
        estimate.estimate(spec, QWEN4)


def test_wrong_work_is_refused_by_name():
    for wrong, name in (({"phase": "train"}, "phase"), ({"users": 0}, "users"), ({"chips": 8}, "chips"), ({"split": "dp", "chips": 8}, "split"), ({"network": "x"}, "network")):
        with pytest.raises(ValueError, match=name):
            estimate.estimate(BASE, QWEN4, **{"phase": "decode", **wrong})
    with pytest.raises(ValueError, match="bf16"):
        estimate.estimate(changed(ov={"workload.precision.weights": "int8"}), "qwen3_8b", "train_fwd", 1)


def test_an_answer_is_the_callers_own_and_a_new_knob_value_is_quick():
    estimate.warm("qwen3_8b", users=(16,))
    first = estimate.estimate(BASE, "qwen3_8b")
    first["die"]["parts"].clear(), first["ops"].clear()
    again = estimate.estimate(BASE, "qwen3_8b")
    assert again["die"]["parts"] and again["ops"]
    took = []
    for banks in (5, 6, 7, 9, 10):
        begun = time.perf_counter()
        estimate.estimate(changed(compute__vector__banks_per_array=banks), "qwen3_8b")
        took.append(time.perf_counter() - begun)
    assert sorted(took)[2] < 0.25                             # 30 ms on the machine it was written on

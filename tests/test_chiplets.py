"""vlsr.chiplets: a split holds the same hardware as the one die, refuses what it cannot divide, and is priced."""
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from vlsr.chiplets import evaluate, main, package_price, split_chip
from vlsr.chipspec import compile_chip, runner

REPO = Path(__file__).resolve().parents[1]
MODEL = str(REPO / "examples/chips/qwen4_35b_a3b_config.json")


def chip(name="nw45_vlsr", **changes):
    spec = yaml.safe_load((REPO / f"examples/chips/{name}.yaml").read_text())
    return compile_chip({**spec, "thermal": {"mode": "fixed", "junction_c": 25}, **changes})


def hardware(one, dies, tmp_path):
    if dies == 1:
        return runner.hardware_spec(one, MODEL, 1, 4096)
    part, design = split_chip(one, dies)
    path = tmp_path / "chiplets.yaml"
    path.write_text(yaml.safe_dump(design))
    return runner.hardware_spec(replace(part, base_path=path), MODEL, 1, 4096)


def test_link_area_is_charged_when_asked_for():
    row = {"tokens_per_s": 600.0, "energy_j_per_token": 0.1, "interposer_outline_mm2": 1200.0}
    areas = [split_chip(chip(), 2, link_area=share)[1]["hardware"]["dies"][0]["area_mm2"] for share in (0.0, 0.10)]
    assert areas == [420.0, pytest.approx(462.0)]
    costs = [package_price(row, 2, 5, die_mm2=a)["usd_per_mtok"] for a in areas]
    assert 1.02 < costs[1] / costs[0] < 1.05
    with pytest.raises(ValueError, match="link_area"):
        split_chip(chip(), 2, link_area=1.5)


@pytest.mark.parametrize("dies", [2, 4, 8])
def test_split_holds_the_same_hardware(dies, tmp_path):
    one = chip()
    whole, part = hardware(one, 1, tmp_path), hardware(one, dies, tmp_path)
    for a, b in zip(whole.compute, part.compute, strict=True):
        assert (a.name, a.count) == (b.name, b.count * dies)
        assert a.area_mm2 == pytest.approx(b.area_mm2 * dies)
        assert a.leakage_w == pytest.approx(b.leakage_w * dies, rel=0.02)   # rebuilt per die, not divided
    for a, b in zip(whole.memory, part.memory, strict=True):
        assert a.capacity_bytes == b.capacity_bytes * dies
        assert a.bandwidth_bytes_per_s == pytest.approx(b.bandwidth_bytes_per_s * dies)


def test_split_leaves_the_chip_unchanged():
    one = chip()
    before = repr((one.spec, one.design_edits, one.hardware))
    split_chip(one, 4)
    assert repr((one.spec, one.design_edits, one.hardware)) == before


@pytest.mark.parametrize("changes, dies, message", [
    ({}, 1, "at least 2"), ({}, 3, "does not divide"), ({}, 16, "does not divide"),
    ({"package": {"kind": "microbump_3d"}}, 2, "interposer_25d"),
    ({"overrides": {"hardware.power_limit_w": 100}}, 2, "overrides")])
def test_refusals(changes, dies, message):
    with pytest.raises(ValueError, match=message):
        split_chip(chip(**changes), dies)


def test_divided_kernels_keep_their_time_and_repeated_ones_do_not():
    """A kernel tensor parallelism divides does half the work on half the hardware: the same time as on one die."""
    one, two = (evaluate(chip(), MODEL, 1, 4096, n, keep_ops=True) for n in (1, 2))
    a, b = ({o["name"]: o["time_s"] for o in r["ops"]} for r in (one, two))
    for name in ("L0.experts.select", "L0.in_proj_qkv", "L0.state_fused", "lm_head"):
        assert b[name] == pytest.approx(a[name], rel=0.01)
    assert b["L0.attn_hc.mix"] > 1.5 * a["L0.attn_hc.mix"]
    assert two["tokens_per_s"] < one["tokens_per_s"]


def test_price_by_hand():
    row = {"dies": [{"role": "logic", "area_mm2": 840.0}], "interposer_outline_mm2": 0.0, "tokens_per_s": 1000.0,
           "energy_j_per_token": 0.1}
    p = package_price(row, 1, 45, stacks=0)
    # 58 gross dies, yield (1 + 8.4 x 0.1 / 2)^-2 = 0.496, $2,274 a wafer
    assert p["die_yield"] == pytest.approx(1.42 ** -2)
    assert p["logic_usd"] == pytest.approx(2274 / (58 * 1.42 ** -2), rel=0.02)


def test_command_line_refuses_with_a_message(capsys):
    assert main([str(REPO / "examples/chips/nw45_vlsr.yaml"), "--dies", "3"]) == 2
    assert "does not divide" in capsys.readouterr().out


def test_compute_on_io_moves_the_memory_side_off_the_compute_die():
    one = chip()
    moved = chip(base="design:compute_on_io", package={"kind": "compute_on_io"})
    a, b = (runner.hardware_spec(c, MODEL, 1, 4096) for c in (one, moved))
    assert [u.area_mm2 for u in a.compute] == pytest.approx([u.area_mm2 for u in b.compute])
    assert "carrier_bond" in b.links and "carrier_bond" not in a.links
    used = lambda h: {d["name"]: d["placement_budget"] for d in h.capabilities.installation["dies"]}
    assert set(used(b)) == {"logic", "io_die"} and set(used(a)) == {"logic"}

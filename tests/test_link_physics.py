"""Light, copper and switches of a rack: each option of docs/results/link_physics.md, and that nothing moves without them."""
import json
import math
from pathlib import Path

import pytest
import yaml

from vlsr import accuracy, arch_scale, optical_link as ol, rack, torus

ROOT = Path(__file__).resolve().parents[1]
QWEN3 = str(ROOT / "tests/fixtures/hf_configs/qwen3_8b/config.json")
ONE = {"chip": "a chip", "feasible": True, "infeasible": None, "phase": "decode", "step_s": 0.06934, "tokens_per_step": 16, "energy_j_per_step": 4.595, "static_w": 45.0,
       "power_w": 66.27, "activation_format": "int8", "training": None, "memory": None}
PUBLISHED = {"switch_chips": "published", "copper_loss": "by_length"}


def test_nothing_moves_without_an_option():
    assert (rack.copper_pj_per_bit(), rack.copper_pj_per_bit(100), rack.copper_pj_per_bit(200)) == (rack.copper_pj_per_bit(),) * 3
    assert rack.copper_loss_db(200) == 15.0
    assert rack.optical_pj_per_bit() == 5.701569589851734 and ol.link(112)["losses_db"]["modulator"] == 2.0
    up = rack.levels("nvl72", 72)[0]
    assert (up.switches, up.link_pj_per_bit) == (41, 2 * 1.4699576618071235) and not any("of cable" in n for n in up.notes)


def test_the_ring_reproduces_an_extinction_ratio_it_was_not_given():
    """Yuan et al. measure 3.6 dB between the outer levels of the 200 Gb/s eye; ours come from the dip, the detuning and the swing alone."""
    high, low = ol.ring_levels()
    assert 10 * math.log10(high / low) == pytest.approx(ol.RING_SPECTRUM["outer_er_db"], abs=0.1)
    ratio = 10 ** (0.1 * ol.RING_SPECTRUM["outer_er_db"])
    point = 10 ** -0.6                                                     # the paper's -6 dB: the mean of the levels, or the upper one
    lost = [0.9 - 10 * math.log10(x) for x in (2 * point * (ratio - 1) / (ratio + 1), point * (1 - 1 / ratio))]
    assert lost == pytest.approx(ol.RING_SPECTRUM["range_db"], abs=0.06)
    assert min(lost) < ol.amplitude_loss_db("ring") < max(lost)


def test_amplitude_meets_amplitude():
    now = ol.link(112)
    with accuracy.scope({"optics": "modulation_amplitude"}):
        ring, mzm, light = ol.link(112), ol.link(112, "mzm"), rack.optical_terms()
    # what reaches the diode is the stated sensitivity plus the margin, as amplitude
    high, low = ol.ring_levels()
    other = sum(v for k, v in ring["losses_db"].items() if k not in ("modulator", "margin"))
    arrived = 10 * math.log10(ring["laser_optical_mw"] * (high - low)) - 0.9 - other
    assert arrived == pytest.approx(ol.sensitivity_dbm(112) + ring["losses_db"]["margin"], abs=1e-9)
    assert ring["parts_pj_per_bit"]["laser"] / now["parts_pj_per_bit"]["laser"] == pytest.approx(5.23, abs=0.01)
    assert mzm["losses_db"]["modulator"] == pytest.approx(3.6 + 1.65, abs=0.01)
    assert sum(light.values()) == pytest.approx(6.30, abs=0.01)


def test_copper_at_the_racks_own_length():
    for gbps, db in ((100, 13.42), (200, 21.35)):
        with accuracy.scope({"copper_loss": "by_length"}):
            assert rack.copper_loss_db(gbps) == pytest.approx(db, abs=0.01)
            assert rack.copper_pj_per_bit(gbps) == arch_scale.medium(gbps, 0.8)["copper_pj_per_bit"]
            assert rack.levels("nv4_a100", 4)[0].link_pj_per_bit == pytest.approx(1.47, abs=0.001)          # a board: no length known
    with accuracy.scope(PUBLISHED):
        up, media = rack.levels("nvl72", 72)[0], None
        media = rack.level_media(up)
        cube = torus.level("torus3d:4x4x4", 64)
    assert up.switches == 18 and up.link_pj_per_bit == pytest.approx(2 * 1.8199, abs=1e-3)
    assert media[0]["pj_per_bit"] == pytest.approx(up.link_pj_per_bit / 2) and cube.link_pj_per_bit == pytest.approx(1.8199, abs=1e-3)
    assert up.idle_bits_per_s == rack.levels("nvl72", 72)[0].idle_bits_per_s                                  # the same rate on half the lanes


def test_the_rack_of_a_chip_file_reads_its_network_options(tmp_path):
    chip = tmp_path / "chip.yaml"
    text = (ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text()
    assert accuracy.network_of(ROOT / "examples/chips/nw45_vlsr_realistic.yaml") == {} == accuracy.network_of("nvidia_b200")
    spec = yaml.safe_load(text)
    spec["accuracy"] = {"use": spec["accuracy"], **PUBLISHED}
    chip.write_text(yaml.safe_dump(spec))
    assert accuracy.network_of(chip) == PUBLISHED
    shape = rack.model_shape(QWEN3, "int8")
    with accuracy.network(chip):
        r = rack.rack(shape, ONE, 32, "nvl72", "tp", "switch")
        assert accuracy.choice("corner") is None                                                             # the chip's own options stay with the chip
    plain = rack.rack(shape, ONE, 32, "nvl72", "tp", "switch")
    assert r["network"]["nvl72"]["switches"] == 8 and plain["network"]["nvl72"]["switches"] == 18
    assert r["step_s"] == plain["step_s"] and r["j_per_token"] < 0.65 * plain["j_per_token"]
    with accuracy.scope({"copper_loss": "by_length"}), accuracy.network(ROOT / "examples/chips/nw45_vlsr_realistic.yaml"):
        assert accuracy.choice("copper_loss") == "by_length"                                                 # the command line's own choice is kept
    assert accuracy.choice("switch_chips") is None


def test_late_echoes_are_the_boards_own_reflections():
    """data/serdes/late_echoes.json (repro/late_echoes.py): what fills 0 to 10 MHz hardly matters, and the late peaks sit where the bare boards reflect."""
    d = json.loads((ROOT / "data/serdes/late_echoes.json").read_text())
    stored = {(n, x["tx_mm"][0]): x["sigma_mv"]["isi"] for n in d["reflections_ns"] for x in json.loads((ROOT / "vlsr/stack/steps/_copper.json").read_text())["channels"][n]["cases"]}
    for r in d["rows"]:
        assert r["isi_mv"]["hold"] == pytest.approx(stored[r["channel"], r["package_mm"]], abs=2e-3)
        assert all(v == pytest.approx(r["isi_mv"]["hold"], rel=4e-3) for v in r["isi_mv"].values())
        assert r["late_share"] > 0.8 and r["slow_share_of_late"] < 0.04
        near = [min(abs(ns - t) for end in d["reflections_ns"][r["channel"]].values() for t in end) for k, ns, _ in r["largest"] if k in (53, 54, 67, 74)]
        assert len(near) >= 3 and max(near) < 0.04

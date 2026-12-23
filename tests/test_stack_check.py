"""The accuracy audit (docs/results/simulator_crosscheck.md): its stored numbers still say what the page says, and our side of the
network comparison is still what today's engine returns."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("simulator_crosscheck", ROOT / "repro/simulator_crosscheck.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_our_network_column_is_todays_engine():
    assert check.live() < 1e-4


def test_ring_forms_agree_with_astrasim_on_the_same_inputs():
    assert check.same_inputs() < 1e-3


def test_stationary_folds_match_scalesim_to_the_cycle():
    rows = check.arrays()
    for flow in ("weight_stationary", "input_stationary"):
        assert rows[flow]["exact"] == rows[flow]["n"] == 18


def test_dram_stream_and_small_random_reads():
    hbm2 = {k: (a, b, ours) for k, a, b, ours in check.dram()["hbm2"]}
    assert hbm2["stream"][2] == pytest.approx(hbm2["stream"][0], abs=0.02)
    # Disagreement on record: the engine shares tFAW between the two pseudochannels, so small random reads get half the rate.
    assert hbm2["block32"][2] / hbm2["block32"][0] == pytest.approx(0.5, abs=0.02)


def test_whole_chip_scores():
    a100, tpu = check.a100(), check.tpu()
    assert a100["totals_ms"]["prefill"]["ours_s"] / a100["totals_ms"]["prefill"]["measured_s"] == pytest.approx(0.857, abs=0.005)
    assert tpu["tpuv4"]["all"]["mean_abs"] == pytest.approx(0.26, abs=0.01)
    assert tpu["tpuv6e"]["all"]["mean_abs"] == pytest.approx(0.13, abs=0.01)


def test_heat_against_the_exact_series():
    for r in check.load("heat_3dice")["rows"]:
        assert r["hotspot_mean_c"] == pytest.approx(r["exact_mean_c"], rel=0.005)

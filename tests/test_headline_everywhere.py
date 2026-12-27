"""docs/results/headline_everywhere.md shows the stored runs, its pair differs in its ports alone, and its rule for waiting power is one number for a chip."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("headline_everywhere_run", ROOT / "repro/headline_everywhere/run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)
HELD, PAGE = run.held(), (ROOT / "docs/results/headline_everywhere.md").read_text()


@pytest.mark.parametrize("make", (run.table_energy, run.table_work, run.table_scale, run.table_map, run.table_verdict))
def test_the_page_has_the_tables_of_the_stored_runs(make):
    assert "\n".join(make(HELD)) in PAGE


def test_the_pair_differs_in_its_ports_alone():
    a, b = run.pair("qwen3_8b")
    assert {k: (v, b.values()[k]) for k, v in a.values().items() if b.values()[k] != v} == {"array.ports": (32, 64), "local_sram.ports": (352, 704)}


def test_at_16_users_it_is_the_pair_of_fair_baseline():
    assert {m: round(HELD[run.point(m, 16)[0]]["ratio"], 2) for m in run.MODELS} == {"qwen3_8b": 1.36, "muse_glimmer_30b": 1.60, "qwen4_35b_a3b": 1.16}


def test_a_waiting_chip_draws_the_same_whatever_its_ports():
    waiting = [v[p]["all_on_w"] - v[p]["arrays_w"] for k, v in HELD.items() if " | waiting | " in k for p in ("32", "64")]
    assert len(waiting) == 18 and max(waiting) == pytest.approx(min(waiting), rel=1e-6)


def test_the_slices_line_goes_through_its_two_points():
    for ports, s in run.SLICE.items():
        a, b = run.slice_line(ports)
        assert (a + b / 16, a + b / 2) == pytest.approx((s["at16"], s["at2"]))


def test_from_8_users_the_ports_always_pay():
    assert min(v["ratio"] for v in HELD.values() if v["asked"].get("work") == "generate" and v["asked"]["users"] >= 8) > run.PAYS

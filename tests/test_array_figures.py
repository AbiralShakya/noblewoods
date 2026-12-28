"""The drawings of docs/figures/array_figures.md come from stored data alone, and that data says what the captions say."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "repro/array_figures"
sys.path[:0] = [str(FOLDER), str(FOLDER.parent / "tile_schedule")]
import array_look  # noqa: E402

DRAWN = {"draw_array_slices": ["array_slices.png", "array_slices_sums.svg"], "draw_sum_ports": ["sum_port_timing.svg"], "draw_split_changes": ["split_changes.svg"], "draw_array_congestion": ["array_congestion.png"]}


@pytest.mark.parametrize("script", DRAWN)
def test_script_draws(script, tmp_path):
    subprocess.run([sys.executable, str(FOLDER / f"{script}.py"), str(tmp_path)], check=True, timeout=300)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(DRAWN[script])
    for name in DRAWN[script]:
        assert (tmp_path / name).stat().st_size > 10_000 and (ROOT / "docs/figures" / name).exists()
        assert name in (ROOT / "docs/figures/array_figures.md").read_text()


@pytest.mark.parametrize("name, stored", (("a", "a_wide30"), ("d", "d_flat8r30")))
def test_slices_hold_the_measured_area_and_wire(name, stored):
    found = json.loads((ROOT / f"physical/openroad/array_slice/results/{stored}.json").read_text())
    found = found[0] if isinstance(found, list) else found
    about, boxes, wires = array_look.slice_of(name)
    assert boxes[:, 0].min() >= 0 and (boxes[:, 0] + boxes[:, 2]).max() <= about["die_um"][0] and boxes[:, 1].max() <= about["die_um"][1]
    assert sum(about["cell_area_um2"].values()) == pytest.approx(found["cells_um2"], rel=2e-3)      # measure.py counts the taps named TAP_ as control, 0.1%
    assert about["cell_area_um2"]["cell"] == pytest.approx(found["area_um2"]["cell"] + found["area_um2"].get("repeaters, cell", 0), rel=1e-4)
    sums = sum(v for k, v in found["wire_mm"].items() if k.startswith("sum"))
    assert sum(about["sum_wire_mm"].values()) == pytest.approx(sums, rel=0.25)       # D's bank multiplexers were counted as control there and as sums here


def test_maps_say_which_floorplan_fails():
    over = {n: array_look.packed(f"congestion_{n}.npz.xz")["about"] for n in ("c_failed", "c_routed", "d")}
    assert {n: a["router_report"]["Total"][2] for n, a in over.items()} == {"c_failed": 316, "c_routed": 0, "d": 0}
    for a in over.values():
        assert a["over_in_this_map"] == {m: a["router_report"][m][2] for m in a["metals"]}


def test_trace_is_the_schedule_that_was_asked_for():
    import sum_ports
    from replay import programme
    stored = json.loads((FOLDER / "data/sum_port_trace.json").read_text())["cases"]
    for case in stored.values():
        latency = case["latency"]
        rows, _ = sum_ports.schedule(programme(5, 2, 5), 16, 16, latency, "token bit 0", 5, 1)
        for t, pair, rd, rb, ra, first, wr, wb, wa, *pins in case["trace"]:
            if pair == 0:
                assert (rows[t].get("read") if rd else None) == ((rb, ra, first) if rd else None) and (rows[t].get("write") if wr else None) == ((wb, wa) if wr else None), t
    assert stored["collides"]["wrong"] == stored["collides"]["checked"] and stored["works"]["wrong"] == 0

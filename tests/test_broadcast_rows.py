"""The broadcast weight-load row entries (vlsr/chipspec/data/ch4_hand_022.json; tools/broadcast_rows_entry.py)."""
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
HAND = json.loads((REPO / "vlsr/chipspec/data/ch4_hand_022.json").read_text())["broadcast"]


def test_4_and_16_reproduce_the_stored_values():
    assert HAND["area_mm2_per_array"]["4"] == 0.125304832
    assert HAND["area_mm2_per_array"]["16"] == 0.13513523200000002
    area_mm2 = pytest.importorskip("broadcast_rows_entry", reason="tools/broadcast_rows_entry.py is absent").area_mm2
    for n in ("4", "16"):
        assert math.isclose(area_mm2(int(n)), HAND["area_mm2_per_array"][n], rel_tol=1e-12)


def test_32_rows_by_the_same_method():
    # hand: muxes 4096 x 8 x 1.862 + 2048 x 16 x 1.862 = 0.122 mm2, drivers 32 x (512 + 512) x 0.8 um2 = 0.0262 mm2
    assert HAND["area_mm2_per_array"]["32"] == pytest.approx(0.122028032 + 0.0262144, rel=1e-12)
    assert HAND["rows_added"]["32"]["layers_needed_int8"] == 2        # 4,588 um of tracks over a 3,271 um mesh


def test_chip_spec_accepts_32_and_widens_the_intake():
    import yaml
    from vlsr.chipspec import compile_chip
    spec = yaml.safe_load((REPO / "examples/chips/nw45_final.yaml").read_text())
    spec["compute"]["arrays"]["weight_load"]["rows_per_cycle"] = 32
    assert compile_chip(spec).design_edits["weight_load_rows"] == 32


def test_weight_load_fields_are_labelled_hand_derived_not_characterized():
    # The broadcast entries come from chapters/scripts/ch4_hand_022.py's hand formula, not a routed measurement.
    from vlsr.chipspec import load_spec
    from vlsr.chipspec.schema import schema
    fields = {f["path"]: f for f in schema(load_spec(str(REPO / "examples/chips/nw45_final.yaml")))["fields"]}
    for path in ("compute.arrays.weight_load.rows_per_cycle", "compute.arrays.weight_load.mode"):
        assert fields[path]["status"] == "derived"


def test_routed_entries_are_additive_and_hand_values_unchanged():
    assert HAND["write_pj_per_weight"]["int8"] == pytest.approx(0.7444835636898446, rel=1e-15)
    routed = HAND["routed"]
    for n in ("16", "32"):
        r = routed[n]
        assert r["slow_bus_arrival_ns"] < r["clock_ns"]                       # closes at the slow corner
        # routed write energy per int8 weight sits 40-45 % below the hand entry (docs/results/broadcast_routed.md)
        assert 0.5 < r["write_pj_per_weight_int8"] / HAND["write_pj_per_weight"]["int8"] < 0.65

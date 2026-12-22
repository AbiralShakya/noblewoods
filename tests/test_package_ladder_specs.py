"""Chip-spec fields the package ladder uses reach the design mapping, and the ladder's final_45nm rung 1 is
examples/process_packs/final_45nm.yaml."""
import copy
from pathlib import Path

import pytest
import yaml

from vlsr.chipspec import ChipSpecError, compile_chip
from vlsr.chipspec.runner import design_document

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "tests/fixtures/hf_configs/qwen4_35b_a3b/config.json"
NW45 = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())


def _doc(**edits):
    spec = copy.deepcopy(NW45)
    for path, value in edits.items():
        cur = spec
        *head, last = path.split("__")
        for p in head:
            cur = cur.setdefault(p, {})
        cur[last] = value
    return design_document(compile_chip(spec), str(MODEL), 1, 4096)


def _tier(doc, name):
    return next(t for t in doc["hardware"]["tiers"] if t["name"] == name)


def test_new_fields_reach_the_design_mapping():
    doc = _doc(package__kind="microbump_3d", memory__hbm__bank_mapping="nearest",
               memory__hbm__wide_io={"signal_fraction": 0.1, "lane_rate_gbps": 8, "core_bandwidth": "8.192TB/s"},
               compute__vector__banks_per_array=2, thermal={"mode": "fixed", "junction_c": 25})
    hbm = _tier(doc, "hbm")
    assert hbm["instances"] == 2 and hbm["bank_mapping"] == "nearest" and hbm["wide_io"]["signal_fraction"] == 0.1
    assert doc["hardware"]["logic"]["vector_banks_per_array"] == 2
    assert doc["hardware"]["thermal"]["fixed_junction_c"] == 25.0
    assert doc["hardware"]["dies"][0]["controller_length_mm"] == 7.25
    assert doc["workload"]["context"] == 4096 and doc["workload"]["batch"] == 1


def test_placement_rules_are_appended():
    doc = _doc(package__kind="hybrid_bond_3d", memory__placement=[{"class": "recurrent_state", "level": "stacked"}])
    assert {"class": "recurrent_state", "level": "stacked"} in doc["placement"]


@pytest.mark.parametrize("thermal", [{"mode": "fixed"}, {"mode": "cold"}, {"junction_c": 25}])
def test_thermal_mode_is_checked(thermal):
    spec = copy.deepcopy(NW45)
    spec["thermal"] = thermal
    with pytest.raises(ChipSpecError):
        compile_chip(spec)


def test_ladder_final_45nm_rung_one_is_the_process_pack():
    import importlib.util
    if not (ROOT / "tools/package_ladder.py").is_file():
        pytest.skip("tools/package_ladder.py is absent")
    spec = importlib.util.spec_from_file_location("package_ladder", ROOT / "tools/package_ladder.py")
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    doc = design_document(compile_chip(ladder.spec("f45", "interposer", "solved")), str(MODEL), 16, 4096)
    ref = yaml.safe_load((ROOT / "examples/process_packs/final_45nm.yaml").read_text())
    a, b = copy.deepcopy(doc["hardware"]), copy.deepcopy(ref["hardware"])
    a.pop("clock_domains")
    for h in (a, b):
        h.pop("name"), h.pop("source")
        for die in h["dies"]:
            die.pop("source")
        for circuit in h["logic"]["vector_circuits"].values():
            circuit.pop("source"), circuit.pop("layout", None)     # provenance; every modelled number must match
    assert a == b
    assert doc["options"] == ref["options"]

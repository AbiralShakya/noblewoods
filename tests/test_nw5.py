"""5 nm on ASAP5 as options of a chip file (vlsr/node_scaling.py asap5): against the patches of repro/split_by_node they replace, the stored rows, and what is refused."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from vlsr import node_scaling as ns
from vlsr import packaging_compare as pc
from vlsr.accuracy import scope
from vlsr.chipspec import ChipSpecError, compile_chip, runner
from vlsr.design import inspect_config

ROOT = Path(__file__).resolve().parents[1]
NAME = "nw5_vlsr_realistic"


def spec(**accuracy):
    s = yaml.safe_load((ROOT / f"examples/chips/{NAME}.yaml").read_text())
    s["accuracy"].update(accuracy)
    return s


def compiled(s):
    chip = compile_chip(s)
    e = chip.design_edits
    path = chip.base_path.with_name(f"{e.get('package_kind', chip.base_path.stem)}.yaml")
    with runner._design_scope(e), ns.use(e.get("node_nm"), clock_basis=e.get("clock_basis")):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str(ROOT / "data/models/qwen3_8b/config.json"))
        return inspect_config(d, config_dir=path.parent)


def test_the_option_is_the_studys_patch():
    found = importlib.util.spec_from_file_location("split_by_node_run", ROOT / "repro/split_by_node/run.py")
    study = importlib.util.module_from_spec(found)
    found.loader.exec_module(study)
    with scope({"node_chain": "from_7nm"}), study.asap5(), ns.use(5) as patched:
        pass
    own = ns.asap5(ns.ASAP5_BASIS)
    assert own.factors == pytest.approx(patched.factors, rel=1e-12) and own.period_ratio == pytest.approx(patched.period_ratio, rel=1e-12)
    assert all(own.unit_factors[u] == pytest.approx(f, rel=1e-12) for u, f in patched.unit_factors.items())
    assert (study.ASAP5_AREA, study.ASAP5_PERIOD) == (ns.ASAP5_AREA, ns.ASAP5_PERIOD)


def test_the_other_ways_to_5_nm_and_7_nm_are_as_they_were():
    with ns.use(5) as plain, scope({"node_chain": "from_7nm"}), ns.use(5) as chained:
        assert plain is ns.scaling(5) and chained is ns.chained(5)
    with ns.use(7, clock_basis="asap7_signoff") as seven:
        assert seven is ns.anchored("asap7_signoff")
    with ns.use(7, band="low") as low:
        assert low.factors["logic_area"] == ns.scaling(7).bands["logic_area"][0]


def test_the_chip_and_where_its_numbers_come_from():
    hw = compiled(spec())
    die, bus = hw["fabric"]["dies"][0], hw["fabric"]["controller_routes"]["logic"]
    seven = compiled(yaml.safe_load((ROOT / "examples/chips/nw7_vlsr_realistic.yaml").read_text()))
    assert hw["compute"][0]["freq_ghz"] == pytest.approx(seven["compute"][0]["freq_ghz"] / 0.67, rel=1e-9)
    assert die["area_mm2"] == pytest.approx(201.64) and bus["lane_count"] == pytest.approx(2 * 14.2 * 1562.5, rel=5e-3)
    assert "Borrowed" in bus["assumptions"]["bus_cross_section"] and "bus_cross_section" not in seven["fabric"]["controller_routes"]["logic"]["assumptions"]
    told = ns.provenance(5, "asap5_estimate", "asap5")
    assert told["factors_vs_45nm"]["logic_area"] == pytest.approx(ns.anchored().factors["logic_area"] * 0.366)
    assert told["value_sources"]["clock"]["basis"] == "assumed" and "an assumption" in told["clock"] and "assumed clock" in told["label"]


def test_what_is_refused():
    with pytest.raises(ChipSpecError, match="node_chain: asap5"):
        compile_chip(spec(node_chain="from_7nm"))
    s = spec()
    s["process"]["node"] = 7
    with pytest.raises(ChipSpecError, match="needs process.node 5"):
        compile_chip(s)
    with pytest.raises(ValueError, match="borrow it with bus_edge: stacks"):
        compiled(spec(bus_edge=None))
    with scope({"node_chain": "asap5"}), pytest.raises(ValueError, match="a 5 nm kit"), ns.use(3):
        pass


def test_thirty_two_arrays_give_the_stored_row():
    """repro/ports_by_node ran it with the patches from outside. SRAM energy there is by the rule, not Google's."""
    from vlsr.roofline import roofline_report
    row = next(r for r in json.loads((ROOT / "repro/ports_by_node/points_fused.json").read_text()) if (r["die"][:4], r["model"], r["arrays"], r["ports"]) == ("5 nm", "qwen3_8b", 32, 64))
    s = spec(node_sram_energy=None)
    s["compute"]["arrays"]["count"] = s["compute"]["vector"]["banks_per_array"] = 32
    s["overrides"] = {"hardware.tiers.local.size": "8MiB", "hardware.tiers.local.regions": 32, "hardware.tiers.local.active_banks_per_region": 64,
                      "hardware.tiers.sram.regions": 32, "hardware.tiers.sram.active_banks_per_region": 16}
    found = roofline_report(str(ROOT / "data/models/qwen3_8b/config.json"), s, phase="decode", batch=16, context=4096)["summary"]
    assert found["tokens_per_s"] == pytest.approx(row["tokens_per_s"], rel=0.01) and 1e3 * found["j_per_token"] == pytest.approx(row["mj_per_token"], rel=0.01)

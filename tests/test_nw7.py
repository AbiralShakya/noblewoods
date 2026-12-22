"""7 nm as a first-class target: the ASAP7 anchors are the stored measurements (checked by hand), the clock basis,
the catalog specs, and (with VLSR_HOTSPOT set) nw7 end to end through `vlsr run` and `vlsr roofline`
with its provenance labels."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlsr import node_scaling as ns

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "examples/chips/qwen4_35b_a3b_config.json"
SPECS = ("nw7", "nw7_filled", "nw7_balanced")


def test_wire_and_bond_anchors_are_the_asap7_port_numbers():
    a, s = ns.anchored("iso_45"), ns.anchored("asap7_signoff")
    # RESULTS.md Answer table, ngspice TT: bus one hop 408 vs 824 fJ (closes at 3,138 ps: 2,950 ps at sign-off),
    # least-energy 4-hop bus 279 fJ, low-swing link 235 vs 305 fJ, 9 um bond 1.42 vs 3.75 fJ.
    assert a.wire(1.1) == pytest.approx(408 / 824) and s.wire(1.1) == pytest.approx(279 / 824)
    assert a.wire(0.3) == pytest.approx(235 / 305)
    assert a.f("bond_energy") == pytest.approx(1.42 / 3.75, rel=1e-3)


def test_sram_area_anchor_is_the_asap7_macro_against_the_same_45nm_macro():
    from vlsr.backends import openram
    m45 = openram.macro("freepdk45", 512, 64, 1, "1rw", node_scaled=False)
    # ASAP7 srambank_128x4x64_6t122: 1,244.16 um2 for 512 x 64 bits = 0.3185 mm2/MiB.
    assert 1244.16e-6 / (512 * 64 / 8 / 2 ** 20) == pytest.approx(0.31850496)
    assert ns.anchored().f("sram_area") == pytest.approx(1244.16e-6 / m45["area_mm2"])


def test_unit_factors_are_the_routed_block_ratios():
    a = ns.anchored()
    rows = {(r["block"], r["quantity"]): r["measured"] for r in ns.check_7nm()}
    mxu = (rows[("gemmini_int8_4x4", "incremental pJ/MAC")] * rows[("gemmini_bf16_4x4", "incremental pJ/MAC")]) ** 0.5
    assert a.unit("mxu").f("logic_energy") == pytest.approx(mxu)
    assert a.unit("vpu").f("logic_area") == pytest.approx(rows[("fpnew_lane", "core area")])
    # anchored energies sit above the C V^2 rule (0.1095): the routed blocks' wiring did not shrink with the gate
    assert a.unit("mxu").f("logic_energy") > ns.scaling(7).f("logic_energy")
    assert ns.scaling(7).f("logic_energy") == pytest.approx(0.1095, abs=5e-4)       # the rule itself unchanged


def test_signoff_ratios_by_hand():
    r = ns.anchored("asap7_signoff").period_ratio
    # routed period - worst setup slack: ASAP7 BF16 mesh 4.5 - 0.0550 ns, FreePDK45 control 5.0668 ns.
    assert r["bf16"] == pytest.approx((4.5 - 0.0549758) / 5.06683, rel=1e-6)
    # FPnew lane: 4.5 ns constraint with 2.255 ns of slack -> 2.245 ns, against 2.5617 ns at 45 nm: 0.876, not 4.5/2.56.
    assert r["fpnew"] == pytest.approx((4.5 - 2.25541) / 2.56169, rel=1e-5)
    assert max(r.values()) == r["bf16"]                                    # the BF16 mesh sets the shared clock
    assert ns.anchored("iso_45").period_ratio == {}


def test_clock_basis_needs_7nm_and_the_catalog_specs_compile():
    import yaml
    from vlsr.chipspec import ChipSpecError, compile_chip
    for name in SPECS:
        spec = yaml.safe_load((ROOT / f"examples/chips/{name}.yaml").read_text())
        assert compile_chip(spec).design_edits["node_nm"] == 7
        spec["clock"] = {"basis": "asap7_signoff"}
        assert compile_chip(spec).design_edits["clock_basis"] == "asap7_signoff"
    spec["process"] = {"node": 5}
    with pytest.raises(ChipSpecError, match="clock.basis"):
        compile_chip(spec)
    with pytest.raises(ValueError, match="clock.basis"):
        with ns.use(5, clock_basis="asap7_signoff"):
            pass


def test_provenance_labels_every_value_with_one_of_three_bases():
    p = ns.provenance(7, "asap7_signoff")
    bases = {v["basis"] for v in p["value_sources"].values()}
    assert bases == {"ASAP7-characterized", "scaled", "published"}
    assert p["value_sources"]["arrays (mxu): energy per MAC, idle, area, leakage"]["basis"] == "ASAP7-characterized"
    assert p["value_sources"]["SRAM access energy"]["basis"] == "scaled"
    assert ns.provenance(45) is None and "anchored" not in ns.provenance(3)["label"]


def test_signoff_clock_in_the_compiled_logic():
    """The compiled nw7 hardware runs at 45 nm clock / BF16 ratio under asap7_signoff, unchanged under iso_45."""
    import vlsr.logic as lg
    base = lg.logic_profile("banked_45nm", array_count=8)["compute"][0]["freq_ghz"]
    with ns.use(7, clock_basis="asap7_signoff") as s:
        f = lg.logic_profile("banked_45nm", array_count=8)["compute"][0]["freq_ghz"]
    assert f == pytest.approx(base / s.period_ratio["bf16"])
    with ns.use(7):
        assert lg.logic_profile("banked_45nm", array_count=8)["compute"][0]["freq_ghz"] == pytest.approx(base)


@pytest.mark.skipif(not os.environ.get("VLSR_HOTSPOT"), reason="full simulator run (set VLSR_HOTSPOT)")
def test_nw7_end_to_end_run_and_roofline(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    cli = [sys.executable, "-m", "vlsr.cli"]
    out = subprocess.run(cli + ["run", str(MODEL), "examples/chips/nw7.yaml", "--exact", "--batch", "1", "--context",
                                "4096", "--out", str(tmp_path)], cwd=ROOT, env=env, capture_output=True, text=True,
                         check=True).stdout
    row = json.loads((tmp_path / "exact.json").read_text())[0]
    assert row["feasible"] and row["tokens_per_s"] > 0
    assert row["process"]["label"].startswith("7 nm PREDICTIVE, anchored")
    assert row["process"]["clock_basis"] == "iso_45"
    assert "process 7 nm, arrays (mxu)" in out and "ASAP7-characterized" in out
    rep = json.loads(subprocess.run(cli + ["roofline", str(MODEL), "examples/chips/nw7.yaml", "--batch", "1", "--ctx",
                                           "4096", "--json"], cwd=ROOT, env=env, capture_output=True, text=True,
                                    check=True).stdout)
    assert rep["hooks"]["process"]["node_nm"] == 7
    assert any(a.startswith("process 7 nm, SRAM access energy: scaled") for a in rep["assumptions"])
    # same engine point: the report's step time is the run's
    assert rep["summary"]["step_time_s"] == pytest.approx(row["step_time_s"], rel=1e-9)

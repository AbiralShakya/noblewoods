"""Fixed-temperature mode (hardware.thermal.fixed_junction_c): every die at one stated junction temperature, no
conduction solve, leakage evaluated at that temperature from the characterized leakage laws."""
from pathlib import Path

import pytest

from vlsr.design import _hardware, _load_design_hardware
from vlsr.thermal import PackageThermal, assessment_budget
from vlsr.thermal_leakage import logic_curve, sram_curve

ROOT = Path(__file__).resolve().parents[1]


def _package(junction_c):
    hw = _load_design_hardware(_hardware({"extends": "fabric_hbm", "thermal": {"fixed_junction_c": junction_c}}, ROOT))
    package = PackageThermal(hw, active_ranks=1, link_die_fraction=None)
    package.budget = assessment_budget()
    return hw, package


def test_fixed_junction_prices_leakage_at_the_stated_temperature():
    # Hand derivation. Logic leakage is declared at the logic law's reference (25 C); SRAM leakage at the SRAM
    # reference (50 C). At 65 C, a sampled knot of both laws, leakage = declared watts x law(65) / law(reference).
    # Logic law (FreePDK45 NGSPICE INV_X1/DFF_X1, openroad.logic_temperature_leakage): 65 C -> 1.72727839523098
    # relative to 25 C. SRAM law (OpenRAM FreePDK45 macro envelope, openram.temperature_leakage): 65 C ->
    # 1.1960586788343015 relative to 50 C.
    logic_points, logic_reference, _ = logic_curve()
    sram_points, _ = sram_curve()
    assert logic_reference == 25.0
    assert dict(logic_points)[65.0] == pytest.approx(1.72727839523098, rel=1e-12)
    assert dict(sram_points)[65.0] == pytest.approx(1.1960586788343015, rel=1e-12)

    hw, package = _package(65.0)
    logic = f"compute:{hw.compute[0].name}"
    result = package.assess({f"static:{logic}": 1.0, logic: 3.0, "static:memory:sram": 0.5})
    assert result["status"] == "within modeled junction limit"
    assert result["fixed_junction_c"] == 65.0
    # Every die, the logic die and every HBM base and DRAM die, is at the stated temperature.
    assert all(t == pytest.approx(65.0, abs=1e-9) for t in result["tj_c"].values())
    assert result["leakage_w_per_rank"][f"static:{logic}"] == pytest.approx(1.0 * 1.72727839523098, rel=1e-9)
    assert result["leakage_w_per_rank"]["static:memory:sram"] == pytest.approx(0.5 * 1.1960586788343015, rel=1e-9)


def test_fixed_junction_at_the_reference_leaves_declared_leakage_unchanged():
    hw, package = _package(25.0)
    logic = f"compute:{hw.compute[0].name}"
    result = package.assess({f"static:{logic}": 2.0, "static:memory:sram": 0.5})
    # 25 C is the lower edge of both laws' sampled domains: it must qualify, not fall outside by rounding.
    assert result["status"] == "within modeled junction limit"
    assert result["leakage_w_per_rank"][f"static:{logic}"] == pytest.approx(2.0, rel=1e-12)
    # SRAM law at 25 C relative to its 50 C reference: 146.96 / 181.05 uW, the 1.1 V macro. It was 1.171, from two macros whose current falls with temperature.
    assert result["leakage_w_per_rank"]["static:memory:sram"] == pytest.approx(0.5 * 0.8117169764423209, rel=1e-9)


@pytest.mark.parametrize("thermal, message", [
    ({"fixed_junction_c": "hot"}, "finite temperature"),
    ({"fixed_junction_c": 25, "model": "w_per_mm2"}, "requires thermal.model hotspot"),
])
def test_fixed_junction_rejects_bad_settings(thermal, message):
    with pytest.raises(ValueError, match=message):
        _load_design_hardware(_hardware({"extends": "fabric_hbm", "thermal": thermal}, ROOT))


def test_fixed_junction_at_the_domain_edge_qualifies_on_a_bonded_stack():
    # nw45_final with a hybrid-bonded SRAM die on logic: block temperatures are area-weighted means of the field,
    # which float rounding put just below 25 C (outside the leakage laws' 25-85 C domain). Every block must be
    # exactly 25 C and the point must qualify.
    import yaml
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import _design_scope, design_document

    spec = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())
    spec["package"]["kind"] = "hybrid_bond_3d"
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    chip = compile_chip(spec)
    doc = design_document(chip, str(ROOT / "tests/fixtures/hf_configs/qwen4_35b_a3b/config.json"), 1, 4096)
    with _design_scope(chip.design_edits):
        hw = _load_design_hardware(_hardware(doc["hardware"], ROOT / "examples/design/packaging"))
    package = PackageThermal(hw, active_ranks=1, link_die_fraction=hw.meta["thermal_attribution"]["link_die_fraction"])
    package.budget = assessment_budget()
    power = {f"static:compute:{u.name}": 1.0 for u in hw.compute}
    power.update({f"static:memory:{m.name}": 1.0 for m in hw.memory})
    result = package.assess(power)
    assert result["status"] == "within modeled junction limit", result.get("reason")
    assert all(t == 25.0 for t in result["tj_c"].values())


def test_fixed_junction_needs_no_hotspot_binary(monkeypatch, tmp_path):
    # Fast mode builds the generated package model and never calls HotSpot, so a missing binary must not move it to
    # the power-density screen or stop it.
    from vlsr.backends import resolve_backends
    monkeypatch.setenv("VLSR_HOTSPOT", str(tmp_path / "no_hotspot_here"))
    hw, _ = _package(25.0)
    assert hw.thermal.model == "hotspot"
    assert resolve_backends(hw)["thermal"].name == "hotspot"

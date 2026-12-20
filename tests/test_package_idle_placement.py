"""Shipped package idle splits: the off-die share lands where each preset declares, and nothing is lost or added."""

import math

import pytest

from pathlib import Path

from noblewoods.spec import load_hardware

REAL = Path(__file__).resolve().parents[1] / "noblewoods/presets/hw/real"


def load_preset(name):
    return load_hardware(REAL / f"{name}.yaml")
from noblewoods.thermal import PackageThermal

RESIDUAL = "static:package_static_residual"


@pytest.mark.parametrize("name, fraction, hbm_share", [
    ("nvidia_a100_sxm4_80gb", 0.833720, 0.125239),
    ("google_tpu_v4", 0.985456, 1.0),
])
def test_declared_off_die_idle_lands_on_its_destinations(name, fraction, hbm_share):
    hw = load_preset(name)
    package = hw.package
    assert package.static_on_die_fraction == fraction
    residual_w = package.static_power_w * (1 - fraction)
    destinations = hw.meta["thermal_attribution"]["package_static_residual"]["destinations"]
    assert math.isclose(sum(destinations.values()), 1.0, abs_tol=1e-9)
    assert destinations["memory:hbm"] == hbm_share
    # The shipped presets do not state the HBM tier outline a placed thermal map needs, so the declared split is
    # placed on the in-package HBM reference fabric, whose geometry is complete.
    import dataclasses

    from noblewoods.presets import load_preset as load_fabric

    fabric = load_fabric("fabric_hbm_in_package")
    attribution = {"source": "test: shipped residual destinations", "package_static_residual":
                   hw.meta["thermal_attribution"]["package_static_residual"]}
    model = PackageThermal(dataclasses.replace(fabric, meta={**fabric.meta, "thermal_attribution": attribution}))
    on_stack, off_stack = model.place({RESIDUAL: residual_w})
    ranks = model.geometry[2]
    # Every watt of the residual is placed once: on the HBM stacks and, for the module, off the package stack.
    assert math.isclose(math.fsum((*on_stack.values(), *off_stack.values())), residual_w * ranks, rel_tol=1e-12)
    assert math.isclose(math.fsum(on_stack.values()), residual_w * hbm_share * ranks, rel_tol=1e-9)
    assert math.isclose(off_stack.get(RESIDUAL, 0.0), residual_w * (1 - hbm_share) * ranks, rel_tol=1e-9, abs_tol=1e-12)
    # The die keeps the rest, so die heat plus residual is exactly the measured idle.
    assert math.isclose(package.static_power_w * fraction + residual_w, package.static_power_w, rel_tol=1e-12)
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/design/hbm_decode.yaml"
LINK = "meta.thermal_attribution.link_die_fraction"


def _evaluate(name, asserted):
    import yaml

    from noblewoods.design import evaluate_config

    config = yaml.safe_load(EXAMPLE.read_text())
    config["workload"]["model"] = str(EXAMPLE.parent / config["workload"]["model"])
    config["hardware"] = str(REAL / f"{name}.yaml")
    config["asserted"] = asserted
    return evaluate_config(config)


def test_a100_default_run_charges_the_idle_split_to_the_die():
    """The shipped run evaluates die power density with the estimated link share and the shipped idle split."""
    whole = {"package.static_on_die_fraction": {"value": 1.0, "source": "test: all idle on the die",
                                                "scope": "package"}}
    shipped, all_on_die = _evaluate("nvidia_a100_sxm4_80gb", {}), _evaluate("nvidia_a100_sxm4_80gb", whole)
    coverage = shipped["constraints"]["metric_coverage"]
    assert coverage["die_power"] == [] and coverage["power_density"] == []
    moved = 78.57 * (1 - 0.833720)
    die = lambda result: result["results"]["power_on_die_w"]
    assert die(all_on_die) - die(shipped) == pytest.approx(moved, rel=1e-6)
    assert shipped["results"]["power_density_w_mm2"] == pytest.approx(die(shipped) / 826, rel=1e-9)
    # The split only moves heat between the die and the rest of the module: timing is identical.
    for key in ("tokens_per_s", "step_time_s"):
        assert shipped["results"][key] == pytest.approx(all_on_die["results"][key], rel=1e-12)


def test_a100_die_power_charges_the_routed_hbm_phy_estimate():
    """HBM traffic crosses the GPU-side PHY, whose labelled energy estimate is priced into die power. The L2
    crossbar adds nothing beyond the L2 coefficient that already contains it."""
    default = _evaluate("nvidia_a100_sxm4_80gb", {})
    fields = default["hardware"]["input_evidence"]["fields"]
    for path in ("links.hbm_phy.energy_pj_per_bit", "links.l2_crossbar.energy_pj_per_bit"):
        assert (fields[path]["kind"], fields[path]["estimate"]) == ("derived", True)
    assert fields["links.l2_crossbar.energy_pj_per_bit"]["value"] == 0
    dynamic = lambda result: sum(joules for key, joules in result["results"]["energy_by_component"].items()
                                 if not key.startswith("static"))
    doubled = {"links.hbm_phy.energy_pj_per_bit": {"value": 2 * 1.07, "source": "test: doubled PHY estimate",
                                                   "scope": "links.hbm_phy"}}
    heavier = _evaluate("nvidia_a100_sxm4_80gb", doubled)
    phy_j = dynamic(heavier) - dynamic(default)
    assert phy_j > 0
    assert heavier["results"]["step_time_s"] == pytest.approx(default["results"]["step_time_s"], rel=1e-12)
    die = lambda result: result["results"]["power_on_die_w"]
    assert 0 < die(heavier) - die(default) <= phy_j / default["results"]["step_time_s"] * (1 + 1e-9)

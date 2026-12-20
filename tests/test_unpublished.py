import json
from copy import deepcopy
from io import StringIO

import pytest
import yaml

from noblewoods.cli import _print_power_coverage
from noblewoods.design import _hardware, _installed_power_coverage, _load_design_hardware
from noblewoods.evaluate import evaluate
from noblewoods.ir import Op, Workload
from noblewoods.presets import HW_DIR, resolve_hardware_path
from noblewoods.serving import _service_latency
from noblewoods.spec import hardware_from_dict, load_hardware
from noblewoods.hardware_coverage import coverage
from noblewoods.unpublished import LINK_DIE_FRACTION, unavailable


def test_installed_power_disclosures_match_console_and_json(tmp_path):
    idle = sorted(["links.hbm_phy.leakage_w_per_lane", "package.static_power_w"])
    presets = ("google_tpu_v5e", "amd_mi300x", "intel_gaudi3", "nvidia_b200", "tenstorrent_blackhole_p150")
    for preset in presets:
        declaration = _hardware(preset, tmp_path)
        disclosures = _load_design_hardware(declaration).meta["unpublished_inputs"]
        if preset == "google_tpu_v5e":
            paths = idle
            metric_coverage = {metric: paths for metric in ("idle_power", "step_energy", "board_power")}
            metric, field, label = "idle_power", "power_w", "Idle power"
        else:
            paths = [LINK_DIE_FRACTION]
            metric_coverage = {"die_power": paths, "power_density": [LINK_DIE_FRACTION, "package.area_mm2"]}
            metric, field, label = "die_power", "power_on_die_w", "Die power"
        results = dict.fromkeys(("power_w", "tokens_per_j", "j_per_token", "energy_by_component",
                                 "power_on_die_w", "power_density_w_mm2"))
        results.update(metric_coverage=metric_coverage, unpublished_inputs=disclosures)
        constraints = {"metric_coverage": metric_coverage, "energy_j_per_rank": None}
        scoped = _installed_power_coverage(declaration, results, constraints)
        rendered = json.loads(json.dumps({"results": {**results, "power_coverage": scoped},
                                          "constraints": {**constraints, "power_coverage": scoped}}))
        parsed = rendered["results"]["power_coverage"][metric]
        assert parsed == {"value": None, "unpublished": {path: disclosures[path] for path in paths}, "missing": []}
        assert rendered["results"][field] is None
        assert rendered["results"]["power_coverage"] == rendered["constraints"]["power_coverage"]
        console = StringIO()
        _print_power_coverage(rendered["constraints"], file=console)
        output = console.getvalue()
        assert f"{label} unavailable. Inputs not published by the vendor: {', '.join(paths)}" in output
        for path, row in parsed["unpublished"].items():
            assert f"{path} [{row['classification']}] {row['source']} | scope {row['scope']} | {row['status']}" in output
        if metric == "die_power":
            assert rendered["results"]["power_density_w_mm2"] is None
            area = "package.area_mm2"
            if area in declaration["unpublished"]:
                assert scoped["power_density"]["unpublished"][area] == disclosures[area]
                assert scoped["power_density"]["missing"] == []
                assert "Die power density unavailable. Missing: package.area_mm2" not in output
            else:
                assert scoped["power_density"]["missing"] == [area]
                assert "Die power density unavailable. Missing: package.area_mm2" in output

    assert set(_installed_power_coverage(declaration, {**results, field: 0}, constraints)) == {"power_density"}
    changed = {**declaration, "meta": {**declaration["meta"], "chip": "unverified product"}}
    assert _installed_power_coverage(changed, results, constraints) == {}
    wrong_scope = {**disclosures, LINK_DIE_FRACTION: {**disclosures[LINK_DIE_FRACTION], "scope": "different scope"}}
    partial = _installed_power_coverage(declaration, {**results, "unpublished_inputs": wrong_scope}, constraints)
    assert "die_power" not in partial
    assert partial["power_density"]["missing"] == [LINK_DIE_FRACTION]
    assert partial["power_density"]["unpublished"] == {area: disclosures[area]}


@pytest.mark.parametrize("preset,field", [
    ("intel_gaudi3", "system.interconnect.energy_pj_per_bit"),
    ("tenstorrent_wormhole_n150", "memory.l1.energy_pj_per_bit"),
    ("cerebras_wse3", "memory.sram.energy_pj_per_bit"),
])
def test_installed_dynamic_energy_disclosures_reach_power_metrics(preset, field, tmp_path):
    declaration = _hardware(preset, tmp_path)
    disclosures = _load_design_hardware(declaration).meta["unpublished_inputs"]
    metrics = {"die_power": [field], "power_density": [field]}
    results = dict(power_on_die_w=None, power_density_w_mm2=None,
                   metric_coverage=metrics, unpublished_inputs=disclosures)
    constraints = {"metric_coverage": metrics}
    scoped = _installed_power_coverage(declaration, results, constraints)
    for metric in metrics:
        assert scoped[metric] == {"value": None, "unpublished": {field: disclosures[field]}, "missing": []}
    console = StringIO()
    _print_power_coverage({**constraints, "power_coverage": scoped}, file=console)
    for label in ("Die power", "Die power density"):
        assert f"{label} unavailable. Inputs not published by the vendor: {field}" in console.getvalue()
    assert _installed_power_coverage(declaration, {**results, "unpublished_inputs": {}}, constraints) == {}


def test_tpu_v4_estimated_ici_and_weight_load_inputs():
    prefix = "system.interconnect"
    energy = f"{prefix}.energy_pj_per_bit"
    latency = f"{prefix}.latency_us"
    hw = load_hardware(resolve_hardware_path("google_tpu_v4"))
    weight = "compute.mxu.weight_load_pj_per_pe"
    assert not {energy, latency, f"{weight}.bf16", f"{weight}.int8"} & set(hw.meta["unpublished_inputs"])
    assert hw.system.interconnect.energy_pj_per_bit == 25.0
    assert hw.system.interconnect.latency_us == 1.0
    assert hw.compute[0].weight_load_pj_per_pe == {"bf16": 1.875, "int8": 0.9375}

    op = Op("gather", "collective", "decode", 0.0, "bf16",
            collective="all_gather", collective_bytes=1e6)
    wl = Workload("ici", "decode", 1, 1, 1, [op], meta={
        "parallelism": {"tp": 4},
        "collectives": {"gather": {"axis": "tp", "group_size": 4, "payload_bytes": 1e6}},
    })
    report = evaluate(hw, wl)
    assert latency not in report.memory_completion["missing"]
    assert latency not in report.memory_completion.get("unpublished", {})
    assert energy not in report.missing_energy
    # All-gather over four ranks sends three quarters of the payload per rank at 25 pJ/bit.
    assert report.energy_by_component["interconnect"] == pytest.approx(0.75e6 * 8 * 25e-12)


@pytest.mark.parametrize("preset", ["google_tpu_v6e"])
def test_unpublished_installed_ici_coefficients(preset):
    prefix = "system.interconnect"
    energy = f"{prefix}.energy_pj_per_bit"
    latency = f"{prefix}.latency_us"
    raw = yaml.safe_load(resolve_hardware_path(preset).read_text())
    hw = hardware_from_dict(raw)
    assert {energy, latency} <= unavailable(hw)
    assert hw.system.interconnect.energy_pj_per_bit is None
    assert hw.system.interconnect.latency_us is None

    op = Op("gather", "collective", "decode", 0.0, "bf16",
            collective="all_gather", collective_bytes=1e6)
    wl = Workload("ici", "decode", 1, 1, 1, [op], meta={
        "parallelism": {"tp": 4},
        "collectives": {"gather": {"axis": "tp", "group_size": 4, "payload_bytes": 1e6}},
    })
    partial = evaluate(hw, wl)
    assert partial.memory_completion["qualification"] == "unavailable"
    assert latency in partial.memory_completion["unpublished"]
    assert energy in partial.missing_energy
    assert "interconnect" not in partial.energy_by_component

    raw["asserted"] = {
        field: {"value": value, "source": "explicit test input", "scope": prefix}
        for field, value in ((energy, 2), (latency, 3))
    }
    overridden = evaluate(hardware_from_dict(raw), wl)
    assert latency not in overridden.memory_completion["missing"]
    assert energy not in overridden.missing_energy
    assert overridden.step_time_s > partial.step_time_s
    assert overridden.energy_by_component["interconnect"] > 0

    for report, expected in ((partial, None), (overridden, True)):
        step = report.step_time_s
        point = {
            "schedule": {"policy": "sequential", "expected_request_latency_s": step},
            "stages": [{"name": "decode", "phase": "decode", "calls_per_request": 1,
                        "seconds_per_call": step, "constraints": {"memory_completion": report.memory_completion}}],
            "transfers": [],
            "results": {"token_kind": "output", "feasible": True, "tokens_per_s": 1 / step,
                        "energy_j_per_request": None},
        }
        latency = _service_latency(point, {"ttft_s": 2 * step})["latency"]
        assert latency["ttft_s"] == step
        assert latency["slo_eligible"] is expected
        assert latency["slo_attainment"] == (1 if expected else None)
        assert latency["slo_tokens_per_s"] == (1 / step if expected else None)
        if expected is None:
            assert latency["timing_status"] == "incomplete"


@pytest.mark.parametrize("preset", ["google_tpu_v5p", "google_tpu_v6e"])
def test_unpublished_installed_ici_power(preset):
    hw = load_hardware(resolve_hardware_path(preset))
    assert {"system.interconnect.energy_pj_per_bit", "system.interconnect.idle_w_per_port"} <= unavailable(hw)
    assert hw.system.interconnect.energy_pj_per_bit is None
    assert hw.system.interconnect.idle_w_per_port is None


def test_unpublished_v5e_request_path_requires_product_identity():
    preset = HW_DIR / "google_tpu_v5e.yaml"
    assert "memory.hbm.request_path" in unavailable(load_hardware(preset))

    raw = yaml.safe_load(preset.read_text())
    del raw["meta"]["vendor"]
    with pytest.raises(ValueError, match=r"unpublished\.memory\.hbm\.request_path: disclosure does not match"):
        hardware_from_dict(raw)


def test_unpublished_weight_load_and_link_fields():
    raw = yaml.safe_load((HW_DIR / "google_tpu_v5e.yaml").read_text())
    weight = "compute.mxu.weight_load_pj_per_pe"
    link = "links.hbm_phy"
    fields = {f"{weight}.bf16", f"{weight}.int8", f"{link}.activity", f"{link}.read_host_share"}
    # Exercise the weight-load disclosure on a copy without the preset's weight-load estimate.
    del raw["compute"][0]["weight_load_pj_per_pe"]
    for fmt in ("bf16", "int8"):
        del raw["compute"][0]["evidence"][f"weight_load_pj_per_pe.{fmt}"]
    raw["unpublished"].update({
        field: {"source": "https://docs.cloud.google.com/tpu/docs/v5e", "scope": field}
        for field in fields if field not in raw["unpublished"]
    })

    hw = hardware_from_dict(raw)
    assert fields <= unavailable(hw)
    assert hw.compute[0].weight_load_pj_per_pe == {}
    assert hw.links["hbm_phy"].activity is None
    assert hw.links["hbm_phy"].read_host_share is None

    for field in ("activity", "read_host_share"):
        path = f"{link}.{field}"
        override = deepcopy(raw)
        override["asserted"] = {path: {"value": 0, "source": "explicit test input", "scope": link}}
        hw = hardware_from_dict(override)
        assert getattr(hw.links["hbm_phy"], field) == 0
        assert hw.meta["unpublished_inputs"][path]["status"] == "overridden"

        conflict = deepcopy(raw)
        conflict["links"]["hbm_phy"][field] = 0
        with pytest.raises(ValueError, match="conflicts with an authored value"):
            hardware_from_dict(conflict)

    conflict = deepcopy(raw)
    conflict["compute"][0]["weight_load_pj_per_pe"] = {"bf16": 0}
    with pytest.raises(ValueError, match="conflicts with an authored value"):
        hardware_from_dict(conflict)

    invalid = deepcopy(raw)
    invalid["unpublished"][f"{weight}.invalid"] = invalid["unpublished"][f"{weight}.bf16"]
    with pytest.raises(ValueError, match="unknown key 'invalid'"):
        hardware_from_dict(invalid)


@pytest.mark.parametrize("preset", [
    "intel_gaudi3",
    "nvidia_b200",
    "tenstorrent_blackhole_p150",
    "tenstorrent_wormhole_n150",
])
def test_unpublished_commercial_cooling_density(preset):
    path = resolve_hardware_path(preset)
    raw = yaml.safe_load(path.read_text())
    field = "thermal.max_w_per_mm2"
    hardware = load_hardware(path)
    assert hardware.thermal.max_w_per_mm2 is None
    link_fields = {LINK_DIE_FRACTION} if preset != "tenstorrent_wormhole_n150" else set()
    # Every declared disclosure loads as unavailable, cooling density and link attribution among them.
    assert {field, *link_fields} <= set(raw["unpublished"])
    assert unavailable(hardware) == set(raw["unpublished"])
    assert hardware.meta["unpublished_inputs"][field] == {
        **raw["unpublished"][field],
        "classification": "not published by the vendor",
        "status": "unavailable",
    }


@pytest.mark.parametrize(("preset", "module_power_w", "compute_die_area_mm2"), [
    ("amd_mi300x", 750, 8 * 110),
    ("nvidia_a100_sxm4_80gb", 400, 826),
])
def test_derived_commercial_density_budget(preset, module_power_w, compute_die_area_mm2):
    hardware = load_hardware(resolve_hardware_path(preset))
    assert hardware.thermal.model == "w_per_mm2"
    assert hardware.package.area_mm2 == compute_die_area_mm2
    assert hardware.thermal.max_w_per_mm2 == pytest.approx(module_power_w / compute_die_area_mm2)
    assert "Derived density budget" in hardware.thermal.source
    assert "Installed cooling capacity is unspecified" in hardware.thermal.source
    assert "thermal.max_w_per_mm2" not in unavailable(hardware)
    assert "thermal.max_w_per_mm2" not in hardware.meta.get("unpublished_inputs", {})


@pytest.mark.parametrize("preset", [
    "amd_mi300x", "intel_gaudi3", "nvidia_b200", "tenstorrent_blackhole_p150",
])
def test_unpublished_link_attribution_only_affects_die_metrics(preset):
    path = resolve_hardware_path(preset)
    raw = yaml.safe_load(path.read_text())
    hardware = load_hardware(path)
    assert hardware.meta["unpublished_inputs"][LINK_DIE_FRACTION] == {
        **raw["unpublished"][LINK_DIE_FRACTION],
        "classification": "not published by the vendor",
        "status": "unavailable",
    }
    missing = coverage(hardware, (), include_idle=False, needs_link_attribution=True)
    assert missing["die_power"] == [LINK_DIE_FRACTION]
    # Density also needs the die area, which some vendors leave unpublished.
    area = ["package.area_mm2"] if hardware.package.area_mm2 is None else []
    assert missing["power_density"] == [LINK_DIE_FRACTION, *area]
    assert missing["step_energy"] == missing["board_power"] == []
    override = coverage(hardware, (), include_idle=False, needs_link_attribution=True, link_die_fraction=0)
    assert LINK_DIE_FRACTION not in override.get("die_power", ())


def test_unpublished_link_attribution_checks_physical_scope(tmp_path):
    path = resolve_hardware_path("nvidia_b200")
    raw = yaml.safe_load(path.read_text())
    raw["meta"]["chip"] = "different chip"
    with pytest.raises(ValueError, match="does not match the installed product scope"):
        hardware_from_dict(raw)

    inherited = {"extends": str(path), "links": {"hbm_phy": {
        "source": "Updated citation",
        "assumptions": {"energy_pj_per_bit": "https://doi.org/10.1109/VLSID64188.2025.00096"},
    }}}
    assert LINK_DIE_FRACTION in unavailable(hardware_from_dict(_hardware(inherited, tmp_path)))
    inherited["links"]["hbm_phy"]["lanes"] = raw["links"]["hbm_phy"]["lanes"] + 1
    with pytest.raises(ValueError, match="does not match the installed product scope"):
        hardware_from_dict(_hardware(inherited, tmp_path))


# The HBM PHY energy is unpublished, so its installed JEDEC unit interval carries the PHY case.
@pytest.mark.parametrize(("scope", "field", "changed"), [
    ("links.hbm_phy", "latency_ns", 0.2), ("system.interconnect", "energy_pj_per_bit", 13)])
def test_unpublished_link_attribution_checks_asserted_scope(tmp_path, scope, field, changed):
    path = resolve_hardware_path("nvidia_b200")
    raw = yaml.safe_load(path.read_text())
    record = raw
    for key in scope.split("."):
        record = record[key]
    assert record[field] is not None
    assertion = {"value": record[field], "scope": scope, "source": "Updated citation"}
    inherited = {"extends": str(path), "asserted": {f"{scope}.{field}": assertion}}
    assert LINK_DIE_FRACTION in unavailable(hardware_from_dict(_hardware(inherited, tmp_path)))
    assertion["value"] = changed
    with pytest.raises(ValueError, match="does not match the installed product scope"):
        hardware_from_dict(_hardware(inherited, tmp_path))


def test_configured_and_asserted_link_attribution_override_unpublished():
    raw = yaml.safe_load(resolve_hardware_path("nvidia_b200").read_text())
    raw["meta"]["thermal_attribution"] = {"link_die_fraction": 0}
    hardware = hardware_from_dict(raw)
    assert hardware.meta["thermal_attribution"]["link_die_fraction"] == 0
    assert hardware.meta["unpublished_inputs"][LINK_DIE_FRACTION]["status"] == "overridden"
    assert LINK_DIE_FRACTION not in unavailable(hardware)

    raw["meta"]["thermal_attribution"]["link_die_fraction"] = 0.25
    raw["asserted"] = {LINK_DIE_FRACTION: {"value": 0, "scope": "design", "source": "Test assertion"}}
    hardware = hardware_from_dict(raw)
    assert hardware.meta["thermal_attribution"]["link_die_fraction"] == 0
    assert hardware.meta["asserted_inputs"][LINK_DIE_FRACTION]["derived_value"] == 0.25
    assert hardware.meta["unpublished_inputs"][LINK_DIE_FRACTION]["status"] == "overridden"
    assert LINK_DIE_FRACTION not in unavailable(hardware)

    raw["asserted"][LINK_DIE_FRACTION]["value"] = 1.01
    with pytest.raises(ValueError, match=r"link_die_fraction.value: expected a fraction"):
        hardware_from_dict(raw)

import pytest

from noblewoods import design
from tools.schema_closure import report, trace


def test_generated_dram_scenario_array_defaults_do_not_close_physical_requirements():
    presets = design.system_paths()
    for name, tier in (
        ("fabric_direct_dram", "dram"),
        ("fabric_edge", "lpddr"),
        ("fabric_hbm", "hbm"),
        ("fabric_hbm_hybrid_cache", "hbm"),
        ("fabric_hbm_in_package", "hbm"),
        ("fabric_speculative", "hbm"),
    ):
        raw = design._hardware(name, presets[name].parent)
        rows = {row["path"]: row["status"] for row in report(trace(raw, generated=True))}
        path = f"asserted.memory.{tier}.dram_circuit"
        # A generated circuit has no authored source or scope.
        for field in ("source", "scope"):
            assert rows[f"{path}.{field}"] == "missing_required", (name, field)
        for field in ("act_pre", "act_pre.bitline_per_bit", "act_pre.cell_per_bit",
                      "act_pre.peripheral_per_page", "act_pre.wordline_per_page", "refresh",
                      "standby.reference_c", "standby.samples"):
            assert rows[f"{path}.value.{field}"] == "missing_required", (name, field)


def test_validated_non_idle_disclosures_cover_only_complete_alternatives():
    path = design._rate_paths()["google_tpu_v5e"]
    raw = design._read_mapping(path, check_finite=False)
    package_idle = raw["unpublished"]["package.static_power_w"]
    raw["unpublished"] = {"package.static_power_w": package_idle}
    # Disclose the controller timing on a copy without the preset's controller estimate.
    hbm = next(level for level in raw["memory"] if level["name"] == "hbm")
    del hbm["controller_pipeline"], hbm["evidence"]["controller_pipeline"]
    source = package_idle["source"]
    energy = "memory.hbm.energy_pj_per_bit"
    write_energy = "memory.hbm.write_energy_pj_per_bit"
    vector = "compute.vpu.energy_pj_per_vector_op"
    pipeline = "memory.hbm.controller_pipeline"
    raw["unpublished"].update({
        "memory.1.energy_pj_per_bit": {"source": source, "scope": "HBM incremental transfer energy"},
        f"{vector}.add": {"source": source, "scope": "VPU addition energy"},
        pipeline: {"source": source, "scope": "HBM controller request and response timing"},
    })
    graph = trace(raw)
    missing = "memory.hbm.unmeasured_transfer_boundary"
    unrelated = f"{pipeline}.clock_domain"
    graph.require("test.mixed", "installed memory", "both inputs are required",
                  (graph.input(energy), graph.input(missing)))
    graph.require("test.pipeline", "installed memory", "clock domain is separately required",
                  graph.input(unrelated))
    rows = {row["path"]: row for row in report(graph)}

    group = "@any_of:" + "|".join((energy, write_energy))
    for key in (group, f"@any_of:compute.vpu.energy_pj_per_flop|{vector}.add",
                *(f"{pipeline}.{field}" for field in ("clock_ghz", "request_cycles", "response_cycles", "source"))):
        assert rows[key]["status"] == "optional_alternative"
        assert all(edge.get("provider", "") == "" for edge in rows[key]["evidence"])
    assert rows[f"@any_of:compute.vpu.energy_pj_per_flop|{vector}.fma"]["status"] == "missing_required"
    for key in (energy, missing, unrelated):
        assert rows[key]["status"] == "missing_required"
    disclosure, = rows[f"unpublished.{energy}"]["evidence"]
    assert all(text in disclosure["reason"] for text in
               ("unavailable", "not published by the vendor", source, "HBM incremental transfer energy"))

    raw["unpublished"][pipeline]["scope"] = ""
    rows = {row["path"]: row for row in report(trace(raw))}
    assert rows["unpublished"]["status"] == "invalid"
    assert rows[group]["status"] == "missing_required"


def test_disclosure_metadata_preserves_physical_validation():
    path = design._rate_paths()["intel_gaudi3"]
    raw = design._read_mapping(path, check_finite=False)
    field = "thermal.max_w_per_mm2"
    declaration = f"unpublished.{field}"

    rows = {row["path"]: row["status"] for row in report(trace(raw))}
    assert rows[f"{declaration}.source"] == "source_metadata"
    assert rows[f"{declaration}.scope"] == "source_metadata"
    assert rows["thermal.model"] == "unchecked"

    raw.setdefault("thermal", {})["max_w_per_mm2"] = 1.0
    rows = {row["path"]: row["status"] for row in report(trace(raw))}
    assert rows["unpublished"] == "invalid"
    assert rows[f"{declaration}.scope"] == "unclassified"

    del raw["thermal"]["max_w_per_mm2"]
    raw["unpublished"][field]["max_w_per_mm2"] = 1.0
    rows = {row["path"]: row["status"] for row in report(trace(raw))}
    assert rows["unpublished"] == "invalid"
    assert rows[f"{declaration}.max_w_per_mm2"] == "unclassified"


@pytest.mark.parametrize(("preset", "row_bytes", "indexed"), [
    ("aws_trainium2", [4, 2048, 4096], True),
    ("google_tpu_v6e", 2048, True),
])
def test_row_scoped_hbm_disclosures_keep_quantitative_requirements(preset, row_bytes, indexed):
    raw = design._read_mapping(design._rate_paths()[preset], check_finite=False)
    pipeline = "memory.hbm.controller_pipeline"
    declaration = f"unpublished.{pipeline}"
    rows = {row["path"]: row for row in report(trace(raw))}

    assert "unpublished" not in rows
    assert rows[f"{declaration}.row_bytes"]["status"] == "source_metadata"
    paths = [f"{pipeline}.{field}" for field in ("clock_ghz", "request_cycles", "response_cycles", "source")]
    if indexed:
        paths.append("memory.hbm.access_granularity_bytes")
        paths.append("@any_of:memory.hbm.indexed_read_issue_ns|memory.hbm.random_access_efficiency")
    for path in paths:
        row = rows[path]
        assert row["status"] == "missing_required"
        assert all(not edge["provider"] for edge in row["evidence"])
        assert any(f"row_bytes {row_bytes}" in edge["detail"] for edge in row["evidence"])

    if preset == "aws_trainium2":
        for tier in ("psum", "sbuf"):
            bandwidth = f"memory.{tier}.bandwidth"
            group = f"@any_of:{bandwidth}|{bandwidth}_bytes_per_s"
            assert rows[group]["status"] == "missing_required"
            assert all(not edge["provider"] for edge in rows[group]["evidence"])
            disclosure = f"unpublished.{bandwidth}_bytes_per_s"
            assert rows[f"{disclosure}.source"]["status"] == "source_metadata"
            assert rows[f"{disclosure}.scope"]["status"] == "source_metadata"

    raw["unpublished"][pipeline]["row_bytes"] = [2048, 2048]
    rows = {row["path"]: row["status"] for row in report(trace(raw))}
    assert rows["unpublished"] == "invalid"
    assert rows[f"{declaration}.row_bytes"] == "unclassified"


def test_tpu_v4_states_estimated_hbm_indexed_service_and_controller_staging():
    raw = design._read_mapping(design._rate_paths()["google_tpu_v4"], check_finite=False)
    rows = {row["path"]: row for row in report(trace(raw))}
    hbm = next(tier for tier in raw["memory"] if tier["name"] == "hbm")
    assert hbm["access_granularity_bytes"] == 512
    assert hbm["indexed_read_issue_ns"] == 3.413333333
    assert hbm["controller_pipeline"]["clock_ghz"] == 1.171875
    for field in ("memory.hbm.access_granularity_bytes", "memory.hbm.indexed_read_issue_ns",
                  *(f"memory.hbm.controller_pipeline.{name}"
                    for name in ("clock_ghz", "request_cycles", "response_cycles", "source"))):
        assert rows[field]["status"] == "satisfied"
    assert "unpublished.memory.hbm.controller_pipeline" not in {path.rpartition(".")[0] for path in rows}


def test_tpu_v5p_controller_estimate_leaves_indexed_service_row_scoped():
    raw = design._read_mapping(design._rate_paths()["google_tpu_v5p"], check_finite=False)
    pipeline = "memory.hbm.controller_pipeline"
    rows = {row["path"]: row for row in report(trace(raw))}

    assert "unpublished" not in rows
    assert pipeline not in raw["unpublished"]
    for field in ("clock_ghz", "request_cycles", "response_cycles", "source"):
        assert rows[f"{pipeline}.{field}"]["status"] == "satisfied"
    for path in ("memory.hbm.access_granularity_bytes",
                 "@any_of:memory.hbm.indexed_read_issue_ns|memory.hbm.random_access_efficiency"):
        row = rows[path]
        assert row["status"] == "missing_required"
        assert all(not edge["provider"] for edge in row["evidence"])
        assert any("row_bytes 2048" in edge["detail"] for edge in row["evidence"])


def test_h100_static_disclosures_are_evidence_only_alongside_row_scoped_disclosures():
    preset = design._rate_paths()["nvidia_h100_sxm"]
    raw = design._hardware("nvidia_h100_sxm", preset.parent)
    rows = {row["path"]: row for row in report(trace(raw))}
    for field in ("memory.hbm.latency_ns",):
        declaration = f"unpublished.{field}"
        assert rows[declaration]["status"] == "source_metadata"
        assert any(declaration in edge["detail"] for edge in rows[field]["evidence"])
        assert rows[field]["status"] != "satisfied"
    # Labeled estimates state the PHY timing, activity and energy, the HBM device energy, write timing,
    # controller and the module idle.
    for field in (
        "links.hbm_phy.latency_ns", "links.hbm_phy.activity", "links.hbm_phy.energy_pj_per_bit",
        "memory.hbm.energy_pj_per_bit", "memory.hbm.write_latency_ns", "package.static_power_w",
        *(f"memory.hbm.controller_pipeline.{key}" for key in ("clock_ghz", "request_cycles", "response_cycles")),
    ):
        assert rows[field]["status"] == "satisfied"
        assert f"unpublished.{field}" not in rows
    assert "unpublished.memory.hbm.controller_pipeline.row_bytes" not in rows
    # The HBM3 request granule is stated (the 32-byte L2 sector), so it carries no row-scoped disclosure.
    assert "unpublished.memory.hbm.access_granularity_bytes.row_bytes" not in rows
    assert rows["memory.hbm.access_granularity_bytes"]["status"] == "satisfied"
    pair = ("memory.hbm.energy_pj_per_bit", "memory.hbm.write_energy_pj_per_bit")
    # The stated HBM device energy closes the read/write energy alternative, which leaves no open row.
    assert "@any_of:" + "|".join(pair) not in rows or rows["@any_of:" + "|".join(pair)]["status"] == "satisfied"

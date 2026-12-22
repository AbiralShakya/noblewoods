import importlib
from dataclasses import replace
import json
from math import ceil
from pathlib import Path

import pytest
import yaml

from model_fixtures import full_workload
from vlsr.backends import hotspot
from vlsr.design import evaluate_config
from vlsr.evaluate import evaluate
from vlsr.mappers.accelforge import accelforge_available
from vlsr.run import ModelSource, load_hw, make_scenario, run, save_workload, sweep, verify_mapper
from test_evaluate_helpers import FABRIC_TEST_KR4_STANDBY, fabric_test_hbm_circuit, gemm, wl_of


# The assertions concern mapping, accounting and qualification decisions.
pytestmark = pytest.mark.usefixtures("compact_package_mesh", "hotspot_default")


@pytest.mark.parametrize(("role", "declaration"), [
    ("weights", "int4"),
    ("activations", {"value": "int4", "source": "scenario"}),
    ("compute", "int4"),
])
def test_fixed_table_rejects_embedded_precision_conflicts(tmp_path, role, declaration):
    table = tmp_path / "table.json"
    save_workload(wl_of([gemm("projection", 8, 16, 32)], precision={role: declaration}), table)

    with pytest.raises(ValueError, match=rf"meta\.precision\.{role}='int4'.*bf16"):
        evaluate_config({"hardware": "fabric_hbm", "workload": {"model": str(table)}})


def test_run_and_sweep_validate_embedded_precision_at_source(tmp_path):
    table = tmp_path / "table.json"
    save_workload(wl_of([gemm("projection", 8, 16, 32)], precision={"weights": "int4"}), table)

    with pytest.raises(ValueError, match=r"meta\.precision\.weights='int4'.*bf16"):
        run("fabric_hbm", str(table), [], options={"mapper": "analytic"})
    with pytest.raises(ValueError, match=r"meta\.precision\.weights='int4'.*bf16"):
        sweep({"hardware": ["fabric_hbm"], "models": [str(table)]}, write=False)


@pytest.mark.parametrize("weights", ["bf16", "int4"])
@pytest.mark.parametrize("relative_model", [True, False])
@pytest.mark.parametrize("explicit_scenario", [True, False])
def test_sweep_cli_resolves_fixed_table_from_experiment(tmp_path, monkeypatch, capsys, weights, relative_model,
                                                       explicit_scenario):
    from vlsr import cli

    experiment_dir = tmp_path / "experiment"
    experiment_dir.mkdir()
    table = experiment_dir / "table.json"
    workload = wl_of([gemm("projection", 1, 64, 8)], tokens=12, precision={"weights": weights, "compute": "bf16"})
    save_workload(replace(workload, batch=3, seq_len=71), table)
    model_ref = table.name if relative_model else str(table)
    config = {"name": "fixed-table", "hardware": ["fabric_hbm"], "models": [{"label": "projection", "ref": model_ref}],
              "options": {"mapper": "analytic"}, "store": "full", "output_dir": "../results"}
    if explicit_scenario:
        config["scenarios"] = [{"phase": "prefill", "batch": 1, "seq_len": 4}]
    experiment = experiment_dir / "sweep.yaml"
    experiment.write_text(yaml.safe_dump(config))
    outside = tmp_path / "outside"
    outside.mkdir()
    save_workload(wl_of([gemm("decoy", 2, 2, 2)]), outside / table.name)
    monkeypatch.chdir(outside)

    status = cli.main(["sweep", "../experiment/sweep.yaml", "--quiet"])
    terminal = capsys.readouterr()
    result_path = tmp_path / "results" / "fixed-table.json"
    if weights == "int4":
        assert status == 2
        assert "vlsr sweep: error: operation table meta.precision.weights='int4'" in terminal.err
        assert "bf16" in terminal.err and "Traceback" not in terminal.err
        assert not result_path.exists()
    else:
        assert status == 0, terminal.err
        assert "1 points (0 errors)" in terminal.out
        record, = json.loads(result_path.read_text())["records"]
        assert "error" not in record
        assert record["scenario"] is None
        assert record["workload_meta"]["source"]["op_table"] == str(table)
        summary = record["summary"]
        assert (summary["phase"], summary["batch"], summary["seq_len"]) == ("decode", 3, 71)


@pytest.mark.parametrize(("command", "explicit_scenario"), [("sweep", True), ("sweep", False), ("design", False)])
def test_cli_rejects_missing_table_present_in_caller_directory(tmp_path, monkeypatch, capsys, command,
                                                              explicit_scenario):
    from vlsr import cli

    declaring = tmp_path / "declaring"
    declaring.mkdir()
    if command == "design":
        config = {"hardware": "fabric_hbm", "workload": {"model": "cwd-only.json"}}
        args = ["design", "../declaring/input.yaml", "--json-out", "../declaring/results/design.json"]
    else:
        config = {"hardware": ["fabric_hbm"], "models": ["cwd-only.json"], "output_dir": "results"}
        if explicit_scenario:
            config["scenarios"] = [{"phase": "decode", "batch": 1, "seq_len": 4}]
        args = ["sweep", "../declaring/input.yaml", "--quiet"]
    (declaring / "input.yaml").write_text(yaml.safe_dump(config))
    outside = tmp_path / "outside"
    outside.mkdir()
    save_workload(wl_of([gemm("decoy", 1, 64, 8)]), outside / "cwd-only.json")
    monkeypatch.chdir(outside)

    assert cli.main(args) == 2
    diagnostic = capsys.readouterr().err
    assert "model file 'cwd-only.json' does not exist" in diagnostic
    assert str(declaring / "cwd-only.json") in diagnostic and "Traceback" not in diagnostic
    assert not (declaring / "results").exists()


@pytest.mark.parametrize(("command", "model"), [
    ("sweep", "Qwen/Qwen3-0.6B"),
    ("sweep", "example-org/example-model.json"),
    ("design", "example-org/example-model.json"),
])
def test_resolves_hub_model_despite_caller_directory_collision(tmp_path, monkeypatch, command, model):
    from workloads import hf

    sha = "a" * 40
    model_config = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "qwen3_0p6b" / "config.json"

    def resolve(repo, revision):
        assert (repo, revision) == (model, "main")
        return sha, None

    def fetch(repo, filename, revision):
        assert (repo, revision) == (model, sha)
        return model_config if filename == "config.json" else None

    monkeypatch.setattr(hf, "_resolve_revision", resolve)
    monkeypatch.setattr(hf, "_hub_fetch", fetch)
    declaring = tmp_path / "declaring"
    declaring.mkdir()
    if command == "design":
        config = {"hardware": "fabric_hbm", "workload": {"model": model, "revision": "main", "context": 4},
                  "options": {"mapper": "analytic"}}
    else:
        config = {"hardware": ["fabric_hbm"], "models": [{"ref": model, "revision": "main"}],
                  "scenarios": [{"phase": "decode", "batch": 1, "seq_len": 4}], "options": {"mapper": "analytic"}}
    (declaring / "input.yaml").write_text(yaml.safe_dump(config))
    outside = tmp_path / "outside"
    decoy = outside / model
    decoy.mkdir(parents=True)
    (decoy / "config.json").write_text("{}")
    monkeypatch.chdir(outside)

    if command == "design":
        report = evaluate_config("../declaring/input.yaml", detail=True)["report"]
        meta = report["provenance"]["workload_meta"]
    else:
        output, _ = sweep("../declaring/input.yaml", write=False)
        record, = output["records"]
        assert "error" not in record
        meta = record["workload_meta"]
    assert meta["provenance"]["repo_id"] == model
    assert meta["provenance"]["revision"] == sha


@pytest.mark.parametrize("ref", ["caller-only.yaml", "./devices/caller-only.yaml"])
def test_sweep_rejects_hardware_present_only_in_caller_directory(tmp_path, monkeypatch, capsys, ref):
    from vlsr import cli

    declaring = tmp_path / "declaring"
    declaring.mkdir()
    save_workload(wl_of([gemm("projection", 1, 64, 8)]), declaring / "table.json")
    config = {"hardware": [ref], "models": ["table.json"], "output_dir": "results"}
    (declaring / "input.yaml").write_text(yaml.safe_dump(config))
    outside = tmp_path / "outside"
    decoy = outside / ref
    decoy.parent.mkdir(parents=True)
    decoy.write_text(json.dumps(load_hw("fabric_hbm").to_dict()))
    monkeypatch.chdir(outside)

    assert cli.main(["sweep", "../declaring/input.yaml", "--quiet"]) == 2
    message = capsys.readouterr().err
    assert f"hardware file {ref!r} does not exist at {declaring / ref}" in message
    assert "Traceback" not in message and not (declaring / "results").exists()


def test_declared_sweep_keeps_file_and_builtin_references(tmp_path, monkeypatch):
    from vlsr.run import _resolve_runtime_files
    from vlsr import stacks
    from vlsr.stacks import load_stack

    declaring = tmp_path / "declaring"
    declaring.mkdir()
    save_workload(wl_of([gemm("projection", 1, 64, 8)]), declaring / "table.json")
    local = replace(load_hw("fabric_hbm"), name="declared-device")
    (declaring / "device.yaml").write_text(json.dumps(local.to_dict()))
    profile = "fixture_stack"
    stack_dir = tmp_path / "builtin"
    stack_dir.mkdir()
    monkeypatch.setattr(stacks, "STACK_DIR", stack_dir)
    (stack_dir / f"{profile}.yaml").write_text(yaml.safe_dump({
        "name": profile, "ops": {"matmul": {"kernels": 1, "bytes_factor": 1}}}))
    config = {"hardware": ["device.yaml", "fabric_hbm.yaml"], "models": ["table.json"],
              "options": {"mapper": "analytic", "link_activity": "derived"}}
    (declaring / "input.yaml").write_text(yaml.safe_dump(config))
    outside = tmp_path / "outside"
    outside.mkdir()
    for name in ("device.yaml", "fabric_hbm.yaml", "derived"):
        (outside / name).write_text("caller-only data")
    caller_profile = {"name": "caller-profile", "ops": {"matmul": {"kernels": 1, "bytes_factor": 1}}}
    (outside / profile).write_text(yaml.safe_dump(caller_profile))
    monkeypatch.chdir(outside)

    result, _ = sweep("../declaring/input.yaml", write=False)
    assert [record["hardware_name"] for record in result["records"]] == ["declared-device", "fabric_hbm"]
    assert all("error" not in record for record in result["records"])
    stack = {"stack": profile}
    _resolve_runtime_files(stack, declaring)
    named = load_stack(stack["stack"])
    assert named.name == profile
    assert Path(named.path) == stack_dir / f"{profile}.yaml"
    assert load_stack(f"./{profile}").name == "caller-profile"


@pytest.mark.parametrize("command", ["design", "sweep"])
@pytest.mark.parametrize(("filename", "name", "host_us"),
                         [("profile", "exact-file", 0.25), ("profile.yaml", "suffixed-sibling", 9)])
def test_declared_stack_uses_exact_filename(tmp_path, monkeypatch, command, filename, name, host_us):
    declaring = tmp_path / "declaring"
    extensions = declaring / "extensions"
    extensions.mkdir(parents=True)
    for file, label, us in (("profile", "exact-file", 0.25), ("profile.yaml", "suffixed-sibling", 9)):
        profile = {"name": label, "ops": {"matmul": {"kernels": 1, "bytes_factor": 1, "host_us": us}}}
        (extensions / file).write_text(yaml.safe_dump(profile))
    save_workload(wl_of([gemm("projection", 1, 64, 8)]), declaring / "table.json")
    options = {"mapper": "analytic", "stack": f"./extensions/{filename}"}
    if command == "design":
        config = {"hardware": "fabric_hbm", "workload": {"model": "table.json"}, "options": options}
    else:
        config = {"hardware": ["fabric_hbm"], "models": ["table.json"], "options": options, "store": "full"}
    (declaring / "input.yaml").write_text(yaml.safe_dump(config))
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)

    if command == "design":
        result = evaluate_config("../declaring/input.yaml", detail=True)
        software = result["software_control"]
        assert software["stack"] == name
        assert software["legacy_host_pricing"] == "disabled"
        assert software["host_busy_s"] == 0
        assert result["report"]["stack"] is None
        assert result["report"]["host_issue_s"] == 0
    else:
        output, _ = sweep("../declaring/input.yaml", write=False)
        record, = output["records"]
        assert "error" not in record
        report = record["report"]
        assert report["stack"] == name
        assert report["host_issue_s"] == pytest.approx(host_us * 1e-6)


def test_optimizer_table_keeps_unused_forward_compute_policy(tmp_path):
    config = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "qwen3_0p6b"
    scenario = make_scenario("optimizer", 1, 1, {"compute": "bf16"}, optimizer="adamw")
    workload = ModelSource(config).workload(scenario)
    table = tmp_path / "optimizer.json"
    save_workload(workload, table)

    source = ModelSource(table)
    assert {op.compute_fmt for op in source.fixed.ops if op.kind == "vector"} == {"fp32"}
    assert source.fixed_precision["compute"] == {"bf16"}


def test_fixed_table_allows_mixed_formats_and_unused_precision_policies(tmp_path):
    table = tmp_path / "table.json"
    projection = gemm("projection", 8, 16, 32)
    attention = gemm("attention", 1, 64, 8, fmt="int8")
    left, right, output = attention.accesses
    left = replace(left, tensor=replace(left.tensor, cls="activation", shared_across_batch=False))
    attention = replace(attention, accesses=(left, right, output))
    precision = {"weights": "bf16", "activations": "int8", "compute": "bf16", "kv_cache": "fp16"}
    save_workload(wl_of([projection, attention], precision=precision), table)
    config = {"hardware": "fabric_hbm", "workload": {"model": str(table)}}
    report = evaluate_config(config, detail=True)
    assert report["workload"]["precision"] == precision
    assert {row["compute_fmt"] for row in report["report"]["ops"]} == {"bf16", "int8"}

    save_workload(wl_of([projection, attention], precision={**precision, "compute": "int8"}), table)
    with pytest.raises(ValueError, match=r"meta\.precision\.compute='int8'.*bf16"):
        evaluate_config(config)


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_verification_uses_selected_plan_and_configured_reference(full_workload):
    hw = load_hw("fabric_hbm")
    wl = wl_of([gemm("flat", 1, 64, 8)])
    options = {} if full_workload else {"exclude_terms": ("thermal",)}
    expected = {name: evaluate(hw, wl, mapper=name, **options).ops[0] for name in ("analytic", "accelforge")}

    check = verify_mapper(hw, wl, "accelforge", 1, reference=None, options=options)
    assert check["status"] == "checked 1 shapes"
    row, = check["shapes"]
    assert row["configured_used_mapper"] == "analytic"
    assert row["accelforge_status"] == "native"
    for label, mapper in (("configured", "analytic"), ("accelforge", "accelforge")):
        kernel = expected[mapper]
        assert row[f"{label}_bytes_by_level"] == kernel.bytes_by_level
        hz = hw.unit(row["unit"]).freq_ghz * 1e9
        assert row[f"{label}_cycles_with_memory"] == pytest.approx(kernel.time_s * kernel.clock_factor * hz)
    panels = ceil(64 / hw.unit("mxu").systolic_columns_by_format["bf16"])
    assert row["configured_bytes_by_level"]["sram"] == 144
    assert row["configured_bytes_by_level"]["local"] == 16 * (panels - 1)
    assert row["accelforge_bytes_by_level"]["sram"] == 128 + 16 * panels
    assert "local" not in row["accelforge_bytes_by_level"]

    reverse = verify_mapper(hw, wl, "analytic", 1, reference="accelforge", options=options)["shapes"][0]
    assert reverse["accelforge_bytes_by_level"] == expected["accelforge"].bytes_by_level


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_verification_reports_declined_plan_as_a_fallback():
    hw = load_hw("fabric_hbm")
    projection = gemm("projection", 8, 16, 32)
    weight, activation, output = projection.accesses
    output = replace(output, read_bytes=output.write_bytes)
    wl = wl_of([replace(projection, accesses=(weight, activation, output))])

    check = verify_mapper(hw, wl, "accelforge", 1)
    assert check["status"] == "checked 0 of 1 selected shapes"
    assert "geomean_cycle_ratio" not in check
    row, = check["shapes"]
    assert row["status"] == "fallback"
    assert row["accelforge_used_mapper"] == "analytic"
    assert "dense GEMM" in row["accelforge_fallback_reason"]
    assert "cycle_ratio" not in row


@pytest.mark.parametrize(("mapper", "reference"), [("calibrated", "analytic"), ("accelforge", "calibrated")])
def test_unfitted_calibrated_mapper_reports_actual_fallback(mapper, reference):
    if mapper == "accelforge" and not accelforge_available():
        pytest.skip("pinned AccelForge is unavailable")
    hw = load_hw("fabric_hbm")
    wl = wl_of([gemm("flat", 1, 64, 8)])
    check = verify_mapper(hw, wl, mapper, 1, reference=reference)
    row, = check["shapes"]
    assert row["calibrated_used_mapper"] == "analytic"
    assert "no calibrated efficiency" in row["calibrated_fallback_reason"]
    assert row["status"] == "fallback"
    assert "cycle_ratio" not in row
    assert "cycle_ratio_with_memory" not in row
    assert "geomean_cycle_ratio" not in check


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_fused_native_verification_does_not_assign_member_utilization():
    hw = load_hw("fabric_hbm")
    example = Path(__file__).resolve().parents[1] / "examples" / "design" / "causal_attention.json"
    attention = ModelSource(example).fixed
    opts = {"placement": [{"class": "kv_cache", "level": "hbm"}]}

    check = verify_mapper(hw, attention, "accelforge", 2, options=opts)
    row, = check["shapes"]
    assert row["accelforge_status"] == "native"
    assert row["accelforge_compute_cycles"] > 0
    assert row["accelforge_utilization"] is None
    assert row["cycle_ratio_with_memory"] is None
    assert row["accelforge_traffic_scope"] == "mapper member"
    assert row["accelforge_bytes_by_level"]["hbm"] == 512


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_fitted_reference_uses_compute_only_cycles_for_compute_ratio():
    hw = load_hw("fabric_hbm", patch={"clock_domains": {"mode": "shared"}})
    hw = replace(hw, compute=[replace(unit, efficiency={"matmul": 0.5}) if unit.name == "mxu" else unit
                              for unit in hw.compute])
    wl = wl_of([gemm("flat", 1, 64, 8)])

    row, = verify_mapper(hw, wl, "accelforge", 1, reference="calibrated")["shapes"]
    matrix = hw.unit("mxu")
    macs_per_cycle = matrix.count * matrix.shape[0] * matrix.systolic_columns_by_format["bf16"]
    fitted_compute_cycles = 64 * 8 / (macs_per_cycle * 0.5)
    assert row["calibrated_compute_cycles"] == pytest.approx(fitted_compute_cycles)
    assert row["calibrated_cycles"] > fitted_compute_cycles
    assert row["cycle_ratio"] == pytest.approx(row["accelforge_compute_cycles"] / fitted_compute_cycles)
    # The fitted reference's evaluated duration is its stalled cycle count.
    assert row["calibrated_cycles_with_memory"] == pytest.approx(row["calibrated_cycles"])
    # The native plan's duration also waits for its first operand beat and
    # drains its last output beat, as its mapped wave boundaries report.
    report = evaluate(hw, wl, mapper="accelforge")
    hz = hw.unit(row["unit"]).freq_ghz * 1e9
    wave, = report.ops[0].memory_completion["mapped_wave_boundaries"]
    assert row["accelforge_cycles_with_memory"] == pytest.approx(wave["completion_not_before_s"] * hz)
    assert row["accelforge_cycles_with_memory"] > row["accelforge_cycles"]
    assert row["cycle_ratio_with_memory"] == pytest.approx(
        row["accelforge_cycles_with_memory"] / row["calibrated_cycles_with_memory"])
    # Without causal timing both arms reduce to their mapper cycle counts.
    plain, = verify_mapper(hw, wl, "accelforge", 1, reference="calibrated",
                           options={"include_latency": False})["shapes"]
    assert plain["cycle_ratio"] == pytest.approx(plain["accelforge_compute_cycles"] / fitted_compute_cycles)
    assert plain["cycle_ratio_with_memory"] == pytest.approx(plain["accelforge_cycles"] / plain["calibrated_cycles"])
    assert plain["cycle_ratio_with_memory"] < plain["cycle_ratio"]
    assert plain["calibrated_cycles"] > plain["calibrated_compute_cycles"]


@pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")
def test_run_captures_reference_during_primary_evaluation(tmp_path, monkeypatch):
    from vlsr.fixed_plan import product_repricing

    calls = []
    table = tmp_path / "table.json"
    save_workload(wl_of([gemm("flat", 1, 64, 8)]), table)

    def counted(hw, wl, **options):
        calls.append((options.get("mapper"), "_mapping_observer" in options, product_repricing()))
        return evaluate(hw, wl, **options)

    monkeypatch.setattr(importlib.import_module("vlsr.run"), "evaluate", counted)
    from vlsr.default_assumptions import replaying_defaults

    with replaying_defaults():
        output = run("fabric_hbm", str(table), [], options={"mapper": "analytic"}, verify=("accelforge", 1))
    record, = output["results"]
    assert record["mapper_check"]["status"] == "checked 1 shapes"
    assert [(mapper, observes) for mapper, observes, replay in calls if not replay] == [
        ("analytic", True), ("accelforge", True)]
    assert {(mapper, observes) for mapper, observes, replay in calls if replay} == {("analytic", False)}
    wafer_price = record["default_assumptions"]["cost.wafers.45.wafer_cost_usd"]
    assert wafer_price["kind"] == "default assumption" and wafer_price["basis"]
    lower, upper = wafer_price["sensitivity"]
    cost = record["cost_proxy"]
    logic, = [line for line in cost["lines"] if line["kind"] in ("logic_die", "wafer_scale_logic")]
    # Wafer price scales the logic subtotal at fixed yield and package count.
    for trial in (lower, upper):
        scale = trial["value"][1] / wafer_price["value"][1]
        expected = cost["value"] + (scale - 1) * logic["total_usd"]["central"]
        assert trial["metrics"]["installed_usd"] == pytest.approx(expected)
    assert lower["metrics"]["installed_usd"] < cost["value"] < upper["metrics"]["installed_usd"]


@pytest.mark.parametrize("command", ["run", "sweep"])
@pytest.mark.parametrize("level, hbm_bytes", [("sram", 0), ("hbm", 1024)])
def test_direct_mapper_verification_uses_evaluated_placement(tmp_path, monkeypatch, command, level, hbm_bytes):
    from vlsr import cli
    from vlsr.default_assumptions import replaying_defaults
    from vlsr.fixed_plan import product_repricing

    hw = load_hw("fabric_hbm")
    hw = replace(hw, compute=[replace(unit, efficiency={"matmul": 0.5}) if unit.name == "mxu" else unit
                              for unit in hw.compute])
    hw_path = tmp_path / "hardware.json"
    hw_path.write_text(json.dumps(hw.to_dict()))
    workload = wl_of([gemm("projection", 1, 64, 8)])
    table = tmp_path / "table.json"
    save_workload(workload, table)
    options = {"mapper": "analytic", "placement": [{"class": "weight", "level": level}],
               "overlap": False, "include_latency": True, "launch_mode": "eager"}
    candidate, = evaluate(hw, workload, **dict(options, mapper="calibrated")).ops
    calls = []

    def counted(hw, wl, **opts):
        calls.append(({key: opts[key] for key in options}, product_repricing()))
        return evaluate(hw, wl, **opts)

    monkeypatch.setattr(importlib.import_module("vlsr.run"), "evaluate", counted)
    if command == "run":
        with replaying_defaults():
            output = run(hw_path, str(table), [], options=options, verify=("calibrated", 1))
        record, = output["results"]
    else:
        config = {"name": "placement", "hardware": [hw_path.name], "models": [str(table)],
                  "options": options, "store": "full"}
        experiment = tmp_path / "sweep.yaml"
        experiment.write_text(yaml.safe_dump(config))
        assert cli.main(["sweep", str(experiment), "--output-dir", str(tmp_path), "--quiet",
                         "--verify-mapper", "calibrated", "1"]) == 0
        record, = json.loads((tmp_path / "placement.json").read_text())["records"]

    assert [declared for declared, replay in calls if not replay] == [options, dict(options, mapper="calibrated")]
    pricing_calls = [declared for declared, replay in calls if replay]
    assert bool(pricing_calls) == (command == "run")
    assert all(declared == options for declared in pricing_calls)
    kernel, = record["report"]["ops"]
    check = record["mapper_check"]
    assert check["arms"] == {role: {"feasible": True, "infeasibility_reasons": []}
                             for role in ("reference", "candidate")}
    row, = check["shapes"]
    assert row["status"] == "compared"
    assert row["analytic_bytes_by_level"] == kernel["bytes_by_level"]
    assert row["calibrated_bytes_by_level"] == candidate.bytes_by_level
    # W[64, 8] is read once from its declared home. A[1, 64] and C[1, 8]
    # remain in SRAM, with two bytes per BF16 element.
    assert hbm_bytes == (64 * 8 * 2 if level == "hbm" else 0)
    assert row["analytic_bytes_by_level"].get("hbm", 0) == hbm_bytes
    assert row["calibrated_bytes_by_level"].get("hbm", 0) == hbm_bytes
    if level == "sram":
        assert row["analytic_bytes_by_level"]["sram"] == (64 * 8 + 64 + 8) * 2
    hz = hw.unit(row["unit"]).freq_ghz * 1e9
    reference_cycles = kernel["time_s"] * kernel["clock_factor"] * hz
    candidate_cycles = candidate.time_s * candidate.clock_factor * hz
    assert row["analytic_cycles_with_memory"] == pytest.approx(reference_cycles)
    assert row["calibrated_cycles_with_memory"] == pytest.approx(candidate_cycles)
    assert row["cycle_ratio_with_memory"] == pytest.approx(candidate_cycles / reference_cycles)


@pytest.fixture(scope="module")
def thermal_mapper_inputs():
    # Thermal and board decisions need complete standby: the fixture characterizes HBM and the KR4 lanes.
    hw = load_hw("fabric_hbm", patch=[{"clock_domains": {"mode": "shared"}}, FABRIC_TEST_KR4_STANDBY,
                                      fabric_test_hbm_circuit()])
    compute = [replace(unit, efficiency={"matmul": 0.5}) if unit.name == "mxu" else unit for unit in hw.compute]
    hw = replace(hw, compute=compute, thermal=replace(hw.thermal, model="w_per_mm2"),
                 meta={**hw.meta, "validation": "mapper comparison algebraic fixture"})
    workload = replace(wl_of([gemm("projection", 1, 64, 8)], tokens=12), batch=3, seq_len=71)
    nominal = [evaluate(hw, workload, mapper=mapper, thermal_policy="ignore", pin={"cls:weight": "sram"})
               for mapper in ("analytic", "calibrated")]
    analytic, calibrated = nominal
    assert analytic.power_w < calibrated.power_w
    assert analytic.power_density_w_mm2 < calibrated.power_density_w_mm2
    density_cap = (analytic.power_density_w_mm2 + calibrated.power_density_w_mm2) / 2
    board_cap = (analytic.power_w + calibrated.power_w) / 2
    return replace(hw, thermal=replace(hw.thermal, max_w_per_mm2=density_cap)), workload, board_cap


def _assert_comparison_rejected(check, primary, hw, limit="thermal"):
    rejected = "reference" if primary == "calibrated" else "candidate"
    feasible = "candidate" if rejected == "reference" else "reference"
    assert check["arms"][feasible] == {"feasible": True, "infeasibility_reasons": []}
    assert check["arms"][rejected]["feasible"] is False
    reason, = check["arms"][rejected]["infeasibility_reasons"]
    if limit == "thermal":
        assert "thermal budget exceeded (reject policy)" in reason
        assert f"against {hw.thermal.max_w_per_mm2:g} W/mm²" in reason
    else:
        assert "board power is" in reason and f"against the {hw.package.power_limit_w:g} W limit" in reason
    assert check["status"] == "checked 0 of 1 selected shapes"
    assert "geomean_cycle_ratio" not in check and "max_abs_log_ratio" not in check
    row, = check["shapes"]
    assert row["status"] == "infeasible"
    assert row["calibrated_model_scope"] == "rejected model"
    assert "analytic_model_scope" not in row
    assert row["calibrated_cycles_with_memory"] > 0
    assert row["calibrated_bytes_by_level"] == {"sram": 1168}
    assert "cycle_ratio" not in row and "cycle_ratio_with_memory" not in row
    return reason


@pytest.mark.parametrize(("primary", "candidate"), [("analytic", "calibrated"), ("calibrated", "analytic")])
def test_standalone_mapper_verification_rejects_infeasible_arm(thermal_mapper_inputs, primary, candidate):
    hw, workload, _ = thermal_mapper_inputs
    check = verify_mapper(hw, workload, candidate, 1, reference=primary,
                          options={"thermal_policy": "reject", "pin": {"cls:weight": "sram"}})
    _assert_comparison_rejected(check, primary, hw)


@pytest.mark.parametrize(("command", "limit"), [("run", "thermal"), ("sweep", "thermal"), ("sweep", "power")])
@pytest.mark.parametrize(("primary", "candidate"), [("analytic", "calibrated"), ("calibrated", "analytic")])
def test_mapper_verification_cli_reports_rejected_arm(thermal_mapper_inputs, tmp_path, monkeypatch, capsys, command,
                                                      limit, primary, candidate):
    from vlsr import cli

    hw, workload, board_cap = thermal_mapper_inputs
    policy = "reject"
    if limit == "power":
        policy = "ignore"
        compute = [replace(unit, vf_curve=((unit.freq_ghz, 1.0),)) if unit.name == "mxu" else unit
                   for unit in hw.compute]
        hw = replace(hw, compute=compute, package=replace(hw.package, power_limit_w=board_cap))
    declaring = tmp_path / "declaring"
    declaring.mkdir()
    (declaring / "device.json").write_text(json.dumps(hw.to_dict()))
    save_workload(workload, declaring / "table.json")
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    verification = ["--verify-mapper", candidate, "1"]
    if command == "run":
        args = ["run", "--hw", "../declaring/device.json", "--model", "../declaring/table.json", "--mapper", primary,
                "--pin", "cls:weight=sram", "--thermal-policy", policy, "--json-out", "../results/check.json"]
        result_key = "results"
    else:
        config = {"name": "check", "hardware": ["device.json"], "models": ["table.json"],
                  "options": {"mapper": primary, "thermal_policy": policy,
                              "placement": [{"class": "weight", "level": "sram"}]},
                  "store": "full", "output_dir": "../results"}
        (declaring / "sweep.yaml").write_text(yaml.safe_dump(config))
        args = ["sweep", "../declaring/sweep.yaml"]
        result_key = "records"
    assert cli.main([*args, *verification]) == (0 if primary == "analytic" else 3)     # 3: the design is infeasible
    record, = json.loads((tmp_path / "results" / "check.json").read_text())[result_key]
    assert record["report"]["feasible"] is (primary == "analytic")
    check = record["mapper_check"]
    reason = _assert_comparison_rejected(check, primary, hw, limit)
    output = capsys.readouterr().out
    console = output.split(f"mapper check {primary} vs {candidate}", 1)[1]
    role = "reference" if primary == "calibrated" else "candidate"
    assert f"{role} calibrated: INFEASIBLE (rejected model)" in console
    assert reason in console
    assert "checked 0 of 1 selected shapes" in console
    assert "geomean" not in console
    if command == "sweep":
        assert "1 points (0 errors)" in output


def test_sweep_console_identifies_verified_points_and_respects_quiet(thermal_mapper_inputs, tmp_path, capsys):
    from vlsr import cli

    hw, workload, _ = thermal_mapper_inputs
    device = tmp_path / "device.json"
    device.write_text(json.dumps(hw.to_dict()))
    save_workload(workload, tmp_path / "table.json")
    experiment = tmp_path / "sweep.yaml"
    # The fixture's cap is the mean of the two arms' power densities, so twice it is their sum and
    # admits both arms: the second point verifies.
    loose = 2 * hw.thermal.max_w_per_mm2
    config = {"name": "check", "hardware": [device.name], "models": ["table.json"],
              "options": {"mapper": "analytic", "thermal_policy": "reject",
                          "placement": [{"class": "weight", "level": "sram"}]},
              "sweep": {"thermal.max_w_per_mm2": [hw.thermal.max_w_per_mm2, loose]}, "output_dir": "results"}
    args = ["sweep", str(experiment)]
    experiment.write_text(yaml.safe_dump(config))
    assert cli.main(args) == 0
    unverified = capsys.readouterr().out.splitlines()
    assert len(unverified) == 4
    assert "mapper check" not in "\n".join(unverified)

    config["verify_mapper"] = {"mapper": "calibrated", "n": 1}
    experiment.write_text(yaml.safe_dump(config))
    assert cli.main(args) == 0
    lines = capsys.readouterr().out.splitlines()
    first = next(i for i, line in enumerate(lines) if "point 1 mapper check" in line)
    second = next(i for i, line in enumerate(lines) if "point 2 mapper check" in line)
    assert f"thermal.max_w_per_mm2={hw.thermal.max_w_per_mm2}" in lines[first - 1]
    assert f"thermal.max_w_per_mm2={loose}" in lines[second - 1]
    assert "analytic vs calibrated: checked 0 of 1 selected shapes" in lines[first]
    assert "analytic vs calibrated: checked 1 shapes" in lines[second]
    assert "geomean calibrated/analytic compute cycles" in lines[second]
    assert "candidate calibrated: feasible" in "\n".join(lines[second:])

    assert cli.main([*args, "--quiet"]) == 0
    quiet = capsys.readouterr().out.splitlines()
    assert quiet == unverified[-1:]
    records = json.loads((tmp_path / "results" / "check.json").read_text())["records"]
    assert [record["mapper_check"]["status"] for record in records] == [
        "checked 0 of 1 selected shapes", "checked 1 shapes",
    ]


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_mapper_rejection_preserves_fallback_details(capsys):
    from vlsr.cli import _print_mapper_check

    hw = load_hw("fabric_hbm", patch=[FABRIC_TEST_KR4_STANDBY, fabric_test_hbm_circuit()])
    hw = replace(hw, thermal=replace(hw.thermal, tj_max_c={"*": 30.0}))
    workload = wl_of([gemm("projection", 1, 64, 8)])
    check = verify_mapper(hw, workload, "calibrated", 1,
                          options={"thermal_policy": "reject", "pin": {"cls:weight": "sram"}})
    row, = check["shapes"]
    for role in ("reference", "candidate"):
        assert check["arms"][role]["feasible"] is False
        assert check["arms"][role]["infeasibility_reasons"]
    assert row["status"] == "infeasible" and check["status"] == "checked 0 of 1 selected shapes"
    assert row["analytic_model_scope"] == row["calibrated_model_scope"] == "rejected model"
    assert row["calibrated_status"] == "fallback"
    assert row["calibrated_used_mapper"] == "analytic"
    assert "cycle_ratio" not in row and "geomean_cycle_ratio" not in check
    _print_mapper_check(check)
    console = capsys.readouterr().out
    assert "candidate calibrated: INFEASIBLE (rejected model)" in console
    assert f"calibrated used analytic ({row['calibrated_fallback_reason']})" in console


def test_unavailable_candidate_preserves_primary_rejection(thermal_mapper_inputs, tmp_path, capsys):
    from vlsr import cli

    hw, workload, _ = thermal_mapper_inputs
    device = tmp_path / "device.json"
    device.write_text(json.dumps(hw.to_dict()))
    table = tmp_path / "table.json"
    save_workload(workload, table)
    result = tmp_path / "check.json"
    assert cli.main(["run", "--hw", str(device), "--model", str(table), "--mapper", "calibrated",
                     "--pin", "cls:weight=sram", "--thermal-policy", "reject", "--verify-mapper", "absent_mapper", "1",
                     "--json-out", str(result)]) == 3
    record, = json.loads(result.read_text())["results"]
    check = record["mapper_check"]
    assert "absent_mapper is not installed" in check["status"]
    assert check["shapes"] == [] and "geomean_cycle_ratio" not in check
    assert check["arms"]["candidate"] == {"feasible": None, "infeasibility_reasons": []}
    assert check["arms"]["reference"] == {"feasible": False,
                                           "infeasibility_reasons": record["report"]["infeasibility_reasons"]}
    console = capsys.readouterr().out.split("mapper check", 1)[1]
    assert check["status"] in console
    assert "reference calibrated: INFEASIBLE (rejected model)" in console
    assert all(reason in console for reason in record["report"]["infeasibility_reasons"])


def test_timeloop_is_reserved_for_independent_verification(capsys):
    from vlsr.cli import main
    from vlsr.run import sweep

    assert main(["run", "--hw", "fabric_hbm", "--model", "examples/models/Llama-3.2-1B.config.json",
                 "--phase", "decode",
                 "--batch", "1", "--seq", "1", "--mapper", "timeloop"]) == 2
    assert "Timeloop is reserved for independent mapper verification" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Timeloop is reserved for independent mapper verification"):
        sweep({"hardware": ["fabric_hbm"], "models": ["model.json"],
               "scenarios": [{"phase": "decode", "batch": 1, "seq_len": 1}],
               "options": {"mapper": "timeloop"}}, write=False)

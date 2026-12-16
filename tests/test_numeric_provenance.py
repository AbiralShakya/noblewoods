"""Build-time numeric site coverage and evidence reconciliation."""

import hashlib
import json
from pathlib import Path
import runpy
import shutil
from zipfile import ZipFile

import numpy as np
import pytest
import yaml

from tools.check_numeric_provenance import (
    ASTRA_SWEEP, LEDGER, MODEL_FIXTURES, OPENRAM_CATALOG, TRUST, EvidenceError, _verify, check,
)
from tools.provenance_sites import scan

ROOT = Path(__file__).resolve().parents[1]
W64_TABLE = "data/openram/freepdk45_w64_d512_b1_1rw_temperature.json"


def write(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def pin(root, name, content):
    path = write(root, name, content)
    return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def ledger(root, *rows):
    write(root, LEDGER, json.dumps({"sites": rows}))


def trust(root, *, documents=None, receipts=None, nonparameters=None):
    write(root, TRUST, json.dumps({"documents": documents or {}, "receipts": receipts or {},
                                   "nonparameters": nonparameters or {}, "noninputs": {}}))


def isolated_evidence(root, *claims, archives=()):
    """Copy the approved evidence without production claims unrelated to the fixture."""
    index = json.loads((ROOT / TRUST).read_bytes())
    for claim in claims:
        index.pop(claim)
    write(root, LEDGER, (ROOT / LEDGER).read_text())
    for name in archives:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return hashlib.sha256(write(root, TRUST, json.dumps(index)).read_bytes()).hexdigest()


def record(site, classification, **fields):
    return {"path": site.path, "key": site.key, "value": site.value,
            "fingerprint": site.fingerprint, "classification": classification,
            "scope": "fixture device", "basis": "Selected fixture row or reproduced physical value", **fields}


def test_rejects_repinned_noninput_numpy_payloads(tmp_path):
    build = tmp_path / "wheel"
    evidence = tmp_path / "source"
    write(build, "noblewoods/coefficients.yaml", "rate: 19\n")
    ledger(evidence)
    dispositions = {}
    payloads = (("gain.npy", np.save), ("array.bin", np.save), ("archive.bin", np.savez))
    for name, save in payloads:
        path = build / "noblewoods" / name
        with path.open("wb") as stream:
            save(stream, np.array([19]))
        dispositions[f"noblewoods/{name}"] = {
            "use": "Documentation only",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    archive = build / "noblewoods" / "archive.lib"
    with ZipFile(archive, "w"):
        pass
    dispositions["noblewoods/archive.lib"] = {
        "use": "Documentation only",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    prefixed = write(build, "noblewoods/prefixed.lib", "Documentation heading\n")
    with ZipFile(prefixed, "a") as stream:
        stream.writestr("coefficients.yaml", "rate: 19\n")
    dispositions["noblewoods/prefixed.lib"] = {
        "use": "Documentation only",
        "sha256": hashlib.sha256(prefixed.read_bytes()).hexdigest(),
    }
    readme = write(build, "noblewoods/README.txt", "Package documentation")
    dispositions["noblewoods/README.txt"] = {
        "use": "Documentation only",
        "sha256": hashlib.sha256(readme.read_bytes()).hexdigest(),
    }
    index = write(evidence, TRUST, json.dumps({"noninputs": dispositions}))
    findings = dict(check(build, evidence, approved_evidence=hashlib.sha256(index.read_bytes()).hexdigest()))
    assert findings == {
        "noblewoods/coefficients.yaml:1 /document/0/rate": "missing numeric provenance",
        **{f"noblewoods/{name}": "cannot inspect build input: NumPy or ZIP payload needs numeric "
           "provenance coverage before distribution"
           for name in [*(name for name, _ in payloads), archive.name, prefixed.name]},
    }


def test_numeric_sources_and_exact_public_export(tmp_path):
    build = tmp_path / "generated"
    evidence = tmp_path / "source"
    name = "noblewoods/presets/example.yaml"
    path = write(build, name, "vacuum_speed: 299792458\n")
    site, = scan(path, name)
    ledger(evidence)
    trust(evidence)
    assert [message for _, message in check(build, evidence)] == ["missing numeric provenance"]
    ledger(evidence, record(site, "structural"))
    assert [message for _, message in check(build, evidence)] == [
        "site is absent from the non-parameter evidence index"]

    claim = {
        "path": site.path, "key": site.key, "scope": "fixture device", "unit": "m/s",
        "locator": "Table 1",
        "heading_line": 1,
        "row_line": 2,
        "quote": "speed of light in vacuum c 299 792 458 m s−1",
        "token": "299 792 458",
        "value": 299792458,
    }
    document = {
        "url": "https://www.bipm.org/documents/20126/41483022/SI-Brochure-9-EN.pdf?version=7.0",
        "issuer": "BIPM",
        "revision": "SI Brochure, ninth edition, version 4.01",
        "publication_sha256": "5442eea2c680caf77a9d96879205a97f57c7c270b98a0bd0126c18fefe47e02c",
        "snapshot": pin(evidence, "standard.txt", f"Table 1\n{claim['quote']}\n"),
        "claims": {"vacuum_speed": claim},
    }
    trust(evidence, documents={"si": document})
    approved = hashlib.sha256((evidence / TRUST).read_bytes()).hexdigest()
    source = {"document": "si", "claim": "vacuum_speed"}
    entry = record(site, "standard", source=source, unit="m/s")
    ledger(evidence, entry)
    assert list(check(build, evidence, approved_evidence=approved)) == []
    assert [location for location, _ in check(build, build)] == ["provenance evidence inputs"]

    source["claim"] = "nonexistent"
    ledger(evidence, entry)
    assert [message for _, message in check(build, evidence)] == [
        "published claim is absent from the approved document"]
    source["claim"] = "vacuum_speed"
    ledger(evidence, entry)

    claim["locator"] = "Table 99"
    trust(evidence, documents={"si": document})
    assert [message for _, message in check(build, evidence, approved_evidence=approved)] == [
        "evidence index differs from the independently accepted build input"]
    assert [message for _, message in check(build, evidence)] == [
        "published locator differs from the pinned snapshot"]
    claim["locator"] = "Table 1"
    trust(evidence, documents={"si": document})
    ledger(evidence, {**entry, "unit": "ns"})
    assert [message for _, message in check(build, evidence)] == [
        "published claim names a different parameter, unit or scope"]
    ledger(evidence, entry)

    write(build, name, "vacuum_speed: 299792458\nlatency_fallback: 30\n")
    failures = list(check(build, evidence))
    assert len(failures) == 1
    assert failures[0][0].endswith("/latency_fallback")

    path = write(build, name, "vacuum_speed: 299792459\n")
    changed, = scan(path, name)
    ledger(evidence, record(changed, "standard", source=source, unit="m/s"))
    assert [message for _, message in check(build, evidence)] == ["site does not match the published claim"]


def test_inherited_defaults_and_computed_factories_are_discovered(tmp_path):
    catalog = write(tmp_path, "catalog.yaml", "base: &base\n  latency: 10\nselected: {<<: *base}\n")
    assert {site.key for site in scan(catalog, catalog.name)} == {
        "/document/0/base/latency", "/document/0/selected/latency",
    }
    loader = write(tmp_path, "loader.py", "def latency(value=resolve_rate()):\n"
                   "    if use_local:\n"
                   "        rate = Local.rate\n"
                   "    return value or data.get('cycles', model.cycle_count)\n"
                   "class Detail(Base):\n"
                   "    if use_parent:\n"
                   "        rate = inherited_rate()\n"
                   "try:\n"
                   "    other = fallback_rate()\n"
                   "except MissingRate:\n"
                   "    other = Base.rate\n")
    expressions = {site.value for site in scan(loader, loader.name) if site.expression}
    assert any("resolve_rate" in expression for expression in expressions)
    assert any("cycle_count" in expression for expression in expressions)
    assert any("inherited_rate" in expression for expression in expressions)
    assert any("fallback_rate" in expression for expression in expressions)
    assert any("Base" in expression for expression in expressions)
    assert all("Local" not in expression for expression in expressions)


def test_computed_branch_defaults_require_evidence(tmp_path):
    build = tmp_path / "wheel"
    evidence = tmp_path / "source"
    ledger(evidence)
    trust(evidence)
    write(build, "defaults.py", """\
def selected(value):
    if value is None:
        value = named_default()
    try:
        return resolve(value) if value is not None else from_table()
    except MissingRate:
        return inherited_rate()
def environment(values):
    return getenv("RATE", configured_rate()), next(values, named_default()), config.get("rates", fallback=base_rate())
""")
    sites = {location.split()[-1]: message for location, message in check(build, evidence)}
    for location in ("/body/0/body/0/body/0/value/@fallback",
                     "/body/0/body/1/body/0/value/orelse/@fallback",
                     "/body/0/body/1/handlers/0/body/0/value/@fallback",
                     "/body/1/body/0/value/elts/0/args/1/@fallback",
                     "/body/1/body/0/value/elts/1/args/1/@fallback",
                     "/body/1/body/0/value/elts/2/keywords/0/value/@fallback"):
        assert sites[location] == "missing numeric provenance"


def test_staged_cache_named_paths_require_evidence(tmp_path):
    wheel = tmp_path / "wheel"
    evidence = tmp_path / "source"
    ledger(evidence)
    trust(evidence)
    name = "data/__pycache__/settings.yaml"
    write(wheel, f"noblewoods/_data/{name}", "fallback: 19\n")
    write(wheel, "noblewoods/.pytest_cache/data.bin", "artifact")
    assert list(check(wheel, evidence)) == [
        ("noblewoods/.pytest_cache/data.bin",
         "cannot inspect build input: unrecognized shipped format has no approved non-input disposition"),
        (f"{name}:1 /document/0/fallback", "missing numeric provenance"),
    ]


def test_freepdk45_card_requires_numeric_evidence(tmp_path):
    build = tmp_path / "wheel"
    evidence = tmp_path / "source"
    card_dir = "silicon/cards/freepdk45"
    model = f"{card_dir}/gpdk45nm.m"
    notice = f"{card_dir}/NOTICE"
    ledger(evidence)
    for name in (model, notice, f"{card_dir}/LICENSE-FreePDK45-Apache-2.0.txt",
                 f"{card_dir}/LICENSE-NanGate45-Apache-2.0.txt"):
        destination = build / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    index = json.loads((ROOT / TRUST).read_bytes())
    index.pop("astrasim_sweep")
    index.pop("upstream_model_configs")
    write(evidence, TRUST, json.dumps(index))
    write(build, "other.m", ".model SAMPLE nmos level = 54\n")

    index = evidence / TRUST
    approved = hashlib.sha256(index.read_bytes()).hexdigest()
    sites = list(scan(build / model, model))
    assert len(sites) == 428
    assert {site.value for site in sites} >= {"54", "4.0", "1.75e-09"}
    assert "requires the approved evidence digest" in dict(check(build, evidence))[model]

    findings = dict(check(build, evidence, approved_evidence=approved))
    assert set(findings) == {"other.m"}
    assert "unrecognized shipped format" in findings["other.m"]

    write(build, notice, "Modified redistribution notice\n")
    findings = dict(check(build, evidence, approved_evidence=approved))
    assert "non-input proof conflicts" in findings[notice]

    write(build, model, "* model card with no numeric tokens\n")
    write(build, "other.json", '{"count": 1}')
    findings = dict(check(build, evidence, approved_evidence=approved))
    assert "model card differs from its pinned upstream content" in findings[model]
    assert findings["other.json:0 /count"] == "missing numeric provenance"


def copy_model_configs(root, approved):
    models = approved["upstream_model_configs"]
    model_files = [MODEL_FIXTURES / name / file
                   for name, pin in models.items() for file in ("_source.json", *pin["files"])]
    for path in [*model_files, MODEL_FIXTURES / "NOTICE"]:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    return model_files


@pytest.mark.parametrize(("distribution", "prefix"), [("sdist", ""), ("wheel", "noblewoods/_data")])
def test_model_configs_bind_only_verified_upstream_files(tmp_path, distribution, prefix):
    evidence = tmp_path / "evidence"
    build = tmp_path / "build"
    ledger(evidence)
    trust(evidence)
    index = evidence / TRUST
    approved = json.loads((ROOT / TRUST).read_bytes())
    notice = (MODEL_FIXTURES / "NOTICE").as_posix()
    dispositions = json.loads(index.read_bytes())
    dispositions["upstream_model_configs"] = approved["upstream_model_configs"]
    dispositions["noninputs"][notice] = approved["noninputs"][notice]
    index.write_text(json.dumps(dispositions))
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    root = build / prefix
    model_files = copy_model_configs(root, approved)
    options = {"distribution": distribution, "approved_evidence": digest}
    assert sum(len(list(scan(root / path, path.as_posix()))) for path in model_files) == 176
    assert list(check(build, evidence, **options)) == []
    assert any("require the approved evidence digest" in reason
               for _, reason in check(build, evidence, distribution=distribution))

    fixture = MODEL_FIXTURES / "qwen3_8b"
    generated = fixture / "tensor_patterns.json"
    write(root, generated, '{"count":314159}\n')
    assert list(check(build, evidence, **options)) == [
        (f"{generated}:0 /count", "missing numeric provenance"),
    ]

    write(root, fixture / "config.json", '{"count":314159}\n')
    assert any("SHA-256 differs from evidence" in reason
               for _, reason in check(build, evidence, **options))
    shutil.copyfile(ROOT / fixture / "config.json", root / fixture / "config.json")
    (root / fixture / "_source.json").unlink()
    assert any("cannot inspect build input" in reason and "_source.json" in reason
               for _, reason in check(build, evidence, **options))

    inkling = MODEL_FIXTURES / "inkling_2_mini"
    misplaced_root = build if prefix else build / "noblewoods/_data"
    (misplaced_root / inkling).parent.mkdir(parents=True, exist_ok=True)
    (root / inkling).rename(misplaced_root / inkling)
    for location in (misplaced_root / inkling, None):
        findings = dict(check(build, evidence, **options))
        for path in model_files:
            if path.parent == inkling:
                canonical = (Path(prefix) / path).as_posix()
                assert findings[canonical] == "required upstream model config is absent from the build tree"
        if location is not None:
            shutil.rmtree(location)


def test_openram_catalog_binds_only_native_timing_tokens(tmp_path):
    build = tmp_path / "stage"
    name = OPENRAM_CATALOG
    catalog = (ROOT / name).read_text()
    write(build, name, catalog)
    source = tmp_path / "source"
    timing = json.loads((ROOT / TRUST).read_bytes())["openram_catalog_timing"]
    liberties = [run["liberty"]["path"] for run in timing["runs"].values()]
    approved = isolated_evidence(source, "openram_catalog_records", archives=liberties)
    findings = dict(check(build, source, approved_evidence=approved))
    w64 = f"{name}:0 /macros/5"
    assert f"{w64}/spice/clk_to_dout_ns" not in findings
    assert f"{w64}/best/min_period_ns/value" not in findings
    assert findings[f"{w64}/spice/read_energy_total_pj"] == "missing numeric provenance"
    assert findings[f"{w64}/best/area_mm2/value"] == "missing numeric provenance"

    changed = catalog.replace('"clk_to_dout_ns": 0.672', '"clk_to_dout_ns": 0.67200000000000001')
    write(build, name, changed)
    findings = dict(check(build, source, approved_evidence=approved))
    assert findings[f"{w64}/spice/clk_to_dout_ns"] == "OpenRAM timing differs from the native Liberty token"
    assert "requires the approved evidence digest" in dict(check(build, source))[name]

    evidence = tmp_path / "isolated-source"
    assert isolated_evidence(evidence, "openram_catalog_records") == approved
    assert dict(check(build, evidence, approved_evidence=approved)) == findings


def test_astra_sweep_requires_the_bound_artifact_and_evidence(tmp_path):
    stage = tmp_path / "stage"
    artifact = stage / ASTRA_SWEEP
    artifact.parent.mkdir(parents=True)
    shutil.copy2(ROOT / ASTRA_SWEEP, artifact)
    evidence = tmp_path / "source"
    approved = isolated_evidence(evidence, "upstream_model_configs")

    assert list(check(stage, evidence, approved_evidence=approved)) == []
    assert next(check(stage, evidence)) == (
        ASTRA_SWEEP,
        "cannot inspect build input: ASTRA-sim field coverage requires the approved evidence digest",
    )

    with artifact.open("ab") as stream:
        stream.write(b"\n")
    assert next(check(stage, evidence, approved_evidence=approved)) == (
        ASTRA_SWEEP,
        "cannot inspect build input: ASTRA-sim replay differs from the approved capture projection",
    )

    artifact.unlink()
    assert (ASTRA_SWEEP, "required ASTRA-sim replay is absent from the build tree") in list(
        check(stage, evidence, approved_evidence=approved)
    )

    misplaced = stage / "noblewoods" / "_data" / ASTRA_SWEEP
    misplaced.parent.mkdir(parents=True)
    shutil.copy2(ROOT / ASTRA_SWEEP, misplaced)
    assert (ASTRA_SWEEP, "cannot inspect build input: ASTRA-sim sweep is outside its runtime package path") in list(
        check(stage, evidence, approved_evidence=approved)
    )


@pytest.mark.parametrize(("name", "contents"), [
    ("settings.py", "sink(19, 23)\n"),
    ("settings.json", '{"rate": 19, "other": 23}\n'),
    ("settings.toml", "rate = 19\nother = 23\n"),
])
def test_nonparameter_evidence_names_the_exact_consuming_field(tmp_path, name, contents):
    build = tmp_path / "build"
    source = tmp_path / "source"
    path = write(build, name, contents)
    target, other = scan(path, name)
    target_record = record(target, "structural")
    ledger(source, target_record)
    usage = {"path": name, "key": target.key, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "value": other.value, "context": other.context}
    disposition = {"classification": "structural", "scope": target_record["scope"], "usage": usage}
    trust(source, nonparameters={target.fingerprint: disposition})
    assert [message for _, message in check(build, source)] == [
        "approved non-parameter evidence does not describe this exact expression or field",
        "missing numeric provenance",
    ]
    usage.update(value=target.value, context=target.context)
    trust(source, nonparameters={target.fingerprint: disposition})
    assert [message for _, message in check(build, source)] == ["missing numeric provenance"]


def test_json_site_identity_preserves_numeric_tokens(tmp_path):
    name = "data/capacitance.json"
    first = write(tmp_path / "first", name, '{"matrix": [1.0000000000000000001, -0, "1.0"]}')
    second = write(tmp_path / "second", name, '{"matrix": [1.0000000000000000002, -0, "1.0"]}')
    first_sites = list(scan(first, name))
    second_sites = list(scan(second, name))
    assert [site.value for site in first_sites] == ["1.0000000000000000001", "-0", "'1.0'"]
    assert first_sites[0].identity == second_sites[0].identity
    assert first_sites[0].fingerprint != second_sites[0].fingerprint
    first.write_text('{"matrix": [NaN]}')
    with pytest.raises(ValueError, match="invalid JSON numeric constant"):
        list(scan(first, name))


def test_derived_output_requires_an_actual_input_to_output_proof(tmp_path):
    wheel = tmp_path / "wheel"
    evidence = tmp_path / "source"
    name = "data/rate.json"
    path = write(wheel, f"noblewoods/_data/{name}", '{"rate": 12}\n')
    site, = scan(path, name)
    proof = {
        "format": "noblewoods.physical_receipt/1",
        "scope": "fixture device",
        "procedure": "Multiply parallel lanes by the rate of one lane",
        "producer": {**pin(evidence, "derive.py", "def generate(lanes, per_lane):\n"
                           "    return lanes * per_lane\n"), "entrypoint": "generate"},
        "inputs": {
            "lanes": {**pin(evidence, "configuration.json", '{"count": 4}'), "selector": "/count"},
            "per_lane": {**pin(evidence, "waveform.json", '{"rate": 3}'), "selector": "/rate"},
        },
        "output": pin(evidence, "native_output.json", '{"rate": 12}'),
        "tools": [{"name": "Fixture solver", "version": "1", "license": "MIT",
                   "identity": pin(evidence, "solver.txt", "Fixture solver source identity")}],
    }

    def store():
        receipt = pin(evidence, "receipt.json", json.dumps(proof))
        receipt["claims"] = [{"path": site.path, "key": site.key, "unit": "bit/s", "selector": "/rate"}]
        trust(evidence, receipts={"fixture": receipt})
        ledger(evidence, record(site, "derived", receipt="fixture", selector="/rate", unit="bit/s", result=12))

    store()
    assert list(check(wheel, evidence)) == []
    proof["producer"]["entrypoint"] = "unrelated"
    store()
    assert [message for _, message in check(wheel, evidence)] == ["producer entry point is absent"]
    proof["producer"]["entrypoint"] = "generate"
    proof["producer"].update(pin(evidence, "derive.py", "def generate(lanes, per_lane):\n"
                                 "    return lanes * per_lane\n"
                                 "def generate(lanes, per_lane):\n"
                                 "    return lanes + per_lane\n"))
    store()
    assert [message for _, message in check(wheel, evidence)] == ["producer entry point is ambiguous"]
    proof["producer"].update(pin(evidence, "derive.py", "def generate(lanes, per_lane):\n"
                                 "    return lanes * per_lane\n"))
    proof["output"] = pin(evidence, "native_output.json", '{"rate": 24}')
    store()
    assert [message for _, message in check(wheel, evidence)] == [
        "producer proof does not reproduce the pinned output"]

    path = write(wheel, "noblewoods/loader.py", "rate = generate(4, 3)\n")
    site, = (row for row in scan(path, "noblewoods/loader.py") if row.expression is not None)
    proof["output"] = pin(evidence, "native_output.json", '{"rate": 12}')
    store()
    assert any(message == "computed site does not run the pinned producer"
               for _, message in check(wheel, evidence))

    producer = "def generate(lanes, per_lane):\n    return lanes * per_lane\n"
    call = "rate = generate(4, 3)\n"
    for code, finding in (
        (producer + call, None),
        (call + producer, "producer module executes another expression"),
        (producer + "generate = None\n" + call, "producer entry point can be rebound"),
        (producer + "def generate(lanes, per_lane):\n    return lanes + per_lane\n" + call,
         "producer entry point is ambiguous"),
        (producer + "async def generate(lanes, per_lane):\n    return lanes + per_lane\n" + call,
         "producer entry point is ambiguous"),
    ):
        path.write_text(code)
        proof["producer"].update(pin(evidence, "noblewoods/loader.py", code))
        site, = (row for row in scan(path, "noblewoods/loader.py") if row.expression is not None)
        store()
        messages = [message for location, message in check(wheel, evidence) if site.key in location]
        assert messages == ([finding] if finding else [])

    write(wheel, "noblewoods/presets/model.params", "window = 19\n")
    assert any("unrecognized shipped format" in message for _, message in check(wheel, evidence))


def test_wheel_metadata_keeps_runtime_inputs_in_scope(tmp_path):
    build = tmp_path / "wheel"
    evidence = tmp_path / "source"
    ledger(evidence)
    trust(evidence)
    info = "noblewoods-0.2.2.dist-info"
    metadata = "Metadata-Version: 2.4\nName: noblewoods\nVersion: 0.2.2\n\nExample batch size 8.\n"
    write(build, f"{info}/METADATA", metadata)
    write(build, f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
    write(build, f"{info}/RECORD", f"{info}/RECORD,,\n")
    write(build, f"noblewoods/_data/{info}/METADATA", metadata)
    write(build, f"{info}/settings.yaml", "batch: 8\n")
    findings = dict(check(build, evidence, distribution="wheel"))
    assert findings == {
        f"{info}/METADATA": "cannot inspect build input: unrecognized shipped format has no approved non-input disposition",
        f"{info}/settings.yaml:1 /document/0/batch": "missing numeric provenance",
    }
    write(build, f"{info}/RECORD", "batch: 8\n")
    assert "unrecognized shipped format" in dict(check(build, evidence, distribution="wheel"))[f"{info}/RECORD"]


def test_release_checks_model_inputs_and_the_approved_sram_payload(tmp_path, monkeypatch):
    import setuptools

    monkeypatch.setattr(setuptools, "setup", lambda **options: None)
    namespace = runpy.run_path(str(ROOT / "setup.py"))
    check_release = namespace["check_release_distribution"]
    source = tmp_path / "source"
    stage = tmp_path / "wheel"
    resources = stage / "noblewoods" / "_data"
    write(source, "pyproject.toml", '[tool.setuptools.package-data]\nnoblewoods = ["presets/*.yaml"]\n')
    preset = "noblewoods/presets/model.yaml"
    write(source, preset, "rate: 17\n")
    write(source, W64_TABLE, "{}\n")

    calls = []
    monkeypatch.setitem(check_release.__globals__, "check_model_sources", calls.append)
    monkeypatch.setenv("NOBLEWOODS_RELEASE_BUILD", "1")
    with pytest.raises(FileNotFoundError, match="Required release characterization missing"):
        check_release(stage, source, resources, [W64_TABLE], "wheel")

    table = write(resources, W64_TABLE, "{}\n")
    approved_digest = hashlib.sha256(table.read_bytes()).hexdigest()
    monkeypatch.setenv("NOBLEWOODS_RELEASE_SRAM_SHA256", approved_digest)
    evidence = json.dumps({"openram_stock_w64_composite": {"files": {W64_TABLE: approved_digest}}})
    write(source, TRUST, evidence)
    monkeypatch.setitem(check_release.__globals__, "APPROVED_NUMERIC_EVIDENCE_SHA256",
                        hashlib.sha256(evidence.encode()).hexdigest().encode())
    monkeypatch.setitem(check_release.__globals__, "W64_CHARACTERIZATION", (Path(W64_TABLE),))
    write(stage, preset, "rate: 19\n")
    with pytest.raises(RuntimeError, match="Packaged model input differs"):
        check_release(stage, source, resources, [W64_TABLE], "wheel")

    write(stage, preset, "rate: 17\n")
    added = write(stage, "noblewoods/presets/unexpected.yaml", "rate: 24\n")
    with pytest.raises(RuntimeError, match="Packaged model input inventory differs"):
        check_release(stage, source, resources, [W64_TABLE], "wheel")
    added.unlink()
    write(stage, "README.md", "Example run: 24 preset evaluations.\n")
    check_release(stage, source, resources, [W64_TABLE], "wheel")
    assert calls == [source]

    write(stage, W64_TABLE, "{}\n")
    check_release(stage, source, stage, [W64_TABLE], "sdist")
    assert calls == [source, stage]


def test_python_fingerprint_includes_empty_ast_fields(tmp_path):
    name = "fixture.py"
    path = write(tmp_path, name, 'RATE = values.get("rate", ())\n')
    fallback = next(site for site in scan(path, name) if site.key.endswith("/args/1/@fallback"))
    assert fallback.value == "Tuple(elts=[], ctx=Load())"
    assert "keywords=[]" in fallback.context


def test_wse3_local_sram_published_proof():
    evidence = json.loads((ROOT / TRUST).read_text())
    rows = {(row["path"], row["key"]): row for row in json.loads((ROOT / LEDGER).read_text())["sites"]}
    name = "noblewoods/presets/hw/real/cerebras_wse3.yaml"
    path = ROOT / name
    site = next(site for site in scan(path, name) if site.key == "/document/0/memory/0/latency_ns")
    entry = rows[site.identity]
    assert entry["classification"] == "published_derivation"
    _verify(entry, site, path, ROOT, evidence)

    proof = evidence["published_derivations"][entry["derivation"]]
    formula = proof["formula"]
    proof["formula"] = next(iter(proof["operands"]))
    with pytest.raises(EvidenceError, match="must use all its pinned operands"):
        _verify(entry, site, path, ROOT, evidence)
    proof["formula"] = f"({formula}) + ({formula})"
    with pytest.raises(EvidenceError, match="site does not match the published derivation"):
        _verify(entry, site, path, ROOT, evidence)

    for source in ("cerebras-wse3-local-sram", "cerebras-wse3-sdk-target"):
        original = json.loads((ROOT / TRUST).read_text())
        del original["documents"][source]
        with pytest.raises(EvidenceError, match="published document is absent from the evidence index"):
            _verify(entry, site, path, ROOT, original)

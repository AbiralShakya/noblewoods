"""Hub models resolve from the local cache with the same result when the network is unavailable."""

from io import BytesIO
import json
from pathlib import Path
import urllib.error

import pytest
import yaml

from model_fixtures import full_workload, integration_mapper
from workloads import hf

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "smollm2_135m" / "config.json"
REPO = "HuggingFaceTB/SmolLM2-135M"
SHA = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


class FakeHub:
    """Serves one commit's config.json; every other file is missing at that commit."""

    def __init__(self):
        self.requests = []

    def __call__(self, request, timeout):
        url = request.full_url
        self.requests.append(url)
        if "/revision/" in url:
            return BytesIO(json.dumps({"sha": SHA}).encode())
        if url.endswith(f"/resolve/{SHA}/config.json"):
            return BytesIO(FIXTURE.read_bytes())
        raise urllib.error.HTTPError(url, 404, "Not Found", {"X-Error-Code": "EntryNotFound"}, None)


def offline(*_args, **_kwargs):
    raise AssertionError("an offline run contacted the Hub")


@pytest.fixture
def caches(tmp_path, monkeypatch):
    monkeypatch.setenv("VLSR_HF_CACHE", str(tmp_path / "vlsr"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "huggingface"))
    # Recorded so teardown also undoes the CLI switch, which sets the variable directly.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    return tmp_path


@pytest.mark.parametrize("revision", [SHA, "main"])
def test_offline_load_matches_online_provenance(caches, monkeypatch, revision):
    hub = FakeHub()
    monkeypatch.setattr(hf._HUB_OPENER, "open", hub)
    online = hf.load_config(REPO, revision)
    assert online.provenance["revision"] == SHA and online.provenance["revision_resolved"]
    assert any(url.endswith("hf_quant_config.json") for url in hub.requests)

    # A pinned commit whose files and missing files are cached needs no request even online.
    hub.requests.clear()
    if revision == SHA:
        assert hf.load_config(REPO, revision).provenance == online.provenance
        assert hub.requests == []

    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert hf.load_config(REPO, revision).provenance == online.provenance


def test_unreachable_hub_leaves_a_branch_symbolic_and_records_no_missing_repository(caches, monkeypatch):
    monkeypatch.setattr(hf._HUB_OPENER, "open", FakeHub())
    hf.load_config(REPO, "main")
    assert (caches / "vlsr" / REPO.replace("/", "--") / "refs" / "main").read_text() == SHA

    def unreachable(*_args, **_kwargs):
        raise urllib.error.URLError("no route to host")

    # Online, a branch may have moved since the cached run, so it is not silently pinned.
    monkeypatch.setattr(hf._HUB_OPENER, "open", unreachable)
    assert hf._resolve_revision(REPO, "main")[0] is None

    def private(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {"X-Error-Code": "RepoNotFound"}, None)

    monkeypatch.setattr(hf._HUB_OPENER, "open", private)
    assert hf._hub_fetch(REPO, "generation_config.json", SHA) is None
    assert not (caches / "vlsr" / REPO.replace("/", "--") / SHA / ".no_exist" / "generation_config.json").exists()


def test_offline_reads_the_standard_hugging_face_cache(caches, monkeypatch):
    repository = caches / "huggingface" / f"models--{REPO.replace('/', '--')}"
    (repository / "snapshots" / SHA).mkdir(parents=True)
    (repository / "snapshots" / SHA / "config.json").write_bytes(FIXTURE.read_bytes())
    (repository / ".no_exist" / SHA).mkdir(parents=True)
    (repository / ".no_exist" / SHA / "hf_quant_config.json").touch()
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text(SHA)
    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for revision in (SHA, "main"):
        config = hf.load_config(REPO, revision)
        assert (config.provenance["revision"], config.provenance["revision_resolved"]) == (SHA, True)


def test_offline_without_the_revision_names_the_field_and_the_prefetch(caches, monkeypatch):
    from vlsr.run import ModelSource

    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(hf.HubCacheMiss, match=r"workload\.model .*workload\.revision .*prefetch it by running"):
        ModelSource(REPO, revision=SHA).model_config()
    assert not (caches / "vlsr").exists()

    # A cached config without a record of the revision's missing files is still incomplete.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(hf._HUB_OPENER, "open", FakeHub())
    hf.load_config(REPO, SHA)
    (caches / "vlsr" / REPO.replace("/", "--") / SHA / ".no_exist" / "hf_quant_config.json").unlink()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    with pytest.raises(hf.HubCacheMiss, match="hf_quant_config.json is not in the local cache"):
        hf.load_config(REPO, SHA)


def test_design_json_is_identical_online_and_offline(caches, monkeypatch, capsys, full_workload, integration_mapper):
    from vlsr.cli import main

    config = caches / "decode.yaml"
    config.write_text(yaml.safe_dump({
        "hardware": "fabric_hbm",
        "options": {"mapper": integration_mapper},
        "workload": {"model": REPO, "revision": SHA, "phase": "decode", "batch": 1,
                     "context": 256 if full_workload else 32},
    }))
    monkeypatch.setattr(hf._HUB_OPENER, "open", FakeHub())
    assert main(["design", str(config), "--json-out", str(caches / "online.json")]) == 0
    online_console = capsys.readouterr().out

    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    assert main(["design", str(config), "--offline", "--json-out", str(caches / "offline.json")]) == 0
    assert capsys.readouterr().out == online_console
    assert (caches / "offline.json").read_bytes() == (caches / "online.json").read_bytes()
    assert '"revision_unresolved_reason"' not in (caches / "offline.json").read_text()

    monkeypatch.setenv("VLSR_HF_CACHE", str(caches / "empty"))
    assert main(["design", str(config), "--offline", "--json-out", str(caches / "missing.json")]) == 2
    error = capsys.readouterr().err
    assert "workload.model 'HuggingFaceTB/SmolLM2-135M'" in error and "prefetch it by running" in error
    assert "Traceback" not in error and not (caches / "missing.json").exists()


def test_offline_tokenizer_metadata_matches_online_and_names_the_field(caches, monkeypatch):
    from vlsr.run import ModelSource
    from vlsr.tokenizer import _assets

    monkeypatch.setattr(hf._HUB_OPENER, "open", FakeHub())
    ModelSource(REPO, revision=SHA).model_config()
    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # The model config is cached, but no run has yet recorded its tokenizer files.
    with pytest.raises(hf.HubCacheMiss, match=r"workload\.model .*tokenizer metadata cannot be read offline"):
        _assets(ModelSource(REPO, revision=SHA), None)

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(hf._HUB_OPENER, "open", FakeHub())
    online = _assets(ModelSource(REPO, revision=SHA), None)
    monkeypatch.setattr(hf._HUB_OPENER, "open", offline)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert _assets(ModelSource(REPO, revision=SHA), None) == online


def test_interpreter_cleanup_warnings_stay_out_of_design_diagnostics():
    """Python 3.14 warns "Implicitly cleaning up <HTTPError 404>" when it collects a Hub 404 response; whether that
    happens inside an evaluation depends on garbage collection, so it is not a design diagnostic (the online and
    offline JSON must stay byte-identical)."""
    import warnings

    from vlsr.design import _host_process_warning

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        warnings.warn("Implicitly cleaning up <HTTPError 404: 'Not Found'>", ResourceWarning)
        warnings.warn("a design note", UserWarning)
    assert [_host_process_warning(r) for r in records] == [True, False]

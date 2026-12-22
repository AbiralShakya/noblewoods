"""The contract of ``import vlsr``: what a Python user can name, run, print, serialize and catch, from any directory."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import vlsr
from vlsr import api

ROOT = Path(__file__).resolve().parents[1]
SMALL = "smollm2_135m"
NEW_2026 = ("muse_glimmer_30b", "qwen4_35b_a3b", "nemotron_cascade3_30b_a3b")
HEAVY = {"matplotlib", "numpy", "numba", "yaml", "joblib", "scipy", "accelforge", "fastapi", "workloads", "silicon"}


@pytest.fixture(autouse=True)
def clean_cwd(tmp_path, monkeypatch):
    """Every test runs in an empty directory without a network, and leaves only what it wrote itself."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("VLSR_HF_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    yield cwd
    assert sorted(p.name for p in cwd.iterdir()) == []


def python(code):
    return subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(ROOT)}, text=True,
                          capture_output=True, check=True).stdout


def strict(card, **kwargs):
    return json.loads(json.dumps(card.to_dict(**kwargs), allow_nan=False))


# --- Import ---------------------------------------------------------------------------------------------------------

def test_import_loads_no_heavy_module():
    loaded = python("import sys, vlsr; from vlsr import api; print(*{m.partition('.')[0] for m in sys.modules})").split()
    assert "vlsr" in loaded and not HEAVY & set(loaded)


def test_import_is_fast():
    code = "import time; t = time.perf_counter(); import vlsr; print(time.perf_counter() - t)"
    assert min(float(python(code)) for _ in range(3)) < 1.0         # about 0.04 s on a laptop


def test_version_matches_the_project():
    from vlsr._resources import distribution_version

    assert vlsr.__version__ == distribution_version() != "unknown"
    with pytest.raises(AttributeError, match="no_such_name"):
        vlsr.no_such_name


def test_every_public_name_exists_and_is_documented():
    for module in (vlsr, api):
        assert len(module.__all__) == len(set(module.__all__)) and module.__doc__
        for name in module.__all__:
            assert getattr(module, name) is not None, name
    for name in ("run", "Card", "list_models", "list_chips", "list_presets", "load_preset"):
        assert getattr(vlsr, name).__doc__, name
    assert vlsr.run is api.run and vlsr.Card is api.Card


# --- Names ----------------------------------------------------------------------------------------------------------

def test_the_lists_name_what_ships():
    assert {SMALL, *NEW_2026} <= set(vlsr.list_models())
    assert {"nw45_final_fast", "nw7"} <= set(vlsr.list_chips())
    assert {"fabric_hbm", "nvidia_b200", "nvidia_a100_sxm4_80gb"} <= set(vlsr.list_presets())
    for model in vlsr.list_models():
        assert Path(api._model_ref(model)).is_file(), model
    for chip in vlsr.list_chips():
        assert api._is_chip_spec(api._chip_ref(chip)[1]), chip


def test_every_listed_preset_loads():
    for name in vlsr.list_presets():
        assert isinstance(vlsr.load_preset(name), vlsr.HardwareSpec), name
    with pytest.raises(FileNotFoundError, match="nvidia_b200"):
        vlsr.load_preset("no_such_preset")


# --- Running --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("model, chip", [
    ("muse_glimmer_30b", "nw45_final_fast"), ("nemotron_cascade3_30b_a3b", "nvidia_b200"),
    ("qwen4_35b_a3b", "nw45_final_fast")])
def test_bundled_2026_models_run_by_name(model, chip):
    card = vlsr.run(model, chip, batch=1, context=1024)
    assert card.feasible is True and card.infeasible is None and card.chip == chip
    assert Path(card.model).parent.name == model and (card.batch, card.context, card.phase) == (1, 1024, "decode")
    assert card.tokens_per_s > 0 and card.step_time_s > 0 and card.energy_j_per_token > 0
    assert card.power_w == pytest.approx(card.tokens_per_s * card.energy_j_per_token)
    assert card.limits == sorted(card.limits, key=lambda kv: -kv[1]) and card.energy_split
    assert "tokens/s" in str(card) and model in str(card)
    document = strict(card)
    assert "result" not in document and document["feasible"] is True and document["tokens_per_s"] == card.tokens_per_s
    assert strict(card, result=True)["result"]


def test_a_name_its_path_and_a_path_object_are_one_chip_and_model():
    named = vlsr.run(SMALL, "nw45_final_fast", context=256)
    config, spec = ROOT / "data/models" / SMALL / "config.json", ROOT / "examples/chips/nw45_final_fast.yaml"
    for model, chip in ((config, spec), (str(config), "examples/chips/nw45_final_fast.yaml")):
        assert vlsr.run(model, chip, context=np.int64(256)).to_dict() == named.to_dict()


def test_a_mapping_may_name_its_hardware():
    named = vlsr.run(SMALL, "nvidia_b200", context=256)
    config = {"hardware": "nvidia_b200"}
    mapped = vlsr.run(SMALL, config, context=256)
    assert (mapped.tokens_per_s, mapped.energy_j_per_token) == (named.tokens_per_s, named.energy_j_per_token)
    assert config == {"hardware": "nvidia_b200"}                    # the caller's mapping is left alone


def test_a_file_in_the_working_directory_wins(clean_cwd):
    (clean_cwd / "nw45_final_fast").write_text("not a chip")
    try:
        with pytest.raises(ValueError, match="expected a .yaml"):
            vlsr.run(SMALL, "nw45_final_fast")
    finally:
        (clean_cwd / "nw45_final_fast").unlink()


# --- Refused designs are answers ------------------------------------------------------------------------------------

@pytest.mark.parametrize("chip", ["fabric_hbm", "nw45_final_fast"])
@pytest.mark.parametrize("point, reason", [({"batch": 10**9}, "fits in no memory level"),
                                           ({"context": 10**9}, "supports 8192")])
def test_a_point_that_cannot_run_is_a_card(chip, point, reason):
    card = vlsr.run(SMALL, chip, **point)
    assert card.feasible is False and reason in card.infeasible and reason in str(card)
    assert card.tokens_per_s is None and strict(card)["infeasible"] == card.infeasible


def test_an_unchecked_limit_is_named_not_called_infeasible():
    result = {"feasible": None, "tokens_per_s": 5.0, "infeasibility_reasons": [],
              "board_power_constraint": {"missing": ["thermal.max_w_per_mm2 not stated"]},
              "thermal_detail": {"status": "unchecked", "reason": "HotSpot not installed"}}
    card = api._card("chip", "model", 1, 1, "decode", {"results": result})
    assert card.feasible is False
    assert card.infeasible == "unverified: thermal.max_w_per_mm2 not stated; HotSpot not installed"
    assert "infeasible" not in str(card)
    assert api._why_not({"feasible": None}) == "unverified: a limit could not be checked"
    assert api._why_not({"feasible": False, "infeasibility_reasons": ["900 W", "too hot"]}) == "900 W; too hot"


# --- Wrong arguments raise ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("model, error, match", [
    ("", ValueError, "empty"), ("  ", ValueError, "empty"), (None, ValueError, "NoneType"), ({}, ValueError, "dict"),
    ("muse_glimmer", ValueError, "did you mean muse_glimmer_30b"), ("no_such_model", ValueError, "Bundled models"),
    ("no/such/file.json", FileNotFoundError, "no such file"), (Path("nowhere"), FileNotFoundError, "no such file"),
    ("/no/such/folder", FileNotFoundError, "no such file"), (ROOT / "docs", FileNotFoundError, "no config.json"),
    ("https://huggingface.co/datasets/a/b", ValueError, "dataset"),
    ("https://example.com/a/b", ValueError, "huggingface.co"),
    ("no-such-org/no-such-model", FileNotFoundError, "not in the local cache")])
@pytest.mark.parametrize("chip", ["nvidia_b200", "nw45_final_fast"])
def test_wrong_models(model, error, match, chip):
    with pytest.raises(error, match=match):
        vlsr.run(model, chip)


@pytest.mark.parametrize("chip, error, match", [
    (None, ValueError, "give a chip spec"), (3, ValueError, "give a chip spec"), ("", ValueError, "give a chip spec"),
    ("nvidia_b20", ValueError, "did you mean nvidia_b200"), ("/no/such.yaml", FileNotFoundError, "no such file"),
    (Path("missing.yaml"), FileNotFoundError, "no such file"), (ROOT / "docs", ValueError, "expected a .yaml"),
    ({}, ValueError, "hardware must be"), ({"hardware": None}, ValueError, "hardware must be"),
    ({"hardware": [1]}, ValueError, "hardware must be"), ({"foo": 1}, ValueError, "no name"),
    ({"hardware": {"extends": "nope"}}, ValueError, "unknown hardware reference"),
    ({"hardware": "fabric_hbm", "workload": [1]}, ValueError, "workload must be a mapping"),
    ({"chip": "x", "base": "nope"}, ValueError, "unknown base kind")])
def test_wrong_chips(chip, error, match):
    with pytest.raises(error, match=match):
        vlsr.run(SMALL, chip)


@pytest.mark.parametrize("options, match", [
    *(({name: value}, "positive integers") for name in ("batch", "context") for value in (0, -1, 1.5, True, "4", None)),
    ({"phase": "train"}, "phase must be"), ({"phase": None}, "phase must be"),
    ({"precision": "bf16"}, "precision must map"), ({"precision": {"activations": "int7"}}, "int7"),
    ({"precision": {"nope": "bf16"}}, "precision fields are"),
    ({"process": "nope"}, "unknown techpack"), ({"process": 7}, "process: give a pack name")])
def test_wrong_options(options, match):
    with pytest.raises(ValueError, match=match):
        vlsr.run(SMALL, "fabric_hbm", **options)


def test_a_missing_pack_file_and_a_spec_with_precision():
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        vlsr.run(SMALL, "fabric_hbm", process="nope.yaml")
    with pytest.raises(ValueError, match="chip specs carry their own formats"):
        vlsr.run(SMALL, "nw45_final_fast", precision={"activations": "bf16"})


# --- Process packs --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("chip, match", [("nvidia_b200", "states its own figures"),
                                         ("nw45_final_fast", "states its own node")])
def test_a_pack_that_would_change_only_the_label_is_refused(chip, match):
    with pytest.raises(ValueError, match=match):
        vlsr.run(SMALL, chip, process="asap7")


def test_a_pack_moves_the_dies_a_preset_declares():
    hardware = {"extends": "fabric_hbm"}
    api._apply_process(hardware, "asap7", Path.cwd())
    assert hardware["process"] == "asap7" and [die["node"] for die in hardware["dies"]] == ["asap7"]
    card = vlsr.run(SMALL, "fabric_hbm", context=256, process="asap7")
    assert not card.feasible and "FreePDK45" in card.infeasible     # its links are characterized at 45 nm only


# --- Hub access -----------------------------------------------------------------------------------------------------

def test_offline_lasts_for_one_call(monkeypatch):
    from workloads import hf

    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(hf._HUB_OPENER, "open", lambda *a, **k: pytest.fail("asked the network"))
    vlsr.run(SMALL, "nvidia_b200", batch=10**9)
    with pytest.raises(FileNotFoundError, match="not in the local cache"):
        vlsr.run("no-such-org/no-such-model", "nvidia_b200", offline=True)
    assert "HF_HUB_OFFLINE" not in os.environ and not hf.hub_offline()


def test_a_chip_spec_runs_a_cached_hub_model(tmp_path):
    commit = "a" * 40
    cache = tmp_path / "hf" / "org--model"
    (cache / commit).mkdir(parents=True)
    (cache / "refs").mkdir()
    (cache / "refs" / "main").write_text(commit)
    (cache / commit / "config.json").write_bytes((ROOT / "data/models" / SMALL / "config.json").read_bytes())
    (cache / commit / ".no_exist").mkdir()
    (cache / commit / ".no_exist" / "hf_quant_config.json").touch()
    card, local = (vlsr.run(model, "nw45_final_fast", context=256) for model in ("org/model", SMALL))
    assert card.feasible and card.model == "org/model" and card.tokens_per_s == local.tokens_per_s

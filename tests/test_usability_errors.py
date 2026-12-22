"""Common mistakes stop with a message that says what to do (no simulation runs: these fail before one starts)."""
from pathlib import Path

import pytest
import yaml

import vlsr.mappers.base as mapper_base
from vlsr.chipspec import ChipSpecError, compile_chip, load_spec
from vlsr.cli import main

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
NW45 = str(ROOT / "examples/chips/nw45_final.yaml")
FAST = str(ROOT / "examples/chips/nw45_final_fast.yaml")


@pytest.fixture
def without_accelforge(monkeypatch):
    available = mapper_base.is_available
    monkeypatch.setattr(mapper_base, "is_available", lambda name: name != "accelforge" and available(name))
    monkeypatch.setattr("vlsr.mappers.accelforge.accelforge_available", lambda: False)  # the doctor asks it directly


def _naming(tmp_path, **stated):
    """The 45 nm spec with a mapper or thermal mode stated: only a stated choice stops a run (the defaults fall back)."""
    path = tmp_path / "stated.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(Path(NW45).read_text()), **stated}))
    return str(path)


@pytest.mark.parametrize("command", ["run", "roofline", "rack"])
def test_missing_accelforge_names_the_lock_environment(without_accelforge, tmp_path, capsys, command):
    chip = _naming(tmp_path, options={"mapper": "accelforge"}, thermal={"mode": "fixed", "junction_c": 25})
    assert main([command, MODEL, chip, *(["--exact"] if command == "run" else [])]) == 2
    err = capsys.readouterr().err
    assert "AccelForge" in err and "lock environment" in err and "options.mapper: analytic" in err


@pytest.mark.parametrize("command", ["run", "roofline", "rack"])
def test_missing_hotspot_offers_the_install_script(monkeypatch, tmp_path, capsys, command):
    monkeypatch.setenv("VLSR_HOTSPOT", str(tmp_path / "no_hotspot_here"))
    chip = _naming(tmp_path, thermal={"mode": "solved"})
    assert main([command, MODEL, chip, *(["--exact"] if command == "run" else [])]) == 2
    err = capsys.readouterr().err
    assert "HotSpot" in err and "third_party/hotspot/install.sh" in err


def test_fast_mode_needs_no_hotspot(monkeypatch, tmp_path):
    from vlsr.doctor import preflight
    monkeypatch.setenv("VLSR_HOTSPOT", str(tmp_path / "no_hotspot_here"))
    preflight(FAST)                       # no error: fixed-junction runs do not call HotSpot


def test_unknown_chip_key_suggests_the_field():
    spec = load_spec(NW45)
    spec["compute"]["arrays"]["cnt"] = 8
    with pytest.raises(ChipSpecError, match="compute.arrays.cnt.*did you mean 'count'"):
        compile_chip(spec)


def test_misspelled_chip_file_suggests_the_spec(capsys):
    main(["run", MODEL, str(ROOT / "examples/chips/nw45_fnal.yaml")])
    out = capsys.readouterr()
    text = out.out + out.err
    assert "did you mean" in text and "nw45_final.yaml" in text and "examples/chips/README.md" in text


def test_power_gating_with_clock_gating_off_says_how_to_fix():
    spec = load_spec(NW45)
    spec["power"] = {"power_gating": "race_to_idle", "clock_gating": "off"}
    with pytest.raises(ChipSpecError, match="power.clock_gating.*Set power.clock_gating: arrays"):
        compile_chip(spec)


def test_doctor_prints_a_fix_for_each_missing_tool(without_accelforge, monkeypatch, tmp_path):
    from vlsr import doctor
    monkeypatch.setenv("VLSR_HOTSPOT", str(tmp_path / "no_hotspot_here"))
    missing = {check.name: check for check in doctor.run_checks() if check.name in ("AccelForge", "HotSpot")}
    assert set(missing) == {"AccelForge", "HotSpot"}
    assert all(check.status != doctor.OK and check.hint for check in missing.values())


def test_yaml_bare_off_is_read_as_off():
    spec = load_spec(NW45)
    spec.update(yaml.safe_load("power: {power_gating: race_to_idle, clock_gating: off}"))
    with pytest.raises(ChipSpecError, match="'off' contradicts power.power_gating"):
        compile_chip(spec)

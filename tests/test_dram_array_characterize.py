from copy import deepcopy
from hashlib import sha256

import pytest

from noblewoods.dram_array_characterize import characterize_array


def _capture():
    """Analytic rectangular-current trace for checking units and event counts."""
    rails = {"core": 1.1, "vpp": 1.8}
    circuit = {
        f"{part}_sha256": sha256(part.encode()).hexdigest()
        for part in ("geometry", "netlist", "model_manifest")
    }
    duration = 2e-9

    def trace(core, vpp):
        return [{"time_s": time, "draw_a": {"core": core, "vpp": vpp}} for time in (0, duration)]

    def pair(unit=None, count=1):
        samples = {}
        for polarity, core in (("low", 1e-3), ("high", 2e-3)):
            capture = {
                "source": "Analytic integration test fixture",
                "boundary": "installed_dram_array",
                "reference_state": "Same data, precharged",
                "stimulus": unit or "Standby",
                "temperature_c": 85,
                "duration_s": duration,
                "rails_v": dict(rails),
                "circuit": dict(circuit),
                "polarity": polarity,
                "reference": trace(core, 1e-3),
            }
            if unit is not None:
                capture.update(unit=unit, count=count, active=trace(3 * core, -1e-3))
            samples[polarity] = capture
        return samples

    def refresh(mode, banks):
        scope = {
            "rows_per_bank": 3,
            "banks_per_command": banks,
            "target_sequence_sha256": sha256(mode.encode()).hexdigest(),
        }
        captures = {label: {**trace, **scope} for label, trace in pair(f"refresh_{mode}").items()}
        return {**scope, "captures": captures}

    return {
        "temperature_c": 85, "installed_rails_v": rails, "circuit": circuit,
        "installed_banks": 32, "rows_per_bank": 4096, "page_bits": 8192,
        "act_pre": pair("act_pre", 2),
        "refresh": {"all_bank": refresh("all_bank", 32), "per_bank": refresh("per_bank", 1)},
        "standby": pair(),
    }


def test_array_counts_complete_events_and_retains_signed_rail_work():
    receipt = characterize_array(_capture())
    low = receipt["act_pre"]["low"]["incremental_charge_c_per_unit"]
    high = receipt["act_pre"]["high"]["incremental_charge_c_per_unit"]
    assert low == pytest.approx({"core": 2e-12, "vpp": -2e-12}, rel=1e-9, abs=0)
    assert high == pytest.approx({"core": 4e-12, "vpp": -2e-12}, rel=1e-9, abs=0)
    refresh = receipt["refresh"]["all_bank"]
    assert (refresh["rows_per_bank"], refresh["banks_per_command"]) == (3, 32)
    assert refresh["target_sequence_sha256"] == _capture()["refresh"]["all_bank"]["target_sequence_sha256"]
    assert receipt["refresh"]["per_bank"]["banks_per_command"] == 1
    work = refresh["polarity"]["high"]["incremental_work_j_per_unit"]
    assert work == pytest.approx({"core": 8.8e-12, "vpp": -7.2e-12}, rel=1e-9, abs=0)
    assert receipt["standby_current_ma"]["low"] == pytest.approx({"core": 1, "vpp": 1})
    assert receipt["standby_current_ma"]["high"] == pytest.approx({"core": 2, "vpp": 1})


@pytest.mark.parametrize(("path", "value", "message"), [
    (("act_pre", "high", "boundary"), "internal_bias", "installed array supplies"),
    (("standby", "high", "temperature_c"), 80, "circuit and temperature"),
    (("standby", "low", "polarity"), "high", "polarity must match"),
    (("refresh", "all_bank", "banks_per_command"), 31, "refresh targets"),
    (("refresh", "per_bank", "banks_per_command"), 2, "refresh targets"),
    (("refresh", "per_bank", "banks_per_command"), 32, "refresh targets"),
    (("refresh", "all_bank", "captures", "low", "unit"), "act_pre", "declared event"),
    (("refresh", "all_bank", "captures", "high", "rows_per_bank"), 2, "capture targets"),
    (("refresh", "all_bank", "captures", "low", "banks_per_command"), 16, "capture targets"),
    (("refresh", "per_bank", "captures", "high", "banks_per_command"), True, "positive integer"),
    (("refresh", "per_bank", "captures", "high", "target_sequence_sha256"), "0" * 64, "capture targets"),
    (("refresh", "per_bank", "captures", "high", "count"), 2, "matching command counts"),
])
def test_array_refuses_mismatched_capture(path, value, message):
    capture = _capture()
    target = capture
    for field in path[:-1]:
        target = target[field]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        characterize_array(capture)


def test_array_refuses_cross_circuit_standby():
    capture = _capture()
    other = deepcopy(capture["standby"]["high"]["circuit"])
    other["geometry_sha256"] = "0" * 64
    capture["standby"]["high"]["circuit"] = other
    with pytest.raises(ValueError, match="circuit and temperature"):
        characterize_array(capture)


def test_array_refuses_unmatched_refresh_windows():
    capture = _capture()
    high = capture["refresh"]["per_bank"]["captures"]["high"]
    high["duration_s"] *= 2
    high["active"][-1]["time_s"] = high["duration_s"]
    high["reference"][-1]["time_s"] = high["duration_s"]
    with pytest.raises(ValueError, match="matching command counts and windows"):
        characterize_array(capture)

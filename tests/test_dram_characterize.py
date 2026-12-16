import json
from hashlib import sha256

import pytest

from noblewoods.dram_characterize import characterize, characterize_burst, main


def _capture():
    return {
        "source": "Synthetic triangular-current fixture",
        "boundary": "Core and pump supplies",
        "reference_state": "Precharged reference",
        "stimulus": "Two ACT/PRE pairs",
        "temperature_c": 85,
        "duration_s": 1e-6,
        "rails_v": {"core": 1, "pump": 2},
        "reference": [{"time_s": t, "draw_a": {"core": 1e-3, "pump": 0}} for t in (0, 1e-6)],
        "active": [{"time_s": t, "draw_a": {"core": core, "pump": pump}} for t, core, pump in (
            (0, 1e-3, 0), (0.5e-6, 5e-3, -1e-3), (1e-6, 1e-3, 0))],
        "unit": "ACT/PRE pair",
        "count": 2,
    }


def test_phase_matched_signed_rail_work(tmp_path, capsys):
    capture = _capture()
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture))
    main([str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["capture_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert report["reference_mean_power_w"] == pytest.approx(1e-3)
    assert report["incremental_charge_c_per_unit"] == pytest.approx({"core": 1e-9, "pump": -0.25e-9}, abs=1e-16)
    assert report["incremental_work_j_per_unit"] == pytest.approx({"core": 1e-9, "pump": -0.5e-9}, abs=1e-16)
    assert report["incremental_total_work_j_per_unit"] == pytest.approx(0.5e-9, abs=1e-16)
    standby = characterize({key: value for key, value in capture.items() if key not in {"active", "unit", "count"}})
    assert standby["reference_mean_current_a"] == pytest.approx({"core": 1e-3, "pump": 0})
    assert "incremental_charge_c_per_unit" not in standby


@pytest.mark.parametrize("problem, message", [
    ("rail", "exact declared rail set"),
    ("order", "increase strictly"),
    ("duration", "final sample must match"),
])
def test_trace_guards(problem, message):
    capture = _capture()
    if problem == "rail":
        del capture["active"][1]["draw_a"]["pump"]
    elif problem == "order":
        capture["active"][1]["time_s"] = 0
    else:
        capture["active"][-1]["time_s"] *= 0.9
    with pytest.raises(ValueError, match=message):
        characterize(capture)


def test_burst_partition_preserves_work_and_excludes_attachment(tmp_path, capsys):
    def trace(core, pump):
        return [{"time_s": t, "draw_a": {"core": core, "pump": pump}} for t in (0, 1e-9)]

    capture = {"source": "Synthetic rail integration fixture", "boundary": "device_internal_column_path",
               "reference_state": "Same open row and clock", "stimulus": "Two column commands with four useful bits each",
               "temperature_c": 25, "duration_s": 1e-9, "rails_v": {"core": 1, "pump": 2},
               "direction": "write", "bursts": 2, "useful_bits_per_burst": 4, "data_transitions": 5,
               "held": trace(1e-3, 3e-3), "command_only": trace(3e-3, 4e-3), "active": trace(7e-3, 3e-3)}
    path = tmp_path / "burst.json"
    path.write_text(json.dumps(capture))
    main(["--burst", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["capture_sha256"] == sha256(path.read_bytes()).hexdigest()
    peripheral = report["peripheral_per_burst"]["incremental_work_j_per_unit"]
    data = report["data_per_dq_bit"]["incremental_work_j_per_unit"]
    assert peripheral == pytest.approx({"core": 1e-12, "pump": 1e-12}, abs=1e-25)
    assert data == pytest.approx({"core": 0.5e-12, "pump": -0.25e-12}, abs=1e-25)
    assert 2 * sum(peripheral.values()) + 8 * sum(data.values()) == pytest.approx(6e-12, abs=1e-25)
    steady_dq = characterize_burst({**capture, "data_transitions": 0})
    assert steady_dq["data_per_dq_bit"]["incremental_work_j_per_unit"] == data
    with pytest.raises(ValueError, match="before the attachment PHY"):
        characterize_burst({**capture, "boundary": "device_and_attachment"})
    with pytest.raises(ValueError, match="data_transitions"):
        characterize_burst({**capture, "data_transitions": 9})

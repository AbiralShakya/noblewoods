"""Physical traffic and causal service of a staged sector."""

from pathlib import Path

import pytest

from noblewoods.evaluate import with_staging
from noblewoods.mappers.base import LevelTraffic, serial_link_traffic, transfer_times
from noblewoods.memory_completion import charge_paths, completion, memory_paths, path_timing
from noblewoods.spec import hardware_from_dict, load_yaml


GPU = Path(__file__).resolve().parents[1] / "validation/gpu/design"


@pytest.mark.parametrize("card", ["a100_pcie_80gb", "h200_sxm"])
@pytest.mark.parametrize("useful, physical", [(2, 32), (32, 32), (34, 64)])
def test_routed_sector_is_charged_once_on_each_payload_visit(card, useful, physical):
    hw = hardware_from_dict(load_yaml(GPU / f"{card}.yaml"))
    hbm = hw.memory[-1]
    for direction in ("read", "write"):
        traffic = LevelTraffic(**{f"{direction}_bytes": useful})
        accesses = with_staging(hw, {"hbm": {"value": traffic}})
        staged, = accesses["l2"].values()
        assert (staged.read_bytes, staged.write_bytes) == (physical, physical)
        word = hbm.controller_pipeline["request_bytes"]
        descriptor = physical // 32 * word
        assert [(name, item.bytes) for name, item in serial_link_traffic(hw, hbm, [traffic])] == [
            ("hbm_attachment", physical), ("sm_distribution", physical), ("sm_distribution", descriptor)]
        path, = memory_paths(hw, accesses)
        _, _, _, trace = path_timing(path, details=True)
        request = next(row for row in trace if row["component"] == "request sm_distribution data")
        data = next(row for row in trace if row["component"] ==
                    ("return" if direction == "read" else "write") + " sm_distribution data")
        rate = hw.links["sm_distribution"].bandwidth_bytes_per_s
        assert request["last_beat_s"] <= data["first_beat_s"] - data["beat_service_s"] + 1e-20
        before_payload = [row for row in trace[:trace.index(data)]
                          if row.get("branch") != "write command eligibility"]
        prior = before_payload[-1]
        inherited_spread = max(0, prior["last_beat_s"] - (data["first_beat_s"] - data["beat_service_s"]))
        assert data["last_beat_s"] - data["first_beat_s"] == pytest.approx(
            max(inherited_spread, (physical - 32 + descriptor - word) / rate), abs=1e-20)


def test_mixed_direction_keeps_distribution_occupancy_when_it_binds():
    data = load_yaml(GPU / "a100_pcie_80gb.yaml")
    data["links"]["sm_distribution"]["lanes"] = 8
    hw = hardware_from_dict(data)
    access = with_staging(hw, {"hbm": {
        "a": LevelTraffic(read_bytes=34), "b": LevelTraffic(write_bytes=2),
    }})
    charged = transfer_times(hw, access, 1.0)
    rate = hw.links["sm_distribution"].bandwidth_bytes_per_s
    descriptor = hw.memory[-1].controller_pipeline["request_bytes"]
    wire_bytes = 96 + 3 * descriptor
    assert charged["link:sm_distribution"] == pytest.approx(wire_bytes / rate)
    paths = charge_paths(memory_paths(hw, access), charged)
    time, receipts = completion(paths, details=True)
    assert time >= charged["link:sm_distribution"]
    for path in receipts:
        stages = [row for row in path["stages"] if row["component"].endswith("sm_distribution data")]
        _, payload = sorted(stages, key=lambda row: not row["component"].startswith("request "))
        assert payload["last_beat_s"] - payload["first_beat_s"] == pytest.approx((wire_bytes - descriptor - 32) / rate)


@pytest.mark.parametrize("card, field, expected", [("a100_pcie_80gb", "command_edges_per_ck", 2),
                                                    ("h200_sxm", "activate_edge_span_ck", 1)])
def test_device_phase_receipt_marks_the_unenforced_jedec_boundary(card, field, expected):
    from noblewoods.rate_hardware import hardware_description

    hw = hardware_from_dict(load_yaml(GPU / f"{card}.yaml"))
    phase = hardware_description(hw)["memory"]["hbm"]["memory_interface"]
    assert phase["qualification"] == "unresolved"
    assert phase["standard_reference"][field] == expected
    assert "clock_cycles" not in phase
    assert "DFI 6.0" in phase["scope"]
    paths = memory_paths(hw, with_staging(hw, {"hbm": {"value": LevelTraffic(write_bytes=32)}}))
    _, receipts = completion(paths, details=True)
    assert receipts[0]["device_command_phase"] == phase["qualification"]
    assert not any(row["component"] == "hbm WR at device CA" for row in receipts[0]["stages"])


def test_hbm3e_uses_density_reference_and_can_compile_both_sxm_widths():
    from noblewoods.dram_timing import directional_stripes
    from noblewoods.rate_hardware import hardware_description

    data = load_yaml(GPU / "h200_sxm.yaml")
    reference = hardware_description(hardware_from_dict(data))["memory"]["hbm"]
    assert reference["dram_timing"]["timings_ns"]["tRFC_bank"] == 240
    assert reference["dram_timing"]["timings_ns"]["tRFC_all"] == 410
    assert reference["dram_timing"]["simulator_scheduler"]["qualification"] == "unresolved"
    alternatives = reference["dq_geometry"]["alternatives"]
    assert [(row["active_dq_bits"], row["pseudochannels"]) for row in alternatives] == [(6016, 188), (6144, 192)]
    data["memory"][-1]["dq_geometry"]["selected_bits"] = 6016
    hw = hardware_from_dict(data)
    hbm = hw.memory[-1]
    assert hw.link("hbm_attachment").lanes == 6016
    assert hw.link("hbm_attachment").bandwidth_bytes_per_s == pytest.approx(4.8e12)
    assert directional_stripes(hbm, [LevelTraffic(read_bytes=192 * 32)], "read") == (2, 188)
    assert hbm.capacity_bytes == 141 * 2**30

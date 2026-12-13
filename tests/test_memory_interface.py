from dataclasses import replace

import pytest

from noblewoods.dram_timing import DirectionBytes, controller_energy_pj, derive_dram_timing, dram_bandwidth
from noblewoods.mappers.base import LevelTraffic, transfer_times
from noblewoods.memory_completion import BeatStage, MemoryPath, path_timing
from noblewoods.memory_interface import PhaseInterface, next_write_slot
from noblewoods.spec import HardwareSpec, LinkModel, MemoryLevel


def test_dfi_active_lpddr5_phase_accounting():
    # x16 BL16 at 6.4 Gb/s per pin. One CK is 1.25 ns with eight DQ
    # transfers per CK. RL=17 CK and WL=9 CK are measured from the last CA CK.
    interface = PhaseInterface(ck_ns=1.25, controller_ratio=2, control_ns=2.5,
                               write_launch_ns=1.25, read_capture_ns=1.25,
                               data_ui_per_ck=8, command_edges_per_ck=2, framing_ck=2)
    result = interface.timing({"tCL": 21.25, "tCWL": 11.25}, 32, 16)
    assert result["signals"]["dfi_beat_bits"] == 256
    assert result["first_dq_read_ns"] == 25
    assert result["first_dq_write_ns"] == 15
    assert result["burst_ns"] == 2.5
    assert result["read_valid_ns"] == 30
    assert result["read_alignment_ns"] == 1.25
    assert result["clock_cycles"] == dict(
        tctrl_delay=1, tphy_wrlat=11, tphy_wrdata=0, trddata_en=20, tphy_rdlat=4,
    )
    # A minimum in ns that falls between two device edges must wait.
    off_edge = interface.timing({"tCL": 21.5, "tCWL": 11.5}, 32, 16)
    assert off_edge["first_dq_read_ns"] == 26.25
    assert off_edge["first_dq_write_ns"] == 16.25


def test_write_late_payload_defers_a_whole_column_phase():
    # CA available at 5 ns, then 6 ns to the device's reserved write slot.
    # Data arrives at 12 ns and must wait for the next slot at 13 ns.
    ns = 1e-9
    cmd = BeatStage("CA", 5 * ns, 0, 0)
    data = BeatStage("payload", 12 * ns, 0, 0)
    device = BeatStage("DQ", 6 * ns, 2 * ns, 3 * ns, "memory",
                       command_can_precede_payload=True, resource="memory:ram")
    path = MemoryPath("ram", "write", (data, device), frozenset(), (cmd,),
                      service_domain="memory", write_slot_s=2 * ns)
    first, last, *_ = path_timing(path)
    assert first / ns == pytest.approx(15)
    assert last / ns == pytest.approx(16)
    early = replace(path, stages=(replace(data, delay_s=8 * ns), device))
    assert path_timing(early)[0] / ns == pytest.approx(13)
    assert next_write_slot(11 * ns, 11 * ns, 2 * ns) / ns == pytest.approx(11)
    assert next_write_slot(11 * ns, 15 * ns, 2 * ns) / ns == pytest.approx(15)


def test_controller_issues_bursts_on_one_cadence():
    rated = 12.8e9
    dram = derive_dram_timing("lpddr5", rated, io_bits=16)
    memory = MemoryLevel("ram", 2**30, rated, 0, dram_timing=dram)
    baseline = dram_bandwidth(memory)
    slow = replace(memory, controller_pipeline={"clock_ghz": 0.4, "column_issue_cycles": 4})
    result = dram_bandwidth(slow)
    assert result["binding"] == "controller column issue"
    # A 32 B word every 10 ns, with the same refresh occupancy fraction.
    assert result["effective_bytes_per_s"] == pytest.approx(3.2e9 * (1 - baseline["refresh_blocked_fraction"]))
    assert result["ns_per_burst"]["column cadence"] == baseline["ns_per_burst"]["column cadence"]


def test_hbm_controller_word_port_cannot_output_a_full_dfi_beat_each_cycle():
    rated = 1.2e12
    dram = derive_dram_timing("hbm3e", rated, io_bits=1024, instance_capacity_bytes=24 * 2**30)
    memory = MemoryLevel("ram", 24 * 2**30, rated, 0, dram_timing=dram)
    # The routed 256-bit port accepts one 32 B word per 2 ns. The HBM
    # command model stays separate and cannot deliver more than this port.
    limited = replace(memory, controller_pipeline={"clock_ghz": 0.5, "burst_port_bits": 256})
    result = dram_bandwidth(limited)
    assert result["binding"] == "controller burst port"
    assert result["effective_bytes_per_s"] == pytest.approx(512e9)
    assert result["ns_per_burst"]["column cadence"] == dram_bandwidth(memory)["ns_per_burst"]["column cadence"]


def test_host_requests_share_payload_wires_and_keep_device_ca_separate():
    rated = 12.8e9
    dram = derive_dram_timing("lpddr5", rated, io_bits=16)
    memory = MemoryLevel("ram", 2**30, rated, 0, dram_timing=dram, location="off_package",
                         link=("dq", "bus"), request_path=("bus", "dq"),
                         controller_pipeline={"request_bytes": 8, "memory_side_links": 1})
    links = {name: LinkModel(name, "wire_2d", 1, lane_rate_gbps=8, lanes=1, wires_per_bit=1) for name in ("dq", "bus")}
    hw = HardwareSpec(name="path", compute=[], memory=[memory], links=links)
    report = transfer_times(hw, {"ram": {"row": LevelTraffic(read_bytes=64, write_bytes=32)}}, 1.0)
    assert report["link:dq"] == pytest.approx(96e-9)
    assert report["link:bus"] == pytest.approx(120e-9)
    memory = replace(memory, controller_pipeline={**memory.controller_pipeline,
                     "activity_pj_per_burst": {"read": 10, "write": 20, "gather": 30}})
    assert controller_energy_pj(memory, LevelTraffic(), DirectionBytes(64, 32)) == 40

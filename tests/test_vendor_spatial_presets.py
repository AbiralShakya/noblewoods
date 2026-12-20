"""Focused evidence checks for sourced commercial preset inputs."""

import json
from dataclasses import replace

import pytest

from noblewoods.backends import presets_real, resolve_backends
from noblewoods.backends.builtin import Fields
from noblewoods.cli import _print_input_evidence, _print_rate_limits
from noblewoods.hardware_provenance import evidence_for
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers.base import GatherMemoryCharacterizationError, LevelTraffic, make_mapper, transfer_times


def assert_cli_and_json_derived(hw, path, value, reference, capsys):
    hardware = json.loads(json.dumps({"input_evidence": evidence_for(hw)}))
    record = hardware["input_evidence"]["fields"][path]
    assert record["kind"] == "derived"
    assert record["value"] == value
    assert reference in json.dumps(record)

    _print_input_evidence(hardware, full=True)
    assert f"{path} = {value} [derived]" in capsys.readouterr().out


def assert_cli_and_json_asserted(hw, path, value, reference, capsys):
    hardware = json.loads(json.dumps({"input_evidence": evidence_for(hw)}))
    record = hardware["input_evidence"]["fields"][path]
    assert record["kind"] == "asserted"
    assert record["value"] == value
    assert reference in record["reason"]

    _print_input_evidence(hardware, full=True)
    assert f"{path} = {value} [asserted] {record['reason']}" in capsys.readouterr().out


def assert_cli_and_json_unpublished(hw, path, reference, scope, capsys):
    assert evidence_for(hw)["fields"].get(path) is None
    hardware = json.loads(json.dumps({"unpublished_inputs": hw.meta["unpublished_inputs"]}))
    record = hardware["unpublished_inputs"][path]
    assert record["classification"] == "not published by the vendor"
    assert record["status"] == "unavailable"
    assert reference in record["source"]
    assert scope in record["scope"]

    _print_rate_limits(hardware)
    assert (f"{path} [not published by the vendor] {record['source']} | scope {record['scope']} | unavailable"
            in capsys.readouterr().out)


def test_cerebras_wse3_local_sram_latency(capsys):
    hw = presets_real.load("cerebras_wse3")
    sram = next(level for level in hw.memory if level.name == "sram")
    assert sram.latency_ns == 1 / 0.85
    assert sram.write_latency_ns == sram.latency_ns
    # Cerebras gives SRAM energy only as a ratio to HBM, so the absolute value is disclosed as unpublished.
    assert sram.energy_pj_per_bit is None
    disclosed = hw.meta["unpublished_inputs"]["memory.sram.energy_pj_per_bit"]
    assert disclosed["classification"] == "not published by the vendor"
    assert "cerebras-sx1.htm" in disclosed["source"]
    assert_cli_and_json_asserted(hw, "memory.sram.latency_ns", sram.latency_ns,
                                 "WSE-3%20Datasheet.pdf#page=1", capsys)
    assert_cli_and_json_asserted(hw, "memory.sram.write_latency_ns", sram.write_latency_ns,
                                 "appendix#simd-mode", capsys)


def test_groq_tsp_sram_energy_and_latency(capsys):
    hw = presets_real.load("groq_tsp")
    sram = next(level for level in hw.memory if level.name == "mem_sram")
    assert sram.bandwidth_bytes_per_s > 0
    # Four pipelined cycles at the 900 MHz core clock; one scheduled write vector per cycle.
    assert sram.latency_ns == pytest.approx(4 / 0.9)
    assert sram.write_latency_ns == pytest.approx(1 / 0.9, abs=0.005)
    expected = 0.3
    reference = "Groq AI Workshop, PDF page 114"
    path = "memory.mem_sram.energy_pj_per_bit"
    assert sram.energy_pj_per_bit == expected
    hardware = json.loads(json.dumps({"input_evidence": evidence_for(hw)}))
    record = hardware["input_evidence"]["fields"][path]
    assert record["kind"] == "published"
    assert record["value"] == expected
    assert reference in record["source"]
    _print_input_evidence(hardware, full=True)
    assert f"{path} = {expected} [published] {record['source']}" in capsys.readouterr().out
    assert_cli_and_json_asserted(hw, "memory.mem_sram.latency_ns", sram.latency_ns, "US20230024670A1", capsys)
    assert_cli_and_json_derived(hw, "memory.mem_sram.write_latency_ns", sram.write_latency_ns,
                                "2206.11062#page=2", capsys)


def test_blackhole_p150_board_ceiling_and_board_idle(capsys):
    hw = presets_real.load("tenstorrent_blackhole_p150")
    assert hw.package.power_limit_w == 300
    # The published 75 W board idle is charged once, with no component leakage beside it.
    assert hw.package.static_power_w == 75
    assert not any(level.leakage_w for level in hw.memory)
    assert_cli_and_json_asserted(hw, "package.power_limit_w", hw.package.power_limit_w,
                                 "tt_blackhole_configuration.html#chip-limits", capsys)


def test_wormhole_n150_die_area(capsys):
    hw = presets_real.load("tenstorrent_wormhole_n150")
    # Tenstorrent publishes no Wormhole die area; the value takes the unpublished-input path.
    assert hw.package.area_mm2 is None
    assert_cli_and_json_unpublished(hw, "package.area_mm2", "aibs/wormhole/#specifications",
                                    "Wormhole ASIC die area", capsys)


def test_mi300x_compute_die_area(capsys):
    hw = presets_real.load("amd_mi300x")
    area = 8 * 110
    backend = resolve_backends(hw)["thermal"]
    power_by_unit = {"cu_matrix": 440}
    assert hw.package.area_mm2 == area
    # The density budget is the 750 W board rating over the compute-die area.
    assert hw.thermal.max_w_per_mm2 == pytest.approx(750 / area)
    assert backend.unchecked_reason(hw) is None
    assert_cli_and_json_asserted(hw, "thermal.max_w_per_mm2", hw.thermal.max_w_per_mm2,
                                 "amd-instinct-mi300x-data-sheet.pdf#page=1", capsys)
    details = backend.details(hw, power_by_unit)
    assert details["area_mm2"] == area
    assert details["w_per_mm2"] == 0.5
    assert_cli_and_json_asserted(hw, "package.area_mm2", area,
                                 "10.1109/ISSCC49663.2026.11409030", capsys)


def test_wormhole_n150_gddr6_burst_granule(capsys):
    hw = presets_real.load("tenstorrent_wormhole_n150")
    gddr6 = next(level for level in hw.memory if level.name == "gddr6")
    assert gddr6.access_granularity_bytes == 16 * 16 / 8
    assert gddr6.random_access_efficiency is None
    assert_cli_and_json_asserted(hw, "memory.gddr6.access_granularity_bytes",
                                 gddr6.access_granularity_bytes,
                                 "tn-ed-04_gddr6_design_guide.pdf#page=3", capsys)
    # Tenstorrent publishes no GDDR6 device parts or currents; transfer energy is disclosed as unpublished.
    assert gddr6.energy_pj_per_bit is None
    assert_cli_and_json_unpublished(hw, "memory.gddr6.energy_pj_per_bit", "aibs/wormhole/#specifications",
                                    "Incremental installed GDDR6 transfer energy per bit", capsys)


def test_wormhole_n150_directional_gddr6_streams(capsys):
    hw = presets_real.load("tenstorrent_wormhole_n150")
    gddr6 = next(level for level in hw.memory if level.name == "gddr6")
    assert gddr6.bandwidth_bytes_per_s == 288e9
    assert gddr6.stream_efficiency_read == gddr6.stream_efficiency == 0.922
    assert gddr6.stream_efficiency_write == 261.3 / 288
    for read_bytes, write_bytes in ((1e9, 0), (0, 1e9), (1e9, 1e9)):
        traffic = {"gddr6": {"tensor": LevelTraffic(read_bytes=read_bytes, write_bytes=write_bytes)}}
        service = transfer_times(hw, traffic, 1.0, Fields())
        assert service["memory:gddr6"] == pytest.approx(read_bytes / 265.536e9 + write_bytes / 261.3e9)

    s8_url = (
        "https://raw.githubusercontent.com/tenstorrent/tt-isa-documentation/"
        "57f0d6009c47ccb59f56797a38ce3229af24b60d/WormholeB0/DRAMTile/README.md"
    )
    assert_cli_and_json_asserted(hw, "memory.gddr6.stream_efficiency_read",
                                 gddr6.stream_efficiency_read,
                                 f"S8 Bandwidth, raw lines 108, 112 and 145 ({s8_url})", capsys)
    assert_cli_and_json_asserted(hw, "memory.gddr6.stream_efficiency_write",
                                 gddr6.stream_efficiency_write,
                                 f"S8 Bandwidth, raw lines 108 and 128 ({s8_url})", capsys)


def test_blackhole_p150_l1_indexed_granule(capsys):
    hw = presets_real.load("tenstorrent_blackhole_p150")
    l1 = next(level for level in hw.memory if level.name == "l1")
    assert l1.access_granularity_bytes == 16
    # Baby RISC-V load-store timings at the 1.35 GHz clock.
    assert l1.latency_ns == pytest.approx(8 / 1.35)
    assert l1.write_latency_ns == pytest.approx(2 / 1.35)
    assert_cli_and_json_derived(hw, "memory.l1.latency_ns", l1.latency_ns, "BabyRISCV/README.md", capsys)
    assert_cli_and_json_derived(hw, "memory.l1.write_latency_ns", l1.write_latency_ns,
                                "BabyRISCV/README.md", capsys)
    assert l1.random_access_efficiency == pytest.approx(16 / 94)
    assert_cli_and_json_derived(hw, "memory.l1.random_access_efficiency", l1.random_access_efficiency,
                                "HC2024.Tenstorrent", capsys)
    assert l1.energy_pj_per_bit == pytest.approx((300 - 75) / (8 * 94 * 120 / 140))
    assert_cli_and_json_derived(hw, "memory.l1.energy_pj_per_bit", l1.energy_pj_per_bit,
                                "aibs/blackhole/#specifications", capsys)
    assert_cli_and_json_asserted(hw, "memory.l1.access_granularity_bytes",
                                 l1.access_granularity_bytes, "ATSWAP.md", capsys)


def test_mi300x_lds_indexed_bank_word(capsys):
    hw = presets_real.load("amd_mi300x")
    lds = next(level for level in hw.memory if level.name == "lds")
    table = Tensor("table", "embedding_table", 128, "bf16")
    gather = Op("fetch", "gather", "decode", 0, "bf16", (Access(table, 8),),
                gather_rows=4, gather_row_bytes=2)
    unit = next(unit for unit in hw.compute if unit.name == "cu_vector")
    mapper = make_mapper("analytic")
    # One wavefront's conflict-free bank accesses reach half the CU's LDS throughput.
    assert lds.random_access_efficiency == 0.5
    assert_cli_and_json_asserted(hw, "memory.lds.random_access_efficiency", 0.5,
                                 "hardware_implementation.html#local-data-share", capsys)
    installed = mapper.map(gather, unit, hw, {table.name: lds}).accesses["lds"][table.name]
    assert installed.random and installed.read_bytes == 16
    without = replace(lds, random_access_efficiency=None)
    with pytest.raises(GatherMemoryCharacterizationError,
                       match=r"missing random-read parameters: random_access_efficiency$"):
        mapper.map(gather, unit, hw, {table.name: without})

    # Supply the same synthetic issue interval in both trials to isolate the word size.
    trial_lds = replace(lds, indexed_read_issue_ns=1)
    narrow_lds = replace(trial_lds, access_granularity_bytes=2)
    wide = mapper.map(gather, unit, hw, {table.name: trial_lds})
    narrow = mapper.map(gather, unit, hw, {table.name: narrow_lds})
    assert wide.accesses["lds"][table.name].read_bytes == 16
    assert narrow.accesses["lds"][table.name].read_bytes == 8
    assert_cli_and_json_asserted(hw, "memory.lds.access_granularity_bytes", 4,
                                 "cdna3-instruction-set-architecture.pdf#page=92", capsys)


def test_mi300x_infinity_cache_indexed_line_granule(capsys):
    hw = presets_real.load("amd_mi300x")
    mall = next(level for level in hw.memory if level.name == "infinity_cache")
    assert mall.access_granularity_bytes == 64
    assert mall.random_access_efficiency is None
    # Peak tier-wide issue: one 64 B line per occupied channel at the published 17.2 TB/s.
    assert mall.indexed_read_issue_ns == pytest.approx(64 / 17.2e12 * 1e9, rel=1e-3)
    assert_cli_and_json_derived(hw, "memory.infinity_cache.indexed_read_issue_ns", mall.indexed_read_issue_ns,
                                "amd-cdna-3-white-paper.pdf#page=11", capsys)

    # The shipped-decode embedding row spans 32 lines. A 32-byte row pays for one line.
    table = Tensor("embed_tokens", "embedding_table", 1 << 20, "bf16")
    unit = next(unit for unit in hw.compute if unit.name == "cu_vector")
    mapper = make_mapper("analytic")
    row = Op("embed", "gather", "decode", 0, "bf16", (Access(table, 8 * 2048),),
             gather_rows=8, gather_row_bytes=2048)
    narrow = Op("embed", "gather", "decode", 0, "bf16", (Access(table, 8 * 32),),
                gather_rows=8, gather_row_bytes=32)
    # The issue interval characterizes indexed service; without it the read is uncharacterized.
    installed = mapper.map(row, unit, hw, {table.name: mall}).accesses["infinity_cache"][table.name]
    assert installed.random and installed.read_bytes == 8 * 2048
    with pytest.raises(GatherMemoryCharacterizationError,
                       match=r"missing random-read parameters: random_access_efficiency$"):
        mapper.map(row, unit, hw, {table.name: replace(mall, indexed_read_issue_ns=None)})

    # Supply the same synthetic efficiency in every trial to isolate the granule.
    trial = replace(mall, random_access_efficiency=1)
    wide = mapper.map(row, unit, hw, {table.name: trial}).accesses["infinity_cache"][table.name]
    assert wide.random and wide.read_bytes == 8 * 2048
    assert mapper.map(narrow, unit, hw, {table.name: trial}).accesses["infinity_cache"][table.name].read_bytes == 8 * 64
    finer = replace(trial, access_granularity_bytes=32)
    assert mapper.map(narrow, unit, hw, {table.name: finer}).accesses["infinity_cache"][table.name].read_bytes == 8 * 32

    path = "memory.infinity_cache.access_granularity_bytes"
    hardware = json.loads(json.dumps({"input_evidence": evidence_for(hw)}))
    record = hardware["input_evidence"]["fields"][path]
    assert record["kind"] == "published"
    assert record["value"] == 64
    assert "kfd_crat.c#1582" in record["source"]
    assert "kfd_device.c#346" in record["source"]
    _print_input_evidence(hardware, full=True)
    assert f"{path} = 64 [published] {record['source']}" in capsys.readouterr().out

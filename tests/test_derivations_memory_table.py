"""Memory hierarchy tables generated from resolved hardware."""

from copy import deepcopy
import dataclasses
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from noblewoods.cli import main
from noblewoods.derivations import memory_table as mt
from noblewoods.ir import FORMAT_BITS

REPO = Path(__file__).resolve().parents[1]
HBM = str(REPO / "examples/design/hbm_decode.yaml")
CARRIER = str(REPO / "examples/design/carrier_hbm_decode.yaml")
A100 = str(REPO / "examples/design/rate_a100_attention.yaml")
CACHE = str(REPO / "examples/design/on_die_tagged_cache.yaml")


@pytest.fixture(scope="module")
def hbm():
    data, hardware = mt._design_hardware(HBM)
    hw = hardware[None]
    return hw, mt.hardware_table(hw, label="hbm")


@pytest.fixture(scope="module")
def hbm_shared():
    # The hbm_decode hardware held on one clock, so the on-die tiers stream at their array rate
    # with no logic-to-memory crossing on the read path.
    data, hardware = mt._design_hardware({"hardware": {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}}})
    hw = hardware[None]
    return hw, mt.hardware_table(hw, label="hbm")


def _priced(hardware):
    """The HBM array rails come from a synthetic circuit; the preset's clocked coupon prices DQ."""
    from test_dram_energy_paths import _reference_dram_circuit

    circuit = {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}
    return {**hardware, "asserted": {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": circuit,
        "source": "Synthetic circuit fixture for memory table energy reconciliation.",
    }}}


@pytest.fixture(scope="module")
def hbm_priced():
    data, hardware = mt._design_hardware({"hardware": _priced({"extends": "fabric_hbm"})})
    hw = hardware[None]
    return hw, mt.hardware_table(hw, label="hbm")


@pytest.fixture(scope="module")
def hbm_shared_priced():
    data, hardware = mt._design_hardware(
        {"hardware": _priced({"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}})})
    hw = hardware[None]
    return hw, mt.hardware_table(hw, label="hbm")


def _row(table, name):
    return next(row for row in table["tiers"] if row["tier"] == name)


def test_rows_follow_the_resolved_hierarchy(hbm):
    hw, table = hbm
    rows = [row for row in table["tiers"] if row["class"] != "registers"]
    assert [row["tier"] for row in rows] == [level.name for level in hw.memory]
    assert [row["class"] for row in rows] == ["scratchpad", "SRAM banks", "HBM"]
    for row, level in zip(rows, hw.memory):
        assert row["capacity_bytes"] == level.capacity_bytes
        assert row["bandwidth"]["installed_bytes_per_s"] == level.bandwidth_bytes_per_s
        assert row["latency"]["device_read_ns"] == level.latency_ns
        assert row["provenance"]["capacity_bytes"]["kind"] in {"derived", "published", "characterized", "asserted"}
    hbm_row = _row(table, "hbm")
    assert hbm_row["placement"]["host_die"] == "logic"
    assert hbm_row["placement"]["attachment_kind"] == "interposer_25d"
    assert hbm_row["placement"]["cells_on"].startswith("2 x ")
    assert set(table["absent_classes"]) >= {"bonded SRAM", "stacked DRAM", "cache"}


def test_shared_clock_sram_streams_at_the_array_rate(hbm, hbm_shared):
    _, table = hbm_shared
    for name in ("local", "sram"):
        row = _row(table, name)
        assert row["bandwidth"]["read"]["binding"] == f"memory:{name}"
        assert row["bandwidth"]["read"]["bytes_per_s"] == pytest.approx(row["bandwidth"]["installed_bytes_per_s"])
    # The independent-clock array's reverse payload FIFO limits this read.
    # Each group carries one word per installed lane at the slower clock.
    hw, table = hbm
    bridge = hw.meta["_clock_bridges"]["compute:mxu", "controller:local"]
    row = _row(table, "local")
    size = min(table["probe"]["stream_bytes"], row["capacity_bytes"])
    groups = math.ceil(size / (bridge.word_bytes * bridge.lane_count(reverse=True)))
    payload_rate = size / (groups * bridge.seconds())
    read = row["bandwidth"]["read"]
    crossing = "clock crossing compute:mxu ↔ controller:local"
    rates = read["service_bytes_per_s"]
    assert read["binding"] == crossing
    assert rates[crossing] == pytest.approx(payload_rate)
    assert rates["memory:local"] > payload_rate >= read["bytes_per_s"]
    assert read["serialized_service_seconds"][crossing] == pytest.approx(bridge.latency(reverse=True))
    elapsed = read["parallel_service_seconds"] + sum(read["serialized_service_seconds"].values())
    assert size / read["bytes_per_s"] == pytest.approx(elapsed)


@pytest.mark.parametrize("preset,tier", [("fabric_hbm", "hbm"), ("fabric_direct_dram", "dram")])
def test_fifo_stream_reports_the_link_that_limits_dram_delivery(preset, tier):
    from noblewoods.run import load_hw

    hw = load_hw(preset)
    level = next(level for level in hw.memory if level.name == tier)
    link = hw.link("logic_controller_to_bank")
    payload = level.dram_timing["organization"]["burst_bytes"]
    request = level.controller_pipeline["request_bytes"]
    assert link.shared_directions
    link_rate = link.bandwidth_bytes_per_s * payload / (payload + request)

    read = _row(mt.hardware_table(hw), tier)["bandwidth"]["read"]
    rates = read["service_bytes_per_s"]
    assert read["binding"] == f"link:{link.name}"
    assert rates[f"link:{link.name}"] == pytest.approx(link_rate)
    assert rates[f"memory:{tier}"] > link_rate >= read["bytes_per_s"]


def test_equal_rate_bindings_name_the_payload_bus_and_list_the_tie():
    from noblewoods.run import load_hw

    # Gaudi 3 HBM2E: two command bytes per 32-byte burst at 230.4 GB/s equal the 3.6864 TB/s DQ supply.
    table = mt.hardware_table(load_hw("intel_gaudi3"))
    for direction in ("read", "write"):
        band = _row(table, "hbm")["bandwidth"][direction]
        rates = band["service_bytes_per_s"]
        assert rates["link:hbm2e_dq"] == pytest.approx(rates["link:hbm2e_column_ca"], rel=1e-12)
        assert band["binding"] == "link:hbm2e_dq"
        assert band["tied_with"] == ["link:hbm2e_column_ca"]
    label = "link:hbm2e_dq (tied with link:hbm2e_column_ca)"
    assert f"read: binding {label};" in "\n".join(mt.format_table(table))
    assert f"| {label} |" in mt.format_markdown([table])
    # A tier and a link rated at the tier's own rate name the tier first.
    l2 = _row(mt.hardware_table(load_hw("nvidia_a100_sxm4_80gb")), "l2")["bandwidth"]["read"]
    assert (l2["binding"], l2["tied_with"]) == ("memory:l2", ["link:l2_crossbar"])


def test_estimated_route_energy_is_labelled_in_the_table():
    from noblewoods.run import load_hw

    hw = load_hw("intel_gaudi3")
    # Stack (4.3, base die included), host PHY and channel (1.07), two command bytes per 32-byte burst on
    # the CA pins, the estimated controller-to-engine fabric (0.756) and, for reads, one 8-byte engine
    # request per 32-byte read on that fabric. Each segment is charged once.
    fabric = hw.link("engine_fabric").energy_pj_per_bit
    assert fabric == pytest.approx(0.25 * 0.17712 * 0.75 ** 2 * 30.36, rel=1e-3)
    assert next(tier for tier in hw.memory if tier.name == "hbm").controller_pipeline["host_request_bytes"] == 8
    table = mt.hardware_table(hw)
    stack_phy_command = 4.3 + 1.07 + 1.07 * 2 / 32
    expected = {"read": stack_phy_command + fabric + fabric * 8 / 32, "write": stack_phy_command + fabric}
    for direction, total in expected.items():
        energy = _row(table, "hbm")["energy"][direction]
        labelled = {(item["component"], item["resource"]): item.get("evidence") for item in energy["components"]}
        assert labelled == {("memory", "hbm"): None, ("request", "hbm2e_column_ca"): "engineering estimate",
                            ("link", "hbm2e_dq"): "engineering estimate",
                            ("link", "engine_fabric"): "engineering estimate",
                            **({("request", "engine_fabric"): "engineering estimate"} if direction == "read" else {})}
        assert energy["estimated"] is True
        assert energy["pj_per_bit"] == pytest.approx(total)
        assert "links.engine_fabric.energy_pj_per_bit" not in energy.get("missing", ())
        assert f"{mt._num(energy['pj_per_bit'])}{mt.ESTIMATE_MARK}" in mt.format_markdown([table])
    text = "\n".join(mt.format_table(table))
    assert "link hbm2e_dq 1.07 [engineering estimate]" in text
    assert "link engine_fabric 0.756 [engineering estimate]" in text
    # Without a fabric bit energy the payload and request energies are open.
    hw = dataclasses.replace(hw, links={**hw.links, "engine_fabric": dataclasses.replace(
        hw.link("engine_fabric"), energy_pj_per_bit=None)})
    open_energy = _row(mt.hardware_table(hw), "hbm")["energy"]["read"]
    assert open_energy["pj_per_bit"] is None
    assert "links.engine_fabric.energy_pj_per_bit" in open_energy["missing"]
    # A request hop without a rate must declare its open timing to be priced.
    timed = dataclasses.replace(hw, links={**hw.links, "engine_fabric": dataclasses.replace(
        hw.link("engine_fabric"), energy_pj_per_bit=0.756, timing_unknown=(), lane_rate_gbps=None)})
    assert "request route needs a finite payload rate" in _row(mt.hardware_table(timed), "hbm")["energy"]["read"]["error"]


@pytest.mark.parametrize("preset,tier,ca,pj_per_bit,command_bytes", [
    ("tenstorrent_blackhole_p150", "gddr6", "gddr6_ca", 2.278, 5),
    ("nvidia_a100_sxm4_80gb", "hbm", "hbm_column_ca", 1.07, 4),
])
def test_command_link_energy_is_charged_per_access(preset, tier, ca, pj_per_bit, command_bytes):
    from noblewoods.run import load_hw

    # Each 64-byte access sends its stated column command bytes over the CA pins.
    for direction in ("read", "write"):
        energy = _row(mt.hardware_table(load_hw(preset)), tier)["energy"][direction]
        request = next(item for item in energy["components"] if item["component"] == "request" and
                       item["resource"] == ca)
        assert request["pj_per_bit"] == pytest.approx(pj_per_bit * command_bytes / 64, rel=1e-9)
        assert request["evidence"] == "engineering estimate"
        assert energy["estimated"] is True
        assert f"links.{ca}.energy_pj_per_bit" not in energy.get("missing", ())


def test_asserted_host_request_packet_prices_its_link_energy():
    from noblewoods.run import load_hw

    field = "memory.hbm3.controller_pipeline.host_request_bytes"
    hw = load_hw("amd_mi300x", overrides={field: 64})
    # A nonzero XCD-IOD coefficient makes the request packet's share visible.
    hw = dataclasses.replace(hw, links={**hw.links, "iod_xcd": dataclasses.replace(hw.link("iod_xcd"),
                                                                                   energy_pj_per_bit=1.0)})
    components = _row(mt.hardware_table(hw), "hbm3")["energy"]["read"]["components"]
    request = next(item for item in components if item["component"] == "request" and item["resource"] == "iod_xcd")
    # One 64-byte packet per 32-byte read granule.
    assert request["pj_per_bit"] == pytest.approx(64 / 32, rel=1e-9)
    writes = _row(mt.hardware_table(hw), "hbm3")["energy"]["write"]["components"]
    assert not any(item["component"] == "request" and item["resource"] == "iod_xcd" for item in writes)


def _zero_energy_hop(hw, link="iod_xcd"):
    """The preset with one routed hop priced at a zero bit energy, so zero-energy hop behaviour stays tested."""
    return dataclasses.replace(hw, links={**hw.links, link: dataclasses.replace(hw.link(link), energy_pj_per_bit=0.0)})


def _without_host_packet(hw, tier, *, unframed=()):
    """The preset without the tier's host packet field and without framing on the ``unframed`` hops."""
    level = next(level for level in hw.memory if level.name == tier)
    controller = {key: value for key, value in level.controller_pipeline.items() if key != "host_request_bytes"}
    links = {name: dataclasses.replace(hw.link(name), packet_header_bytes=None, max_packet_payload_bytes=None)
             for name in unframed}
    return dataclasses.replace(hw, links={**hw.links, **links},
                               memory=[dataclasses.replace(level, controller_pipeline=controller)
                                       if level.name == tier else level for level in hw.memory])


def test_p150_noc_packets_carry_their_headers_in_both_directions():
    from noblewoods.run import load_hw

    row = _row(mt.hardware_table(load_hw("tenstorrent_blackhole_p150")), "gddr6")
    read, write = row["energy"]["read"], row["energy"]["write"]
    volume = row["bandwidth"]["probe_bytes"]
    # The stream moves in 16 KiB packets (256 data flits), each behind one 64-byte header flit.
    headers = 64 * math.ceil(volume / 16384)

    def part(energy, component):
        return next(item for item in energy["components"]
                    if item["component"] == component and item["resource"] == "dram_noc")

    # One header-only read request per read response packet, at the dram_noc bit energy.
    request = part(read, "request")
    assert request["pj_per_bit"] == pytest.approx(0.598 * headers / volume, rel=1e-12)
    assert request["evidence"] == "engineering estimate"
    # Read responses and write packets carry their own headers on the same link.
    for energy in (read, write):
        assert part(energy, "link")["pj_per_bit"] == pytest.approx(0.598 * (volume + headers) / volume, rel=1e-12)
    assert "missing" not in read and "missing" not in row["bandwidth"]["read"]
    # A write carries its address in its own header, so it sends no request.
    assert not any(item["component"] == "request" and item["resource"] == "dram_noc"
                   for item in write["components"])
    assert read["pj_per_bit"] == pytest.approx(write["pj_per_bit"] + request["pj_per_bit"], rel=1e-12)


def test_unstated_host_packet_leaves_read_energy_and_rate_open():
    from noblewoods.run import load_hw

    field = "memory.gddr6.controller_pipeline.host_request_bytes"
    table = mt.hardware_table(_without_host_packet(load_hw("tenstorrent_blackhole_p150"), "gddr6",
                                                   unframed=("dram_noc",)))
    row = _row(table, "gddr6")
    read, write = row["energy"]["read"], row["energy"]["write"]
    # The dram_noc hop has a bit energy, so its unknown request packet is open, not zero.
    assert field in read["missing"]
    assert read["pj_per_bit"] is None
    assert {"component": "request", "resource": "dram_noc", "pj_per_bit": None}.items() <= next(
        item for item in read["components"] if item["component"] == "request" and item["resource"] == "dram_noc"
    ).items()
    assert field in row["bandwidth"]["read"]["missing"]
    # Writes send no host request packet.
    assert field not in write.get("missing", ())
    assert "missing" not in row["bandwidth"]["write"]
    text = "\n".join(mt.format_table(table))
    read_line = next(line for line in text.splitlines() if line.startswith("    read:") and field in line)
    assert f"missing {field}" in read_line and f"rate lacks {field}" in read_line
    assert json.loads(json.dumps(table)) == table
    # The read rate cell carries the rate-gap mark; the write rate is complete.
    markdown = next(line for line in mt.format_markdown([table]).splitlines() if line.startswith("| gddr6 |"))
    cells = [cell.strip() for cell in markdown.split("|")]
    assert cells[6] == mt._rate(row["bandwidth"]["read"]["bytes_per_s"]) + "\u2021"
    assert cells[7] == mt._rate(row["bandwidth"]["write"]["bytes_per_s"])


def test_zero_energy_host_hop_prices_mi300x_reads_and_leaves_their_rate_open():
    from noblewoods.run import load_hw

    field = "memory.hbm3.controller_pipeline.host_request_bytes"
    hw = _zero_energy_hop(_without_host_packet(load_hw("amd_mi300x"), "hbm3"))
    assert hw.link("iod_xcd").energy_pj_per_bit == 0
    row = _row(mt.hardware_table(hw), "hbm3")
    # A zero-energy XCD-IOD hop adds no energy for any packet size.
    assert row["energy"]["read"]["pj_per_bit"] is not None
    assert field not in row["energy"]["read"].get("missing", ())
    # The hop's occupancy still depends on the unstated packet.
    assert field in row["bandwidth"]["read"]["missing"]
    assert "\u2021 marks a read or write rate" in mt.format_markdown([])
    assert f"{mt._rate(row['bandwidth']['read']['bytes_per_s'])}\u2021" in mt.format_markdown(
        [mt.hardware_table(hw)])


def test_fifo_stream_reports_the_read_credit_window_when_it_limits_delivery():
    from noblewoods.run import load_hw

    hw = load_hw("fabric_hbm")
    original = _row(mt.hardware_table(hw), "hbm")["bandwidth"]["read"]
    fabric = deepcopy(hw.meta["fabric"])
    window = fabric["memory"]["hbm"]["read_window"]
    # Reserve a smaller descriptor window to make the credit reuse interval
    # exceed the payload time, while the added wait is shorter than that time.
    window["reserved_bytes"] = 12 * 1024
    window["minimum_outstanding_transactions"] = window["reserved_bytes"] // window["transaction_bytes"]
    hw = dataclasses.replace(hw, meta={**hw.meta, "fabric": fabric})

    bandwidth = _row(mt.hardware_table(hw), "hbm")["bandwidth"]
    read = bandwidth["read"]
    credit_resource = "read credit window:hbm"
    credit_seconds = bandwidth["probe_bytes"] / read["service_bytes_per_s"][credit_resource]
    payload_seconds = read["parallel_service_seconds"]
    assert payload_seconds < credit_seconds < 2 * payload_seconds
    assert read["binding"] == credit_resource
    serial = read["serialized_service_seconds"]
    assert serial[credit_resource] > 0
    assert {key: seconds for key, seconds in serial.items() if key != credit_resource} == (
        original["serialized_service_seconds"])
    elapsed = payload_seconds + sum(serial.values())
    assert bandwidth["probe_bytes"] / read["bytes_per_s"] == pytest.approx(elapsed)


def _hbm_with_read_credits(clock_domains, slots):
    _, hardware = mt._design_hardware({
        "hardware": {"extends": "fabric_hbm", "clock_domains": clock_domains},
        "asserted": {"memory.hbm.read_window.slots": {
            "value": slots, "source": "Controller storage for the declared outstanding reads", "scope": "hbm"}}})
    return hardware[None]


@pytest.mark.parametrize("clocks", [
    {"mode": "shared"},
    {"mode": "independent"},
    {"mode": "independent", "crossing": "four_phase_handshake"},
], ids=["shared", "fifo", "handshake"])
def test_stream_applies_asserted_read_credits_in_each_clock_mode(clocks):
    from noblewoods.memory_completion import path_timing
    from noblewoods.range_credits import read_credits

    hw = _hbm_with_read_credits(clocks, slots=1)
    bandwidth = _row(mt.hardware_table(hw), "hbm")["bandwidth"]
    read = bandwidth["read"]
    size = bandwidth["probe_bytes"]
    credit = read_credits(hw, "hbm", size)
    expected = (credit.transactions - 1) * path_timing(credit.single_read)[1]
    credit_resource = "read credit window:hbm"
    assert read["binding"] == credit_resource
    assert read["service_bytes_per_s"][credit_resource] == pytest.approx(size / expected)
    serial = read["serialized_service_seconds"]
    assert serial[credit_resource] == pytest.approx(expected - read["parallel_service_seconds"])
    crossing_seconds = sum(seconds for name, seconds in serial.items() if name != credit_resource)
    assert size / read["bytes_per_s"] == pytest.approx(expected + crossing_seconds)


@pytest.mark.parametrize("trailing_link", [False, True], ids=["one-leg", "fast-final-leg"])
def test_stream_releases_read_credits_before_host_delivery(trailing_link):
    from noblewoods.mappers.base import LevelTraffic, link_path
    from noblewoods.memory_completion import memory_paths, path_timing

    hw = _hbm_with_read_credits({"mode": "shared"}, slots=2)
    level = next(level for level in hw.memory if level.name == "hbm")
    link_name = link_path(level)[-1]
    link = hw.link(link_name)
    transaction = level.dram_timing["organization"]["burst_bytes"]
    probe_bytes = 4 * transaction
    normal = _row(mt.hardware_table(hw, probe_bytes=probe_bytes), "hbm")["bandwidth"]["read"]
    slower = dataclasses.replace(link, lane_rate_gbps=link.lane_rate_gbps / 100)
    changed = dataclasses.replace(hw, links={**hw.links, link_name: slower})
    if trailing_link:
        final = dataclasses.replace(link, name="final_delivery", shared_directions=False)
        new_level = dataclasses.replace(level, link=(*link_path(level), final.name))
        changed = dataclasses.replace(changed, links={**changed.links, final.name: final},
                                      memory=tuple(new_level if row is level else row for row in hw.memory))
    read = _row(mt.hardware_table(changed, probe_bytes=probe_bytes), "hbm")["bandwidth"]["read"]
    credit_resource = "read credit window:hbm"

    assert read["service_bytes_per_s"][credit_resource] == pytest.approx(normal["service_bytes_per_s"][credit_resource])
    assert read["binding"] == f"link:{link_name}"
    path, = memory_paths(changed, {"hbm": {"probe": LevelTraffic(read_bytes=probe_bytes)}}, initial_state=False)
    _, release = path.credit_cut
    round_trip = path_timing(path.read_credits.single_read)[1]
    downstream, = (stage for stage in path.stages[release:] if stage.resource == f"link:{link_name}")
    slot = downstream.stream_s / path.read_credits.transactions
    assert round_trip > 2 * slot
    # The link drains the first pair before the second pair's credit returns.
    wait = read["serialized_service_seconds"][credit_resource]
    assert wait > 0
    assert read["parallel_service_seconds"] + wait == pytest.approx(round_trip + 2 * slot)


def test_stream_exposes_credit_wait_at_the_consumer_fifo():
    from noblewoods.clock_domains import bridge_component
    from noblewoods.memory_completion import path_timing
    from noblewoods.range_credits import read_credits

    hw = _hbm_with_read_credits({"mode": "independent"}, slots=2)
    pair = ("compute:mxu", "link:logic_controller_to_bank")
    bridges = hw.meta["_clock_bridges"]
    bridge = dataclasses.replace(bridges[pair], lanes=(1, 1), parallel_words=1)
    hw = dataclasses.replace(hw, meta={**hw.meta, "_clock_bridges": {**bridges, pair: bridge}})
    window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
    size = 4 * window["transaction_bytes"]
    read = _row(mt.hardware_table(hw, probe_bytes=size), "hbm")["bandwidth"]["read"]

    credit = read_credits(hw, "hbm", size)
    round_trip = path_timing(credit.single_read)[1]
    slot = math.ceil(credit.transaction_bytes / bridge.word_bytes) * bridge.seconds()
    assert round_trip > 2 * slot
    assert size / read["service_bytes_per_s"][bridge_component(pair)] == pytest.approx(4 * slot)
    wait = read["serialized_service_seconds"]["read credit window:hbm"]
    assert wait > 0
    assert read["parallel_service_seconds"] + wait == pytest.approx(round_trip + 2 * slot)


def test_stream_overlaps_descriptor_service_with_asserted_credit_reuse():
    from noblewoods.clock_domains import DESCRIPTOR, bridge_component

    hw = _hbm_with_read_credits({"mode": "independent"}, slots=1)
    bridges = hw.meta["_clock_bridges"]
    pair = ("compute:mxu", "link:logic_controller_to_bank", DESCRIPTOR)
    bridge = bridges[pair]
    lanes = tuple(max(1, bridge.lane_count(reverse) // 2) for reverse in (False, True))
    reduced = dataclasses.replace(bridge, lanes=lanes, parallel_words=max(lanes))
    changed = dataclasses.replace(hw, meta={**hw.meta, "_clock_bridges": {**bridges, pair: reduced}})

    original = _row(mt.hardware_table(hw), "hbm")["bandwidth"]["read"]
    bandwidth = _row(mt.hardware_table(changed), "hbm")["bandwidth"]
    read = bandwidth["read"]
    size = bandwidth["probe_bytes"]
    descriptor = bridge_component(pair)
    descriptor_path = "posted descriptor path:hbm"
    delivery_path = "read delivery path:hbm"
    credit_resource = "read credit window:hbm"
    parallel = read["parallel_service_seconds"]
    assert parallel > original["parallel_service_seconds"]
    rates = read["service_bytes_per_s"]
    assert parallel == pytest.approx(size / rates[delivery_path])
    assert rates[delivery_path] < rates[descriptor_path] <= rates[descriptor]
    serial = read["serialized_service_seconds"]
    original_serial = original["serialized_service_seconds"]
    assert serial[descriptor] == pytest.approx(original_serial[descriptor])
    assert rates[credit_resource] == pytest.approx(original["service_bytes_per_s"][credit_resource])
    assert serial[credit_resource] == pytest.approx(
        original_serial[credit_resource] - (parallel - original["parallel_service_seconds"]))
    assert read["bytes_per_s"] == pytest.approx(original["bytes_per_s"])


def test_stream_credit_reuse_preserves_descriptor_spacing_in_a_partial_group():
    from noblewoods.clock_domains import DESCRIPTOR, bridge_component
    from noblewoods.memory_completion import path_timing
    from noblewoods.range_credits import read_credits

    hw = _hbm_with_read_credits({"mode": "independent"}, slots=2)
    bridges = hw.meta["_clock_bridges"]
    pair = ("compute:mxu", "link:logic_controller_to_bank", DESCRIPTOR)
    bridge = dataclasses.replace(bridges[pair], source_ghz=0.1, lanes=(1, 1), parallel_words=1)
    hw = dataclasses.replace(hw, meta={**hw.meta, "_clock_bridges": {**bridges, pair: bridge}})
    window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
    size = 4 * window["transaction_bytes"]
    read = _row(mt.hardware_table(hw, probe_bytes=size), "hbm")["bandwidth"]["read"]

    credit = read_credits(hw, "hbm", size)
    round_trip = path_timing(credit.single_read)[1]
    spacing = (size / read["service_bytes_per_s"][bridge_component(pair)]) / (credit.transactions - 1)
    # The fourth response follows the second by one credit round trip.
    expected = round_trip + spacing
    assert round_trip > 2 * spacing
    assert read["binding"] == "read credit window:hbm"
    assert size / read["service_bytes_per_s"]["read credit window:hbm"] == pytest.approx(expected)


def test_read_credit_span_preserves_descriptor_batches():
    spaced = mt._read_delivery_span(4, 0, ((1, 4, 1e-9),), (), slots=2, round_trip=12e-9)
    paired = mt._read_delivery_span(4, 0, ((2, 4, 3e-9),), (), slots=2, round_trip=12e-9)
    assert spaced == pytest.approx((13e-9, 13e-9))
    assert paired == pytest.approx((12e-9, 12e-9))


def test_read_credit_span_composes_successive_descriptor_fifos():
    descriptors = ((2, 4, 10e-9), (1, 4, 4e-9))
    spans = mt._read_delivery_span(4, 0, descriptors, (), slots=3, round_trip=13e-9)
    assert spans == pytest.approx((14e-9, 14e-9))


@pytest.mark.parametrize("return_lanes", [1, 2])
def test_downstream_link_can_drain_before_a_credit_limited_response_arrives(return_lanes):
    downstream = ((1, 2, 4e-9), (return_lanes, 2, 10e-9), (1, 2, 1e-9))
    _, available = mt._read_delivery_span(2, 0, (), downstream)
    _, limited = mt._read_delivery_span(2, 0, (), downstream, slots=1, round_trip=15e-9)
    assert available == pytest.approx(20e-9)
    assert limited == pytest.approx(25e-9)


@pytest.mark.parametrize("fixture", ["hbm", "hbm_shared"], ids=["fifo", "shared"])
def test_stream_write_service_is_bounded_by_array_result_egress(request, fixture):
    hw, table = request.getfixturevalue(fixture)
    array = hw.unit("mxu")
    # The BF16 and dual INT8 datapaths both retire 32 bits per column per clock.
    egress = array.count * array.shape[1] * 4 * array.freq_ghz * 1e9
    for name in ("local", "sram"):
        write = _row(table, name)["bandwidth"]["write"]
        rates = write["service_bytes_per_s"]
        assert rates["compute:mxu result egress"] == pytest.approx(egress)
        assert write["binding"] == "compute:mxu result egress"
        assert write["bytes_per_s"] <= egress
        if fixture == "hbm":
            crossing = f"clock crossing compute:mxu ↔ controller:{name}"
            assert rates[crossing] > egress


def test_stream_uses_memory_service_when_result_width_is_unstated():
    from noblewoods.run import load_hw

    rated = load_hw("intel_gaudi3")
    assert next(level for level in rated.memory if level.name == "hbm").stream_efficiency == 1.0
    unknown = dataclasses.replace(rated, memory=[
        dataclasses.replace(level, stream_efficiency=None) if level.name == "hbm" else level
        for level in rated.memory])
    unmeasured = _row(mt.hardware_table(unknown), "hbm")["bandwidth"]
    assert unmeasured["installed_bytes_per_s"] == 3.7e12
    assert "stream_efficiency" in unmeasured["write"]["error"]
    from noblewoods.clock_domains import _consumer_results

    hw = load_hw("intel_gaudi3", overrides={"memory.hbm.stream_efficiency": 0.5})
    write = _row(mt.hardware_table(hw), "hbm")["bandwidth"]["write"]
    assert write["bytes_per_s"] > 0
    assert "memory:hbm" in write["service_bytes_per_s"]
    # The MME states its FP32 accumulator, so its array output egress bounds writes.
    assert write["service_bytes_per_s"]["compute:mme result egress"] == pytest.approx(
        _consumer_results(hw, "compute:mme")[0])
    # A tensor core with no stated output geometry leaves the memory service alone.
    hw = load_hw("nvidia_h100_sxm")
    assert _consumer_results(hw, "compute:tensor_core")[0] is None
    write = _row(mt.hardware_table(hw), "hbm")["bandwidth"]["write"]
    assert write["bytes_per_s"] > 0
    assert "memory:hbm" in write["service_bytes_per_s"]
    assert all(not key.endswith(" result egress") for key in write["service_bytes_per_s"])


def test_stream_reports_the_descriptor_path_even_when_all_reads_fit_the_window():
    from noblewoods.clock_domains import DESCRIPTOR

    hw = _hbm_with_read_credits({"mode": "independent"}, slots=4)
    bridges = hw.meta["_clock_bridges"]
    host = ("compute:mxu", "link:logic_controller_to_bank", DESCRIPTOR)
    controller = ("controller:hbm", "link:logic_controller_to_bank", DESCRIPTOR)
    delivery = ("compute:mxu", "link:logic_controller_to_bank")
    window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
    outgoing = dataclasses.replace(bridges[host], source_ghz=0.01, lanes=(2, 2), parallel_words=2)
    incoming = dataclasses.replace(bridges[controller], source_ghz=0.025, lanes=(1, 1), parallel_words=1)
    returning = dataclasses.replace(bridges[delivery], source_ghz=0.05, lanes=(1, 1), parallel_words=1,
                                    word_bytes=window["transaction_bytes"])
    hw = dataclasses.replace(hw, meta={**hw.meta, "_clock_bridges": {
        **bridges, host: outgoing, controller: incoming, delivery: returning}})
    size = 4 * window["transaction_bytes"]
    read = _row(mt.hardware_table(hw, probe_bytes=size), "hbm")["bandwidth"]["read"]
    # The two descriptor banks release at 0, the controller period, the
    # host period, and the sum of those periods. The one-lane return FIFO
    # consumes one more period after the last release.
    assert outgoing.seconds() > 2 * incoming.seconds()
    assert returning.seconds() < incoming.seconds()
    descriptor_span = outgoing.seconds() + incoming.seconds()
    delivery_span = descriptor_span + returning.seconds()
    assert read["binding"] == "read delivery path:hbm"
    assert read["parallel_service_seconds"] == pytest.approx(delivery_span, rel=1e-9)
    assert read["service_bytes_per_s"]["posted descriptor path:hbm"] == pytest.approx(size / descriptor_span)
    assert read["service_bytes_per_s"]["read delivery path:hbm"] == pytest.approx(size / delivery_span)
    assert "read credit window:hbm" not in read["serialized_service_seconds"]


def test_stream_carries_credit_stalls_through_the_return_fifo():
    from noblewoods.clock_domains import bridge_component
    from noblewoods.memory_completion import path_timing
    from noblewoods.range_credits import read_credits

    hw = _hbm_with_read_credits({"mode": "independent"}, slots=1)
    bridges = hw.meta["_clock_bridges"]
    pair = ("compute:mxu", "link:logic_controller_to_bank")
    slow = dataclasses.replace(bridges[pair], source_ghz=0.5, lanes=(1, 1), parallel_words=1)
    hw = dataclasses.replace(hw, meta={**hw.meta, "_clock_bridges": {**bridges, pair: slow}})
    window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
    size = 2 * window["transaction_bytes"]
    read = _row(mt.hardware_table(hw, probe_bytes=size), "hbm")["bandwidth"]["read"]
    credit = read_credits(hw, "hbm", size)
    round_trip = path_timing(credit.single_read)[1]
    fifo_slot = size / read["service_bytes_per_s"][bridge_component(pair)] / credit.transactions

    assert round_trip > fifo_slot
    wait = read["serialized_service_seconds"]["read credit window:hbm"]
    assert wait > 0
    assert read["parallel_service_seconds"] + wait >= round_trip + fifo_slot


def test_stream_charges_an_intermediate_credit_stall_with_the_same_final_controller_release():
    from noblewoods.clock_domains import DESCRIPTOR
    from noblewoods.memory_completion import path_timing
    from noblewoods.range_credits import read_credits

    hw = _hbm_with_read_credits({"mode": "independent"}, slots=2)
    bridges = hw.meta["_clock_bridges"]
    host = ("compute:mxu", "link:logic_controller_to_bank", DESCRIPTOR)
    controller = ("controller:hbm", "link:logic_controller_to_bank", DESCRIPTOR)
    delivery = ("compute:mxu", "link:logic_controller_to_bank")
    window = hw.meta["fabric"]["memory"]["hbm"]["read_window"]
    burst = window["transaction_bytes"]
    size = 4 * burst
    credit = read_credits(hw, "hbm", size)
    unit = path_timing(credit.single_read)[1] / 11

    def at_period(pair, period, lanes, **fields):
        bridge = bridges[pair]
        return dataclasses.replace(bridge, source_ghz=1e-9 / (period * bridge.saturation_fraction),
                                   lanes=(lanes, lanes), parallel_words=lanes, **fields)

    hw = dataclasses.replace(hw, meta={**hw.meta, "_clock_bridges": {
        **bridges, host: at_period(host, 12 * unit, 3), controller: at_period(controller, unit, 1),
        delivery: at_period(delivery, 5 * unit, 1, word_bytes=burst)}})
    read = _row(mt.hardware_table(hw, probe_bytes=size), "hbm")["bandwidth"]["read"]

    # The controller would release at 0, 1, 2, 12. Reusing its two credits
    # gives 0, 1, 11, 12; the last response still clears the controller at 12.
    # The host FIFO's four 5-period slots then end at 21 instead of 20.
    resource = "read credit window:hbm"
    assert size / read["service_bytes_per_s"][resource] == pytest.approx(12 * unit)
    assert read["parallel_service_seconds"] == pytest.approx(20 * unit)
    assert read["serialized_service_seconds"][resource] == pytest.approx(unit)


def test_hbm_energy_components_are_the_evaluator_charges(hbm_priced):
    hw, table = hbm_priced
    level = next(level for level in hw.memory if level.name == "hbm")
    read = _row(table, "hbm")["energy"]["read"]
    parts = {(item["component"], item["resource"]): item["pj_per_bit"] for item in read["components"]}
    activation_per_page = level.activation_energy_pj_per_page / (level.activation_page_bytes * 8)
    assert parts[("memory", "hbm")] == pytest.approx(level.energy_pj_per_bit + activation_per_page)
    attachment = hw.link("hbm_attachment")
    from noblewoods.evaluate import read_host_share

    host_share = read_host_share(attachment) if level.drives_link else 1
    # The attachment is priced per direction by the clocked burst coupon, not one flat link figure.
    assert attachment.energy_pj_per_bit is None
    dq = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]["dq_energy"]
    assert parts[("link", "hbm_attachment")] == pytest.approx(dq["read"]["nominal_pj_per_useful_bit"] * host_share)
    write = {(item["component"], item["resource"]): item["pj_per_bit"]
             for item in _row(table, "hbm")["energy"]["write"]["components"]}
    assert write[("link", "hbm_attachment")] == pytest.approx(dq["write"]["nominal_pj_per_useful_bit"])
    assert read["pj_per_bit"] == pytest.approx(math.fsum(parts.values()))
    assert _row(table, "hbm")["bandwidth"]["read"]["device_binding"]


def test_labelled_parts_match_the_copy_charges(hbm):
    from noblewoods.backends.builtin import Fields
    from noblewoods.evaluate import with_staging
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.serving_transport import copy_energy_parts, copy_energy_terms

    hw, _ = hbm
    level = next(level for level in hw.memory if level.name == "hbm")
    access = with_staging(hw, {"hbm": {"t": LevelTraffic(read_bytes=1 << 20, write_bytes=1 << 18)}})
    terms = list(copy_energy_terms(hw, level, list(access["hbm"].values()), Fields(), set()))
    parts = list(copy_energy_parts(hw, level, list(access["hbm"].values()), Fields(), set()))
    assert terms == [value for _, _, value in parts]
    assert [component for component, _, _ in parts][:2] == ["memory", "controller"]


def test_table_responds_to_the_tier_inputs(hbm_shared_priced):
    # Held on one clock so the halved local array rate, not a crossing, binds the read.
    hw, table = hbm_shared_priced
    levels = list(hw.memory)
    index = next(i for i, level in enumerate(levels) if level.name == "hbm")
    levels[index] = dataclasses.replace(levels[index], energy_pj_per_bit=levels[index].energy_pj_per_bit + 1.0)
    local = next(i for i, level in enumerate(levels) if level.name == "local")
    levels[local] = dataclasses.replace(levels[local], bandwidth_bytes_per_s=levels[local].bandwidth_bytes_per_s / 2,
                                        shared_ceiling_bytes_per_s=levels[local].shared_ceiling_bytes_per_s / 2)
    changed = mt.hardware_table(dataclasses.replace(hw, memory=levels))
    before, after = _row(table, "hbm")["energy"]["read"], _row(changed, "hbm")["energy"]["read"]
    assert after["pj_per_bit"] - before["pj_per_bit"] == pytest.approx(1.0)
    assert (_row(changed, "local")["bandwidth"]["read"]["bytes_per_s"]
            == pytest.approx(_row(table, "local")["bandwidth"]["read"]["bytes_per_s"] / 2))


def test_stationary_registers_come_from_the_systolic_unit(hbm):
    hw, table = hbm
    unit = hw.unit("mxu")
    rows = [row for row in table["tiers"] if row["class"] == "registers"]
    assert {row["tier"] for row in rows} == {f"mxu stationary registers ({fmt})" for fmt in unit.stationary_write_energy_pj}
    # A shift chain clocks every one of the R x C registers on each of the R row shifts of a tile
    # load, so each stored value costs R register writes; a row-addressed broadcast writes it once.
    writes_per_value = 1 if unit.weight_load_mode == "broadcast" else unit.shape[0]
    for row in rows:
        fmt = row["tier"].split("(")[1].rstrip(")")
        lanes = unit.shape[0] * unit.shape[1] * unit.macs_per_pe_per_cycle[fmt]
        assert row["capacity_bytes"] == pytest.approx(unit.count * lanes * FORMAT_BITS[fmt] / 8)
        assert row["energy"]["write"]["pj_per_bit"] == pytest.approx(
            unit.stationary_write_energy_pj[fmt] * writes_per_value / FORMAT_BITS[fmt])
        assert row["energy"]["read"]["pj_per_bit"] is None
        assert row["placement"]["cells_on"] == "logic"


def test_bonded_sram_and_crossings_are_reported():
    table, = mt.config_tables(CARRIER)
    sram = _row(table, "sram")
    assert sram["class"] == "bonded SRAM"
    assert sram["placement"]["cells_on"] == "carrier"
    assert "carrier_bond" in sram["links"]
    assert any(item["resource"] == "carrier_bond" for item in sram["energy"]["read"]["components"])
    assert sram["bandwidth"]["read"]["binding"] == "link:carrier_bond"
    local = _row(table, "local")
    # The on-die local array reaches compute through its own payload FIFO.
    assert local["bandwidth"]["read"]["binding"] == "clock crossing compute:mxu ↔ controller:local"
    assert local["bandwidth"]["read"]["bytes_per_s"] < local["bandwidth"]["installed_bytes_per_s"]


def test_staging_tiers_are_labelled_and_missing_energy_stays_missing():
    table, = mt.config_tables(A100)
    assert _row(table, "l2")["class"] == "L2 / staging SRAM"
    hbm = _row(table, "hbm")
    assert hbm["staged_through"] == ["l2"]
    components = {item["component"] for item in hbm["energy"]["read"]["components"]}
    assert "staging memory" in components
    read = hbm["energy"]["read"]
    assert not read.get("missing")
    assert read["pj_per_bit"] == pytest.approx(sum(item["pj_per_bit"] for item in read["components"]))
    assert [item["pj_per_bit"] for item in read["components"]
            if item["resource"] == "hbm_attachment"] == [1.2]
    assert [item["pj_per_bit"] for item in read["components"]
            if item["resource"] == "l2"] == [0.5]

    # The underlying rate profile omits the example's DQ and staging energy estimates.
    bare, = mt.config_tables(str(REPO / "validation/gpu/design/a100_pcie_80gb.yaml"))
    hbm = _row(bare, "hbm")
    assert hbm["energy"]["read"]["pj_per_bit"] is None
    assert "memory.hbm.energy_pj_per_bit" not in hbm["energy"]["read"]["missing"]
    assert "memory.hbm.dram_circuit.dq" in hbm["energy"]["read"]["missing"]


def test_cache_tier_is_priced_on_its_hit_path():
    table, = mt.config_tables(CACHE)
    tagged = _row(table, "tagged")
    assert tagged["class"] == "cache"
    lookup = [item for item in tagged["energy"]["read"]["components"] if item["component"] == "tag lookup"]
    assert lookup and lookup[0]["pj_per_bit"] > 0
    assert tagged["cache"]["next_tier"]
    assert "cache" in tagged["derivation"]["energy"]


def _console_values(lines, row):
    prefix = f"  {row['tier']} "
    line = next(line for line in lines[2:] if line.startswith(prefix))
    rest = line[len(prefix):].strip()
    assert rest.startswith(row["class"])
    tokens = rest[len(row["class"]):].split()
    capacity = tokens[:2] if tokens[0] != "-" else tokens[:1]
    return " ".join(capacity), tokens[len(capacity):len(capacity) + 7]


def _close(text, value):
    if text in ("-",):
        return value is None
    number = float(text.rstrip("*"))
    return value is not None and number == pytest.approx(value, rel=5e-4)


def test_console_and_json_agree(tmp_path, capsys):
    out = tmp_path / "table.json"
    assert main(["design", HBM, "--memory-table", "--json-out", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    tables = json.loads(out.read_text())["tables"]
    assert len(tables) == 1
    for row in tables[0]["tiers"]:
        capacity, values = _console_values(printed, row)
        assert capacity == mt._bytes(row["capacity_bytes"])
        band, energy, latency = row["bandwidth"], row["energy"], row["latency"]
        expected = [band["installed_bytes_per_s"] / 1e9, (band["read"].get("bytes_per_s") or 0) / 1e9 or None,
                    (band["write"].get("bytes_per_s") or 0) / 1e9 or None, energy["read"].get("pj_per_bit"),
                    energy["write"].get("pj_per_bit"), latency.get("device_read_ns"),
                    latency.get("read", {}).get("first_beat_ns")]
        for text, value in zip(values, expected):
            assert _close(text, value), (row["tier"], text, value)


def test_memory_table_rejects_evaluation_options():
    assert main(["design", HBM, "--memory-table", "--marginal"]) == 2


def test_committed_tables_are_current():
    from noblewoods.design import _read_design

    committed = json.loads(mt.JSON_PATH.read_text())
    assert not committed["failures"]
    expected = mt.reference_configs()
    for config in mt.example_configs():
        data, _ = _read_design(REPO / config)
        if "pools" in data:
            expected.extend(f"{config} [pool {pool}]" for pool in data["pools"])
        else:
            expected.append(config)
    assert Counter(table["configuration"] for table in committed["tables"]) == Counter(expected)
    assert mt.MARKDOWN_PATH.read_bytes() == mt.format_markdown(committed["tables"]).encode("utf-8")

    by_name = {table["configuration"]: table for table in mt._with_sources(committed)}
    fresh = mt.generate(["fabric_hbm", "examples/design/direct_dram_decode.yaml"])
    assert not fresh["failures"]
    for table in mt._with_sources(fresh):
        assert _same(table, by_name[table["configuration"]]), table["configuration"]


def _same(a, b):
    if isinstance(a, float) and isinstance(b, (int, float)):
        return b == pytest.approx(a, rel=1e-9, abs=1e-12)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def test_occupancy_comes_from_the_evaluated_residency():
    from noblewoods.design import evaluate_config

    config = str(REPO / "examples/design/rate_mixed_attention.yaml")
    table, = mt.config_tables(config, occupancy=True)
    results = evaluate_config(config)["results"]
    row = _row(table, "local")
    assert row["occupancy"]["resident_bytes"] == results["residency_by_level"]["local"]
    assert row["occupancy"]["scratch_bytes"] == results["reservations_by_level"]["local"]["scratch_bytes"]
    assert table["occupancy"]["derivation"] == ["residency"]


def test_hbm_table_charges_default_array_energy_and_activation(hbm):
    read = _row(hbm[1], "hbm")["energy"]["read"]
    level = next(level for level in hbm[0].memory if level.name == "hbm")
    array, = [item for item in read["components"] if item["component"] == "memory" and item["resource"] == "hbm"]
    assert array["pj_per_bit"] == pytest.approx(
        level.energy_pj_per_bit + level.activation_energy_pj_per_page / (level.activation_page_bytes * 8))
    assert read["pj_per_bit"] > array["pj_per_bit"] > 0
    assert not read.get("missing")


def test_unstated_request_packet_on_an_untimed_route_is_reported():
    from noblewoods.run import load_hw

    # MI300X Infinity Cache reads send a request over iod_xcd; without its packet size the read rate is open.
    # The hop is priced at zero here so the zero-energy request case stays tested.
    field = "memory.infinity_cache.controller_pipeline.request_bytes"
    hw = _zero_energy_hop(load_hw("amd_mi300x"))
    level = next(level for level in hw.memory if level.name == "infinity_cache")
    controller = {key: value for key, value in level.controller_pipeline.items() if key != "request_bytes"}
    hw = dataclasses.replace(hw, memory=[dataclasses.replace(item, controller_pipeline=controller)
                                         if item.name == "infinity_cache" else item for item in hw.memory])
    tier = next(level for level in hw.memory if level.name == "infinity_cache")
    assert tuple(tier.request_path) == ("iod_xcd",) and not (tier.controller_pipeline or {}).get("request_bytes")
    table = mt.hardware_table(hw)
    row = _row(table, "infinity_cache")
    read, write = row["bandwidth"]["read"], row["bandwidth"]["write"]
    # The request hop carries an unknown request volume, so the read rate is an upper bound.
    assert read["missing"] == [field]
    assert "missing" not in write
    # The hop's stated zero bit energy prices the request at zero for any packet size.
    assert row["energy"]["read"]["pj_per_bit"] is not None
    assert field not in row["energy"]["read"].get("missing", ())
    text = "\n".join(mt.format_table(table))
    assert any(line.startswith("    read:") and f"rate lacks {field}" in line for line in text.splitlines())
    markdown = next(line for line in mt.format_markdown([table]).splitlines() if line.startswith("| infinity_cache |"))
    cells = [cell.strip() for cell in markdown.split("|")]
    assert cells[6] == mt._rate(read["bytes_per_s"]) + "\u2021"
    assert cells[7] == mt._rate(write["bytes_per_s"])
    assert json.loads(json.dumps(table)) == table

    # A request hop with bit energy leaves the read energy open as well.
    priced = dataclasses.replace(hw, links={**hw.links, "iod_xcd": dataclasses.replace(
        hw.link("iod_xcd"), energy_pj_per_bit=1.0)})
    energy = _row(mt.hardware_table(priced), "infinity_cache")["energy"]
    assert energy["read"]["pj_per_bit"] is None
    assert field in energy["read"]["missing"]
    assert {"component": "request", "resource": "iod_xcd", "pj_per_bit": None}.items() <= next(
        item for item in energy["read"]["components"] if item["component"] == "request").items()
    assert field not in energy["write"].get("missing", ())

    # A stated request packet closes the gap and prices the request hop.
    stated = load_hw("amd_mi300x", overrides={"memory.infinity_cache.controller_pipeline": {"request_bytes": 64,
                                                                                          "source": "test"}})
    assert "missing" not in _row(mt.hardware_table(stated), "infinity_cache")["bandwidth"]["read"]


def test_framed_host_hop_states_its_read_request():
    from noblewoods.run import load_hw

    # Without host_request_bytes the p150 NoC read request is still one 64-byte header packet.
    hw = load_hw("tenstorrent_blackhole_p150")
    stated = _row(mt.hardware_table(hw), "gddr6")
    framed = _row(mt.hardware_table(_without_host_packet(hw, "gddr6")), "gddr6")
    assert framed["energy"]["read"] == stated["energy"]["read"]
    assert framed["bandwidth"]["read"] == stated["bandwidth"]["read"]
    assert "missing" not in framed["bandwidth"]["read"]


def test_engineering_estimates_of_zero_mark_the_energy():
    from noblewoods.run import load_hw

    # Links whose zero bit energy is an engineering estimate stay listed, so the cell carries the mark.
    # The MI300X XCD-IOD hop is priced in the preset; a zero-energy copy keeps the zero case tested.
    cases = (("amd_mi300x", "hbm3", {"iod_xcd"}),
             ("nvidia_a100_sxm4_80gb", "l2", {"l2_crossbar"}))
    for preset, tier, zero in cases:
        hw = load_hw(preset)
        table = mt.hardware_table(_zero_energy_hop(hw) if preset == "amd_mi300x" else hw)
        energy = _row(table, tier)["energy"]["read"]
        estimated_zero = {item["resource"] for item in energy["components"] if item["pj_per_bit"] == 0}
        assert estimated_zero == zero
        assert all(item["evidence"] == "engineering estimate" for item in energy["components"]
                   if item["pj_per_bit"] == 0)
        assert energy["estimated"] is True
        assert f"| {mt._num(energy['pj_per_bit'])}{mt.ESTIMATE_MARK} |" in mt.format_markdown([table])
    # The A100 L2 hit is charged only its own coefficient: the estimated zero adds nothing.
    l2 = _row(mt.hardware_table(load_hw("nvidia_a100_sxm4_80gb")), "l2")["energy"]["read"]
    assert l2["pj_per_bit"] == pytest.approx(4.71)


def test_engine_fabric_and_crossbar_wire_estimates_are_priced_and_labelled():
    from noblewoods.run import load_hw

    # The Gaudi 3 engine fabric and the B200 SM-to-L2 crossbar state an estimated rate and an estimated wire energy,
    # priced and labelled in the table.
    for preset, link in (("intel_gaudi3", "engine_fabric"), ("nvidia_b200", "l2_crossbar")):
        row = _row(mt.hardware_table(load_hw(preset)), "hbm")
        for direction in ("read", "write"):
            assert f"links.{link}.bandwidth" not in row["bandwidth"][direction].get("missing", ())
            energy = row["energy"][direction]
            part = next(item for item in energy["components"]
                        if item["component"] == "link" and item["resource"] == link)
            assert energy["pj_per_bit"] > 0
            assert f"links.{link}.energy_pj_per_bit" not in energy.get("missing", ())
            assert part["pj_per_bit"] == pytest.approx(0.756)
            assert part["evidence"] == "engineering estimate"


def test_a100_hbm_fill_states_the_l2_coefficient_as_an_upper_bound():
    from noblewoods.run import load_hw

    table = mt.hardware_table(load_hw("nvidia_a100_sxm4_80gb"))
    evidence = _row(table, "l2")["provenance"]["energy_pj_per_bit"]
    assert "upper bound for the L2 fill" in evidence["scope"]
    assert any(item.startswith("Upper bound for an HBM-to-L2 fill") for item in evidence["inputs"])
    text = "\n".join(mt.format_table(table))
    assert "Upper bound for an HBM-to-L2 fill" in text


def test_untimed_request_without_a_granule_is_open_not_zero():
    from noblewoods.run import load_hw

    from test_envelope_energy_basis import _hw, _read_stream

    # The H100 HBM3 read sends one 8-byte request per 32-byte sector over the SM-to-L2 crossbar.
    hw = _hw("nvidia_h100_sxm")
    read = _row(mt.hardware_table(hw), "hbm")["energy"]["read"]
    request = next(item for item in read["components"]
                   if item["component"] == "request" and item["resource"] == "l2_crossbar")
    assert request["pj_per_bit"] == pytest.approx(hw.link("l2_crossbar").energy_pj_per_bit * 8 / 32, rel=1e-9)
    # Without the granule the request count is unknown: the request energy and the read rate stay open.
    field = "memory.hbm.access_granularity_bytes"
    bare = dataclasses.replace(hw, memory=[dataclasses.replace(level, access_granularity_bytes=None)
                                           if level.name == "hbm" else level for level in hw.memory])
    row = _row(mt.hardware_table(bare), "hbm")
    assert row["energy"]["read"]["pj_per_bit"] is None
    assert field in row["energy"]["read"]["missing"]
    assert field in row["bandwidth"]["read"]["missing"]
    # The evaluator reports the same gap in memory completion and in every energy and power metric, die power
    # included, since the open request energy lands on the on-die crossbar.
    report = _read_stream(bare).to_dict()
    assert field in report["memory_completion"]["missing"]
    assert report["memory_completion"]["status"] == "incomplete"
    for metric in ("dynamic_energy", "step_energy", "board_power", "die_power", "power_density"):
        assert field in report["metric_coverage"][metric], metric
    assert field not in _read_stream(hw).to_dict()["metric_coverage"]["dynamic_energy"]


def test_column_host_request_without_a_granule_is_open_not_zero():
    from noblewoods.dram_timing import column_host_request_bytes, request_packet_gaps
    from noblewoods.run import load_hw

    # The B200 HBM3E tier sends an 8-byte host read request over the unframed SM-to-L2 crossbar per 32-byte read.
    hw = load_hw("nvidia_b200")
    tier = next(level for level in hw.memory if level.name == "hbm")
    crossbar = hw.link("l2_crossbar")
    assert column_host_request_bytes(tier, 1 << 20, (), crossbar) == pytest.approx(8 * (1 << 20) / 32)
    field = "memory.hbm.access_granularity_bytes"
    assert field not in request_packet_gaps(tier, 1 << 20, 0, hw.links)
    bare = dataclasses.replace(tier, access_granularity_bytes=None)
    assert request_packet_gaps(bare, 1 << 20, 0, hw.links)[field] == ("l2_crossbar",)
    # A framed host hop still counts one stated request per response packet without the granule.
    framed = dataclasses.replace(crossbar, packet_header_bytes=64, max_packet_payload_bytes=16384)
    assert column_host_request_bytes(bare, 1 << 20, (), framed) == pytest.approx(8 * (1 << 20) / 16384)
    assert field not in request_packet_gaps(bare, 1 << 20, 0, {**hw.links, "l2_crossbar": framed})

import json
import math
from collections import Counter
from types import SimpleNamespace

import pytest

from noblewoods.cli import main
from noblewoods.ethernet import latency_ns
from noblewoods.evaluate import _board_static_power, resolved_interconnect
from noblewoods.fabric_collectives import ring_round
from noblewoods.hardware_coverage import network_standby_gaps
from noblewoods.kr4_pipeline import ENDPOINT_NS, UI_NS, tagged_slot
from noblewoods.link_characterization import apply_endpoint_characterization
from noblewoods.marginal_cache import pricing_cache
from noblewoods.marginal_kernels import _same_packets
from noblewoods.marginal_resources import hardware_resources
from noblewoods.marginal_trace import Trace
from noblewoods.mappers.base import LevelTraffic
from noblewoods.run import load_hw
from noblewoods.wafer import WaferTraffic, _routed_edges, _tree_depths


def test_neighbor_routes_count_each_multicast_edge_once():
    nodes = ((0, 0), (0, 1), (1, 0), (1, 1))
    trees = [_tree_depths(source, nodes, nodes) for source in nodes]
    assert all(len(tree) == 3 and hops == 2 for tree, hops in trees)
    assert all(abs(src[0] - dst[0]) + abs(src[1] - dst[1]) == 1
               for tree, _ in trees for (src, dst), _ in tree)


def test_public_wafer_inspection_checks_geometry_and_installed_duplex(tmp_path):
    config = tmp_path / "wafer.yaml"
    config.write_text("hardware: fabric_wafer_sram\n")
    output = tmp_path / "inspect.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    report = json.loads(output.read_text())
    stitch = report["fabric"]["wafer_stitch"]
    assert stitch["usable_wafer_diameter_mm"] == 294
    assert stitch["regions"] == 60
    assert stitch["directed_links"] == 208
    assert stitch["active_area_mm2"] == 60 * stitch["region_side_mm"] ** 2
    assert report["fabric"]["dies"][0]["area_mm2"] == stitch["active_area_mm2"]
    assert report["fabric"]["logic"]["array_count"] == 60 * 31
    assert [tier["capacity_bytes"] for tier in report["memory"]] == [30 * 2**20, 60 * 48 * 2**20]
    assert report["links"]["wafer_stitch"]["shared_directions"] is False
    assert stitch["shared_directions"] is False
    half = stitch["region_side_mm"] / 2
    radius = stitch["usable_wafer_diameter_mm"] / 2
    for reticle in stitch["reticles"]:
        assert math.hypot(abs(reticle["center_x_mm"]) + half, abs(reticle["center_y_mm"]) + half) <= radius
    cost = next(line for line in report["cost_proxy"]["lines"] if line["kind"] == "wafer_scale_logic")
    assert cost["count"] == 4
    assert cost["details"]["active_reticles_per_wafer"] == stitch["regions"]
    assert cost["details"]["active_area_mm2_per_wafer"] == stitch["active_area_mm2"]

    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    nodes = tuple(router.nodes)
    assert nodes[0] == (0, 1) and (0, 0) not in nodes
    assert _routed_edges((0, 1), (1, 0), nodes) == (((0, 1), (1, 1)), ((1, 1), (1, 0)))
    assert router.link.shared_directions == report["links"]["wafer_stitch"]["shared_directions"]
    flit = stitch["capacity_bytes_per_s_per_direction"] * router.period_s
    left, right = nodes[:2]
    forward, reverse = (left, (right,), flit), (right, (left,), flit)
    single = router._schedule((forward,))
    opposing = router._schedule((forward, reverse))
    assert opposing.seconds == single.seconds
    assert set(opposing.edge_usage) == {(left, right), (right, left)}
    assert router.energy(opposing) == 2 * router.energy(single)


@pytest.mark.parametrize("preset", ["fabric_wafer_sram", "fabric_hbm"])
def test_kr4_reports_installed_supply_and_scoped_endpoint_inputs(tmp_path, capsys, preset):
    config = tmp_path / "wafer.yaml"
    config.write_text(f"hardware: {preset}\n")
    output = tmp_path / "inspect.json"
    assert main(["design", str(config), "--inspect", "--json-out", str(output)]) == 0
    circuit = json.loads(output.read_text())["fabric"]["link_circuits"]["fabric_between"]
    assert circuit["ethernet"] == "40GBASE-KR4"
    assert circuit["requirements"]["modulation"] == "NRZ"
    assert circuit["requirements"]["fec"] == "disabled"
    assert circuit["raw_signaling_bytes_per_s"] == 41.25e9 / 8
    assert circuit["mac_bytes_per_s"] == 5e9
    service = 5e9 * 1500 / 1538
    assert circuit["full_frame_payload_bytes_per_s"] == pytest.approx(service)
    assert circuit["characterized_inputs"]["endpoint_bytes_per_s"]["value"] == 64e9
    assert circuit["channel_status"] == "physical compliance unevaluated"
    flight = circuit["modeled_channel_flight_ns"]
    assert circuit["endpoint_budget_ns"] == pytest.approx(844.8 - flight)
    assert circuit["fixed_latency_budget_ns"] == pytest.approx(844.8)
    assert latency_ns(circuit["ethernet"], 51.2) == pytest.approx(844.8)
    with pytest.raises(ValueError, match="backplane flight"):
        latency_ns(circuit["ethernet"], 51.3)

    console = capsys.readouterr().out
    assert "4 lanes at 10.3125 GBd NRZ | FEC disabled | physical compliance unevaluated" in console
    assert "41.25 Gb/s signaling, 40 Gb/s MAC, 4.876 GB/s full-frame payload" in console
    assert "Hypothetical registered endpoint design plus modeled channel flight." in console
    estimate = circuit["complete_link_estimate"]
    assert estimate["classification"] == "engineering estimate"
    for field in ("leakage_w_per_lane", "energy_pj_per_bit"):
        assert field not in circuit["unresolved_reasons"]
        assert estimate["applied"][field] > 0
    for field in ("actual_endpoint_latency_ns",):
        assert field in circuit["unresolved_reasons"]
        assert f"Unresolved {field}" in console
    idle = 0.020208285371359117
    for field, value in (("activity", 1.0), ("energy_pj_per_bit", 0.36), ("client_tail_latency_ns", 3.2),
                         ("actual_endpoint_latency_ns", ENDPOINT_NS), ("leakage_w_per_lane", idle)):
        item = circuit["characterized_inputs"][field]
        assert item["value"] == value
        assert item["source"] and item["scope"]
        reading = {
            "actual_endpoint_latency_ns": "Modeled endpoint delay 38.4 ns",
            "leakage_w_per_lane": "Directly terminated analog idle 20.208285 mW per paired lane",
        }.get(field, f"{field} {value:g}")
        assert f"{reading} | {item['scope']} | {item['source']}" in console
    assert circuit["characterized_inputs"]["actual_endpoint_latency_ns"]["basis"] == "registered_design"
    assert circuit["characterized_inputs"]["leakage_w_per_lane"]["basis"] == "paired_analog_idle"
    assert circuit["known_analog_idle_w_per_lane"] == idle
    assert circuit["characterized_inputs"]["client_tail_latency_ns"]["basis"] == "xlgmii_transfer_budget"
    assert "mac_client_framing_and_tail_completion" in circuit["unresolved_reasons"]
    assert "Unresolved mac_client_framing_and_tail_completion" in console

    hw = load_hw(preset)
    installed = hw.links["fabric_between"]
    assert installed.bandwidth_bytes_per_s == pytest.approx(service)
    assert installed.endpoint_bytes_per_s == 64e9
    # The registered pipeline omits receive clock recovery, elastic buffering and deskew, so three 6.4 ns block
    # periods are charged as a labeled estimate and the physical delay stays bounded by the IEEE allocation.
    assert installed.latency_ns == pytest.approx(38.4 + 19.2 + flight + 2 + 3.2)
    timing = circuit["timing_estimates"]
    assert timing["actual_endpoint_latency_ns"]["charged_ns"] == pytest.approx(38.4 + 19.2)
    assert timing["actual_endpoint_latency_ns"]["physical_range_ns"] == pytest.approx(
        [38.4, circuit["endpoint_budget_ns"]])
    assert timing["mac_client_framing_and_tail_completion"]["charged_ns"] == 3.2
    assert timing["mac_client_dma_and_intake"]["charged_ns"] == 2
    assert not installed.timing_unknown
    assert "registered_endpoint.receive_alignment_ns = 19.2 ns" in console
    assert installed.leakage_w_per_lane == estimate["applied"]["leakage_w_per_lane"] > idle
    assert "links.fabric_between.leakage_w_per_lane" not in network_standby_gaps(hw)
    excludes = []
    _, terms, total, *_ = _board_static_power(hw, None, True, excludes)
    assert terms["static:interconnect"] == pytest.approx(installed.leakage_w_per_lane * 4 * 2)
    assert "remaining PHY standby of the interconnect link fabric_between" not in excludes
    info = {"ring_scope": "direct", "group_size": 4, "package_stripes": 1}
    payload = 128 * 1500
    baseline = ring_round(hw, resolved_interconnect(hw), payload, info)
    assert baseline.serialization_s == pytest.approx(128 * 1538 / 5e9)
    assert baseline.path.energy_j > 0 and baseline.energy_known
    adjusted = load_hw(preset, {
        "system.between.endpoint_characterization.actual_endpoint_latency_ns.value": 44.8,
        "system.between.endpoint_characterization.leakage_w_per_lane.value": 2 * idle,
        "system.between.endpoint_characterization.energy_pj_per_bit.value": 0.72,
    })
    adjusted_round = ring_round(adjusted, resolved_interconnect(adjusted), payload, info)
    assert adjusted_round.path.seconds - baseline.path.seconds == pytest.approx(6.4e-9, rel=1e-12, abs=0)
    assert adjusted_round.serialization_s == baseline.serialization_s
    assert adjusted_round.path.energy_j == pytest.approx(baseline.path.energy_j, abs=0)
    _, _, adjusted_total, *_ = _board_static_power(adjusted, None, True, [])
    assert adjusted_total - total == pytest.approx(idle * 4 * 2)
    intake = next(resource for resource in hardware_resources(None, hw)
                  if resource.knob == "links.fabric_between.endpoint_bytes_per_s")
    assert intake.value == pytest.approx(installed.endpoint_bytes_per_s / 1e9)
    for factor in (0.999999, 1.000001):
        near = intake.apply(factor)
        assert near.links["fabric_between"].endpoint_bytes_per_s == pytest.approx(64e9 * factor)
        assert ring_round(near, resolved_interconnect(near), payload, info).path.seconds == baseline.path.seconds
    constrained = intake.apply(service * 0.25 / installed.endpoint_bytes_per_s)
    replay = ring_round(constrained, resolved_interconnect(constrained), payload, info)
    assert replay.serialization_s == pytest.approx(payload / (service * 0.25))
    assert replay.path.seconds > baseline.path.seconds
    assert constrained.links["fabric_between"].lane_rate_gbps == installed.lane_rate_gbps


@pytest.mark.parametrize(("field", "basis", "mode", "host", "message"), [
    ("actual_endpoint_latency_ns", None, "40GBASE-KR4", "freepdk45", "unsupported characterization basis"),
    ("leakage_w_per_lane", None, "40GBASE-KR4", "freepdk45", "unsupported characterization basis"),
    ("energy_pj_per_bit", None, "40GBASE-KR4", "freepdk45", "unsupported characterization basis"),
    ("actual_endpoint_latency_ns", "paired_analog_idle", "40GBASE-KR4", "freepdk45",
     "unsupported characterization basis"),
    ("actual_endpoint_latency_ns", "registered_design", "400GBASE-CR4", "freepdk45",
     "unsupported characterization basis"),
    ("leakage_w_per_lane", "paired_analog_idle", "40GBASE-KR4", None, "requires a FreePDK45 host"),
])
def test_kr4_rejects_untyped_or_out_of_scope_characterization(field, basis, mode, host, message):
    item = {"value": 1, "source": "Test source", "scope": "Test scope"}
    if basis is not None:
        item["basis"] = basis
    declaration = {"endpoint_characterization": {field: item}}
    with pytest.raises(ValueError, match=message):
        apply_endpoint_characterization({"ethernet": mode}, declaration, "system.between", host_node=host)


def test_kr4_tagged_pipeline_across_a_shared_marker():
    before, after = tagged_slot(16382), tagged_slot(16383)
    assert before["tags_by_lane"] == (65528, 65529, 65530, 65531)
    assert after["tags_by_lane"] == (65532, 65533, 65534, 65535)
    assert after["accept_ui"] - before["accept_ui"] == 132
    for slot in (before, after):
        accept = slot["accept_ui"]
        assert slot["tx_ui"] == {"mac_crc": accept + 66, "pcs_scramble_and_stripe": accept + 132,
                                 "pma_load": accept + 198}
        assert slot["gearbox_ui"] == tuple(accept + 198 + offset for offset in (0, 11, 22, 33, 44, 55))
        end = accept + 264
        assert slot["wire_end_ui"] == end
        assert end - slot["last_decision_ui"] == 1 / 8
        assert slot["rx_ui"] == {"aligned_deskew": end + 66, "pcs_descramble_and_decode": end + 132,
                                 "mac_fcs_release": end + 198}
        assert slot["clause74_fec_ui"] == 0
        assert float((slot["rx_ui"]["mac_fcs_release"] - accept - 66) * UI_NS) == ENDPOINT_NS


def test_physical_stitch_path_sensitivity_and_energy_reconciliation():
    def point(length):
        h = load_hw("fabric_wafer_sram", {"system.wafer_stitch.length_mm": length},
                    patch={"clock_domains": {"mode": "shared"}})
        route = WaferTraffic(h)
        payload = 8192
        transfer = route.multicast(payload)
        energy = route.energy(transfer)
        route.record(transfer, 1)
        paths = route.path_costs()
        assert len(paths) == h.meta["fabric"]["wafer_stitch"]["directed_links"]
        assert math.isclose(sum(p["energy_j"] for p in paths.values()), energy)
        assert sum(p["wire_bytes"] for p in paths.values()) == pytest.approx(payload * (len(route.nodes) - 1))
        assert route.idle_w > 0
        assert h.meta["fabric"]["wafer_stitch"]["max_region_used_area_mm2"] < (
            h.package.area_mm2 / h.meta["fabric"]["wafer_stitch"]["regions"])
        return transfer.seconds, energy, paths

    long_time, long_energy, long_paths = point(20)
    short_time, short_energy, short_paths = point(10)
    # Both lengths meet the same register edge. Wire energy still responds.
    assert short_time == long_time and short_energy < long_energy
    assert {k: v["wire_bytes"] for k, v in short_paths.items()} == {
        k: v["wire_bytes"] for k, v in long_paths.items()
    }
    assert all(v["seconds"] == long_paths[k]["seconds"] and v["energy_j"] < long_paths[k]["energy_j"]
               for k, v in short_paths.items())


def test_joined_wafer_pipelines_registered_flits_per_wave():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    flit_payload = len(router.nodes) * router.bandwidth * router.period_s
    short, long = 0.75 * flit_payload, 1.25 * flit_payload
    panels = [SimpleNamespace(resident_reads={"A": size}, repetitions=repeats)
              for size, repeats in ((short, 3), (long, 1))]
    bursts = list(router.mapped_inputs(panels, 1, {"A"}, ()))
    assert len(bursts) == 2
    for transfer in bursts:
        router.record(transfer, 1)
    paths = router.path_costs()
    origin = router.nodes[0]
    edges = Counter(edge for owner in router.nodes for edge in _routed_edges(owner, origin, tuple(router.nodes)))
    for (src, dst), traversals in edges.items():
        path = paths[f"wafer_stitch:wafer_region_{src[0]}_{src[1]}:wafer_region_{dst[0]}_{dst[1]}"]
        expected_time = traversals * 5 * router.period_s
        assert path["seconds"] == pytest.approx(expected_time)
    elapsed = sum(transfer.seconds for transfer in bursts)
    assert elapsed >= max(path["seconds"] for path in paths.values())
    assert elapsed < sum(edges.values()) * 4 * router.latency_s


def test_shared_router_uses_independent_directions_and_reuses_delayed_slots():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    flit = router.bandwidth * router.period_s
    packets = (((1, 0), ((1, 2),), flit),
               ((2, 1), ((1, 1),), flit),
               ((1, 1), ((1, 2),), flit))
    waits = []
    transfer = router._schedule_links(packets, lambda *conflict: waits.append(conflict))
    assert not waits
    assert transfer.seconds == pytest.approx(2 * router.latency_s)
    assert transfer.serialization_s == 0.0
    assert transfer.edge_usage[((1, 1), (1, 2))] == pytest.approx((2 * flit, 2 * router.period_s))


def test_shared_direction_waits_for_link_service_without_repaying_hops():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    payload = 2 * router.bandwidth * router.period_s
    packet = ((1, 0), ((1, 2),), payload)
    waits = []
    transfer = router._schedule_links((packet, packet), lambda *conflict: waits.append(conflict))
    assert len(waits) == 1
    sender, predecessor, edge, requested, ready = waits[0]
    assert (sender, predecessor, edge, requested) == (1, 0, ((1, 0), (1, 1)), 0)
    assert ready == pytest.approx(2 * router.period_s)
    assert transfer.seconds == pytest.approx(2 * router.latency_s + 3 * router.period_s)
    assert transfer.serialization_s == pytest.approx(3 * router.period_s)


def test_stitch_schedule_reused_across_evaluators_at_the_same_link_service(monkeypatch):
    hw = load_hw("fabric_wafer_sram")
    first = WaferTraffic(hw)
    second = WaferTraffic(hw, retain_packets=True)
    packets = (((1, 0), ((1, 2),), 2 * first.bandwidth * first.period_s),) * 2
    original = WaferTraffic._reserve_links
    calls = []

    def reserve(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    WaferTraffic._physical_schedule.cache_clear()
    monkeypatch.setattr(WaferTraffic, "_reserve_links", staticmethod(reserve))
    plain = first._schedule(packets)
    expected_usage = plain.edge_usage.copy()
    assert expected_usage
    plain.edge_usage.clear()
    retained = second._schedule(packets)
    assert retained.seconds == plain.seconds
    assert retained.serialization_s == plain.serialization_s
    assert retained.edge_usage == expected_usage
    assert retained.recipe == ("packets", packets, False)
    retained.edge_usage.clear()
    assert first._schedule(packets).edge_usage == expected_usage
    assert len(calls) == 1

    second.bandwidth /= 2
    repriced = retained.reprice(second)
    assert repriced.seconds > plain.seconds
    assert repriced == second._schedule(packets)
    assert len(calls) == 2


def test_fixed_stitch_packet_reservations_hold_until_a_flit_changes():
    hw = load_hw("fabric_wafer_sram")
    router = WaferTraffic(hw, retain_packets=True)
    left, right = router.nodes[:2]
    payload = 1.5 * router.bandwidth * router.period_s
    transfer = router._schedule(((left, (right,), payload),))
    plan = SimpleNamespace(hardware=hw, kernels=(SimpleNamespace(wafer_transfers=(transfer,)),))
    rate = next(r for r in hardware_resources(None, hw) if r.kind == "wafer_stitch")
    with pricing_cache() as cache:
        with Trace(1.0, -1) as trace:
            changed = WaferTraffic(rate.apply(1 / trace.variable(1.0, 1.0)))
            assert _same_packets(plan, changed, cache)
            assert trace.distance == pytest.approx(1 / 3)
        changed = WaferTraffic(rate.apply(2.0))
        assert not _same_packets(plan, changed, cache)
        assert transfer.reprice(changed).seconds < transfer.seconds


def test_collective_returns_data_after_the_gateway_gather():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    router.nodes = [(1, 0), (1, 1)]
    flit = router.bandwidth * router.period_s
    transfer = router.collective(2 * flit)
    assert transfer.seconds == pytest.approx(2 * router.latency_s)
    assert len(transfer.edge_usage) == 2
    assert all(payload == flit for payload, _ in transfer.edge_usage.values())


def test_single_record_mailbox_preserves_arrival_order_with_overlapping_hops():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    flit = router.bandwidth * router.period_s
    destination = (1, 1)
    packets = (((1, 3), (destination,), flit), ((2, 1), (destination,), flit))
    waits = []
    free = router._schedule(packets)
    ordered = router._schedule_links(packets, lambda *wait: waits.append(wait), ordered_ejection=True)
    assert free.seconds == pytest.approx(2 * router.latency_s)
    assert ordered.seconds == pytest.approx(free.seconds + router.period_s)
    assert ordered.serialization_s == pytest.approx(router.period_s)
    assert len(waits) == 1
    packet, predecessor, edge, requested, launch = waits[0]
    assert (packet, predecessor, edge, requested) == (1, 0, None, 0)
    assert launch == pytest.approx(router.latency_s + router.period_s)
    assert free.edge_usage == ordered.edge_usage


def test_wafer_path_costs_include_only_the_selected_bank_wave():
    traffic = WaferTraffic(load_hw("fabric_wafer_sram"))
    selected, = traffic.mapped_inputs([SimpleNamespace(resident_reads={"A": 32}, repetitions=2)], 8, {"A"}, ())
    alternative, = traffic.mapped_inputs([SimpleNamespace(resident_reads={"A": 64}, repetitions=4)], 8, {"A"}, ())
    selected_energy, alternative_energy = map(traffic.energy, (selected, alternative))
    traffic.record(selected, 1)

    paths = traffic.path_costs()
    assert alternative_energy > selected_energy > 0
    assert sum(row["energy_j"] for row in paths.values()) == pytest.approx(selected_energy)


def test_shared_inputs_send_one_stream_to_the_actual_consumer_tree():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    request = 16384
    panels = [SimpleNamespace(resident_reads={"A": request}, repetitions=3)]
    shared, = router.mapped_inputs(panels, 8, {"A"}, ("A",))
    private, = router.mapped_inputs(panels, 8, {"A"}, ())
    receivers = router.nodes[:3]
    expected = Counter(edge for owner in router.nodes
                       for edge in {step for node in receivers for step in _routed_edges(owner, node, tuple(router.nodes))})
    assert {edge: size for edge, (size, _) in shared.edge_usage.items()} == pytest.approx({
        edge: request * transmissions / len(router.nodes) for edge, transmissions in expected.items()
    })
    assert router.energy(shared) < router.energy(private)
    for transfer in (shared, private):
        assert transfer.seconds >= max(seconds for _, seconds in transfer.edge_usage.values())


def test_mailbox_reads_each_vocabulary_scan_in_shard_order():
    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    count = len(router.nodes) + 2
    worker = SimpleNamespace(repetitions=count, operand_traffic_by_level={
        "sram": {"ShardMax": LevelTraffic(write_bytes=8), "Z": LevelTraffic(write_bytes=32)},
    })
    coordinator = SimpleNamespace(operand_traffic_by_level={
        "sram": {"ShardMax": LevelTraffic(read_bytes=count * 8), "Z": LevelTraffic(read_bytes=count * 64)},
    })
    plan = SimpleNamespace(mailbox_tier="sram", panel_phases=((worker,), (coordinator,)),
                           exchange_operands=("ShardMax", "Z"), exchange_scans=())
    maxima, logits = router._mailbox_streams(plan, count)
    assert (maxima[0], maxima[2]) == (("ShardMax",), 1)
    assert (logits[0], logits[2]) == (("Z",), 2)
    expected = [*router.nodes, *router.nodes[:2]]
    assert [origin for origin, _ in logits[1]] == expected


def test_wafer_requires_a_routed_integral_partition():
    with pytest.raises(ValueError, match="explicit system.wafer_stitch"):
        load_hw("fabric_wafer_sram", {"system.wafer_stitch": None})
    with pytest.raises(ValueError, match="array count.*cannot be striped equally"):
        load_hw("fabric_wafer_sram", {"logic.array_count": 1952})


def test_wafer_reserves_whole_region_stripes_for_resident_tensors():
    from noblewoods.evaluate import plan_residency
    from test_evaluate_helpers import gemm, wl_of

    hardware = load_hw("fabric_wafer_sram")
    workload = wl_of([gemm("g", 1, 16, 16)])
    _, records, used = plan_residency(hardware, workload)
    stripe = hardware.meta["fabric"]["wafer_stitch"]["region_stripe_bytes"]
    expected = sum(math.ceil(tensor.bytes / stripe) * stripe for tensor in workload.tensors().values())
    assert used["sram"] == sum(record.bytes for record in records) == expected
    assert next(record for record in records if record.tensor == "g.x").logical_bytes == 32
    assert all(record.bytes % stripe == 0 for record in records)


@pytest.mark.parametrize("near_capacity", [False, True])
def test_wafer_capacity_charges_serial_scratch_slot_once(near_capacity):
    from noblewoods.design import _constraints
    from noblewoods.evaluate import evaluate, plan_residency
    from noblewoods.ir import Access, Op, Tensor
    from test_evaluate_helpers import wl_of

    hardware = load_hw("fabric_wafer_sram")
    stripe = hardware.meta["fabric"]["wafer_stitch"]["region_stripe_bytes"]
    sram = next(level for level in hardware.memory if level.name == "sram")
    size = 3 * int(sram.capacity_bytes) // (5 * stripe) * stripe if near_capacity else stripe
    ops = []
    for name in ("first", "second"):
        tensor = Tensor(name, "activation", size, "bf16", scratch=True)
        ops.extend([
            Op(f"write_{name}", "vector", "decode", 1, "bf16", (Access(tensor, write_bytes=size),),
               vector_ops={"add": 1}),
            Op(f"read_{name}", "vector", "decode", 1, "bf16", (Access(tensor, read_bytes=size),),
               vector_ops={"add": 1}),
        ])
    workload = wl_of(ops)
    _, planned, used = plan_residency(hardware, workload)
    assert used["sram"] == size
    assert planned[0].storage_slot is not None and planned[0].storage_slot == planned[1].storage_slot

    report = evaluate(hardware, workload)
    capacity = _constraints(report)["capacity_bytes"]["sram"]
    assert capacity["used"] == sum(record.charged_bytes for record in report.residency) == size
    assert next(level for level in report.levels if level.name == "sram").bytes_moved == 4 * size

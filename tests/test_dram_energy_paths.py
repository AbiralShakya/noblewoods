"""Device bursts reconcile transfer timing and energy at physical memory boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from noblewoods.dram_timing import DirectionBytes, derive_dram_timing, dram_bandwidth, dram_traffic_service
from noblewoods.evaluate import evaluate
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers.base import LevelTraffic, transfer_times
from noblewoods.serving import _kv_endpoint
from noblewoods.serving_transport import BufferCopy, price_resident_copy
from noblewoods.spec import LinkModel

from test_evaluate_helpers import toy_hw, wl_of


def _ddr5_hw(*, receiver_share=None, timing_overrides=None, production=False):
    hw = toy_hw()
    granularity = 64
    rate = 25.6e9
    part = replace(hw.memory[-1], capacity_bytes=2**30, bandwidth_bytes_per_s=rate,
                   energy_pj_per_bit=1, technology="ddr5", latency_ns=0,
                   access_granularity_bytes=granularity, link=("phy", "internal"),
                   drives_link=receiver_share is not None,
                   dram_timing=derive_dram_timing(
                       "ddr5", rate, io_bits=32, overrides=None if production else {
                           "timings_ns": {"tRC": 60, "tRFC_all": 400, "tCWL": 15, **(timing_overrides or {})},
                           "source": {"document": "Synthetic transport fixture",
                                      "location": "Independent row, refresh and write constraints"},
                       }))
    # Each route is 1 GB/s so its duration directly exposes charged bytes.
    phy = LinkModel("phy", "offchip", 1, activity=0.5, lane_rate_gbps=1, lanes=8,
                    wires_per_bit=1, latency_ns=0, read_host_share=receiver_share)
    wire = replace(phy, name="internal", kind="wire_2d", read_host_share=None)
    return replace(hw, memory=[*hw.memory[:-1], part], links={phy.name: phy, wire.name: wire})


def test_partial_stream_read_charges_one_burst_on_array_and_attachment():
    hw = _ddr5_hw()
    payload = Tensor("source", "activation", 64, "bf16")
    op = Op("add", "vector", "decode", 6.0, "bf16", (Access(payload, 12),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={payload.name: "dram"})
    term = report.ops[0].terms_s
    energy = report.energy_by_component
    assert term["link:phy"] == pytest.approx(64e-9)
    assert term["link:internal"] == pytest.approx(12e-9)
    assert energy["memory:dram"] == pytest.approx(512e-12, abs=1e-18)
    assert energy["link:phy"] == pytest.approx(512e-12, abs=1e-18)
    assert energy["link:internal"] == pytest.approx(96e-12, abs=1e-18)


def test_mixed_directions_round_separately_and_phy_reads_keep_host_fraction():
    hw = _ddr5_hw(receiver_share=0.25)
    payload = Tensor("cache", "kv_cache", 64, "bf16")
    op = Op("update", "vector", "decode", 6.0, "bf16", (Access(payload, 12, 16),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={payload.name: "dram"})
    term = report.ops[0].terms_s
    energy = report.energy_by_component
    assert term["link:phy"] == pytest.approx(128e-9)
    assert term["link:internal"] == pytest.approx(28e-9)
    assert energy["memory:dram"] == pytest.approx(1024e-12, abs=1e-18)
    assert energy["link:phy"] == pytest.approx(640e-12, abs=1e-18)
    assert energy["link:internal"] == pytest.approx(224e-12, abs=1e-18)
    timing = report.dram_timing["dram"]
    assert (timing["wire_read_bytes"], timing["wire_write_bytes"]) == (64, 64)
    assert timing["charged_service_s"] == pytest.approx(
        timing["rated_service_s"] + sum(timing["loss_seconds"].values()))


def test_fused_reads_share_the_same_burst_group_in_time_and_energy():
    hw = _ddr5_hw()
    source = Tensor("source", "activation", 64, "bf16")
    ops = [
        Op(name, "vector", "decode", 6.0, "bf16", (Access(source, 12),),
           fusion_group="layer.attention", vector_ops={"add": 6})
        for name in ("first", "second")
    ]
    report = evaluate(hw, wl_of(ops), pin={source.name: "dram"})
    assert len(report.ops) == 1
    assert report.ops[0].terms_s["link:phy"] == pytest.approx(64e-9)
    assert report.energy_by_component["memory:dram"] == pytest.approx(512e-12, abs=1e-18)


def test_gather_uses_one_physical_burst_and_only_useful_internal_bytes():
    hw = _ddr5_hw()
    table = Tensor("table", "embedding_table", 4096, "int8")
    op = Op("gather", "gather", "decode", 0.0, "int8", (Access(table, 16),),
            gather_rows=1, gather_row_bytes=16)
    report = evaluate(hw, wl_of([op]), pin={table.name: "dram"})
    assert report.ops[0].terms_s["link:phy"] == pytest.approx(64e-9)
    assert report.ops[0].terms_s["link:internal"] == pytest.approx(16e-9)
    assert report.energy_by_component["memory:dram"] == pytest.approx(512e-12, abs=1e-18)
    assert report.energy_by_component["link:internal"] == pytest.approx(128e-12, abs=1e-18)


@pytest.mark.parametrize("activation_spacing_ns", [None, 70])
def test_resident_copies_keep_independent_bursts_at_the_busiest_rank(activation_spacing_ns):
    hw = _ddr5_hw(timing_overrides={"tRRD_S": activation_spacing_ns} if activation_spacing_ns else None)
    payload = Tensor("buffer", "activation", 64, "bf16")
    op = Op("produce", "vector", "decode", 6.0, "bf16", (Access(payload, write_bytes=12),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={payload.name: "dram"}, include_latency=False)
    leg = price_resident_copy(hw, report, [BufferCopy(payload.name, 12, 2, 2)], writes=False, label="handoff")
    # Each cold copy pays its own ACT or row cycle, derated for all-bank refresh.
    ns = activation_spacing_ns or 60
    assert leg.seconds == pytest.approx(2 * max(64, ns / (1 - 400 / 3900)) * 1e-9)
    assert leg.energy_j == pytest.approx(2 * (512 + 512 + 96) * 1e-12, abs=1e-18)
    assert leg.wire_bytes == 24


@pytest.mark.parametrize("controller_rate_gb_s", [1, 0.5])
@pytest.mark.parametrize("production,cwl_ns", [(False, 15), (True, 50 * 0.3125)])
def test_kv_endpoint_charges_physical_dq_and_useful_controller_bytes(controller_rate_gb_s, production, cwl_ns):
    hw = _ddr5_hw(production=production)
    hw = replace(hw, links={**hw.links, "phy": replace(hw.links["phy"], lane_rate_gbps=0.5),
                            "internal": replace(hw.links["internal"], lane_rate_gbps=controller_rate_gb_s)})
    cache = Tensor("cache", "kv_cache", 64, "bf16")
    op = Op("append", "vector", "decode", 6.0, "bf16", (Access(cache, write_bytes=12),), vector_ops={"add": 6})
    report = evaluate(hw, wl_of([op]), pin={cache.name: "dram"})
    stage = SimpleNamespace(name="cache", scenario=SimpleNamespace(parallelism=SimpleNamespace(tp=1, dp=1)))
    completions = []
    seconds, energy_j = _kv_endpoint(hw, stage, report, {cache.name: 12}, writes=True, completions=completions)

    # DDR5-6400B uses 50 CK for CWL. The synthetic fixture uses 48 CK.
    # The DQ leg serializes one complete 64-byte burst.
    cwl_s = cwl_ns * 1e-9
    controller_s = 12 / (controller_rate_gb_s * 1e9)
    dq_s = 64 / 0.5e9
    start_s = max(cwl_s, controller_s)
    assert seconds == pytest.approx(start_s + dq_s, abs=1e-15)
    timing, = completions
    assert timing["status"] == "incomplete"
    assert "memory.dram.initial_row_state" in timing["missing"]
    assert timing["added_kernel_s"] == pytest.approx(start_s, abs=1e-15)

    service = evaluate(hw, wl_of([op]), pin={cache.name: "dram"}, include_latency=False)
    service_seconds, service_energy_j = _kv_endpoint(hw, stage, service, {cache.name: 12}, writes=True)
    assert service_seconds == pytest.approx(dq_s, abs=1e-15)
    assert energy_j == pytest.approx((512 + 512 + 96) * 1e-12, abs=1e-18)
    assert service_energy_j == pytest.approx(energy_j, abs=1e-18)


@pytest.mark.parametrize("tech,pins,rated,instances,chunk", [
    ("hbm2e", 1024, 1935e9, 5, 32 * 160 * 4096),
    ("gddr6", 32, 448e9, 8, 32 * 16 * 4096),
])
@pytest.mark.parametrize("reads,writes", [(2, 0), (0, 4), (2, 4)])
def test_aligned_bf16_directions_keep_the_existing_timing_equation(tech, pins, rated, instances, chunk, reads, writes):
    payload = DirectionBytes(reads * chunk, writes * chunk)
    level = replace(_ddr5_hw().memory[-1], technology=tech, bandwidth_bytes_per_s=rated,
                    dram_timing=derive_dram_timing(tech, rated, io_bits=pins, instances=instances))
    estimate = dram_bandwidth(level, stream_traffic=payload)
    # With both directions burst-aligned across all occupied pseudochannels,
    # aggregate and independent burst rounding agree exactly. Command and
    # bank timing still uses the original normalized direction mix.
    assert estimate["payload_fraction"] == 1
    assert estimate["dq_read_fraction"] == estimate["read_fraction"] == payload.read_bytes / payload.bytes
    assert estimate["wire_read_bytes"] == payload.read_bytes
    assert estimate["wire_write_bytes"] == payload.write_bytes
    hw = _ddr5_hw()
    hw = replace(hw, memory=[*hw.memory[:-1], level])
    times = transfer_times(hw, {"dram": {"bf16": LevelTraffic(*payload)}}, 1.0)
    assert times["memory:dram"] == pytest.approx(payload.bytes / estimate["wire_effective_bytes_per_s"])
    assert times["link:phy"] == times["link:internal"] == pytest.approx(payload.bytes * 1e-9)


def test_distinct_allocations_round_to_separate_bursts():
    hw = _ddr5_hw()
    tensors = [Tensor(name, "activation", 64, "bf16") for name in ("left", "right")]
    op = Op("read", "vector", "decode", 12.0, "bf16", tuple(Access(t, 12) for t in tensors),
            vector_ops={"add": 12})
    report = evaluate(hw, wl_of([op]), pin={t.name: "dram" for t in tensors})
    assert report.ops[0].terms_s["link:phy"] == pytest.approx(128e-9)
    assert report.ops[0].terms_s["link:internal"] == pytest.approx(24e-9)
    assert report.energy_by_component["memory:dram"] == pytest.approx(1024e-12, abs=1e-18)
    assert report.dram_timing["dram"]["wire_read_bytes"] == 128


def test_runtime_and_resident_copy_charge_the_same_channel_row_energy():
    hw = _ddr5_hw()
    level = replace(hw.memory[-1], channel_interleave_bytes=256, activation_page_bytes=512,
                    activation_energy_pj_per_page=100,
                    dram_timing=derive_dram_timing("ddr5", 25.6e9, io_bits=64))
    hw = replace(hw, memory=[*hw.memory[:-1], level])
    tensor = Tensor("buffer", "activation", 1024, "bf16")
    op = Op("read", "vector", "decode", 128.0, "bf16", (Access(tensor, 257),),
            vector_ops={"add": 128})
    report = evaluate(hw, wl_of([op]), pin={tensor.name: "dram"})
    memory_pj = 320 * 8 + 2 * 100
    assert report.energy_by_component["memory:dram"] == pytest.approx(memory_pj * 1e-12, abs=1e-18)
    leg = price_resident_copy(hw, report, [BufferCopy(tensor.name, 257, 1, 1)], writes=False, label="handoff")
    assert leg.energy_j == pytest.approx((memory_pj + (320 + 257) * 8) * 1e-12, abs=1e-18)


def _reference_dram_circuit():
    def load(rail, capacitance, swing):
        return {"rail": rail, "capacitance_ff": capacitance, "charge_swing_v": swing}

    row = {"cell_per_bit": load("VDDC", 20, 0.05), "bitline_per_bit": load("VDDC", 200, 0.55),
           "wordline_per_page": load("VPP", 100, 1.8), "peripheral_per_page": load("VDDC", 10, 1.1)}
    column = {"data_per_dq_bit": load("VDDC", 10, 1.1), "peripheral_per_burst": load("VDDC", 20, 1.1)}
    link = {"channel_per_rise": load("VDDQL", 500, 0.4), "endpoint_per_bit": load("VDDQ", 10, 1.1),
            "rise_fraction": 0.25, "termination": "disabled"}
    hot = {"VDDC": 2, "VDDQ": 0, "VDDQL": 0, "VPP": 0}
    return {
        "act_pre": row, "read": column, "write": column,
        "refresh": {"all_bank": {**row, "rows_per_bank": 2, "peripheral_per_command": load("VDDC", 30, 1.1)}},
        "standby": {"reference_c": 25, "samples": [
            {"temperature_c": 25, "current_ma": {**hot, "VDDC": 1}},
            {"temperature_c": 95, "current_ma": hot},
        ]},
        "dq": {"read": link, "write": link},
    }


def _compile_hbm_circuit(circuit=None, *, refresh_multiplier=1, study=False, length_mm=None, board_idle_w_per_lane=None):
    from noblewoods.presets import preset_path
    from noblewoods.spec import hardware_from_dict, load_yaml

    definition = load_yaml(preset_path("fabric_hbm"))
    tier = next(tier for tier in definition["tiers"] if tier["name"] == "hbm")
    if length_mm is not None:
        tier["length_mm"] = length_mm
    if study:
        tier["technology"] = "hbm3_jedec"
    else:
        tier["dram_timing_overrides"] = {"refresh_rate_multiplier": refresh_multiplier}
    if length_mm is not None or study or (circuit is not None and "dq" in circuit):
        # The preset DQ captures are bound to the shipped route and stack and carry their own DQ price.
        for field in ("dq_transition_characterization", "clocked_hbm_characterization"):
            tier.pop(field)
    if circuit is not None:
        definition["asserted"] = {"memory.hbm.dram_circuit": {
            "scope": "memory.hbm", "value": circuit,
            "source": "Synthetic circuit fixture for unit and command population checks.",
        }}
    if board_idle_w_per_lane is not None:
        # The preset leaves installed board endpoint idle open; tests that need board power supply it.
        definition.setdefault("asserted", {})["links.fabric_between.leakage_w_per_lane"] = {
            "scope": "links.fabric_between", "value": board_idle_w_per_lane,
            "source": "Synthetic installed board endpoint idle for power tests.",
        }
    return hardware_from_dict(definition)


@pytest.mark.parametrize("routed_compute", [False, True], ids=["rated-vector", "routed-vector"])
def test_rated_dram_circuit_reaches_runtime_and_description(routed_compute):
    from io import StringIO
    import json

    from noblewoods.cli import _print_memory_controllers
    from noblewoods.hardware_provenance import described_hardware
    from noblewoods.spec import hardware_from_dict
    from test_rate_hardware import _bare, _rates

    data = _rates(_bare())
    data["compute"] = [{"name": "lanes", "kind": "vector", "freq_ghz": 1, "leakage_w": 0,
                        "vector_rates": {"add:bf16": 16}, "assertion": "16 lanes issue one add per cycle."}]
    if routed_compute:
        from test_routed_compute import _lanes

        routed = _rates(_lanes())
        data.update(tech=routed["tech"], compute=routed["compute"])
    data["memory"] = [{
        "name": "store", "technology": "hbm3", "capacity": "16GiB", "bandwidth": "716.8GB/s",
        "data_io_bits": 1024, "device_io_bits": 1024, "lane_rate_gbps": 5.6,
        "location": "package_25d", "attachment": "silicon interposer", "link": "bump",
        "request_path": ["bump"], "io_included": False, "assertion": "Synthetic device geometry.",
    }]
    data["links"] = {"bump": {
        "kind": "interposer_25d", "lanes": 1024, "lane_rate_gbps": 5.6, "wires_per_bit": 1,
        "latency_ns": 0.027, "assertion": "Declared 27 ps transit for the test route.",
    }}
    circuit = _reference_dram_circuit()
    source = "Synthetic command-scoped rail loads and standby samples."
    path = "memory.store.dram_circuit"
    data["asserted"] = {path: {"scope": "memory.store", "source": source, "value": circuit}}
    payload = Tensor("rated_payload", "activation", 64, "bf16")
    op = Op("copy", "vector", "decode", 6.0, "bf16", (Access(payload, 12),), vector_ops={"add": 6})

    def execute(**options):
        hw = hardware_from_dict(data)
        result = evaluate(hw, wl_of([op]), pin={payload.name: "store"}, include_latency=False,
                          exclude_terms=("thermal", "power_limit"), assumption_sensitivity=False, **options)
        return hw, result

    hw, base = execute()
    rated = json.loads(json.dumps(described_hardware(hw, base)))
    detail = rated["memory"]["store"]["dram_energy"]
    assert detail["missing"] == []
    assert rated["asserted"][path]["source"] == detail["circuit_source"] == source
    assert "memory:all" in base.term_coverage["static_power"]
    assert "compute:all" in base.term_coverage["static_power"]
    assert not {"compute.lanes.leakage_w", "memory.store.leakage_w"}.intersection(
        base.metric_coverage["idle_power"])
    if routed_compute:
        bank = hw.unit("lanes")
        assert base.energy_by_component["compute:lanes"] == pytest.approx(
            6 * bank.energy_pj_per_vector_op["bf16_add"] * 1e-12, abs=0)
    assert base.energy_by_component["link:bump"] == pytest.approx(
        256 * (10 * 1.1**2 + 0.25 * 500 * 0.4**2) * 1e-15, abs=1e-20)
    console = StringIO()
    _print_memory_controllers(rated, file=console)
    assert source in console.getvalue()
    assert f"DQ read {detail['dq_energy']['read']['fixed_pj_per_bit']:.6g} pJ/bit" in console.getvalue()

    circuit["read"]["data_per_dq_bit"]["capacitance_ff"] *= 2
    _, changed = execute()
    assert changed.energy_by_component["memory:store"] - base.energy_by_component["memory:store"] == pytest.approx(
        256 * 10e-15 * 1.1**2, abs=1e-20)
    assert changed.step_time_s == base.step_time_s
    del circuit["standby"]
    _, partial = execute()
    assert "memory:none" not in partial.term_coverage["static_power"]
    assert "memory.store.leakage_w" not in partial.metric_coverage.get("idle_power", ())
    declared_link = data["links"]["bump"]
    declared_link.update(energy_pj_per_bit=1, activity=0.5)
    with pytest.raises(ValueError, match="attachment already has authored energy"):
        hardware_from_dict(data)

    dq = circuit.pop("dq")
    hw, _ = execute()
    assert f"{path}.dq" not in hw.meta["rate_description"]["memory"]["store"]["dram_energy"]["missing"]

    if not routed_compute:
        data["tech"] = "45nm"
    data["links"]["bump"] = {
        "lanes": 1024, "derive": {"kind": "interposer_25d", "length_mm": 0.1},
        "assertion": "Synthetic interposer geometry for the device energy boundary test.",
    }
    hw, generic = execute()
    assert hw.links["bump"].energy_pj_per_bit > 0
    assert hw.links["bump"].derived_from["tech"] == "45nm"
    assert f"{path}.dq" in hw.meta["rate_description"]["memory"]["store"]["dram_energy"]["missing"]
    assert not generic.energy_by_component.get("link:bump")

    coefficient = "links.bump.energy_pj_per_bit"
    data["asserted"][coefficient] = {"scope": "links.bump", "source": "Synthetic installed DQ energy.",
                                     "value": "1pJ/bit"}
    hw, asserted = execute()
    assert f"{path}.dq" not in hw.meta["rate_description"]["memory"]["store"]["dram_energy"]["missing"]
    assert asserted.energy_by_component["link:bump"] == pytest.approx(256e-12, abs=1e-20)
    bump = hw.links["bump"]
    assert bump.coupling_pj_per_toggle > 0
    assert bump.miller is not None
    overrides = {"link_miller": {payload.name: 2.0 if bump.miller != 2.0 else 0.0},
                 "link_activity": {payload.name: 0.8}}
    hw, overridden = execute(**overrides)
    assert overridden.energy_by_component["link:bump"] == asserted.energy_by_component["link:bump"]
    rated = json.loads(json.dumps(described_hardware(hw, overridden)))
    detail = rated["memory"]["store"]["dram_energy"]
    assert detail["dq_attachment_pj_per_bit"] == 1
    assert detail["dq_attachment_source"] == data["asserted"][coefficient]["source"]
    assert f"{path}.dq" not in detail["missing"]
    console = StringIO()
    _print_memory_controllers(rated, file=console)
    assert "DQ attachment 1 pJ/bit at its sourced conditions" in console.getvalue()
    assert detail["dq_attachment_source"] in console.getvalue()
    data["asserted"][coefficient]["value"] = "2pJ/bit"
    _, repriced = execute(**overrides)
    assert repriced.energy_by_component["link:bump"] == pytest.approx(512e-12, abs=1e-20)
    circuit["dq"] = dq
    with pytest.raises(ValueError, match="attachment already has authored energy"):
        hardware_from_dict(data)
    del data["asserted"][coefficient]
    hw, characterized = execute()
    assert f"{path}.dq" not in hw.meta["rate_description"]["memory"]["store"]["dram_energy"]["missing"]
    assert characterized.energy_by_component["link:bump"] == pytest.approx(
        base.energy_by_component["link:bump"], abs=1e-20)

    data["links"]["bump"] = declared_link
    level = data["memory"][0]
    del level["request_path"]
    level["controller_pipeline"] = {"clock_ghz": 1, "request_cycles": 1, "response_cycles": 1,
                                    "memory_side_links": 0, "source": "Synthetic host controller boundary."}
    with pytest.raises(ValueError, match="requires a declared device attachment"):
        hardware_from_dict(data)
    del circuit["dq"]
    hw, host = execute()
    assert f"{path}.dq" in hw.meta["rate_description"]["memory"]["store"]["dram_energy"]["missing"]
    assert host.energy_by_component["link:bump"] == pytest.approx(12 * 8e-12, abs=1e-20)


def test_dram_circuit_reconciles_array_rails_and_dq_boundary():
    from noblewoods.evaluate import _link_access_energy_pj
    from noblewoods.mappers.base import link_path

    circuit = _reference_dram_circuit()
    circuit["dq"]["write"] = {**circuit["dq"]["write"], "termination": {
        "rail": "VDDQ", "resistance_ohm": 50, "drop_v": 0.2, "conducting_fraction": 0.25,
    }}
    hw = _compile_hbm_circuit(circuit)
    level = next(level for level in hw.memory if level.name == "hbm")
    report = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]
    expected_page = 8192 * 1.1 * (20 * 0.05 + 200 * 0.55) / 1000 + (100 * 1.8**2 + 10 * 1.1**2) / 1000
    assert level.activation_energy_pj_per_page == pytest.approx(expected_page)
    assert level.energy_pj_per_bit == pytest.approx((10 + 20 / 256) * 1.1**2 / 1000)
    assert report["refresh_commands"]["all_bank"]["command_energy_pj"] == pytest.approx(
        48 * 2 * expected_page + 30 * 1.1**2 / 1000)
    faster = _compile_hbm_circuit(_reference_dram_circuit(), refresh_multiplier=2)
    fast = faster.meta["fabric"]["memory"]["hbm"]["dram_energy"]
    assert fast["refresh_w_per_instance"] == pytest.approx(2 * report["refresh_w_per_instance"])
    assert fast["standby_w_per_instance"] == pytest.approx(0.0011)
    link = hw.link(link_path(level)[0])
    assert link.energy_pj_per_bit is None
    energy, missing = _link_access_energy_pj(link, level, 0, DirectionBytes(12, 0), DirectionBytes(32, 0))
    assert missing == ()
    assert energy == pytest.approx(256 * (10 * 1.1**2 + 0.25 * 500 * 0.4**2) / 1000)
    changed_activity, _ = _link_access_energy_pj(
        link, level, 0, DirectionBytes(12, 0), DirectionBytes(32, 0), activity=0.6)
    assert changed_activity - energy == pytest.approx(256 * (0.3 - 0.25) * 500 * 0.4**2 / 1000)
    write, _ = _link_access_energy_pj(link, level, 0, DirectionBytes(0, 12), DirectionBytes(0, 32))
    assert write - energy == pytest.approx(256 * (1.1 * 0.2 / 50) * 0.25 / (5.6e9 * 1e-12))


def test_dram_circuit_reports_missing_and_rejects_unphysical_swing(capsys):
    from noblewoods.cli import _print_memory_controllers
    from noblewoods.hardware_coverage import coverage

    missing = _compile_hbm_circuit({})
    fabric = missing.meta["fabric"]
    energy = fabric["memory"]["hbm"]["dram_energy"]
    assert energy["status"] == "unresolved"
    assert energy["standby_w_per_instance"] is None
    assert "memory.hbm.leakage_w" in coverage(missing, (), include_idle=True)["step_energy"]
    _print_memory_controllers(fabric)
    console = capsys.readouterr().out
    assert "hbm DRAM energy (unresolved)" in console
    assert all(path in console for path in energy["missing"])

    circuit = _reference_dram_circuit()
    circuit["act_pre"]["wordline_per_page"]["charge_swing_v"] = 2.5
    with pytest.raises(ValueError, match="charge swing exceeds the selected supply"):
        _compile_hbm_circuit(circuit)


def test_dram_circuit_hot_state_reprices_refresh_and_standby():
    from noblewoods.dram_temperature import apply_state

    hw = _compile_hbm_circuit(_reference_dram_circuit())
    level = next(level for level in hw.memory if level.name == "hbm")
    report = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]
    row = {"temperature_c": 95, "refresh_rate_multiplier": 2, "timing_offsets_ns": {}}
    heated = apply_state(level, row, static_enabled=True)
    instances = level.dram_timing["instances"]
    assert row["refresh_power_w"] == pytest.approx(2 * report["refresh_w_per_instance"] * instances)
    assert row["standby_power_w"] == pytest.approx(2 * report["standby_w_per_instance"] * instances)
    assert heated.leakage_w == pytest.approx(2 * level.leakage_w)
    assert heated.energy_pj_per_bit == level.energy_pj_per_bit
    assert row["target_refresh_interval_ns"] == level.dram_timing["timings_ns"]["tREFI"] / 2


def test_hbm3_all_bank_refresh_counts_commands_per_stack():
    for multiplier in (1, 2, 4):
        hw = _compile_hbm_circuit(_reference_dram_circuit(), refresh_multiplier=multiplier)
        level = next(level for level in hw.memory if level.name == "hbm")
        timing = level.dram_timing
        report = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]
        assert timing["instances"] == 2
        assert timing["organization"]["pseudochannels_per_instance"] == 32
        assert timing["timings_ns"]["tREFI"] == 3900
        # REFab targets one pseudochannel. The fixture's command energy already
        # includes all banks addressed by that command.
        command_pj = report["refresh_commands"]["all_bank"]["command_energy_pj"]
        assert command_pj > 0
        commands_per_stack_per_second = 32 / (3.9e-6 / multiplier)
        assert report["refresh_w_per_instance"] == pytest.approx(command_pj * 1e-12 * commands_per_stack_per_second)
        assert report["standby_w_per_instance"] == pytest.approx(0.0011)


def test_dram_circuit_refresh_power_prices_each_per_bank_command():
    from noblewoods.dram_energy import refresh_power

    timing = derive_dram_timing("hbm2", 256e9, io_bits=1024)
    assert timing["refresh_mode"] == "per_bank"
    commands = {"per_bank": {"banks_per_command": 1, "command_energy_pj": 2500}}
    # Eight channels, two pseudochannels each, and a 32-bank rotation.
    expected_power = 16 * 32 * 2500e-12 / (3900e-9)
    assert refresh_power(timing, commands) == pytest.approx(expected_power)
    timing["timings_ns"]["tREFI_bank_command"] *= 2
    with pytest.raises(ValueError, match="miss the bank's tREFI deadline"):
        refresh_power(timing, commands)
    commands["per_bank"]["banks_per_command"] = 2
    commands["per_bank"]["command_energy_pj"] *= 2
    assert refresh_power(timing, commands) == pytest.approx(expected_power)


@pytest.mark.parametrize("study", [False, True])
@pytest.mark.parametrize("perturbation", ["capacitance", "measured_charge"])
def test_dram_circuit_perturbation_reaches_runtime_and_copy(study, perturbation):
    from noblewoods.dram_characterize import characterize

    def execute(circuit):
        hw = _compile_hbm_circuit(circuit, study=study)
        payload = Tensor("circuit_payload", "activation", 64, "bf16")
        op = Op("copy", "vector", "decode", 6.0, "bf16", (Access(payload, 12),), vector_ops={"add": 6})
        report = evaluate(hw, wl_of([op]), pin={payload.name: "hbm"}, exclude_terms=("thermal", "power_limit"),
                          include_latency=False, assumption_sensitivity=False)
        copy = price_resident_copy(hw, report, [BufferCopy(payload.name, 12, 1, 1)], writes=False, label="copy")
        return report, copy

    circuit = _reference_dram_circuit()
    base, base_copy = execute(circuit)
    wordline = circuit["act_pre"]["wordline_per_page"]
    if perturbation == "capacitance":
        wordline["capacitance_ff"] *= 2
    else:
        # A separately probed pump load charges during the activate/precharge pair.
        # Its reference omits only that load, retaining the modeled wordline.
        charge = characterize({
            "source": "Synthetic differential pump fixture", "boundary": "Wordline pump",
            "reference_state": "Wordline without the independently probed load",
            "stimulus": "One ACT/PRE pair", "temperature_c": 25, "duration_s": 10e-9,
            "rails_v": {"VPP": 1.8}, "unit": "ACT/PRE", "count": 1,
            "active": [{"time_s": t, "draw_a": {"VPP": 18e-6}} for t in (0, 10e-9)],
            "reference": [{"time_s": t, "draw_a": {"VPP": 0}} for t in (0, 10e-9)],
        })
        wordline["additional_charge_fc"] = charge["incremental_charge_c_per_unit"]["VPP"] * 1e15
    changed, changed_copy = execute(circuit)
    expected_j = 100e-15 * 1.8**2
    expected_dq_j = 256 * (10 * 1.1**2 + 0.25 * 500 * 0.4**2) * 1e-15
    assert base.energy_by_component["link:hbm_attachment"] == pytest.approx(expected_dq_j, abs=1e-20)
    assert changed.energy_by_component["memory:hbm"] - base.energy_by_component["memory:hbm"] == pytest.approx(
        expected_j, abs=1e-20)
    assert changed_copy.energy_j - base_copy.energy_j == pytest.approx(expected_j, abs=1e-20)
    assert changed.step_time_s == base.step_time_s


def test_design_discloses_evaluated_hbm_power_and_thermal_limits(tmp_path, capsys, monkeypatch, board_test_transport):
    import json

    import yaml

    from noblewoods import backends
    from noblewoods.cli import main
    from noblewoods.run import save_workload

    payload = Tensor("payload", "activation", 64, "bf16")
    op = Op("copy", "vector", "decode", 16, "bf16", (Access(payload, 32, 32),), vector_ops={"add": 16})
    table, config, output = (tmp_path / name for name in ("ops.json", "design.yaml", "result.json"))
    save_workload(wl_of([op]), table)
    from noblewoods.presets import preset_path
    from noblewoods.spec import load_yaml

    hardware = load_yaml(preset_path("fabric_hbm"))
    tier = next(tier for tier in hardware["tiers"] if tier["name"] == "hbm")
    # The asserted circuit prices DQ; the preset captures carry their own DQ price.
    for field in ("dq_transition_characterization", "clocked_hbm_characterization"):
        tier.pop(field)
    design = {"hardware": hardware, "workload": {"model": str(table)},
              "placement": [{"tensor": payload.name, "level": "hbm"}]}
    circuit = _reference_dram_circuit()

    fabric_idle = "links.fabric_between.leakage_w_per_lane"

    between = hardware["system"]["between"]
    between.pop("endpoint_characterization")
    between.update(attachment="test_board_transport", lane_gbps=24)

    def run(evidence, *, status=0, price_fabric_idle=True):

        assertions = hardware["asserted"] = {}
        if evidence == {"dq": circuit["dq"]}:
            # Withhold the entire array explicitly, while pricing the attachment separately.
            evidence = {}
            assertions["links.hbm_attachment.energy_pj_per_bit"] = {
                "scope": "links.hbm_attachment", "source": "Synthetic DQ fixture.", "value": 1.0,
            }
        if price_fabric_idle:
            assertions[fabric_idle] = {
                "scope": "links.fabric_between", "value": 0.001,
                "source": "Synthetic installed board endpoint idle for the HBM constraint test.",
            }
        if evidence is not None:
            assertions["memory.hbm.dram_circuit"] = {
                "scope": "memory.hbm", "value": evidence, "source": "Synthetic sensitivity fixture.",
            }
        config.write_text(yaml.safe_dump(design))
        code = main(["design", str(config), "--json-out", str(output)])
        console = capsys.readouterr()
        assert code == status, console.err[-1200:]
        return json.loads(output.read_text()), console.out + console.err

    board, thermal = "package.power_limit_w", "thermal.max_w_per_mm2"
    attachment_missing = {"links.hbm_attachment.energy_pj_per_bit"}
    array_missing = {"memory.hbm.energy_pj_per_bit", "memory.hbm.leakage_w"}
    hardware["thermal"] = {**hardware["thermal"], "model": "hotspot"}
    # Power coverage withholds the solve before the backend can invoke its binary.
    with monkeypatch.context() as patch:
        patch.setitem(backends._AVAIL["thermal"], "hotspot", lambda: True)
        unresolved, console = run({"dq": circuit["dq"]}, price_fabric_idle=False)
        assert set(unresolved["constraints"]["board_power_constraint"]["missing"]) == array_missing | {fabric_idle}
        assert set(unresolved["constraints"]["thermal_constraint"]["missing"]) == array_missing | {fabric_idle}
        assert fabric_idle in console
        partial, console = run({"dq": circuit["dq"]})
    constraints = partial["constraints"]
    assert set(constraints["board_power_constraint"]["missing"]) == array_missing
    assert set(constraints["thermal_constraint"]["missing"]) == array_missing
    assert constraints["thermal_constraint"]["field"] == "thermal.model"
    assert "evaluated_limits" not in constraints
    assert "thermal.model (hotspot) unchecked" in console

    hardware["thermal"]["model"] = "w_per_mm2"
    partial, console = run({"dq": circuit["dq"]})
    constraints = partial["constraints"]
    assert set(constraints["board_power_constraint"]["missing"]) == array_missing
    assert "thermal_constraint" not in constraints
    assert set(constraints["evaluated_limits"]) == {thermal}
    assert f"{board} (160 W/chip) unchecked" in console
    assert f"{thermal} (0.5 W/mm²) evaluated" in console

    partial, console = run({key: value for key, value in circuit.items() if key != "dq"})
    constraints = partial["constraints"]
    assert set(constraints["board_power_constraint"]["missing"]) == attachment_missing
    assert set(constraints["thermal_constraint"]["missing"]) == attachment_missing
    assert "evaluated_limits" not in constraints
    assert f"{thermal} (0.5 W/mm²) unchecked" in console

    partial, console = run({})
    constraints = partial["constraints"]
    assert set(constraints["board_power_constraint"]["missing"]) == attachment_missing | array_missing
    assert set(constraints["thermal_constraint"]["missing"]) == attachment_missing
    assert "evaluated_limits" not in constraints
    assert all(path in console for path in attachment_missing | array_missing)

    complete, console = run(circuit)
    constraints = complete["constraints"]
    assert "board_power_constraint" not in constraints and "thermal_constraint" not in constraints
    limits = constraints["evaluated_limits"]
    assert limits[board]["limit_w_per_rank"] == 160
    assert limits[thermal]["limit_w_per_mm2"] == 0.5
    assert limits[thermal]["die_power_density_w_mm2"] == pytest.approx(complete["results"]["power_density_w_mm2"])
    assert f"{board} (160 W/chip) evaluated" in console
    assert f"{thermal} (0.5 W/mm²) evaluated" in console

    for sample in circuit["standby"]["samples"]:
        sample["current_ma"]["VDDC"] *= 2
    changed, _ = run(circuit)
    assert changed["results"]["power_w"] > complete["results"]["power_w"]
    assert changed["constraints"]["evaluated_limits"][thermal] == limits[thermal]

    design["options"] = {"exclude_terms": ["power_limit", "thermal"]}
    excluded, console = run(circuit)
    assert {"board_power_constraint", "thermal_constraint", "evaluated_limits"}.isdisjoint(excluded["constraints"])
    assert f"{board} (160 W/chip)" not in console
    assert f"{thermal} (0.5 W/mm²)" not in console

    tighter = limits[thermal]["die_power_density_w_mm2"] / 2
    hardware["thermal"].update(max_w_per_mm2=tighter, source="Synthetic rejection threshold for the density test.")
    design["options"] = {"thermal_policy": "reject"}
    rejected, console = run(circuit, status=2)
    assert rejected["results"]["feasible"] is False
    assert rejected["constraints"]["evaluated_limits"][thermal]["limit_w_per_mm2"] == tighter
    assert f"{thermal} ({tighter:g} W/mm²) evaluated" in console


def test_expert_circuit_charges_dq_for_each_independent_copy_access():
    from noblewoods.serving_transport import copy_energy_parts

    hw = _compile_hbm_circuit(_reference_dram_circuit(), study=True)
    level = next(level for level in hw.memory if level.name == "hbm")
    traffic = LevelTraffic(read_bytes=24, independent_lines=((12, 2, 0),))
    missing = set()
    parts = {(kind, name): value for kind, name, value in copy_energy_parts(hw, level, [traffic], None, missing)}
    assert not missing
    expected_pj = 2 * 256 * (10 * 1.1**2 + 0.25 * 500 * 0.4**2) / 1000
    assert parts["link", "hbm_attachment"] == pytest.approx(expected_pj)
    assert level.dram_timing is None


@pytest.mark.parametrize("direction", ["read", "write"])
def test_dram_circuit_one_direction_handles_independent_lines(direction):
    from noblewoods.evaluate import _level_access_energy_pj

    circuit = _reference_dram_circuit()
    circuit.pop("write" if direction == "read" else "read")
    hw = _compile_hbm_circuit(circuit)
    level = next(level for level in hw.memory if level.name == "hbm")
    count = (32, 0) if direction == "read" else (0, 32)
    lines = ((32, 1, 0),) if direction == "read" else ((32, 0, 1),)
    traffic = LevelTraffic(*count, independent_lines=lines)
    priced = _level_access_energy_pj(None, level, traffic, None, dq_bytes=DirectionBytes(*count))
    column_energy = (10 + 20 / 256) * 1.1**2 / 1000
    assert priced == pytest.approx(256 * column_energy + level.activation_energy_pj_per_page)


@pytest.mark.parametrize("other_failure", [False, True])
@pytest.mark.parametrize("native_timeout", [False, True])
def test_dram_circuit_outside_standby_samples_withholds_operating_power(monkeypatch, other_failure, native_timeout):
    from noblewoods import dram_temperature
    from noblewoods.evaluate import format_report

    hw = _compile_hbm_circuit(_reference_dram_circuit(), board_idle_w_per_lane=0.001)
    payload = Tensor("temperature_payload", "activation", 64, "bf16")
    op = Op("copy", "vector", "decode", 6.0, "bf16", (Access(payload, 12),), vector_ops={"add": 6})
    workload = wl_of([op])
    options = {"pin": {payload.name: "hbm"}, "include_latency": False,
               "exclude_terms": ("thermal",), "assumption_sensitivity": False}
    report = evaluate(hw, workload, **options)
    assert report.summary()["power_w"] is not None
    failure = "Provisional DRAM board power exceeds the limit."
    junction = "HotSpot over junction limit: provisional DRAM power map."
    grid = "hardware.power_delivery: kernel drop bound exceeds the nominal-rail budget"
    rail = "hardware.power_delivery: a voltage-changing clock trial needs a resolved supply rail"
    timeout_reason = "HotSpot did not finish within the remaining assessment time"
    timeout = dram_temperature.CLOCK_BUDGET_EXHAUSTED
    report.thermal_detail = {"model": "hotspot", "tj_c": {"hbm": 100},
                             "status": "over junction limit", "board_limit_exceeded": True,
                             "board_limit_failure": failure, "junction_limit_failure": junction}
    report.feasible = False
    report.infeasibility_reasons = [failure, junction, grid]
    if other_failure:
        report.thermal_detail["grid_unresolved_rail"] = rail
    report.thermal_detail.update(
        margin_c=-6, board_power_w_per_rank=200, tj_max_c={"hbm": 94},
        grid_limit_failure=grid, power_delivery={"dc_drop_check_v": 0.2, "dc_drop_status": "over budget"},
        package_occupancy=[{"margin_c": -6, "status": "over junction limit"}],
        clock_search_stop=timeout if native_timeout else "no qualified clock found within search budget",
        clock_search={"tested_factors": [1.0, 0.5], "rejected_trial_pricing": "provisional",
                      "trials": [{"factor": factor, "status": "over junction limit",
                                  "reason": junction, "margin_c": -6, "board_limit_exceeded": True,
                                  "grid_limit_failure": grid,
                                  "board_power_w_per_rank": 200} for factor in (1.0, 0.5)]})
    lower_trial = report.thermal_detail["clock_search"]["trials"][-1]
    if native_timeout:
        lower_trial.update(status=timeout, reason=timeout_reason)
    if other_failure:
        lower_trial["grid_unresolved_rail"] = rail
        report.infeasibility_reasons.append(rail)
    report.metric_coverage["board_power"] = [grid]
    report.warnings.extend((failure, grid, report.thermal_detail["clock_search_stop"]))
    monkeypatch.setattr(dram_temperature, "uses_temperature_profile", lambda _: True)
    monkeypatch.setattr(dram_temperature, "tier_state", lambda *_: {
        "status": "within specification", "temperature_c": 100, "refresh_rate_multiplier": 1,
        "timing_offsets_ns": {},
    })
    result = dram_temperature.evaluate_at_dram_temperature(lambda *_args, **_kwargs: report, hw, workload, options)
    assert result.summary()["power_w"] is None
    data = result.to_dict()
    assert data["system_energy_j"] is None
    assert "memory.hbm.dram_circuit.standby" in result.metric_coverage["idle_power"]
    assert result.thermal_detail["board_limit_exceeded"] is None
    assert result.board_power_constraint["status"] == "unchecked"
    assert result.thermal_constraint["status"] == "unchecked"
    assert data["thermal_constraint"]["status"] == "unchecked"
    thermal = data["thermal_detail"]
    assert not {"margin_c", "board_power_w_per_rank", "tj_max_c"} & thermal.keys()
    assert thermal.get("clock_search_stop") == (timeout if native_timeout else None)
    assert thermal.get("grid_limit_failure") == (rail if other_failure else None)
    assert thermal["power_delivery"]["dc_drop_status"] == "unchecked"
    assert "dc_drop_check_v" not in thermal["power_delivery"]
    assert thermal["package_occupancy"] == [{}]
    assert "rejected_trial_pricing" not in thermal["clock_search"]
    trials = [
        {"factor": factor, "status": "unqualified DRAM temperature", "board_limit_exceeded": None,
         "dram_energy_missing": ["memory.hbm.dram_circuit.standby"]} for factor in (1.0, 0.5)]
    if native_timeout:
        trials[-1].update(status=timeout, reason=timeout_reason)
    if other_failure:
        trials[-1].update(grid_limit_failure=rail, grid_unresolved_rail=rail)
    assert thermal["clock_search"]["trials"] == trials
    assert result.thermal_detail["status"] == "unqualified DRAM temperature"
    assert not result.terms["power_limit"]
    assert not result.terms["static_power"]
    assert result.term_coverage["power_limit"] == ("off",)
    assert junction not in result.infeasibility_reasons
    assert failure not in result.warnings
    assert grid not in result.warnings
    assert grid not in result.board_power_constraint["missing"]
    assert result.feasible is (False if other_failure else None)
    console = format_report(result)
    assert "thermal limit thermal.model (hotspot) unchecked" in console
    assert "standby" in console
    if native_timeout:
        assert timeout_reason in console
    assert "no qualified clock" not in console
    assert "over junction limit" not in console


def test_dram_circuit_coupled_standby_reports_charged_power(monkeypatch):
    from types import SimpleNamespace

    from noblewoods import dram_temperature
    from noblewoods.thermal_leakage import TEMPERATURE_TOL_C

    hw = _compile_hbm_circuit(_reference_dram_circuit(), study=True)
    nominal = next(level for level in hw.memory if level.name == "hbm")
    trials = []

    def price(current, _workload, **_options):
        level = next(tier for tier in current.memory if tier.name == "hbm")
        delta = level.leakage_w - nominal.leakage_w
        temperature = 60 + 600 * delta
        trials.append((temperature, delta))
        return SimpleNamespace(
            thermal_detail={"model": "hotspot", "status": "within modeled junction limit",
                            "tj_c": {"hbm": temperature}},
            step_time_s=2,
        )

    monkeypatch.setattr(dram_temperature, "uses_temperature_profile", lambda level: level is nominal)
    monkeypatch.setattr(dram_temperature, "tier_state", lambda _level, detail: {
        "status": "within specification", "temperature_c": detail["tj_c"]["hbm"],
        "refresh_rate_multiplier": 1, "timing_offsets_ns": {},
    })
    report = dram_temperature.evaluate_at_dram_temperature(price, hw, None, {})
    row = report.thermal_detail["dram_temperature"]["hbm"]
    assert len(trials) > 2
    assert 0 < abs(trials[-1][0] - trials[-2][0]) <= TEMPERATURE_TOL_C
    assert row["standby_power_delta_w"] == pytest.approx(trials[-1][1])
    assert row["refresh_energy_j_per_rank"] == pytest.approx(2 * row["refresh_power_w"])


def test_dram_circuit_expert_ceiling_keeps_timing_and_uses_same_rail_boundary():
    from noblewoods.memory_completion import completion, memory_paths

    for circuit in (None, _reference_dram_circuit()):
        hw = _compile_hbm_circuit(circuit, study=True)
        level = next(level for level in hw.memory if level.name == "hbm")
        detail = hw.meta["fabric"]["memory"]["hbm"]
        assert detail["study_memory"]
        assert level.dram_timing is None
        assert level.stream_efficiency == 1
        assert level.dram_energy_timing["organization"]["banks_per_pseudochannel"] == 48
        timings = level.dram_energy_timing["timings_ns"]
        assert level.latency_ns == pytest.approx(timings["tRCD_read"] + timings["tCL"])
        assert detail["latency_ns"] == level.latency_ns
        assert level.energy_pj_per_bit > 0
        assert detail["dram_energy"]["status"] == ("estimated defaults" if circuit is None else "asserted circuit inputs")
        traffic = {"hbm": {"operand": LevelTraffic(read_bytes=level.access_granularity_bytes)}}
        _, events = completion(memory_paths(hw, traffic), details=True)
        assert "memory.hbm.device_array_timing" in events[0]["unknown_stages"]
        assert "memory.hbm.latency_ns" not in events[0]["unknown_stages"]
        if circuit is None:
            assert detail["dram_energy"]["missing"] == []
            assert detail["dram_energy"]["dq_attachment_pj_per_bit"] > 0

    incomplete = _reference_dram_circuit()
    incomplete["read"] = incomplete["read"].copy()
    del incomplete["read"]["data_per_dq_bit"]
    with pytest.raises(
        ValueError, match=r"^asserted\.memory\.hbm\.dram_circuit\.value\.read\.data_per_dq_bit: required$",
    ):
        _compile_hbm_circuit(incomplete, study=True)


def test_dram_circuit_prices_installed_route_capacitance_at_device_swing():
    from noblewoods.evaluate import _link_access_energy_pj
    from noblewoods.mappers.base import link_path

    circuit = _reference_dram_circuit()
    for direction in ("read", "write"):
        case = circuit["dq"][direction].copy()
        case.pop("channel_per_rise")
        case["route_per_rise"] = {"rail": "VDDQL", "charge_swing_v": 0.4, "miller": 1}
        circuit["dq"][direction] = case
    observed = []
    for length in (2, 4):
        hw = _compile_hbm_circuit(circuit, length_mm=length)
        level = next(level for level in hw.memory if level.name == "hbm")
        link = hw.link(link_path(level)[0])
        cap = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]["routed_channel"]
        expected = 256 * (10 * 1.1**2 + 0.25 * (cap["c_ground_ff"] + cap["c_coupling_ff"]) * 0.4**2) / 1000
        measured, missing = _link_access_energy_pj(link, level, 0, DirectionBytes(12, 0), DirectionBytes(32, 0))
        assert not missing
        assert measured == pytest.approx(expected)
        observed.append(measured)
    assert observed[1] > observed[0]


@pytest.mark.parametrize(("technology", "profile"), [
    ("hbm3", "micron_y31m_lpddr5"),
    ("sedram", "micron_y31m_lpddr5"),
    ("hbm3", "hbm3_folded_banks"),
])
def test_dram_published_array_requires_applicable_generation_and_quantities(technology, profile):
    from noblewoods.dram_published_energy import published_energy

    assert published_energy(technology, {"profile": profile}, {}, 1) == {}


@pytest.mark.parametrize(("preset", "tier"), [("fabric_hbm", "hbm"), ("fabric_direct_dram", "dram")])
def test_dram_default_estimates_include_array_energy_and_idle(preset, tier, capsys):
    from noblewoods.cli import _print_memory_controllers
    from noblewoods.hardware_coverage import coverage
    from noblewoods.presets import preset_path
    from noblewoods.spec import hardware_from_dict, load_yaml

    hw = hardware_from_dict(load_yaml(preset_path(preset)))
    fabric = hw.meta["fabric"]
    detail = fabric["memory"][tier]["dram_energy"]
    level = next(level for level in hw.memory if level.name == tier)
    assert detail["status"] in {"estimated defaults", "partial estimated defaults"}
    assert len(detail["quantities"]) == 5
    for quantity in detail["quantities"].values():
        assert quantity["basis"] == "estimate"
        assert quantity["value"] > 0
        assert quantity["document"] and quantity["derivation"]
    assert level.leakage_w == pytest.approx(level.dram_timing["instances"] * (
        detail["standby_w_per_instance"] + detail["refresh_w_per_instance"]))
    assert f"memory.{tier}.leakage_w" not in coverage(hw, (), include_idle=True).get("step_energy", ())
    _print_memory_controllers(fabric)
    assert capsys.readouterr().out.count("engineering estimate for") >= 5


def test_hbm_reference_current_units_and_refresh_scaling():
    base = _compile_hbm_circuit()
    double = _compile_hbm_circuit(refresh_multiplier=2)
    details = [hw.meta["fabric"]["memory"]["hbm"]["dram_energy"] for hw in (base, double)]
    nominal, fast = details
    assert nominal["read_pj_per_dq_bit"] == pytest.approx(1.1 * (631.2 - 143.8) / (32 * 6.4))
    assert nominal["write_pj_per_dq_bit"] == pytest.approx(1.1 * (460 - 143.8) / (32 * 6.4))
    assert fast["refresh_w_per_instance"] == pytest.approx(2 * nominal["refresh_w_per_instance"])
    assert fast["standby_w_per_instance"] == nominal["standby_w_per_instance"]
    assert base.link("hbm_attachment").energy_pj_per_bit is None
    assert nominal["dq_energy"] and nominal["missing"] == []


def test_dram_explicit_array_override_charges_only_asserted_idle_terms():
    circuit = _reference_dram_circuit()
    del circuit["dq"]
    hw = _compile_hbm_circuit(circuit)
    detail = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]
    level = next(level for level in hw.memory if level.name == "hbm")
    assert {name: quantity["status"] for name, quantity in detail["quantities"].items()} == {
        "read_pj_per_dq_bit": "asserted",
        "write_pj_per_dq_bit": "asserted",
        "activation_precharge_pj_per_page": "asserted",
        "refresh_w_per_instance": "asserted",
        "standby_w_per_instance": "asserted",
    }

    baseline = _compile_hbm_circuit().meta["fabric"]["memory"]["hbm"]["dram_energy"]
    assert detail["dq_energy"] == baseline["dq_energy"]
    assert hw.link("hbm_attachment").energy_pj_per_bit is None
    assert detail["standby_w_per_instance"] == pytest.approx(0.0011)
    idle_per_instance = detail["refresh_w_per_instance"] + detail["standby_w_per_instance"]
    assert level.leakage_w == pytest.approx(level.dram_timing["instances"] * idle_per_instance)


def test_dram_edge_retains_supported_lpddr5_array_reference():
    from noblewoods.presets import preset_path
    from noblewoods.spec import hardware_from_dict, load_yaml

    hw = hardware_from_dict(load_yaml(preset_path("fabric_edge")))
    detail = hw.meta["fabric"]["memory"]["lpddr"]["dram_energy"]
    standby = detail["quantities"]["standby_w_per_instance"]
    assert standby["status"] == "default"
    assert standby["generation"] == "LPDDR5"
    assert standby["mode"] == "IDD2N"
    assert standby["excluded_rails"] == ["VDDQ"]


def test_user_refresh_power_replaces_estimated_refresh_only():
    from noblewoods.dram_energy import install_array_energy
    from noblewoods.dram_timing import derive_dram_timing
    timing = derive_dram_timing("ddr4", 3.2e9, io_bits=16, instance_capacity_bytes=2**30,
                                overrides={"temperature": {"nominal_refresh_w": 0.5, "source": "test"}})
    energy, detail = install_array_energy("ddr4", timing, name="tier", assertions=None, core_parallelism=1)
    assert energy["leakage_w"] == pytest.approx(0.5 + timing["instances"] * detail["standby_w_per_instance"])
    assert "array_refresh_energy" not in timing
    assert energy["energy_pj_per_bit"] > 0


def test_lpddr5_estimate_tracks_both_refresh_modes():
    from noblewoods.dram_energy import install_array_energy, refresh_power
    from noblewoods.dram_timing import derive_dram_timing
    timing = derive_dram_timing("lpddr5", 12.8e9, instance_capacity_bytes=2**28,
                                overrides={"refresh_mode": "per_bank", "timings_ns": {"tRFC_all": 130}})
    _, detail = install_array_energy("lpddr5", timing, name="tier", assertions=None, core_parallelism=1)
    commands = detail["refresh_commands"]
    assert commands["per_bank"]["banks_per_command"] == 2
    assert refresh_power(dict(timing, refresh_mode="all_bank"), commands) == pytest.approx(
        refresh_power(timing, commands), rel=0.001)


def test_dq_only_assertion_retains_estimated_array():
    hw = _compile_hbm_circuit({"dq": _reference_dram_circuit()["dq"]})
    detail = hw.meta["fabric"]["memory"]["hbm"]["dram_energy"]
    assert detail["dq_energy"] and not detail["missing"]
    assert all(q["basis"] == "estimate" and q["value"] > 0 for q in detail["quantities"].values())


def test_hbm_standby_tracks_pseudochannels_and_refresh_tracks_capacity():
    from noblewoods.dram_published_energy import estimated_energy
    from noblewoods.dram_energy import refresh_power

    level = next(level for level in _compile_hbm_circuit().memory if level.name == "hbm")
    timing = level.dram_timing
    powers = []
    for gib in (16, 24):
        record = dict(timing, instance_capacity_bytes=gib * 2**30)
        quantities = estimated_energy("hbm3", record)
        assert quantities["standby_w_per_instance"]["value"] == pytest.approx(32 * 1.1 * 141e-3)
        command = quantities["refresh_w_per_instance"]["command"]
        powers.append(refresh_power(record, {record["refresh_mode"]: command}))
    assert powers[1] == pytest.approx(1.5 * powers[0])

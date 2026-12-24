"""Physical service obligations derived from the compiled design."""

from dataclasses import replace
import json
from pathlib import Path
import re

import pytest
import yaml

from model_fixtures import COMPACT_DECODER, compact_decode, compact_prefill, long_prefill
from vlsr.backends import hotspot
from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.evaluate import evaluate
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.mappers.accelforge import accelforge_available
from vlsr.physical_floor import BoundaryCredit, StageFloor, Traffic, boundary_credit
from vlsr.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel
from vlsr.thermal_leakage import logic_curve

pytestmark = pytest.mark.usefixtures("board_test_transport", "hotspot_default")


DESIGNS = Path(__file__).resolve().parents[1] / "examples" / "design"
LARGE_DECODES = {
    "hbm_floorplan_decode", "hbm_floorplan_fast_bus_decode",
    "hbm_poor_floorplan_decode", "hbm_poor_floorplan_fast_bus_decode",
    "wafer_decode", "carrier_hbm_decode", "package_scaleup_decode", "layer_pipeline_decode", "hbm_mapping_decode",
}
LARGE_FLOOR_DESIGNS = {path for path in DESIGNS.glob("*.yaml") if path.stem in LARGE_DECODES or long_prefill(path)}
needs_hotspot = pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
# These examples name an optional tool themselves. The others default to one and fall back without it.
TOOL_MARKS = {
    **dict.fromkeys(("fullstack_reference", "hbm_transient", "power_delivery"), needs_hotspot),
    "hbm_mapping_decode": pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable"),
}


def _design_param(path):
    return pytest.param(path, id=path.stem, marks=TOOL_MARKS.get(path.stem, ()))


def _memory(name, rate, **fields):
    return MemoryLevel(name, 1 << 20, rate, 1.0, stream_efficiency=1.0, staged_through=(), **fields)


def _unit(**fields):
    return replace(ComputeUnit("matrix", "tensor_core", 1, 1.0, (2, 2, 2), {"int8": 1.0},
                               accumulator_fmt={"int8": "int32"}, rate_ceiling_ghz=1.0), **fields)


def _work(*ops):
    return Workload("one call", "decode", 1, 1, 1, list(ops))


def _product(size=64):
    a, b, c = (Tensor(name, kind, size**2, "int8")
               for name, kind in (("A", "activation"), ("B", "weight"), ("C", "activation")))
    return Op("matrix product", "matmul", "decode", 2 * size**3, "int8",
              (Access(a, a.bytes), Access(b, b.bytes), Access(c, write_bytes=c.bytes)),
              m=size, n=size, k=size)


def _floor(hw, op, homes, *, effective=None, credit=BoundaryCredit(), staging=True, internal=(), previous=(), ranks=1):
    floor = StageFloor(hw, _work(*previous, op), credit, ranks=ranks, staging=staging, expert_aliases={})
    for before in previous:
        floor.record(before, homes, set(), (), staging=staging)
    floor.record(op, homes, set(internal), [(hw.compute[0], effective or op)], staging=staging)
    return floor.result(), floor.kernel([op.name])


def test_shared_operand_packing_has_one_arithmetic_interval():
    # Two 1×2×2 products share B. They can fill the two rows of one 2×2×2 instruction.
    # Eight useful MACs at two billion MAC/s require 4 ns. Separate issues would charge 8 ns.
    a = Tensor("batched A", "activation", 4, "int8")
    b = Tensor("shared B", "weight", 4, "int8")
    c = Tensor("batched C", "activation", 4, "int8")
    op = Op("batched product", "matmul", "decode", 16, "int8",
            (Access(a, 4), Access(b, 8), Access(c, write_bytes=4)), m=1, n=2, k=2, count=2)
    memory = _memory("storage", 1e12, shared_ceiling_bytes_per_s=1e12)
    hw = HardwareSpec("packed compute", [_unit()], [memory]).validate()
    report = evaluate(hw, _work(op), mapper="ideal", floor_boundary={})
    floor = report.ops[0].physical_floor
    compute = floor["resources"]["compute:matrix:mac"]
    assert compute["required_work"] == 8
    assert compute["ceiling_per_s"] == 2e9
    assert floor["seconds"] == pytest.approx(4e-9)
    assert report.physical_floor["seconds"] == pytest.approx(4e-9)
    assert floor["resources"]["memory:storage:read"]["charged_work"] == 8


def test_emulation_work_is_counted_once_at_the_declared_clock_ceiling():
    op = replace(_product(4), compute_fmt="fp32")
    unit = _unit(freq_ghz=0.5, emulates={"fp32": {"via": "int8", "passes": 3}})
    memory = _memory("storage", 1e12, shared_ceiling_bytes_per_s=1e12)
    hw = HardwareSpec("declared emulation", [unit], [memory]).validate()
    report = evaluate(hw, _work(op), mapper="ideal", floor_boundary={})
    row = report.ops[0].physical_floor["resources"]["compute:matrix:mac"]
    assert row["required_work"] == 3 * 64
    assert row["seconds"] == pytest.approx(96e-9)
    assert (row["precision_route"], row["passes"]) == ("declared emulation", 3)
    assert (row["requested_format"], row["execution_format"], row["accumulator_format"]) == ("fp32", "int8", "int32")
    assert row["clock_ceiling_ghz"] == 1


def test_nominal_clock_has_no_arithmetic_floor():
    op = _product(4)
    memory = _memory("storage", 10, shared_ceiling_bytes_per_s=10)
    hw = HardwareSpec("nominal compute", [_unit(rate_ceiling_ghz=None)], [memory])
    floor, _ = _floor(hw, op, {a.tensor.name: memory for a in op.accesses})
    assert set(floor["resources"]) == {"memory:storage:read", "memory:storage:write", "memory:storage:shared"}


def test_dense_floor_places_operands_before_macs_and_output_afterwards():
    op = _product(2)
    tier = _memory("storage", 1e9, read_ceiling_bytes_per_s=1e9, write_ceiling_bytes_per_s=0.5e9)
    hw = HardwareSpec("cold dense product", [_unit()], [tier])
    homes = {access.tensor.name: tier for access in op.accesses}
    _, member = _floor(hw, op, homes)
    row = member["resources"]["causal:matrix"]
    mac = member["resources"]["compute:matrix:mac"]["seconds"]
    assert row["first_operand_not_before_s"] == pytest.approx(1e-9)
    assert row["last_result_release_not_before_s"] == pytest.approx(1e-9 + mac)
    assert row["seconds"] == pytest.approx(3e-9 + mac)
    _, warm = _floor(hw, op, homes, credit=BoundaryCredit(compute_side=Traffic(read_bytes=1)))
    assert "causal:matrix" not in warm["resources"]


@pytest.mark.parametrize(("read", "write", "shared", "seconds"), [
    (100, 100, None, 1),  # Independent 100 B/s ports can move both 100 B extents simultaneously.
    (100, 50, None, 2),   # The write port is the independent limit.
    (None, None, 100, 2), # Reads and writes use the same 100 B/s physical port.
    (100, None, None, 1), # A read ceiling makes no claim about the write port.
])
def test_directional_memory_ceilings(read, write, shared, seconds):
    inp = Tensor("input", "activation", 100, "int8")
    out = Tensor("output", "activation", 100, "int8")
    op = Op("copy", "vector", "decode", 0, "int8", (Access(inp, 100), Access(out, write_bytes=100)))
    tier = _memory("storage", 100, read_ceiling_bytes_per_s=read, write_ceiling_bytes_per_s=write,
                   shared_ceiling_bytes_per_s=shared)
    floor, _ = _floor(HardwareSpec("directional ports", [_unit()], [tier]), op, {"input": tier, "output": tier})
    assert floor["seconds"] == seconds
    assert floor["resources"]["memory:storage:write"]["seconds"] == (100 / (write or shared) if write or shared else None)


def test_fused_transient_and_in_stage_reuse_do_not_add_cold_bytes():
    inp = Tensor("input", "activation", 100, "int8")
    intermediate = Tensor("intermediate", "activation", 100, "int8", transient=True)
    out = Tensor("output", "activation", 100, "int8")
    first = Op("producer", "vector", "decode", 0, "int8", (Access(inp, 100), Access(intermediate, write_bytes=100)))
    second = Op("consumer", "vector", "decode", 0, "int8", (Access(inp, 80), Access(intermediate, 100),
                                                          Access(out, write_bytes=100)))
    tier = _memory("scratch", 100, shared_ceiling_bytes_per_s=100)
    floor = StageFloor(HardwareSpec("local storage", [_unit()], [tier]), _work(first, second), BoundaryCredit(),
                       ranks=1, staging=True, expert_aliases={})
    homes = {tensor.name: tier for tensor in (inp, intermediate, out)}
    floor.record(first, homes, {1}, (), staging=True)
    floor.record(second, homes, {1}, (), staging=True)
    assert floor.result()["resources"]["memory:scratch:shared"]["required_work"] == 200


def test_warm_staging_can_skip_upstream_traffic_but_still_reads_local_sram():
    inp = Tensor("input", "weight", 100, "int8")
    op = Op("fetch", "gather", "decode", 0, "int8", (Access(inp, 100),), gather_rows=1, gather_row_bytes=100)
    storage = _memory("far", 100, shared_ceiling_bytes_per_s=100)
    cache = _memory("cache", 100, shared_ceiling_bytes_per_s=100)
    storage = replace(storage, staged_through=("cache",), link=("attachment", "bank_bus"))
    # A shared name in two descriptions can be the same physical visit.
    cache = replace(cache, link="bank_bus")
    links = {name: LinkModel(name, "noc", 1.0, lanes=1, lane_rate_gbps=8e-7, wires_per_bit=1)
             for name in ("attachment", "bank_bus")}
    hw = HardwareSpec("staged route", [_unit()], [cache, storage], links)
    cold, _ = _floor(hw, op, {"input": storage})
    assert cold["resources"]["memory:cache:shared"]["charged_work"] == 200
    assert cold["resources"]["link:bank_bus:read"]["charged_work"] == 100
    credit = boundary_credit({"resources": {"memory:far": {"read_credit_bytes": 40},
                              "memory:cache": {"write_credit_bytes": 40},
                              "link:attachment": {"read_credit_bytes": 40}}})
    warm, _ = _floor(hw, op, {"input": storage}, credit=credit)
    assert warm["resources"]["memory:far:read"]["charged_work"] == 60
    assert warm["resources"]["memory:cache:read"]["charged_work"] == 100
    assert warm["resources"]["memory:cache:write"]["charged_work"] == 60
    assert warm["resources"]["link:attachment:read"]["charged_work"] == 60


def test_shared_link_combines_home_traffic_before_applying_one_boundary_credit():
    a = Tensor("first input", "activation", 100, "int8")
    b = Tensor("second input", "activation", 100, "int8")
    out = Tensor("output", "activation", 100, "int8")
    op = Op("copy", "vector", "decode", 0, "int8", (Access(a, 100), Access(b, 100), Access(out, write_bytes=100)))
    left = _memory("left", 1000, shared_ceiling_bytes_per_s=1000, link="controller")
    right = replace(left, name="right")
    bus = LinkModel("controller", "noc", 1.0, lanes=1, lane_rate_gbps=8e-7, wires_per_bit=1, shared_directions=True)
    hw = HardwareSpec("one shared bus", [_unit()], [left, right], {"controller": bus})
    floor, _ = _floor(hw, op, {a.name: left, b.name: right, out.name: right},
                      credit=BoundaryCredit(Traffic(read_bytes=40)))
    read = floor["resources"]["link:controller:read"]
    assert (read["required_work"], read["boundary_credit"], read["charged_work"]) == (200, 40, 160)
    assert floor["limiting_resource"] == "link:controller:shared"
    assert floor["seconds"] == pytest.approx(2.6)


def test_expected_routing_reports_a_conditional_floor_even_without_expert_residency():
    op = _product(4)
    wl = replace(_work(op), meta={"moe_gemms": {"routing": {"assignments_per_microbatch": 2.5}}})
    memory = _memory("storage", 1e12, shared_ceiling_bytes_per_s=1e12)
    hw = HardwareSpec("compiled routing", [_unit()], [memory]).validate()
    report = evaluate(hw, wl, mapper="ideal", floor_boundary={})
    for floor in (report.physical_floor, report.ops[0].physical_floor):
        assert floor["conditional_workload"]
        assert floor["time_unit"] == "modeled call"


@pytest.mark.parametrize(("home_link", "rate"), [(None, 50), ("port", 100)])
def test_weight_delivery_prices_staging_only_shared_hop_in_both_directions(home_link, rate):
    op = _product(4)
    near = _memory("near", 1000, shared_ceiling_bytes_per_s=1000, link="port")
    far = replace(_memory("far", 1000, shared_ceiling_bytes_per_s=1000), staged_through=("near",), link=home_link)
    link = LinkModel("port", "noc", 1.0, lanes=1, lane_rate_gbps=8e-7, wires_per_bit=1, shared_directions=True)
    hw = HardwareSpec("staged weight route", [_unit(operand_ingress_bytes_per_s=1000)], [near, far], {"port": link})
    floor, _ = _floor(hw, op, {a.tensor.name: far for a in op.accesses})
    delivery, = floor["weight_delivery"]
    assert delivery["effective_bytes_per_s"] == rate
    assert delivery["limiting_resource"] == "link:port"


def test_excluded_bridge_staging_creates_no_floor_or_estimator_traffic():
    # A 65,344-byte operand at the backing store passes through the bridge only in the staged run.
    weight = Tensor("weights", "weight", 65_344, "int8")
    op = Op("matrix product", "matmul", "decode", 2 * weight.bytes, "int8",
            (Access(weight, weight.bytes),), m=1, n=1, k=int(weight.bytes))
    bridge = _memory("bridge", 1e9, shared_ceiling_bytes_per_s=1e9)
    backing = replace(_memory("backing", 1e9, shared_ceiling_bytes_per_s=1e9), staged_through=("bridge",))
    hw = HardwareSpec("staged path", [_unit()], [bridge, backing]).validate()
    options = {"mapper": "ideal", "pin": {"weights": "backing"}}
    staged = evaluate(hw, _work(op), floor_boundary={}, **options)
    assert staged.physical_floor["resources"]["memory:bridge:shared"]["charged_work"] == 2 * weight.bytes
    priced = evaluate(hw, _work(op), exclude_terms=("staging",), **options)
    unstaged = evaluate(hw, _work(op), exclude_terms=("staging",), floor_boundary={}, **options)
    assert not any(key.startswith("memory:bridge:") for key in unstaged.physical_floor["resources"])
    assert unstaged.ops[0].bytes_by_level == priced.ops[0].bytes_by_level == {"backing": weight.bytes}
    assert unstaged.step_time_s == priced.step_time_s
    assert unstaged.chip_energy_j == priced.chip_energy_j


@pytest.mark.parametrize(("unlisted", "near", "expected_words", "expected_io"), [
    (128, 128, 256, 32_000),
    (896, 128, 1_024, 13_312),
    (None, 128, None, None),
])
def test_smith_finite_io_floor_counts_all_fast_state(unlisted, near, expected_words, expected_io):
    op = _product()
    fast = replace(_memory("near", 1e9, shared_ceiling_bytes_per_s=1e9), capacity_bytes=near)
    far = _memory("far", 100, read_ceiling_bytes_per_s=100, write_ceiling_bytes_per_s=60)
    hw = HardwareSpec("complete hierarchy", [_unit()], [fast, far],
                      meta={"fabric": {"logic": {"unlisted_fast_state_bytes": unlisted}}})
    credit = BoundaryCredit(Traffic(read_bytes=16))
    floor, _ = _floor(hw, op, {a.tensor.name: far for a in op.accesses}, credit=credit)
    ports = floor["resources"]
    assert ports["memory:far:read"]["charged_work"] == 8_192 - 16
    assert ports["memory:far:write"]["charged_work"] == 4_096
    if expected_words is None:
        assert "memory:far:gemm_io" not in ports
    else:
        term = ports["memory:far:gemm_io"]
        assert term["fast_words"] == expected_words
        assert term["required_work"] == term["charged_work"] == expected_io
        assert term["ceiling_per_s"] == 160
        assert floor["seconds"] == pytest.approx(expected_io / 160)


def test_unknown_boundary_credit_cannot_hide_finite_gemm_floor():
    storage = _memory("store", 100, shared_ceiling_bytes_per_s=100)
    hw = HardwareSpec("dense product", [_unit()], [storage],
                      meta={"fabric": {"logic": {"unlisted_fast_state_bytes": 256}}}).validate()
    workload = _work(_product())
    cold = evaluate(hw, workload, mapper="ideal", floor_boundary={}).physical_floor
    assert cold["limiting_resource"] == "memory:store:gemm_io"
    assert cold["seconds"] == 320
    credit = {"resources": {"memory:misspeled": {"write_credit_bytes": 1}}}
    with pytest.raises(ValueError, match=r"options\.floor_boundary\.resources\.memory:misspeled.*memory:store"):
        evaluate(hw, workload, mapper="ideal", floor_boundary=credit)


def test_boundary_credit_applies_only_to_compiled_movement():
    op = _product(4)
    store = _memory("store", 100, shared_ceiling_bytes_per_s=100)
    idle = replace(store, name="idle", link="idle")
    link = LinkModel("idle", "noc", 1.0, lanes=1, lane_rate_gbps=8e-7, wires_per_bit=1)
    hw = HardwareSpec("dense product", [_unit(operand_ingress_bytes_per_s=1e9)], [store, idle], {"idle": link})
    homes = {a.tensor.name: store for a in op.accesses}
    cold, _ = _floor(hw, op, homes)
    credit = boundary_credit({"resources": {"memory:idle": {"read_credit_bytes": 1},
                                          "link:idle": {"write_credit_bytes": 1},
                                          "intake:matrix": {"read_credit_bytes": 1}}})
    warm, _ = _floor(hw, op, homes, credit=credit)
    intake = "intake:matrix:read"
    assert warm["resources"][intake]["charged_work"] == cold["resources"][intake]["charged_work"] - 1
    # Intake credit may already supply the first operand word.
    assert warm["resources"].keys() == cold["resources"].keys() - {"causal:matrix"}
    assert warm["seconds"] == cold["seconds"]


def test_logic_intake_refuses_write_credit():
    op = _product(4)
    store = _memory("store", 100, shared_ceiling_bytes_per_s=100)
    hw = HardwareSpec("dense product", [_unit(operand_ingress_bytes_per_s=1e9)], [store])
    credit = boundary_credit({"resources": {"intake:matrix": {"write_credit_bytes": 1}}})
    with pytest.raises(ValueError, match=r"options\.floor_boundary\.resources\.intake:matrix\.write_credit_bytes"):
        _floor(hw, op, {a.tensor.name: store for a in op.accesses}, credit=credit)


@pytest.mark.parametrize(("boundary", "limiter", "seconds"), [
    ({"resources": {"memory:auxiliary": {"write_credit_bytes": 1}}}, "memory:store:gemm_io", 320),
    ({"resources": {"memory:store": {"write_credit_bytes": 1}}}, "memory:store:shared", 122.87),
    ({"write_credit_bytes": 1}, "memory:store:shared", 122.87),
])
def test_finite_gemm_requires_the_products_own_output(boundary, limiter, seconds):
    op = _product()
    aux = Tensor("auxiliary output", "activation", 32, "int8")
    clear = Op("clear auxiliary buffer", "vector", "decode", 0, "int8", (Access(aux, write_bytes=aux.bytes),))
    store = _memory("store", 100, shared_ceiling_bytes_per_s=100)
    other = replace(store, name="auxiliary", capacity_bytes=128)
    hw = HardwareSpec("dense product with auxiliary buffer", [_unit()], [other, store],
                      meta={"fabric": {"logic": {"unlisted_fast_state_bytes": 128}}})
    stage = StageFloor(hw, _work(clear, op), boundary_credit(boundary), ranks=1, staging=True, expert_aliases={})
    stage.record(clear, {aux.name: other}, set(), (), staging=False)
    stage.record(op, {a.tensor.name: store for a in op.accesses}, set(), [(hw.compute[0], op)], staging=False)
    for floor in (stage.result(), stage.kernel([op.name])):
        assert floor["limiting_resource"] == limiter
        assert floor["seconds"] == pytest.approx(seconds)


def test_smith_cut_can_be_bypassed_or_have_in_stage_operand_producer():
    op = _product()
    first = Op("local generator", "vector", "decode", 0, "int8",
               (Access(op.accesses[0].tensor, write_bytes=op.accesses[0].tensor.bytes),))
    cache = _memory("stage", 100, shared_ceiling_bytes_per_s=100)
    far = replace(_memory("backing", 100, shared_ceiling_bytes_per_s=100), staged_through=("stage",))
    isolated = _memory("spill store", 100, shared_ceiling_bytes_per_s=100)
    meta = {"fabric": {"logic": {"unlisted_fast_state_bytes": 256}}}
    homes = {a.tensor.name: far for a in op.accesses}
    for tiers, staging, before, ranks, expected in (
        ([cache, far], True, (), 1, True),
        ([cache, far], False, (), 1, False),
        ([cache, far, isolated], True, (), 1, False),
        ([cache, far], True, (first,), 1, False),
        ([cache, far], True, (), 2, False),
    ):
        hw = HardwareSpec("spill alternatives", [_unit()], tiers, meta=meta)
        floor, _ = _floor(hw, op, homes, staging=staging, previous=before, ranks=ranks)
        assert ("memory:stage:gemm_io" in floor["resources"]) is expected
        if before or ranks > 1:
            assert not any("gemm_io" in key for key in floor["resources"])


# Status of each shipped example on the HotSpot path: feasibility, metrics scope
# and thermal status. A change in any of them must be a stated model change.
# With DRAM device energy and lane standby and DQ power counted, most designs
# have complete package power and are checked against the junction limit.
# Designs that still lack a package power input keep nominal service timing
# and must name the missing input.
NOMINAL = ("feasible", "nominal timing at stated service ceilings", "unchecked")
ESTIMATED = ("feasible", "estimated", "within modeled junction limit")
# Package power is complete, but timing still rests on a stated service ceiling.
CHECKED_NOMINAL = ("feasible", "nominal timing at stated service ceilings", "within modeled junction limit")
EXPECTED_STATUS = {
    'board_endpoint_range': CHECKED_NOMINAL,
    'bf16_mesh64': ESTIMATED,
    'carrier_hbm_decode': ESTIMATED,
    'causal_attention': ESTIMATED,
    'clock_domains': ESTIMATED,
    'direct_dram_decode': ESTIMATED,
    'fullstack_reference': ('feasible', 'assumed package boundary', None),
    'hbm_decode': ESTIMATED,
    'hbm_floorplan_decode': ESTIMATED,
    'hbm_floorplan_fast_bus_decode': ESTIMATED,
    'hbm_mapping_decode': ESTIMATED,
    'hbm_poor_floorplan_decode': ESTIMATED,
    'hbm_poor_floorplan_fast_bus_decode': ESTIMATED,
    'hbm_striping': ESTIMATED,
    'hbm_temperature_refresh': ESTIMATED,
    'hbm_transient': ESTIMATED,
    'host_dispatch': ESTIMATED,
    'inkling_2_mini_decode': ESTIMATED,
    'inkling_2_mini_prefill': ESTIMATED,
    'layer_pipeline_decode': ('feasible', 'assumed package boundary', 'assumed package boundary'),
    'leaf_spine_network': ('feasible', 'conditional package-network estimate', 'within modeled junction limit'),
    'lpddr_controller': ESTIMATED,
    'lpddr_prefill': ESTIMATED,
    'marginal_switch': ESTIMATED,
    # Stated power-density envelopes check these dies without a junction model.
    'network_pair_legacy': ('feasible', 'estimated', None),
    'network_pair_named': ('feasible', 'conditional package-network estimate', None),
    'on_die_tagged_cache': ESTIMATED,
    'package_network': ('feasible', 'conditional package-network estimate', 'within modeled junction limit'),
    'package_scaleup_decode': ESTIMATED,
    'power_delivery': ESTIMATED,
    'qwen3_8b_decode': ESTIMATED,
    'qwen3_8b_prefill': ESTIMATED,
    'qwen4_35b_a3b_decode': ESTIMATED,
    'qwen4_35b_a3b_prefill': ESTIMATED,
    'rate_a100_attention': ('feasible', 'estimated', None),
    'rate_attention': ('feasible', 'estimated', None),
    'rate_h200_attention': ('feasible', 'estimated', None),
    'rate_mixed_attention': ESTIMATED,
    'sram_mesh_decode': ('feasible', 'assumed package boundary', 'assumed package boundary'),
    'sram_striping': ESTIMATED,
    'staged_hbm_decode': ESTIMATED,
    'transformer_training': ('feasible', 'estimated', None),
    'vector_bank': ESTIMATED,
    'wafer_decode': ESTIMATED,
    'fabric_speculative_decode': ESTIMATED,
    'hbm_decode_llama3b': ESTIMATED,
    'intel_gaudi3_decode': NOMINAL,
    'rate_cerebras_wse3_attention': NOMINAL,
    'rate_groq_tsp_attention': (NOMINAL[0], NOMINAL[1], None),
    'tenstorrent_wormhole_n150_decode': NOMINAL,
    'aws_trainium2_decode': NOMINAL,
    # Thermal is excluded by the caller, so the throughput is a labeled counterfactual.
    'hbm_decode_marginal': ('feasible', 'nominal counterfactual', 'counterfactual: thermal excluded'),
}
# Thermal statuses that only a HotSpot solve can give. A thermal exclusion reads the same with or without HotSpot.
HOTSPOT_STATUSES = {"within modeled junction limit", "assumed package boundary"}
# Infeasible examples and the condition each must name.
INFEASIBLE_BECAUSE = {
    'hbm_transient': "copper links logic_controller_to_bank cannot hold the installed lane rate",
}


def _floor_is_bounded(result, stem):
    status, scope, thermal = EXPECTED_STATUS[stem]
    if "constraints" not in result:
        assert result["results"]["feasibility_status"] == status
        for stage in result["stages"]:
            assert 0 < stage["constraints"]["physical_floor"]["seconds"] <= stage["seconds_per_call"]
        return
    constraints = result["constraints"]
    metrics = result["results"]
    if ((not hotspot.available() and thermal in HOTSPOT_STATUSES)
            or (not accelforge_available() and stem == "rate_mixed_attention")):
        # The table states the HotSpot path (and, for the mixed-rate example, the native mapping). Without them a
        # design takes the power-density screen or the analytic mapper, whose scope is its own, so only the
        # feasibility and the floor bounds below are checked.
        assert hotspot.available() or (constraints.get("thermal") or {}).get("status") != "within modeled junction limit"
        scope, thermal = metrics["metrics_scope"], (constraints.get("thermal") or {}).get("status")
        if thermal == "unchecked":
            assert constraints["thermal"]["reason"]
            thermal = None
    else:
        assert metrics["metrics_scope"] == scope
        assert (constraints.get("thermal") or {}).get("status") == thermal
    assert {True: "feasible", False: "infeasible", None: "unverified"}[metrics["feasible"]] == status
    # An infeasible design names its limiting condition in the same record.
    assert metrics["feasible"] is not False or metrics["infeasibility_reasons"]
    if result.get("kind") == "partial":
        assert metrics["tokens_per_s"] is None and metrics["system_energy_j"] is None
        assert metrics["chip_energy_j"] is None and metrics.get("tokens_per_j") is None
        assert status == "unverified" and metrics["step_time_s"] is None
        assert constraints["indexed_gathers"] and constraints["unpriced_operations"]
        assert constraints["memory_completion"]["missing"]
        return
    if status == "unverified":
        assert metrics["tokens_per_s"] is None and metrics["tokens_per_j"] is None
    else:
        assert metrics["tokens_per_s"] > 0
    if status == "infeasible":
        assert any(INFEASIBLE_BECAUSE[stem] in reason for reason in metrics["infeasibility_reasons"])
    if thermal == "unchecked":
        # The record names the package input that keeps the junction check from running.
        assert re.search(r"missing |not stated", constraints["thermal"]["reason"])
    if thermal == "within modeled junction limit":
        # A checked junction needs complete package power, so energy per token is reported.
        assert constraints["thermal"]["margin_c"] > 0
        assert metrics["tokens_per_j"] > 0
    if scope == "estimated":
        assert metrics["tokens_per_j"] > 0
    stages = constraints.get("stage_constraints") or [
        {"constraints": constraints, "seconds": result["results"]["step_time_s"]},
    ]
    for stage in stages:
        record = stage["constraints"]["physical_floor"]
        floor = record["seconds"]
        if stem in {"rate_cerebras_wse3_attention", "rate_groq_tsp_attention", "tenstorrent_wormhole_n150_decode",
                    "aws_trainium2_decode"}:
            assert floor is None
            assert all(row["seconds"] is None for row in record.get("resources", {}).values())
            assert stage["seconds"] > 0
        else:
            assert 0 < floor <= stage["seconds"]
            # The reported floor is the binding resource's own interval.
            limiter = record["resources"][record["limiting_resource"]]
            assert limiter["seconds"] == pytest.approx(floor)


@pytest.mark.parametrize("design", [
    _design_param(path) for path in sorted(DESIGNS.glob("*.yaml")) if path not in LARGE_FLOOR_DESIGNS
] + [_design_param(Path(__file__).parent / "fixtures/board_endpoint_range.yaml")])
def test_physical_floor_is_at_most_evaluated_design_time(design, request):
    if design.stem != "hbm_transient":
        request.getfixturevalue("compact_package_mesh")
    result = evaluate_config(design)
    _floor_is_bounded(result, design.stem)
    if design.stem == "hbm_transient":
        copper = result["constraints"]["thermal"]["copper_links"]
        assert copper["policy"] == "throttle"
        assert "logic_controller_to_bank" in copper["links_below_installed_rate"]
        for row in copper["routes"]:
            assert row["lane_rate_gbps"] == min(row["installed_lane_rate_gbps"], row["sustainable_lane_rate_gbps"])


@needs_hotspot
def test_fixed_copper_rate_rejects_the_same_hot_route():
    config = yaml.safe_load((DESIGNS / "hbm_transient.yaml").read_text())
    config["hardware"]["thermal"]["policy"] = "reject"
    result = evaluate_config(config, config_dir=DESIGNS)
    thermal = result["constraints"]["thermal"]
    assert thermal["margin_c"] > 0
    assert thermal["copper_links"]["status"] == "infeasible lane rate"
    assert result["results"]["feasible"] is False
    assert any(INFEASIBLE_BECAUSE["hbm_transient"] in reason for reason in result["results"]["infeasibility_reasons"])


@pytest.mark.parametrize("design", [_design_param(path) for path in sorted(LARGE_FLOOR_DESIGNS)])
@pytest.mark.usefixtures("compact_package_mesh")
def test_compact_physical_floor_is_at_most_evaluated_design_time(design):
    config = compact_prefill(design) if long_prefill(design) else compact_decode(design)
    result = evaluate_config(config)
    _floor_is_bounded(result, design.stem)
    if design.stem == "wafer_decode" and hotspot.available():
        from vlsr.presets import preset_path

        thermal = result["constraints"]["thermal"]
        assert thermal["margin_c"] > 0
        assert set(thermal["junction_bound"]["placement_by_reticle"].values()) == {"striped_banks"}
        # Concentrating the full reticle load into one compute tile exceeds the sampled range.
        cooling = yaml.safe_load(preset_path("fabric_wafer_sram").read_text())["cooling"]
        for zone in cooling["wafer_zones"]:
            zone["source_tiles_per_reticle"] = "compute_banks"
        config["hardware"] = {
            "extends": "fabric_wafer_sram", "cooling": cooling,
            "asserted": {
                f"links.fabric_between.{field}": {
                    "value": value, "scope": "links.fabric_between", "source": "Synthetic wafer thermal test link."
                }
                for field, value in (("energy_pj_per_bit", 1.0), ("activity", 0.5), ("leakage_w_per_lane", 1e-6))
            },
        }
        result = evaluate_config(config)
        assert result["results"]["feasible"] is False
        assert result["constraints"]["thermal"]["status"] == "outside leakage characterization"
        # The installed clocked banks heat the wafer even for the compact decode.
        # The conservative bank-tile envelope extends past the sampled leakage range.
        points, _, _ = logic_curve()
        assert result["constraints"]["thermal"]["junction_temperature_upper_c"] > points[-1][0]


def test_console_and_json_use_the_same_stage_floor(tmp_path, capsys, compact_package_mesh):
    result_file = tmp_path / "result.json"
    design = DESIGNS / "staged_hbm_decode.yaml"
    assert main(["design", str(design), "--json-out", str(result_file), "--detail"]) == 0
    console = capsys.readouterr().out
    data = json.loads(result_file.read_text())
    floor = data["constraints"]["physical_floor"]
    displayed = re.search(r"Physical floor ([\d.e+-]+) s per call \(([^\n]*)\)$", console, re.MULTILINE)
    assert float(displayed[1]) == pytest.approx(floor["seconds"], rel=1e-8)
    assert displayed[2].endswith(floor["resources"][floor["limiting_resource"]]["direction"])
    for path in floor["weight_delivery"]:
        for field, printed in (("installed_supply_bytes_per_s", "installed"),
                               ("logic_intake_bytes_per_s", "logic intake"),
                               ("effective_bytes_per_s", "effective ceiling")):
            assert f"{printed} {path[field] / 1e9:.9g} GB/s" in console
    assert any(row["physical_floor"] for row in data["report"]["ops"])


def check_serving_transfer_floor(tmp_path, capsys, model):
    cfg = {
        "pools": {"prepare": {"hardware": "fabric_hbm"}, "generate": {"hardware": "fabric_hbm"}},
        "stages": [
            {"name": name, "pool": name, "workload": {"model": str(model), "phase": phase,
                                                     "batch": 1, "context": 8, "parallelism": {"tp": 2}}}
            for name, phase in (("prepare", "prefill"), ("generate", "decode"))
        ],
        "links": {"payload": {"attachment": "test_board_transport", "lanes": 8, "lane_gbps": 45}},
        "transfers": [{"from": "prepare", "to": "generate", "tensor": "kv_cache", "link": "payload", "overlap": True}],
        "schedule": {"policy": "pipeline"},
    }
    cfg_path = tmp_path / "design.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    result_file = tmp_path / "result.json"
    assert main(["design", str(cfg_path), "--json-out", str(result_file)]) == 0
    results = json.loads(result_file.read_text())
    for stage in results["stages"]:
        floor = stage["constraints"]["physical_floor"]
        assert 0 < floor["seconds"] <= stage["seconds_per_call"]
    transfer = results["transfers"][0]
    floor = transfer["physical_floor"]
    assert 0 < floor["seconds"] * transfer["calls_per_request"] <= transfer["seconds_per_request"]
    wire = floor["resources"]["link:payload:prepare>generate:send"]
    assert wire["seconds"] == transfer["bytes_per_call"] / transfer["bandwidth_bytes_per_s"]
    source = floor["resources"]["source:adapter:payload:send"]
    adapter = transfer["source_adapter"]
    assert 0 < adapter["effective_bandwidth_bytes_per_s"] <= adapter["bandwidth_bytes_per_s"]
    assert source["ceiling_per_s"] == 2 * adapter["effective_bandwidth_bytes_per_s"]
    assert any(key.startswith("target:memory:") and key.endswith(":write") for key in floor["resources"])
    console = capsys.readouterr().out
    assert f"Physical floor {floor['seconds']:.9g} s per call" in console


def test_serving_transfer_floor_uses_compiled_copy_and_wire_legs(tmp_path, capsys, compact_package_mesh):
    check_serving_transfer_floor(tmp_path, capsys, COMPACT_DECODER)


@pytest.mark.parametrize("accesses,commands", [
    # One 20-bit (2.5 B) GDDR6 column command per 32-byte write burst, per access.
    ({"a": Traffic(write_bytes=16), "b": Traffic(write_bytes=16)}, 5.0),
    ({"a": Traffic(write_bytes=80)}, 7.5),
    ({"a": Traffic(write_bytes=32)}, 2.5),
    # Reads move the whole 64-byte read unit, two commands.
    ({"a": Traffic(read_bytes=16)}, 5.0),
    ({"a": Traffic(read_bytes=16), "b": Traffic(read_bytes=64)}, 10.0),
])
def test_floor_charges_whole_column_commands_per_access(accesses, commands):
    from vlsr.dram_timing import untimed_request_bytes
    from vlsr.physical_floor import transfer_memory_floor
    from vlsr.run import load_hw

    hw = load_hw("tenstorrent_blackhole_p150")
    tier = next(tier for tier in hw.memory if tier.name == "gddr6")
    rows = transfer_memory_floor(hw, {"gddr6": accesses})
    row = rows["link:gddr6_ca:write"]
    assert row["carries"] == "commands"
    assert row["required_work"] == pytest.approx(commands, rel=1e-12)
    # The timed route issues the same commands for each access.
    assert sum(untimed_request_bytes(tier, access.read_bytes, (), access.write_bytes)
               for access in accesses.values()) == pytest.approx(commands, rel=1e-12)


def test_floor_charges_whole_host_packets_per_read_access():
    from vlsr.physical_floor import transfer_memory_floor
    from vlsr.run import load_hw

    hw = load_hw("nvidia_a100_sxm4_80gb")
    rows = transfer_memory_floor(hw, {"hbm": {"a": Traffic(read_bytes=16), "b": Traffic(read_bytes=16)}})
    # Each 16-byte read is one 8-byte SM request packet and one 64-byte read unit, two 2-byte commands.
    assert rows["link:hbm_column_ca:write"]["required_work"] == pytest.approx(8.0, rel=1e-12)
    assert rows["link:l2_crossbar:write"]["required_work"] == pytest.approx(16.0, rel=1e-12)


def test_floor_reports_an_unstated_host_packet_on_reads():
    from vlsr.physical_floor import summarize, transfer_memory_floor
    from vlsr.run import load_hw

    field = "memory.gddr6.controller_pipeline.host_request_bytes"
    hw = load_hw("tenstorrent_blackhole_p150")
    stated = transfer_memory_floor(hw, {"gddr6": {"a": Traffic(read_bytes=64)}})
    # One header-only 64-byte NoC request for the single response packet.
    assert stated["link:dram_noc:write"]["required_work"] == pytest.approx(64.0, rel=1e-12)
    assert "missing" not in summarize(stated, scope="test")

    level = next(level for level in hw.memory if level.name == "gddr6")
    controller = {key: value for key, value in level.controller_pipeline.items() if key != "host_request_bytes"}
    hw = replace(hw, memory=[replace(level, controller_pipeline=controller) if level.name == "gddr6" else level
                             for level in hw.memory])
    # The framed hop states its own read request: one header-only packet.
    framed = transfer_memory_floor(hw, {"gddr6": {"a": Traffic(read_bytes=64)}})
    assert framed["link:dram_noc:write"]["required_work"] == pytest.approx(64.0, rel=1e-12)
    assert "missing" not in summarize(framed, scope="test")
    # Without the packet field and without framing the request size is unstated.
    hw = replace(hw, links={**hw.links, "dram_noc": replace(hw.link("dram_noc"), packet_header_bytes=None,
                                                            max_packet_payload_bytes=None)})
    reads = transfer_memory_floor(hw, {"gddr6": {"a": Traffic(read_bytes=64)}})
    assert "link:dram_noc:write" not in reads
    assert field in reads["link:dram_noc:read"]["missing"]
    assert summarize(reads, scope="test")["missing"] == [field]
    writes = transfer_memory_floor(hw, {"gddr6": {"a": Traffic(write_bytes=64)}})
    assert "missing" not in summarize(writes, scope="test")


@pytest.mark.parametrize("direction,volume", [("read", 64), ("read", 40000), ("write", 16), ("write", 40000)])
def test_floor_counts_noc_packet_headers_in_both_directions(direction, volume):
    from vlsr.physical_floor import transfer_memory_floor
    from vlsr.run import load_hw

    hw = load_hw("tenstorrent_blackhole_p150")
    rows = transfer_memory_floor(hw, {"gddr6": {"a": Traffic(**{f"{direction}_bytes": volume})}})
    # Each packet carries at most 256 64-byte data flits behind one 64-byte header flit.
    headers = 64 * -(-volume // 16384)
    other = "write" if direction == "read" else "read"
    assert rows[f"link:dram_noc:{direction}"]["required_work"] == pytest.approx(volume + headers, rel=1e-12)
    if direction == "read":
        # One header-only request per response packet travels toward the DRAM tile.
        assert rows["link:dram_noc:write"]["required_work"] == pytest.approx(headers, rel=1e-12)
    else:
        assert f"link:dram_noc:{other}" not in rows
    # The GDDR6 data pins carry no NoC header.
    assert rows[f"link:gddr6_dq:{direction}"]["required_work"] == pytest.approx(
        rows[f"memory:gddr6:{direction}"]["required_work"], rel=1e-12)


def test_unstated_host_packet_is_missing_in_energy_and_floor_outputs(tmp_path, capsys):
    # The p150 preset without its NoC header estimate: a column-command tier with a host request hop.
    field = "memory.gddr6.controller_pipeline.host_request_bytes"
    preset = Path(__file__).resolve().parents[1] / "vlsr/presets/hw/real/tenstorrent_blackhole_p150.yaml"
    text, lines = re.subn(r"\n *# One header-only 64-byte NoC read request[^\n]*\n *host_request_bytes: 64\n", "\n",
                          preset.read_text())
    text, blocks = re.subn(r"\n      controller_pipeline\.host_request_bytes:\n(?:        [^\n]*\n)+", "\n", text)
    assert lines == blocks == 1
    # A framed hop states its read request as one header, so the NoC framing goes as well.
    text, framing = re.subn(r"(?m)^    (?:packet_header_bytes: 64|max_packet_payload_bytes: 16384)\n", "", text)
    text, framing_blocks = re.subn(
        r"(?m)^      (?:packet_header_bytes|max_packet_payload_bytes):\n(?:        [^\n]*\n)+", "", text)
    assert framing == framing_blocks == 2
    # The link-attribution disclosure is bound to the installed links, which this copy edits.
    text, attribution = re.subn(r"(?m)^  meta\.thermal_attribution\.link_die_fraction:\n(?:    [^\n]*\n)+", "", text)
    assert attribution == 1
    hardware = tmp_path / "p150.yaml"
    hardware.write_text(text)
    model = Path(__file__).resolve().parents[1] / "examples/models/Llama-3.2-1B.config.json"
    cfg_path = tmp_path / "design.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "hardware": str(hardware), "options": {"mapper": "analytic"},
        "workload": {"model": str(model), "phase": "decode", "batch": 1, "context": 4096}}))
    result_file = tmp_path / "result.json"
    assert main(["design", str(cfg_path), "--offline", "--json-out", str(result_file)]) == 0
    console = capsys.readouterr().out
    data = json.loads(result_file.read_text())
    constraints = data["constraints"]
    assert field in constraints["metric_coverage"]["dynamic_energy"]
    assert field in constraints["physical_floor"]["missing"]
    assert constraints["physical_floor"]["seconds"] > 0
    # The preset charges its idle, so the console names the missing inputs of the whole step energy.
    energy = next(line for line in console.splitlines() if line.strip().startswith("Missing energy inputs:"))
    assert energy.split(":", 1)[1].strip().split(", ") == constraints["metric_coverage"]["step_energy"]
    assert field in constraints["metric_coverage"]["step_energy"]
    floor = next(line for line in console.splitlines() if line.strip().startswith("Physical floor lacks:"))
    assert floor.split(":", 1)[1].strip().split(", ") == constraints["physical_floor"]["missing"]


def test_floor_writes_do_not_visit_a_read_only_staging_tier():
    from vlsr.physical_floor import transfer_memory_floor
    from vlsr.run import load_hw

    hw = load_hw("amd_mi300x")
    reads = transfer_memory_floor(hw, {"hbm3": {"a": Traffic(read_bytes=4096)}})
    writes = transfer_memory_floor(hw, {"hbm3": {"a": Traffic(write_bytes=4096)}})
    assert reads["memory:infinity_cache:write"]["required_work"] == 4096
    assert reads["memory:infinity_cache:read"]["required_work"] == 4096
    assert not any(key.startswith("memory:infinity_cache") for key in writes)
    assert writes["memory:l2:write"]["required_work"] == writes["memory:l2:read"]["required_work"] == 4096


def test_equal_time_floor_resources_name_payload_ports_before_commands():
    from vlsr.physical_floor import summarize

    def row(resource, direction, seconds, **extra):
        return {"resource": resource, "direction": direction, "seconds": seconds, **extra}

    rows = {
        "link:ca:write": row("link:ca", "write", 2.0, carries="commands"),
        "link:dq:shared": row("link:dq", "shared", 2.0),
        "link:noc:read": row("link:noc", "read", 1.0),
    }
    for order in (rows, dict(reversed(rows.items()))):
        floor = summarize(order, scope="test")
        assert floor["limiting_resource"] == "link:dq:shared"
        assert floor["tied_resources"] == ["link:ca:write"]
    # Payload ports keep the route order: the memory array the route adds first leads.
    floor = summarize({"memory:hbm:read": row("memory:hbm", "read", 2.0), **rows}, scope="test")
    assert floor["limiting_resource"] == "memory:hbm:read"
    assert floor["tied_resources"] == ["link:dq:shared", "link:ca:write"]
    # The shared and read limits of one port are a single binding.
    port = summarize({**rows, "link:dq:read": row("link:dq", "read", 2.0)}, scope="test")
    assert (port["limiting_resource"], port["tied_resources"]) == ("link:dq:shared", ["link:ca:write"])
    alone = summarize({"link:noc:read": rows["link:noc:read"]}, scope="test")
    assert alone["limiting_resource"] == "link:noc:read" and "tied_resources" not in alone


def test_floor_reports_an_unstated_request_packet_on_an_untimed_route():
    from vlsr.physical_floor import summarize, transfer_memory_floor
    from vlsr.run import load_hw

    import dataclasses

    field = "memory.infinity_cache.controller_pipeline.request_bytes"
    hw = load_hw("amd_mi300x")
    level = next(level for level in hw.memory if level.name == "infinity_cache")
    controller = {key: value for key, value in level.controller_pipeline.items() if key != "request_bytes"}
    hw = dataclasses.replace(hw, memory=[dataclasses.replace(item, controller_pipeline=controller)
                                         if item.name == "infinity_cache" else item for item in hw.memory])
    reads = transfer_memory_floor(hw, {"infinity_cache": {"a": Traffic(read_bytes=4096)}})
    # No request work is counted toward the IOD, and the data direction names the open packet.
    assert "link:iod_xcd:write" not in reads
    assert field in reads["link:iod_xcd:read"]["missing"]
    assert field in reads["memory:infinity_cache:read"]["missing"]
    assert summarize(reads, scope="test")["missing"] == [field]
    writes = transfer_memory_floor(hw, {"infinity_cache": {"a": Traffic(write_bytes=4096)}})
    assert "missing" not in summarize(writes, scope="test")
    stated = load_hw("amd_mi300x", overrides={"memory.infinity_cache.controller_pipeline": {"request_bytes": 64,
                                                                                          "source": "test"}})
    closed = transfer_memory_floor(stated, {"infinity_cache": {"a": Traffic(read_bytes=4096)}})
    assert closed["link:iod_xcd:write"]["required_work"] == pytest.approx(4096 / 64 * 64, rel=1e-12)
    assert "missing" not in summarize(closed, scope="test")


@pytest.mark.parametrize("preset,link", [("intel_gaudi3", "engine_fabric"), ("nvidia_b200", "l2_crossbar")])
def test_floor_charges_the_estimated_engine_fabric_rate(preset, link):
    from vlsr.physical_floor import summarize, transfer_memory_floor
    from vlsr.run import load_hw

    hw = load_hw(preset)
    rate = hw.link(link).bandwidth_bytes_per_s
    for direction in ("read", "write"):
        rows = transfer_memory_floor(hw, {"hbm": {"a": Traffic(**{f"{direction}_bytes": 4096})}})
        row = rows[f"link:{link}:{direction}"]
        # The fabric carries the payload at its estimated rate: its work and its time are counted.
        assert row["required_work"] == 4096 and row["seconds"] == pytest.approx(4096 / rate, rel=1e-12)
        assert f"links.{link}.bandwidth" not in row.get("missing", ())
        assert f"links.{link}.bandwidth" not in summarize(rows, scope="test").get("missing", ())

"""Native GEMM mapping through the design evaluator and its resource ledger."""

from dataclasses import replace
import json

import pytest
import yaml

from vlsr.cli import main
from vlsr.design import evaluate_config
from vlsr.evaluate import evaluate, structural_kind
from vlsr.ir import Access, Op, Tensor
from vlsr.mappers import CapacityError
from vlsr.mappers.accelforge import ACCELFORGE_COMMIT, accelforge_available
from vlsr.run import save_workload
from test_evaluate_helpers import gemm, toy_hw, wl_of

try:
    from vlsr.engine_behaviour import ENGINE_BEHAVIOUR
except ImportError:       # an engine without the version module predates every numbered change
    ENGINE_BEHAVIOUR = 1


pytestmark = pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")


def _hardware(*, count=1, shape=(4, 4), size=16384, staging=0, ingress=1e15):
    hw = toy_hw()
    matrix = replace(hw.compute[0], count=count, shape=shape, split_reduction=False,
                     fold_pipelining="pipelined", weight_load_mode="broadcast",
                     weight_load_pj_per_pe={"bf16": 0.25}, operand_ingress_bytes_per_s=ingress)
    local = replace(hw.memory[0], technology="sram", capacity_bytes=size)
    external = hw.memory[1]
    if staging:
        external = replace(external, staged_through=(local.name,), staging_buffer_bytes={local.name: staging})
    return replace(hw, compute=[matrix, hw.compute[1]], memory=[local, external],
                   meta={**hw.meta, "residency": {"bank_regions": {local.name: count},
                                                  "bank_stripe_bytes": {local.name: 8 * count}}})


def _evaluate(hardware, ops, mapper="accelforge", **options):
    return evaluate(hardware, wl_of(ops), mapper=mapper, **options)


def _pin_to_external(op):
    return {access.tensor.name: "dram" for access in op.accesses}


def _actions(plan, component, role, verb):
    return sum(action.count for action in plan.native_actions if
               (action.component, action.operand, action.action) == (component, role, verb))


def test_one_fold_agrees_with_analytic_in_shared_ledger():
    hw = _hardware()
    op = gemm("projection", 8, 4, 4)
    # Compare the mapper service ledgers without adding memory path completion.
    analytic, native = [_evaluate(hw, [op], mapper, include_latency=False).ops[0]
                        for mapper in ("analytic", "accelforge")]
    assert native.time_s == analytic.time_s == pytest.approx(14e-9)
    assert native.bytes_by_level == analytic.bytes_by_level == {"sram": 160}
    assert native.energy_by_component == analytic.energy_by_component
    plan = native.tile_plans[op.name]
    assert plan.tile == {"m": 8, "n": 4, "k": 4}
    assert _actions(plan, "sram", "A", "read") == 8 * 4 * 16
    assert _actions(plan, "sram", "B", "read") == 4 * 4 * 16
    assert _actions(plan, "sram", "Z", "write") == 8 * 4 * 16
    assert _actions(plan, "Mac", None, "compute") == 8 * 4 * 4
    assert native.energy_by_component["compute:mxu"] == pytest.approx((128 + 16 * 0.25) * 1e-12)


def test_logic_intake_changes_service_for_both_mappers():
    op = gemm("projection", 8, 4, 4)
    for mapper in ("analytic", "accelforge"):
        fast, slow = [_evaluate(_hardware(ingress=rate), [op], mapper, include_latency=False).ops[0]
                      for rate in (1e15, 1e3)]
        assert fast.time_s == pytest.approx(14e-9)
        assert slow.time_s == pytest.approx(96 / 1e3)
        assert fast.energy_by_component == slow.energy_by_component
        if mapper == "accelforge":
            assert fast.tile_plans[op.name] == slow.tile_plans[op.name]
            assert slow.bound_by == "logic_ingress:mxu"
            assert slow.operand_ingress["mxu"]["bytes"] == 96
            assert slow.operand_ingress["mxu"]["active_bytes_per_s"] == 1e3


def test_fused_indexed_read_keeps_its_intake_with_a_tiled_contraction():
    hw = _hardware(ingress=1e3)
    projection = gemm("projection", 8, 4, 4, deps=("lookup",))
    table = Tensor("table", "embedding_table", 2**20, "bf16")
    idx = Tensor("indices", "activation", 32, "int32", address_index=True)
    operand = projection.accesses[1].tensor
    lookup = Op("lookup", "gather", "decode", 0.0, "bf16",
                (Access(table, read_bytes=operand.bytes), Access(idx, read_bytes=idx.bytes),
                 Access(operand, write_bytes=operand.bytes)),
                gather_rows=8, gather_row_bytes=8)
    fused = [replace(op, fusion_group="gemm_epilogue") for op in (lookup, projection)]
    for mapper in ("analytic", "accelforge"):
        options = dict(mapper=mapper, include_latency=False, unit_for={"gather": "mxu"})
        result, = _evaluate(hw, fused, **options).ops
        assert result.ops == [lookup.name, projection.name]
        if mapper == "accelforge":
            assert projection.name in result.mapping_fallbacks
        assert result.terms_s["compute:mxu"] == pytest.approx(14e-9)
        # GEMM reads 96 B, and the lookup reads 64 B of rows plus 32 B of indices.
        assert result.operand_ingress["mxu"]["bytes"] == 192
        assert result.terms_s["logic_ingress:mxu"] == pytest.approx(192 / 1e3)
        assert result.time_s == pytest.approx(192 / 1e3)


def test_partial_wave_uses_only_occupied_bank_ports():
    op = gemm("projection", 4, 4, 4)
    report = _evaluate(_hardware(count=4, ingress=4e3), [op]).ops[0]
    plan = report.tile_plans[op.name]
    assert plan.active_banks == 1
    assert report.operand_ingress["mxu"]["installed_bytes_per_s"] == 4e3
    assert report.operand_ingress["mxu"]["active_bytes_per_s"] == 1e3
    assert report.terms_s["logic_ingress:mxu"] == pytest.approx(64 / 1e3)


def test_bank_local_sram_service_is_invariant_to_idle_arrays():
    op = gemm("projection", 4, 4, 4)
    times = []
    for count in (1, 4):
        hardware = _hardware(count=count)
        local = replace(hardware.memory[0], scope="per_unit", bandwidth_bytes_per_s=1000)
        hardware = replace(hardware, compute=hardware.compute[:1], memory=[local, hardware.memory[1]])
        result = _evaluate(hardware, [op]).ops[0]

        assert result.tile_plans[op.name].active_banks == 1
        assert result.bytes_by_level == {"sram": 96}
        assert result.bound_by == "memory:sram"
        assert result.time_s == result.terms_s["memory:sram"] == pytest.approx(0.096)
        times.append(result.time_s)
    assert times[0] == times[1]


def test_bank_local_sram_uses_the_busiest_bank_with_directional_service():
    op = gemm("projection", 4, 5, 4)
    hardware = _hardware(count=4)
    local = replace(hardware.memory[0], scope="per_unit", bandwidth_bytes_per_s=1000,
                    stream_efficiency_read=0.5, stream_efficiency_write=1.0)
    hardware = replace(hardware, compute=hardware.compute[:1], memory=[local, hardware.memory[1]])
    result = _evaluate(hardware, [op]).ops[0]

    assert result.tile_plans[op.name].active_banks == 2
    assert result.bytes_by_level == {"sram": 144}
    # The full panel reads 64 B and writes 32 B. The shorter panel
    # runs on another bank and takes less time at the same rates.
    assert result.terms_s["memory:sram"] == pytest.approx(64 / 500 + 32 / 1000)


def test_tail_panel_carries_only_its_valid_weight_elements():
    op = gemm("projection", 1, 5, 4)
    report = _evaluate(_hardware(count=2, ingress=2e3), [op]).ops[0]
    plan = report.tile_plans[op.name]
    assert plan.active_banks == 2 and plan.waves == 1
    assert _actions(plan, "sram", "B", "read") == 4 * 5 * 16
    assert plan.ingress_bytes == 2 * 8 + 40
    assert report.terms_s["logic_ingress:mxu"] == pytest.approx((8 + 32) / 1e3)


@pytest.mark.parametrize("shape, written, loads", [((1, 1, 1), 1, 1), ((1, 5, 4), 20, 2)])
def test_broadcast_energy_charges_the_native_register_values(shape, written, loads):
    op = gemm("projection", *shape)
    result = _evaluate(_hardware(count=2), [op]).ops[0]
    register = result.stationary_register_loads[op.name]
    assert register["native_operand_values_written"] == written
    assert register["physical_tile_loads"] == loads
    assert register["charged_writes"] == written
    assert register["energy_j"] == pytest.approx(written * 0.25e-12)
    assert result.energy_by_component["compute:mxu"] == pytest.approx(op.flops / 2 * 1e-12 + register["energy_j"])


def test_initial_output_read_retains_analytic_intake():
    op = gemm("projection", 8, 4, 4)
    output = op.accesses[-1]
    op = replace(op, accesses=(*op.accesses[:-1], replace(output, read_bytes=output.write_bytes)))
    hw = _hardware(ingress=1e3)
    analytic, selected = [_evaluate(hw, [op], mapper).ops[0] for mapper in ("analytic", "accelforge")]
    assert selected.mapper == analytic.mapper == "analytic"
    assert selected.mapping_fallbacks and not selected.tile_plans
    assert selected.time_s == analytic.time_s == pytest.approx(160 / 1e3)


def test_staged_attention_reserves_scratch_before_unrelated_pins():
    q, k, v, output = [Tensor(name, "activation", 512, "bf16") for name in ("q", "k", "v", "output")]
    scores, probability = [Tensor(name, "activation", 512, "bf16", transient=True)
                           for name in ("scores", "probability")]
    group = "block.attention"

    def product(name, left, right, result):
        return Op(name, "matmul", "decode", 2 * 16**3, "bf16",
                  (Access(left, 512), Access(right, 512), Access(result, 0, 512)),
                  m=16, n=16, k=16, fusion_group=group)

    normalize = Op("normalize", "vector", "decode", 1024, "bf16",
                   (Access(scores, 512), Access(probability, 0, 512)), m=16, n=16, fusion_group=group,
                   vector_ops=dict.fromkeys(("compare", "reduce", "exp", "div"), 256))
    resident = Tensor("resident", "weight", 16288, "bf16")
    pinned = Op("resident_read", "vector", "decode", 1.0, "bf16", (Access(resident, 2),))
    hw = _hardware(shape=(16, 16), staging=64)
    hw = replace(hw, meta={**hw.meta, "fabric": {"memory": {}}})
    pin = {resident.name: "sram", **{t.name: "dram" for t in (q, k, v, output)}}
    with pytest.raises(CapacityError, match="resident.*pinned to 'sram'.*after reserving"):
        _evaluate(hw, [pinned, product("qk", q, k, scores), normalize,
                       product("pv", probability, v, output)], pin=pin)


def test_pinned_tensor_and_staging_leave_too_little_for_accumulator():
    op = gemm("projection", 16, 16, 32)
    resident = Tensor("resident", "weight", 16288, "bf16")
    pinned = Op("resident_read", "vector", "decode", 1.0, "bf16", (Access(resident, 2),))
    pin = {**_pin_to_external(op), resident.name: "sram"}
    # Residence and staging leave 4 B, short of the 8 B allocation granule.
    hw = _hardware(shape=(16, 16), size=16356, staging=64)
    with pytest.raises(CapacityError, match="needs 8 B per bank for one partial sum; only 4 B free"):
        _evaluate(hw, [pinned, op], pin=pin)

    report = _evaluate(_hardware(shape=(16, 16), size=16416, staging=64), [pinned, op], pin=pin)
    local = report.levels[0]
    assert (local.used_bytes, local.reserved_staging_bytes, local.reserved_scratch_bytes) == (16288, 64, 64)
    assert local.used_bytes + local.reserved_staging_bytes + local.reserved_scratch_bytes == local.capacity_bytes


def test_bank_local_limit_does_not_pool_free_bytes_across_inactive_banks():
    op = gemm("projection", 1, 16, 32)
    hw = _hardware(count=4, shape=(16, 16), size=320, staging=128)
    # Four banks have 192 B free in total and 48 B each.
    report = _evaluate(hw, [op], pin=_pin_to_external(op))
    plan = report.ops[0].tile_plans[op.name]
    assert plan.tile == {"m": 1, "n": 12, "k": 16}
    assert plan.active_banks == 2
    assert plan.lifetimes[0].bytes_per_bank == 48
    assert report.levels[0].reserved_scratch_bytes == plan.reserved_bytes["sram"] == 192

    # With 16 B free in total, no bank has an 8 B allocation granule.
    hw = _hardware(count=4, shape=(16, 16), size=144, staging=128)
    with pytest.raises(CapacityError, match="needs 8 B per bank for one partial sum; only 4 B free"):
        _evaluate(hw, [op], pin=_pin_to_external(op))


@pytest.mark.parametrize("change", [{"technology": "ddr5"}, {"location": "stacked_3d"}, {"link": "phy"}])
def test_accumulator_requires_local_sram_and_a_local_route(change):
    op = gemm("projection", 1, 16, 32)
    hw = _hardware(shape=(16, 16))
    hw = replace(hw, memory=[replace(hw.memory[0], **change), hw.memory[1]])
    with pytest.raises(CapacityError, match="compute-local SRAM"):
        _evaluate(hw, [op], pin=_pin_to_external(op))


def test_input_cache_and_partial_sums_charge_overlapping_lifetimes():
    op = gemm("projection", 8, 32, 32)
    hw = _hardware(shape=(16, 16), staging=64)
    hw = replace(hw, memory=[hw.memory[0], replace(hw.memory[1], bandwidth_bytes_per_s=1e6)])
    report = _evaluate(hw, [op], pin=_pin_to_external(op))
    plan = report.ops[0].tile_plans[op.name]
    by_role = {item.operand: item.bytes_per_bank for item in plan.lifetimes}
    # Hand: M = 8, N = 32 on a 16-column array is two column folds; K = 32 on 16 rows is two reduction folds, so each
    # column fold keeps 8 x 16 int32 partial sums (512 B) until its second K fold. Since engine behaviour 3, with pipelined folds the second
    # column fold starts accumulating while the first drains to its home, so both live at once: Z = 2 x 512 B.
    # The input cache holds the 8 x 32 bf16 activation row block: A = 512 B.
    live_folds = 2 if ENGINE_BEHAVIOUR >= 3 else 1
    assert by_role == {"A": 8 * 32 * 2, "Z": live_folds * 8 * 16 * 4}
    assert plan.reserved_bytes == {"sram": sum(by_role.values())}
    assert report.levels[0].reserved_scratch_bytes == sum(by_role.values())
    assert report.ops[0].bytes_by_level["dram"] == op.read_bytes + op.write_bytes
    assert report.ops[0].bytes_by_level["sram"] > 2 * report.ops[0].bytes_by_level["dram"]


def test_pointwise_normalization_does_not_select_a_fused_plan():
    first = gemm("first", 4, 4, 4)
    last = gemm("last", 4, 4, 4)
    values = replace(first.accesses[-1].tensor, transient=True)
    probs = replace(last.accesses[1].tensor, transient=True)
    group = "block.attention"
    first = replace(first, accesses=(*first.accesses[:-1], Access(values, 0, values.bytes)), fusion_group=group)
    last = replace(last, accesses=(last.accesses[0], Access(probs, probs.bytes), last.accesses[2]), fusion_group=group)
    elementwise = Op("pointwise", "vector", "decode", 32, "bf16",
                     (Access(values, values.bytes), Access(probs, 0, probs.bytes)), m=4, n=4,
                     vector_ops={"exp": 16, "div": 16}, fusion_group=group)
    assert structural_kind(elementwise) == "activation"
    report = _evaluate(_hardware(), [first, elementwise, last])
    assert len(report.ops) == 1
    assert report.ops[0].mapper == "analytic"
    assert not report.ops[0].tile_plans
    assert set(report.ops[0].mapping_fallbacks) == {first.name, last.name}


def test_cached_plan_binds_current_operands_and_reuses_workspace():
    first, second = [gemm(name, 16, 16, 32) for name in ("first", "second")]
    hw = _hardware(shape=(16, 16))
    report = _evaluate(hw, [first, second])
    plans = [row.tile_plans[row.name] for row in report.ops]
    assert plans[0].operands["Z"] == "first.y"
    assert plans[1].operands["Z"] == "second.y"
    assert report.options["mapping_cache"]["hits"] == 1
    assert report.levels[0].reserved_scratch_bytes == plans[0].reserved_bytes["sram"]


def _design_case(tmp_path):
    op = gemm("projection", 8, 16, 32)
    save_workload(wl_of([op]), tmp_path / "operations.json")
    return {
        "hardware": "fabric_hbm",
        "workload": {"model": "operations.json"},
        "options": {"mapper": "accelforge"},
    }


def test_stage_and_single_call_console_agree_with_json(tmp_path, capsys):
    config = _design_case(tmp_path)
    config.pop("options")
    graph = {
        "pools": {"engine": {"hardware": config["hardware"]}},
        "stages": [{"name": "generation", "pool": "engine", "workload": config["workload"]}],
        "schedule": {"policy": "sequential", "requests": {"decode_tokens": 1}},
    }
    result_path = tmp_path / "result.json"
    config_path = tmp_path / "design.yaml"
    for spec in (config, graph):
        config_path.write_text(yaml.safe_dump(spec))
        assert main(["design", str(config_path), "--detail", "--json-out", str(result_path)]) == 0
        console = capsys.readouterr().out
        result = json.loads(result_path.read_text())
        constraints = result["constraints"] if spec is config else result["stages"][0]["constraints"]
        mapping = constraints["mapping"]
        assert mapping["accelforge"]["commit"] == ACCELFORGE_COMMIT
        assert mapping["native_gemms"] == 1
        floor = constraints["physical_floor"]["seconds"]
        assert floor > 0 and f"Physical floor {floor:.9g} s per call" in console
        assert "1 AccelForge | 0 analytic" in console
        assert f"{result['results']['tokens_per_s']:,.2f} tokens/s" in console
        assert constraints["feasible"] == result["results"]["feasible"]
        assert result["results"]["feasible"]
        assert constraints["dram_timing"]["hbm"]["charged_service_s"] > 0


def test_partial_unit_mapper_overrides_keep_default_for_other_units(tmp_path):
    config = _design_case(tmp_path)
    config["options"]["mapper"] = {"vpu": "analytic"}
    cfg = tmp_path / "case.yaml"
    cfg.write_text(yaml.safe_dump(config))

    result = evaluate_config(cfg, detail=True)
    assert result["constraints"]["mapping"]["native_gemms"] == 1
    assert result["report"]["ops"][0]["mapper"] == "accelforge"


def test_design_reports_each_unsupported_operation_beside_the_native_plan(tmp_path, capsys):
    config = _design_case(tmp_path)
    config.pop("options")
    main_op = gemm("projection", 8, 16, 32)
    output_read = gemm("accumulate", 8, 16, 32)
    *inputs, result = output_read.accesses
    output_read = replace(output_read, accesses=(*inputs, replace(result, read_bytes=result.write_bytes)))
    save_workload(wl_of([main_op, output_read]), tmp_path / "operations.json")
    cfg = tmp_path / "case.yaml"
    out = tmp_path / "result.json"
    cfg.write_text(yaml.safe_dump(config))

    assert main(["design", str(cfg), "--detail", "--json-out", str(out)]) == 0
    result = json.loads(out.read_text())
    mapping = result["constraints"]["mapping"]
    message, = mapping["fallback_messages"]
    assert message.startswith("accumulate: analytical fallback")
    assert message in capsys.readouterr().out
    native, fallback = result["report"]["ops"]
    assert native["mapper"] == "accelforge"
    assert fallback["mapper"] == "analytic"
    assert result["constraints"]["physical_floor"]["seconds"] > 0


@pytest.mark.parametrize(("spill", "pin_panel"), [(False, False), (True, False), (True, True)],
                         ids=["False", "True", "pinned_two_waves"])
def test_controller_lanes_charge_the_largest_bank_in_each_wave(tmp_path, monkeypatch, spill, pin_panel):
    from vlsr.run import load_hw

    config = _design_case(tmp_path)
    config["hardware"] = {"extends": "fabric_hbm", "clock_domains": {"mode": "shared"}}
    matrix = load_hw(config["hardware"]).unit("mxu")
    panel_width = matrix.physical_columns("bf16")
    cols = panel_width * (matrix.count if spill else 1) + 1
    k = matrix.shape[0]
    op = gemm("projection", 1, cols, k)
    save_workload(wl_of([op]), tmp_path / "operations.json")
    config["placement"] = [
        {"tensor": "projection.w", "level": "hbm"},
        {"tensor": "projection.x", "level": "sram"},
        {"tensor": "projection.y", "level": "sram"},
    ]
    if pin_panel:
        config["options"]["mapper_options"] = {"constraints": [{"op": op.name, "tile": {"n": panel_width}}]}
    monkeypatch.chdir(tmp_path)
    result = evaluate_config(config, detail=True)
    row = result["report"]["ops"][0]
    route = result["hardware"]["controller_routes"]["logic"]
    rate_per_bank = route["capacity_bytes_per_s"] / (route["lane_count"] // route["lanes_per_bank"])
    # A Gemmini array can execute two column folds on one bank in a single wave.
    # With a one-fold tile pinned, the spill column must cross its bank corridor in a second wave.
    plan = row["tile_plans"][op.name]
    tile_n = panel_width * (2 if spill and not pin_panel else 1)
    assert plan["tile"]["n"] == tile_n and plan["waves"] == 1 + pin_panel
    bank_bytes = k * (tile_n + pin_panel) * 2
    # A 64-bit request crosses the same wire as each 32-byte device burst.
    assert row["terms_s"]["link:logic_controller_to_bank"] == pytest.approx((bank_bytes + bank_bytes / 4) / rate_per_bank)


def test_serial_traffic_sharing_a_staging_tier_charges_each_stream_once():
    op = gemm("projection", 8, 4, 4)
    hw = _hardware(staging=64)
    route = replace(hw.links["phy"], name="bank_corridor", lanes=1, lane_rate_gbps=8e-6, wires_per_bit=1)
    hw = replace(hw, memory=[replace(hw.memory[0], link=route.name), hw.memory[1]],
                 links={**hw.links, route.name: route},
                 meta={**hw.meta, "fabric": {"controller_routes": {
                     "logic": {"link": route.name, "lane_count": 1, "lanes_per_bank": 1}}}})
    result = _evaluate(hw, [op], pin={"projection.w": "dram"}, overlap=False).ops[0]
    assert result.mapped_traffic["sram"]["projection.w@dram"].bytes == 64
    assert result.bytes_by_level["sram"] == 128 + 64
    assert result.terms_s["link:bank_corridor"] == pytest.approx(192 / 1e3)
    assert result.time_s == pytest.approx(192 / 1e3 + 14e-9)


@pytest.mark.parametrize("reprice", [True, False], ids=["hotspot", "nominal"])
@pytest.mark.usefixtures("characterized_test_energy")
def test_derived_dram_and_route_service_match_same_traffic(tmp_path, monkeypatch, reprice):
    from vlsr import backends
    from vlsr.backends import hotspot
    from vlsr.clock_domains import COMPONENT_PREFIX, bridge_component

    if reprice and not hotspot.available():
        pytest.skip("HotSpot not installed")
    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", "hotspot" if reprice else None)
    monkeypatch.setenv("VLSR_DEFAULT_THERMAL_MODEL", "hotspot" if reprice else "none")
    config = _design_case(tmp_path)
    save_workload(wl_of([gemm("projection", 8, 8, 8)]), tmp_path / "operations.json")
    monkeypatch.chdir(tmp_path)

    def crossings(result):
        return {row.get("component") or bridge_component(tuple(row["endpoints"])): row
                for row in result["results"]["clock_domains"]["crossings"]}

    corridor_work = []
    for array_count in (None, 1):
        config["hardware"] = {"extends": "fabric_hbm"}
        if array_count is not None:
            config["hardware"]["logic"] = {"array_count": array_count}
        report = evaluate_config(config, detail=True)
        analytic = evaluate_config({**config, "options": {"mapper": "analytic"}}, detail=True)
        native_op = report["report"]["ops"][0]
        analytic_op = analytic["report"]["ops"][0]
        assert native_op["bytes_by_level"] == analytic_op["bytes_by_level"]
        for term in ("memory:hbm", "link:hbm_attachment"):
            assert native_op["terms_s"][term] > 0
            assert native_op["terms_s"][term] == analytic_op["terms_s"][term]
        assert native_op["tile_plans"]["projection"]["active_banks"] == 1
        controller = "link:logic_controller_to_bank"
        assert native_op["terms_s"][controller] > 0
        route = report["hardware"]["controller_routes"]["logic"]
        bank_count = route["lane_count"] // route["lanes_per_bank"]
        rank_rate = route["capacity_bytes_per_s"]
        rate_per_bank = rank_rate / bank_count
        if array_count is None:
            assert bank_count == 8
            assert native_op["terms_s"][controller] == pytest.approx(8 * analytic_op["terms_s"][controller])
        else:
            assert bank_count == 1
            assert native_op["terms_s"][controller] == analytic_op["terms_s"][controller]
        native_wire_bytes = native_op["terms_s"][controller] * rate_per_bank
        analytic_wire_bytes = analytic_op["terms_s"][controller] * rank_rate
        assert native_wire_bytes == pytest.approx(analytic_wire_bytes)
        corridor_work.append((native_op["bytes_by_level"], native_wire_bytes))
        # Split logic and clock-crossing handoff internal energy follow each mapping's own solved temperature.
        # A handoff's words carry the same traffic in both mappings, so at its declared basis, energy over
        # (1 - w + w r) with w the bridge's word internal fraction and r each run's own ratio, the two agree.
        # The mappers schedule the array differently, so compute energy is outside this comparison.
        rows = [crossings(result) for result in (report, analytic)]
        native_energy, analytic_energy = native_op["energy_by_component"], analytic_op["energy_by_component"]
        assert native_energy.keys() == analytic_energy.keys()
        handoffs = {key for key in analytic_energy if key.startswith(COMPONENT_PREFIX)}
        assert handoffs and handoffs <= rows[0].keys() == rows[1].keys()
        thermal = [result["constraints"]["thermal"] or {} for result in (report, analytic)]
        assert thermal[0].get("model") == thermal[1].get("model")
        if reprice:
            assert all(detail["model"] == "hotspot" for detail in thermal)
            assert all(detail["component_service_feedback"]["status"] == "converged" for detail in thermal)
            ratios = [detail["logic_energy"]["internal_energy_ratio"] for detail in thermal]
            assert handoffs <= ratios[0].keys() == ratios[1].keys()
            assert all(any(ratio[key] != 1 for key in handoffs) for ratio in ratios)
        else:
            assert all("logic_energy" not in detail for detail in thermal)
        for key in handoffs:
            w = rows[0][key]["word_internal_fraction"]
            assert rows[1][key]["word_internal_fraction"] == w and 0 < w < 1
            if reprice:
                assert native_energy[key] / (1 - w + w * ratios[0][key]) == pytest.approx(
                    analytic_energy[key] / (1 - w + w * ratios[1][key]), rel=1e-12, abs=0), key
            else:
                assert native_energy[key] == analytic_energy[key], key
        for component, energy in analytic_energy.items():
            if not component.startswith("compute:") and component not in handoffs:
                assert native_energy[component] == energy

        config["hardware"]["tiers"] = [{"name": "hbm", "dram_timing_overrides": {"timings_ns": {"tRFC_all": 560}}}]
        slower = evaluate_config(config, detail=True)
        assert slower["report"]["ops"][0]["terms_s"]["memory:hbm"] > native_op["terms_s"]["memory:hbm"]

    # The same one-panel traffic must take one bank's corridor under either thermal basis.
    (preset_bytes, preset_wire_bytes), (single_bytes, single_wire_bytes) = corridor_work
    assert preset_bytes == single_bytes
    assert preset_wire_bytes == pytest.approx(single_wire_bytes)


def _typed_attention(queries, keys, *, depth=16, heads=1, causal=False, offset=0, inplace=False):
    from vlsr.ir import SoftmaxReduction

    pairs = sum(min(keys, q + offset + 1) if causal else keys for q in range(queries)) * heads
    query, key, value, output = [Tensor(name, "activation", elems * heads * 2, "bf16")
                                 for name, elems in (("q", queries * depth), ("k", keys * depth),
                                                     ("v", keys * depth), ("o", queries * depth))]
    score = Tensor("score", "activation", heads * queries * keys * 2, "bf16", transient=True)
    probability = score if inplace else replace(score, name="probability")
    group = "block.attention"
    return [
        Op("first", "matmul", "prefill", 2 * pairs * depth, "bf16",
           (Access(query, query.bytes), Access(key, key.bytes), Access(score, 0, score.bytes)),
           m=queries, n=keys, k=depth, count=heads, fusion_group=group),
        Op("second", "vector", "prefill", 3 * pairs, "bf16",
           (Access(score, score.bytes), Access(probability, 0, probability.bytes)),
           m=queries, n=keys, count=heads, fusion_group=group, deps=("first",),
           vector_ops=dict.fromkeys(("compare", "reduce", "exp", "add", "div"), pairs),
           softmax_reduction=SoftmaxReduction("causal" if causal else "none", offset)),
        Op("third", "matmul", "prefill", 2 * pairs * depth, "bf16",
           (Access(probability, probability.bytes), Access(value, value.bytes), Access(output, 0, output.bytes)),
           m=queries, n=depth, k=keys, count=heads, fusion_group=group, deps=("second",)),
    ]


def _external_attention_pins(ops):
    return {a.tensor.name: "dram" for op in ops for a in op.accesses if not a.tensor.transient}


def test_joined_ranking_observes_controller_mutation_from_cache_window(tmp_path, monkeypatch):
    from importlib import import_module

    from vlsr.cache_traffic import CacheWindow
    from vlsr.spec import MemoryLevel
    from test_native_grouped_attention import _group

    evaluator = import_module("vlsr.evaluate")
    hardware = _hardware(count=8, shape=(16, 16), size=65536)
    matrix, vector = hardware.compute
    local, dram = hardware.memory
    controller = {"clock_ghz": 1, "request_cycles": 1, "response_cycles": 1,
                  "request_bytes": 8, "source": "test controller"}
    dram = replace(dram, controller_pipeline=controller, request_path=("phy",), latency_ns=2)
    tagged = MemoryLevel("tagged", 32768, 32e9, 2, kind="cache", access_granularity_bytes=32,
                         latency_ns=2, stream_efficiency=1, random_access_efficiency=1,
                         cache=dict(line_bytes=32, ways=1024, banks=1, slices=1, replacement="lru",
                                    write_policy="write_back", write_allocate=True, inclusivity="non_inclusive",
                                    next_tier=dram.name))
    hardware = replace(hardware, compute=[matrix, replace(vector, count=matrix.count)],
                       memory=[local, tagged, dram])
    forks = []
    ranked = []

    class UpdatingWindow(CacheWindow):
        def fork(self):
            controller["response_cycles"] += 1
            forks.append(controller["response_cycles"])
            return super().fork()

    kernel_terms = evaluator._kernel_terms

    def observe_candidate(hw, kernel, *args, **kwargs):
        if kernel.fused and not kernel.ops:
            delays = [stage.delay_s for path in kernel.memory_paths for stage in path.stages
                      if stage.name == f"{dram.name} controller response"]
            assert forks and delays
            assert all(delay == forks[-1] * 1e-9 for delay in delays)
            ranked.append(forks[-1])
        return kernel_terms(hw, kernel, *args, **kwargs)

    monkeypatch.setattr(evaluator, "_kernel_terms", observe_candidate)
    ops = _group(tmp_path, "decode", window=5)
    _evaluate(hardware, ops, pin=_external_attention_pins(ops),
              include_latency=True, _cache_window=UpdatingWindow())
    assert len(set(ranked)) > 1


def test_typed_causal_attention_skips_wholly_masked_tiles():
    hw = _hardware(shape=(16, 16), size=32768)
    ops = _typed_attention(128, 128, causal=True, inplace=True)
    report = _evaluate(hw, ops, pin=_external_attention_pins(ops))
    kernel, = report.ops
    plan, = kernel.tile_plans.values()
    schedule = plan.attention_schedule
    assert (schedule.heads, schedule.queries, schedule.keys, schedule.mask) == (1, 128, 128, "causal")
    assert plan.tile == {"query": 32, "key": 16, "head": 1}
    assert [(b.query_start, b.query_stop, b.key_stop, b.key_tiles) for b in schedule.blocks] == [
        (0, 32, 32, 2), (32, 64, 64, 4), (64, 96, 96, 6), (96, 128, 128, 8),
    ]
    for op in (ops[0], ops[2]):
        assert sum(a.count for a in plan.native_actions if a.stage == op.name and a.component == "Mac") == (
            32 * (32 + 64 + 96 + 128) * 16
        )
    assert plan.operands["S"] == plan.operands["P"]
    assert {"S", "P", "output_accumulator"} <= {part.operand for part in plan.lifetimes}
    assert report.levels[0].reserved_scratch_bytes == plan.reserved_bytes["sram"]


def test_fused_attention_dram_traffic_and_service_use_the_common_ledger(monkeypatch):
    from vlsr.mappers.accelforge import AccelForgeMapper

    ops = _typed_attention(128, 128, causal=True)
    hw = _hardware(shape=(16, 16), size=32768, staging=64)
    pin = _external_attention_pins(ops)
    fused = _evaluate(hw, ops, pin=pin).ops[0]
    unfused_hw = replace(hw, fusion=replace(hw.fusion, patterns=("none",)))
    materialized = {a.tensor.name: "dram" for op in ops for a in op.accesses}
    unfused = _evaluate(unfused_hw, ops, mapper="analytic", pin=materialized)
    floor = 4 * 128 * 16 * 2
    materialized_bytes = sum(row.bytes_by_level["dram"] for row in unfused.ops)
    assert materialized_bytes == floor + 4 * 128 * 128 * 2
    assert floor <= fused.bytes_by_level["dram"] < materialized_bytes
    assert fused.bytes_by_level["dram"] == (2 * 128 + 2 * (32 + 64 + 96 + 128)) * 16 * 2
    plan, = fused.tile_plans.values()
    assert plan.attention_schedule.compulsory_bytes_by_level == {"dram": floor}
    issued = sum(action.count for action in plan.native_actions if action.component == "Mac")
    useful = sum(op.flops / 2 for op in ops if op.kind == "matmul")
    assert issued == 2 * 32 * (32 + 64 + 96 + 128) * 16
    assert useful == 2 * (128 * 129 // 2) * 16
    assert issued > useful
    assert fused.terms_s["memory:dram"] == pytest.approx(fused.bytes_by_level["dram"] / 100e9)
    assert fused.energy_by_component["link:phy"] == pytest.approx(fused.bytes_by_level["dram"] * 8e-12)

    candidates = AccelForgeMapper.group_candidates

    def same_plan(self, *args):
        options, reason = candidates(self, *args)
        return tuple(option for option in options if option.plan == plan), reason

    monkeypatch.setattr(AccelForgeMapper, "group_candidates", same_plan)
    slow_hw = replace(hw, compute=[replace(hw.compute[0], operand_ingress_bytes_per_s=1e3), hw.compute[1]])
    slow = _evaluate(slow_hw, ops, pin=pin).ops[0]
    assert slow.bound_by == "logic_ingress:mxu"
    assert slow.time_s > fused.time_s
    # fb3bfea (AccelForge joined kernels, engine behaviour v3): a double-buffered stationary operand is staged, so the
    # array work overlaps the operand stream; the step is bounded below by its slowest term, no longer by the serial
    # sum of compute and ingress.
    terms = [slow.terms_s[term] for term in ("compute:mxu", "compute:vpu", "logic_ingress:mxu")]
    if ENGINE_BEHAVIOUR >= 3:
        assert max(terms) <= slow.time_s <= sum(terms) * (1 + 1e-12)
    else:
        assert slow.time_s >= sum(terms)
    assert slow.mapped_traffic == fused.mapped_traffic


def test_native_attention_rejects_overcommit_after_staging_and_residency():
    resident = Tensor("resident", "weight", 16288, "bf16")
    pinned = Op("resident_read", "vector", "prefill", 1, "bf16", (Access(resident, 2),))
    ops = _typed_attention(16, 16)
    pin = {"resident": "sram", **_external_attention_pins(ops)}
    hw = _hardware(shape=(16, 16), staging=64)
    with pytest.raises(CapacityError, match="attention needs .* only 32 B free in sram"):
        _evaluate(hw, [pinned, *ops], pin=pin)


@pytest.mark.parametrize("change", [{"technology": "ddr5"}, {"location": "stacked_3d"}, {"link": "phy"}])
def test_native_attention_requires_an_unrouted_compute_local_sram(change):
    ops = _typed_attention(16, 16)
    hw = _hardware(shape=(16, 16))
    hw = replace(hw, memory=[replace(hw.memory[0], **change), hw.memory[1]])
    with pytest.raises(CapacityError, match="attention scratch needs compute-local SRAM"):
        _evaluate(hw, ops, pin=_external_attention_pins(ops))


def test_declaring_a_softmax_shape_without_reductions_does_not_fuse():
    ops = _typed_attention(16, 16)
    ops[1] = replace(ops[1], vector_ops={"exp": 256, "div": 256})
    kernel, = _evaluate(_hardware(shape=(16, 16)), ops).ops
    assert not kernel.tile_plans
    assert set(kernel.mapping_fallbacks) == {"first", "third"}
    assert all("reduction lack a supported joined representation" in reason
               for reason in kernel.mapping_fallbacks.values())


def test_typed_attention_through_design_cli(tmp_path, capsys):
    ops = _typed_attention(16, 16)
    save_workload(wl_of(ops), tmp_path / "operations.json")
    config = {
        "hardware": "fabric_hbm",
        "workload": {"model": "operations.json"},
        "options": {"mapper": "accelforge"},
    }
    config_path = tmp_path / "design.yaml"
    result_path = tmp_path / "result.json"
    config_path.write_text(yaml.safe_dump(config))
    assert main(["design", str(config_path), "--detail", "--json-out", str(result_path)]) == 0
    console = capsys.readouterr().out
    result = json.loads(result_path.read_text())
    assert "Attention mapping 1 AccelForge fused" in console
    mapping = result["constraints"]["mapping"]
    assert mapping["native_attention_groups"] == 1
    assert mapping["native_gemms"] == 2 and mapping["native_fused_vector_ops"] == 1
    assert "2 AccelForge | 0 analytic" in console
    plan = result["report"]["ops"][0]["tile_plans"]["block.attention"]
    assert plan["attention_schedule"]["blocks"][0]["key_tiles"] == 1


def test_model_builder_declares_the_full_causal_domain():
    from vlsr.ir import Scenario
    from vlsr.mappers.attention import bind_attention
    from workloads.builders import build_workload
    from workloads.hf import config_from_dict

    model = config_from_dict(dict(model_type="llama", hidden_size=32, intermediate_size=64,
                                  num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                                  vocab_size=64, torch_dtype="bfloat16"))
    workload = build_workload(model, Scenario("prefill", batch=1, seq_len=16))
    attention = [op for op in workload.ops if op.fusion_group == "L0.attention"]
    reduction = attention[1].softmax_reduction
    assert (reduction.mask, reduction.key_extent, reduction.query_offset, reduction.kv_layout) == (
        "causal", 16, 0, "packed"
    )
    operands, _ = bind_attention(attention)
    assert operands["K"] == operands["V"]


def test_cached_group_fallback_keeps_the_diagnostic_for_each_group():
    first_group = _typed_attention(16, 16)
    first_group[1] = replace(first_group[1], softmax_reduction=None)
    second_group = _typed_attention(16, 16)
    second_group[1] = replace(second_group[1], vector_ops={"exp": 256, "div": 256})
    group_ops = []
    for op in second_group:
        accesses = tuple(replace(a, tensor=replace(a.tensor, name=f"other.{a.tensor.name}")) for a in op.accesses)
        group_ops.append(replace(op, name=f"other.{op.name}", fusion_group="other.attention", accesses=accesses,
                                 deps=tuple(f"other.{dep}" for dep in op.deps)))
    report = _evaluate(_hardware(shape=(16, 16)), first_group + group_ops)
    first, second = report.ops
    assert "typed projection or attention dependency" in first.mapping_fallbacks["first"]
    assert "key domain or reduction" in second.mapping_fallbacks["other.first"]
    assert report.options["mapping_cache"]["hits"] > 0


def test_joined_wafer_routes_resident_queries_and_keeps_workspace_local():
    from vlsr.run import load_hw
    from vlsr.wafer import WaferTraffic, _routed_edges

    ops = _typed_attention(2, 4, depth=128)
    ops = [
        replace(op, accesses=tuple(replace(access, tensor=replace(access.tensor, cls="kv_cache"))
                                   if access.tensor.name in {"k", "v"} else access
                                   for access in op.accesses))
        for op in ops
    ]
    hw = load_hw("fabric_wafer_sram")
    pin = {access.tensor.name: "sram" for op in ops for access in op.accesses if not access.tensor.transient}
    report = _evaluate(hw, ops, pin=pin)
    kernel, = report.ops
    plan, = kernel.tile_plans.values()
    assert plan.active_banks == 1 and not kernel.mapping_fallbacks
    assert kernel.bytes_by_level["local"] > 0
    nodes = tuple(WaferTraffic(hw).nodes)
    recipient = nodes[0]
    # Only the active reticle consumes the query stripes. The resident keys
    # per cache occupy the first four reticles.
    distances = [len(_routed_edges(source, recipient, nodes)) for source in nodes]
    query_wire = sum(distances) * (2 * 128 * 2) / len(nodes)
    kv_wire = sum(distances[:4]) * 2 * 128 * 2
    wire_bytes = query_wire + kv_wire
    assert sum(path["wire_bytes"] for path in report.path_costs.values()) == pytest.approx(wire_bytes)

    link = hw.link("wafer_stitch")
    longer = replace(hw, links={**hw.links, link.name: replace(link, latency_ns=2 * link.latency_ns)})
    delayed = _evaluate(longer, ops, pin=pin)
    assert delayed.ops[0].terms_s["link:wafer_stitch"] > kernel.terms_s["link:wafer_stitch"]
    assert delayed.ops[0].mapped_traffic == kernel.mapped_traffic
    assert sum(path["wire_bytes"] for path in delayed.path_costs.values()) == pytest.approx(wire_bytes)


def test_joined_wafer_routes_the_tail_wave_to_its_own_consumers():
    from types import SimpleNamespace

    from vlsr.run import load_hw
    from vlsr.wafer import WaferTraffic, _routed_edges

    router = WaferTraffic(load_hw("fabric_wafer_sram"))
    demands = [SimpleNamespace(resident_reads={"Q": amount}, repetitions=2) for amount in (16, 32)]
    full, tail = router.mapped_inputs(demands, 3, {"Q"}, ())

    def hop_bytes(recipients):
        recipients = tuple(recipients)
        return sum(amount * len(_routed_edges(source, target, tuple(router.nodes)))
                   for source in router.nodes for target, amount in recipients) / len(router.nodes)

    assert sum(size for size, _ in full.edge_usage.values()) == pytest.approx(
        hop_bytes(zip(router.nodes[:3], (16, 16, 32))))
    assert sum(size for size, _ in tail.edge_usage.values()) == pytest.approx(hop_bytes(((router.nodes[0], 32),)))


def test_pipelined_column_folds_fill_and_drain_once_per_panel():
    """Hand: 4 x 4 array, one row per cycle (L = 4), fill/drain F = (4 - 1) + (4 - 1) = 6 cycles. A decode GEMM
    M = 1, N = 16 (4 column folds), K = 8 (2 reduction folds) is 8 tiles of max(M, L) = 4 cycles with pipelined
    folds; with room for two column folds of accumulator the pipeline fills and drains once: 8 x 4 + 6 = 38 cycles
    (Gemmini issues consecutive matmuls without draining). The analytic mapper's rule is the same. A single-fold
    accumulator would add a drain per column fold: 4 x (2 x 4 + 6) = 56 cycles."""
    hw = _hardware(count=1, shape=(4, 4))
    unit = hw.compute[0]
    op = gemm("decode_projection", 1, 16, 8)
    native, analytic = [_evaluate(hw, [op], mapper, include_latency=False).ops[0]
                        for mapper in ("accelforge", "analytic")]
    period = 1e-9 / unit.freq_ghz
    assert unit.fill_drain_cycles(op.compute_fmt) == 6
    assert native.terms_s["compute:mxu"] == pytest.approx(38 * period, rel=1e-9)
    assert analytic.terms_s["compute:mxu"] == pytest.approx(38 * period, rel=1e-9)

from dataclasses import replace
import math

import pytest

from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers.base import EvaluationError
from noblewoods.spec import ComputeUnit
from noblewoods.vector import expand, lower_matrix_emulation, lower_rms_norm, service, with_vector_accesses


def bank():
    return ComputeUnit(
        "lanes", "vector", 1, 0.25,
        vector_instructions={"add": 1, "exp": 19, "mul": 1, "int_add": 1,
                             "float_to_bf16": 1, "int4_to_float": 1},
        vector_rates={"add": 2, "exp": 1 / 19, "mul": 2, "int_add": 2,
                      "float_to_bf16": 2, "int4_to_float": 2},
        energy_pj_per_vector_op={"add": 6, "exp": 48, "mul": 12, "int_add": 1,
                                 "float_to_bf16": 2, "int4_to_float": 3},
    )


def test_vector_bank_combines_issue_and_result_latency():
    unit = bank()
    op = Op("softmax", "vector", "decode", 2, "fp32", vector_ops={"add": 1, "exp": 1},
            vector_dependency=("add", "exp"))
    cycles, _, joules = service(op, unit)
    assert cycles == 20
    assert joules == pytest.approx(54e-12)
    wide = replace(op, vector_ops={"add": 64, "exp": 32})
    assert service(wide, unit)[0] == 32 + 32 * 19
    assert service(wide, replace(unit, count=2))[0] == 16 + 16 * 19


def test_index_storage_uses_the_memory_path_without_a_float_cast():
    index = Tensor("labels", "activation", 8, "int64", address_index=True)
    op = Op("loss", "vector", "train_fwd", 1, "fp32", accesses=(Access(index, read_bytes=8),),
            vector_ops={"add": 1})
    assert expand(op, bank()) == {"add": 1}
    numeric = replace(op, accesses=(Access(replace(index, address_index=False), read_bytes=8),))
    with pytest.raises(EvaluationError, match="no characterized FP32 lane boundary for int64"):
        expand(numeric, bank())


def test_dequantization_expands_unpack_scale_and_round():
    unit = bank()
    op = Op("dequantize", "vector", "decode", 8, "bf16", vector_ops={"convert": 8},
            vector_conversions=(("int4", "bf16", 8, True),))
    assert expand(op, unit) == {"int4_to_float": 8, "mul": 8, "float_to_bf16": 8}
    assert service(op, unit)[2] == pytest.approx(8 * (3 + 12 + 2) * 1e-12)
    with pytest.raises(EvaluationError, match="convert requires explicit source"):
        service(replace(op, vector_conversions=()), unit)


def test_rotary_charges_one_resident_coefficient_pair_and_two_reads_per_output():
    from noblewoods.ir import Precision, Scenario
    from workloads.builders import build_workload
    from workloads.hf import config_from_dict

    model = config_from_dict(dict(model_type="llama", hidden_size=8, intermediate_size=12, num_attention_heads=2,
                                  num_key_value_heads=1, num_hidden_layers=1, vocab_size=12, torch_dtype="bfloat16"))
    context, head_width, float_bytes = 4, 4, 4
    precision = Precision(weights="bf16", activations="bf16", kv_cache="bf16", compute="bf16")
    workload = build_workload(model, Scenario("decode", 1, context, precision=precision))
    lowered = with_vector_accesses(workload)
    assert with_vector_accesses(lowered) is lowered
    rope = next(op for op in lowered.ops if op.name.endswith(".rope"))
    coefficients, = [access for access in rope.accesses if access.tensor.name.startswith("rope_coefficients.")]
    outputs = (2 + 1) * head_width
    assert rope.vector_ops["rotate"] == outputs
    assert coefficients.tensor.fmt == "fp32"
    assert coefficients.tensor.bytes == 2 * context * (head_width // 2) * float_bytes
    assert coefficients.read_bytes == 2 * outputs * float_bytes


def test_vector_weights_can_use_a_different_storage_format_from_matrix_weights():
    from noblewoods.ir import Precision, Scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import config_from_dict

    model = config_from_dict(dict(model_type="llama", hidden_size=8, intermediate_size=12, num_attention_heads=2,
                                  num_key_value_heads=2, num_hidden_layers=1, vocab_size=12, torch_dtype="float16"))
    precision = Precision(weights="int4", activations="bf16", kv_cache="bf16", compute="bf16")
    scenario = Scenario("decode", 1, 4, precision=precision)
    original_workload = build_workload(model, scenario)
    deployed_workload = build_workload(model, scenario, BuildOptions(vector_weight_fmt="bf16"))
    original = original_workload.tensors()
    deployed = deployed_workload.tensors()

    assert original["L0.input_norm"].fmt == "fp16"
    assert deployed["L0.input_norm"].fmt == "bf16"
    assert deployed["L0.input_norm"].bytes == original["L0.input_norm"].bytes
    assert deployed["L0.attn.q_proj"] == original["L0.attn.q_proj"]
    assert "vector_weight_fmt" not in original_workload.meta["build_options"]
    assert all("vector_weight_fmt" not in note for note in original_workload.meta["assumptions"])
    assert deployed_workload.meta["build_options"]["vector_weight_fmt"] == "bf16"
    assert any("vector_weight_fmt='bf16'" in note for note in deployed_workload.meta["assumptions"])


def test_inferred_vector_weight_storage_is_scoped_to_characterized_designs(tmp_path):
    import json

    from noblewoods.design import _source_and_scenario
    from test_evaluate_helpers import toy_hw

    config = dict(model_type="llama", hidden_size=8, intermediate_size=12, num_attention_heads=2,
                  num_key_value_heads=2, num_hidden_layers=1, vocab_size=12, torch_dtype="float16")
    model = tmp_path / "config.json"
    model.write_text(json.dumps(config))
    hw = toy_hw()
    characterized = replace(hw, compute=[bank()])
    workload = {"model": model.name}
    def build(config, hardware):
        source, _ = _source_and_scenario("test", config, tmp_path, hardware=hardware)
        return source.build

    assert build(workload, characterized) == {"vector_weight_fmt": "bf16"}
    assert build(workload, hw) == {}
    requested = {**workload, "build": {"vector_weight_fmt": "fp32"}}
    assert build(requested, characterized) == requested["build"]


def test_integer_arithmetic_cannot_use_fp32_energies():
    unit = bank()
    op = Op("next_id", "vector", "decode", 1, "int32", vector_ops={"add": 1})
    assert expand(op, unit) == {"int_add": 1}
    with pytest.raises(EvaluationError, match="no characterized int32 exp"):
        service(replace(op, vector_ops={"exp": 1}), unit)
    with pytest.raises(EvaluationError, match="needs its rate, result latency and energy"):
        service(op, replace(unit, energy_pj_per_vector_op={}))


def test_native_bf16_arithmetic_needs_no_storage_casts():
    from noblewoods.backends.openroad_vector import vector_bank

    row, _ = vector_bank(1, 1, 3, "fp32_bf16")
    add = row["instructions"]["bf16_add"]
    unit = replace(bank(), vector_instructions={"bf16_add": add["result_latency_cycles"]},
                   vector_rates={"bf16_add": 1 / add["issue_cycles"]},
                   energy_pj_per_vector_op={"bf16_add": add["dynamic_pj"]})
    data = Tensor("operands", "activation", 16, "bf16")
    op = Op("native BF16", "vector", "decode", 8, "bf16", (Access(data, read_bytes=16),),
            vector_ops={"bf16_add": 8})
    assert expand(op, unit) == {"bf16_add": 8}
    assert service(op, unit)[2] == pytest.approx(8 * add["dynamic_pj"] * 1e-12)
    with pytest.raises(EvaluationError, match="native BF16 arithmetic requires BF16 operands"):
        expand(replace(op, compute_fmt="fp32"), unit)


def test_residual_split_materializes_operands_once_and_preserves_accumulation():
    from test_evaluate_helpers import toy_hw, wl_of

    a = Tensor("a", "activation", 8 * 16 * 4, "fp32")
    b = Tensor("b", "weight", 16 * 12 * 4, "fp32")
    c = Tensor("c", "activation", 8 * 12 * 4, "fp32")
    op = Op("dot", "matmul", "decode", 2 * 8 * 12 * 16, "fp32", m=8, n=12, k=16,
            accesses=(Access(a, a.bytes), Access(b, b.bytes), Access(c, write_bytes=c.bytes)))
    base = toy_hw()
    matrix = replace(base.compute[0], emulates={"fp32": {"via": "bf16", "passes": 3,
                                                        "operand_split": "bf16_residual"}})
    hw = replace(base, compute=[matrix, bank()])
    prepare, hi_hi, hi_lo, lo_hi = lower_matrix_emulation(wl_of([op]), hw, {}, {}).ops
    assert prepare.vector_ops == {"float_to_bf16": 640, "bf16_to_float": 320, "sub": 320}
    assert sum(ac.write_bytes for ac in prepare.accesses) == a.bytes + b.bytes
    assert all(ac.tensor.scratch for ac in prepare.accesses if ac.write_bytes)
    assert hi_hi.accesses[-1].tensor == hi_lo.accesses[-2].tensor == lo_hi.accesses[-2].tensor
    assert lo_hi.accesses[-1].tensor == c
    assert [x.deps for x in (hi_hi, hi_lo, lo_hi)] == [(prepare.name,), (hi_hi.name,), (hi_lo.name,)]
    assert sum(x.flops for x in (hi_hi, hi_lo, lo_hi)) == 3 * op.flops

    gemmini = replace(hw, compute=[replace(matrix, partial_sum_unit="lanes"), bank()])
    split, hi_hi, hi_lo, merge_a, lo_hi, merge_b = lower_matrix_emulation(wl_of([op]), gemmini, {}, {}).ops
    assert [stage.deps for stage in (hi_hi, hi_lo, merge_a, lo_hi, merge_b)] == [
        (stage.name,) for stage in (split, hi_hi, hi_lo, merge_a, lo_hi)]
    assert all(len(stage.accesses) == 3 and len([a for a in stage.accesses if a.read_bytes]) == 2
               for stage in (hi_hi, hi_lo, lo_hi))
    assert merge_a.vector_ops == merge_b.vector_ops == {"add": 8 * 12}
    assert merge_a.accesses[1].tensor == hi_lo.accesses[-1].tensor == lo_hi.accesses[-1].tensor
    assert merge_b.accesses[-1].tensor == c
    report_only = replace(hw, meta={"fabric": {"logic": {"matrix": {"partial_sum_unit": "lanes"}}}})
    assert lower_matrix_emulation(wl_of([op]), report_only, {}, {}) == lower_matrix_emulation(wl_of([op]), hw, {}, {})


def test_rms_norm_stripes_one_row_and_materializes_the_partials():
    from test_evaluate_helpers import toy_hw, wl_of

    x = Tensor("x", "activation", 14, "bf16")
    out = Tensor("out", "activation", 14, "bf16")
    operation = Op("norm", "vector", "decode", 29, "fp32", (Access(x, x.bytes), Access(out, write_bytes=out.bytes)),
                   m=1, n=7, vector_ops={"mul": 21, "reduce": 7, "rsqrt": 1}, vector_rms_norm=True,
                   fusion_group="norm", fusion_kind="norm")
    hardware = replace(toy_hw(), compute=[replace(bank(), count=4)])
    square, merge, apply = lower_rms_norm(wl_of([operation]), hardware, {}, {}).ops
    assert (square.m, square.n) == (4, 2)
    assert square.vector_ops == {"mul": 7, "reduce": 3}
    assert merge.vector_ops == {"reduce": 3, "mul": 1, "add": 1, "rsqrt": 1}
    assert (merge.m, merge.n) == (1, 4)
    assert [merge.deps, apply.deps] == [(square.name,), (merge.name,)]
    assert square.accesses[-1].write_bytes == merge.accesses[0].read_bytes == 16
    assert merge.accesses[-1].write_bytes == 4
    assert apply.accesses[-1].read_bytes == 16
    assert apply.accesses[0] == square.accesses[0]
    assert apply.vector_ops == {"mul": 7}
    assert apply.fusion_group is apply.fusion_kind is None


@pytest.mark.parametrize("limit", ("board", "thermal"))
def test_clock_power_slows_with_the_routed_domain_and_leakage_does_not(limit):
    from noblewoods.evaluate import evaluate
    from noblewoods.spec import PackageSpec, ThermalSpec
    from test_evaluate_helpers import toy_hw, wl_of

    unit = replace(bank(), clock_pj_per_cycle=2, leakage_w=0.001)
    base = toy_hw()
    memory = [replace(level, leakage_w=0) for level in base.memory]
    package = PackageSpec(area_mm2=1, power_limit_w=0.00275 if limit == "board" else None)
    thermal = ThermalSpec(model="w_per_mm2", max_w_per_mm2=0.00275 if limit == "thermal" else 1)
    hw = replace(base, compute=[unit], memory=memory, package=package, thermal=thermal)
    op = Op("sum", "vector", "decode", 1000, "fp32", vector_ops={"add": 1000})
    report = evaluate(hw, wl_of([op]))
    assert report.throttle_factor == pytest.approx(0.5, rel=1e-5)
    assert report.energy_by_component["compute:lanes"] == pytest.approx(6e-9)
    assert report.energy_by_component["clock:lanes"] == pytest.approx(1e-9)
    assert report.energy_by_component["static"] == pytest.approx(4e-9)


def test_bank_service_charges_partial_issue_windows_and_result_latency():
    unit = replace(bank(), count=2, vector_resources={"add": "lanes"}, vector_resource_width={"lanes": 2})
    # A two-cycle issue interval and three-cycle latency on four installed lanes.
    unit = replace(unit, vector_rates={"add": 1}, vector_instructions={"add": 3})
    op = Op("sum", "vector", "decode", 5, "fp32", vector_ops={"add": 5})
    assert service(op, unit)[0] == 5
    assert service(replace(op, vector_ops={"add": 4}), unit)[0] == 3


def test_routed_bank_choices_and_shared_clock_cost(monkeypatch):
    from noblewoods.backends import openroad_vector
    from noblewoods.logic import logic_profile
    from noblewoods.vector_recipes import RECIPE_COUNTS

    matrix_limit = logic_profile("banked_45nm", array_count=1)["vector"]["matrix_clock_limit_ghz"]
    opcodes = {"fma"} | {opcode for counts in RECIPE_COUNTS.values() for opcode in counts}
    entries = {
        op: {"resource": "divider" if op in ("div", "sqrt") else "lanes", "issue_cycles": 1,
             "result_latency_cycles": 5, "dynamic_pj": 10}
        for op in opcodes
    }
    bank = {"vector_lanes": 2, "vector_dividers": 1, "vector_pipeline_registers": 3,
            "certified_period_ps": math.floor(500 / matrix_limit),
            "core_area_um2": 100_000, "cell_area_um2": 50_000,
            "leakage_w": 0.001, "idle_pj_per_cycle": 4, "setup_slack_ns": 0.01,
            "hold_slack_ns": 0.01, "route_violations": 0, "instructions": entries}
    slow_period = math.ceil(2000 / matrix_limit)
    slow_clock = 1000 / slow_period
    slow = {**bank, "vector_lanes": 1, "certified_period_ps": slow_period, "core_area_um2": 200_000}
    for row in (bank, slow):
        period_ps = row["certified_period_ps"]
        # In the idle window, power in watts is energy in pJ divided by time in ps.
        internal_pj_per_cycle = 3
        internal_w = internal_pj_per_cycle / period_ps
        switching_w = (row["idle_pj_per_cycle"] - internal_pj_per_cycle) / period_ps
        row["idle"] = {
            "period_ps": period_ps,
            "dynamic_pj_per_cycle": row["idle_pj_per_cycle"],
            "power_w": {"total": {"internal_w": internal_w, "switching_w": switching_w,
                                  "leakage_w": row["leakage_w"],
                                  "total_w": internal_w + switching_w + row["leakage_w"]}},
        }
    dataset = {"defaults": {key: bank[key] for key in openroad_vector.GEOMETRY},
               "source": "timing fixture", "upstream": {}, "tools": {"capture": "timing fixture"},
               "banks": [bank, slow]}
    monkeypatch.setattr(openroad_vector, "_read", lambda: dataset)
    fast = logic_profile("banked_45nm", array_count=1)
    reduced = logic_profile("banked_45nm", array_count=1, vector_lanes=1)
    assert fast["compute"][0]["freq_ghz"] == matrix_limit
    assert reduced["compute"][0]["freq_ghz"] == slow_clock
    for profile in (fast, reduced):
        assert profile["vector"]["idle_internal_pj_per_cycle"] == pytest.approx(3)
    assert fast["vector"]["matrix_peak_rate_fraction"] == 1
    assert reduced["vector"]["matrix_peak_rate_fraction"] == pytest.approx(slow_clock / matrix_limit)
    assert reduced["peak_macs_per_s"]["bf16"] / fast["peak_macs_per_s"]["bf16"] == pytest.approx(slow_clock / matrix_limit)
    exp_slots = sum(RECIPE_COUNTS["exp"].values())
    assert fast["vector"]["operations_per_s_per_rank"]["exp"] == pytest.approx(2 * matrix_limit * 1e9 / exp_slots)
    assert fast["vector"]["recipes"]["exp"]["dynamic_pj"] == 10 * exp_slots
    area = 2 * fast["compute_area_per_array_mm2"]
    assert logic_profile("banked_45nm", compute_area_budget_mm2=area)["array_count"] == 2
    assert logic_profile("banked_45nm", compute_area_budget_mm2=area, vector_lanes=1)["array_count"] == 1

    with pytest.raises(ValueError, match=r"logic.vector_pipeline_registers=2.*no qualified"):
        logic_profile("banked_45nm", vector_pipeline_registers=2)
    dataset["banks"][0] = {**bank, "route_violations": 1}
    with pytest.raises(ValueError, match="DRC clean"):
        openroad_vector.vector_catalog()

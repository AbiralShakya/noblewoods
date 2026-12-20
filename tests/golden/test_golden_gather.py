"""Golden gather tests: access granularity rounding and random-access efficiency.

Contract: a gather of ``rows`` rows of ``row_bytes`` each costs
    rows * ceil(row_bytes / granularity) * granularity
bytes at the home level of the gathered tensor, moved at
    bandwidth * random_access_efficiency
(and those bytes are what energy is charged on). A level a gather touches that does not
state its granularity or its random-access efficiency is an error.

Hardware ("golden_gather")
--------------------------
vpu : vector 1 unit @ 1 GHz, flops_per_cycle 64, no energy per flop
sram: 256 KiB, 4e12 B/s, 0.25 pJ/bit, no link, granularity 4 B, random eff 1.0, stream eff 1.0
dram: 1 GiB, 1e11 B/s, 8.0 pJ/bit, through ddr_phy (2.0 pJ/bit, not rate-limited),
      granularity 64 B, random_access_efficiency 0.5, stream eff 1.0, off_package
The gathered table (100 MB) only fits dram; the gathered output (activation) goes to sram.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from noblewoods.backends.presets_real import load
from noblewoods.evaluate import EvaluationError, evaluate, select_unit, sensitivity, sourced_params
from noblewoods.ir import Access, Op, Precision, Scenario, Tensor, Workload
from noblewoods.mappers.base import GatherMemoryCharacterizationError
from noblewoods.spec import ComputeUnit, HardwareSpec, LinkModel, MemoryLevel, PackageSpec
from tools import schema_closure
from workloads.builders import build_workload
from workloads.hf import load_config

KiB = 2**10
GiB = 2**30
_UNSET = object()


def exact(v: float):
    return pytest.approx(v, rel=1e-9, abs=0.0)


def gather_hw(dram_granularity=64.0, dram_random_eff=0.5, dram_stream_eff=1.0) -> HardwareSpec:
    return HardwareSpec(
        name="golden_gather",
        compute=[ComputeUnit(name="vpu", kind="vector", count=1, freq_ghz=1.0, flops_per_cycle=64.0)],
        memory=[
            MemoryLevel(name="sram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=256 * KiB, bandwidth_bytes_per_s=4e12,
                        energy_pj_per_bit=0.25, access_granularity_bytes=4.0,
                        random_access_efficiency=1.0, stream_efficiency=1.0, location="on_die"),
            MemoryLevel(name="dram", latency_ns=0.0, staged_through=(), io_included=False,
                        capacity_bytes=1 * GiB, bandwidth_bytes_per_s=1e11,
                        energy_pj_per_bit=8.0, link="ddr_phy",
                        access_granularity_bytes=dram_granularity,
                        random_access_efficiency=dram_random_eff, stream_efficiency=dram_stream_eff,
                        location="off_package"),
        ],
        links={"ddr_phy": LinkModel(name="ddr_phy", latency_ns=0.0, kind="offchip", energy_pj_per_bit=2.0,
                                    activity=0.5)},
        package=PackageSpec(area_mm2=100.0),
        meta={"thermal_attribution": {"link_die_fraction": 0.0, "source": "golden: unused, no thermal limit"}},
    ).validate()


def gather_wl(rows: int = 1000, row_bytes: int = 100) -> Workload:
    table = Tensor("table", "embedding_table", 1_000_000 * row_bytes, "bf16")
    out = Tensor("rows_out", "activation", rows * row_bytes, "bf16", shared_across_batch=False)
    op = Op("lookup", "gather", "decode", flops=0.0, compute_fmt="bf16",
            accesses=(Access(table, read_bytes=rows * row_bytes), Access(out, write_bytes=rows * row_bytes)),
            gather_rows=rows, gather_row_bytes=row_bytes)
    return Workload("golden_gather", "decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])


@pytest.mark.parametrize("preset", ["tenstorrent_wormhole_n150", "tenstorrent_blackhole_p150"])
def test_tensix_gather_uses_riscv_reader(preset):
    hw = load(preset)
    op = gather_wl().ops[0]
    unit, _, _ = select_unit(hw, op, {}, {})
    assert unit.name == "riscv_gather"
    assert unit.flops_per_s is None and unit.flops_per_cycle == 0
    assert select_unit(hw, op, {}, {"gather": "sfpu"})[0].name == "sfpu"


def test_n150_indexed_reader_arithmetic_disposition():
    preset = "tenstorrent_wormhole_n150"
    hw = load(preset)
    model = Path(__file__).resolve().parents[2] / "examples/models/Llama-3.2-1B.config.json"
    workload = build_workload(load_config(str(model)), Scenario(phase="decode", batch=1, seq_len=4096))
    lookup = next(op for op in workload.ops if op.name == "embed")
    assert lookup.kind == "gather" and not lookup.flops and not lookup.vector_ops
    report = evaluate(hw, replace(workload, ops=[lookup]), mapper="ideal", include_latency=False)
    result, = report.ops
    reader = hw.unit("riscv_gather")
    assert result.units == [reader.name]
    assert reader.flops_per_cycle == 0 and reader.energy_pj_per_flop is None
    arithmetic_j = sum(value for name, value in result.energy_by_component.items() if name.startswith("compute:"))
    assert arithmetic_j == 0
    assert sum(result.bytes_by_level.values()) > 0
    # Tenstorrent publishes no GDDR6 or L1 access energy, so the moved bytes carry no energy credit.
    unpriced = ("memory.gddr6.energy_pj_per_bit", "memory.l1.energy_pj_per_bit")
    assert tuple(result.missing_energy) == unpriced
    assert all(path in hw.meta["unpublished_inputs"] for path in unpriced)
    entry = json.loads(report.to_json())
    assert entry["ops"][0]["energy_j"] is entry["ops"][0]["energy_by_component"] is None
    assert entry["chip_energy_j"] is None and entry["dynamic_energy"]["missing"] == list(unpriced)

    path = schema_closure.design._rate_paths()[preset]
    raw = schema_closure.design._hardware(preset, path.parent)
    graph = schema_closure.trace(raw)
    base = "compute.riscv_gather"
    rate = f"@any_of:{base}.flops_per_cycle|{base}.vector_rates"
    energy = f"{base}.energy_pj_per_flop"
    reason = "pure indexed gather moves bytes and executes zero FLOPs and zero vector operations"
    assert list(schema_closure.inactive_arithmetic_rows(preset, graph)) == [
        (preset, rate, "not_applicable", "arithmetic throughput", reader.flops_per_cycle, "FLOP/cycle", reason),
        (preset, energy, "not_applicable", "total arithmetic energy per pure gather", arithmetic_j, "J", reason),
    ]
    status = {row["path"]: row["status"] for row in schema_closure.report(graph)}
    assert status[rate] == status[energy] == "optional_alternative"
    print(f"{preset} {lookup.name} unit={reader.name} FLOP/cycle={reader.flops_per_cycle} "
          f"arithmetic_J={arithmetic_j} bytes={result.bytes_by_level} energy_J={result.energy_by_component}")


def test_indexed_arithmetic_zero_has_no_provider_credit():
    base = "compute.reader"
    raw = {"compute": {"reader": {"kind": "scalar", "executes": ["gather"], "freq_ghz": 1,
                                  "flops_per_cycle": 0}}}
    graph = schema_closure.trace(raw)
    flop_rate = f"{base}.flops_per_cycle"
    vector_rate = f"{base}.vector_rates"
    rate_group = f"@any_of:{flop_rate}|{vector_rate}"
    energy = f"{base}.energy_pj_per_flop"
    assert [(path, value, unit) for path, _, value, unit, _ in graph.inactive_arithmetic] == [
        (rate_group, 0, "FLOP/cycle"), (energy, 0, "J")
    ]
    rows = {row["path"]: row for row in schema_closure.report(graph)}
    for path in (flop_rate, vector_rate, rate_group, energy):
        assert rows[path]["status"] == "optional_alternative"
        assert all(not item.get("provider") for item in rows[path]["evidence"])


@pytest.mark.parametrize("override", [
    {"executes": ["gather", "vector"], "flops_per_cycle": 0},
    {"executes": ["vector"]},
    {"flops_per_cycle": 1},
    {"flops_per_cycle": False},
    {"vector_rates": {"add": 1}},
    {"flops_per_s": 1},
])
def test_indexed_arithmetic_does_not_exempt_other_compute(override):
    base = "compute.reader"
    raw = {"compute": {"reader": {"kind": "scalar", "executes": ["gather"], "freq_ghz": 1, **override}}}
    graph = schema_closure.trace(raw)
    assert not list(schema_closure.inactive_arithmetic_rows("arithmetic", graph))
    assert any(edge.required and edge.reason == "usable throughput by precision or operation"
               for edge in graph.requirements)
    assert any(
        edge.required and edge.consumer == "evaluate.compute_energy"
        and any(item.path.startswith(base + ".energy_pj_per_")
                for branch in edge.alternatives for item in branch.inputs)
        for edge in graph.requirements
    )


def test_gather_uses_reachable_matrix_unit_and_charges_indices_once():
    hw = gather_hw()
    sram, dram = hw.memory
    reader = ComputeUnit(name="matrix", kind="matrix", macs_per_s={"bf16": 1e12},
                         operand_ingress_bytes_per_s=20e9)
    dram = replace(dram, scope="per_unit", owner=reader.name, staged_through=(sram.name,))
    hw = replace(hw, compute=[*hw.compute, reader], memory=[sram, dram]).validate()
    wl = gather_wl()
    op = wl.ops[0]
    index = Tensor("indices", "activation", 4_000, "int32", address_index=True)
    wl = replace(wl, ops=[replace(op, accesses=(*op.accesses, Access(index, read_bytes=index.bytes)))])

    result = evaluate(hw, wl, mapper="ideal", include_latency=False).ops[0]
    assert result.units == ["matrix"]
    # Staging reads and writes the 128 kB of serviced granules. SRAM also
    # serves the index stream once and receives the 100 kB result.
    assert result.bytes_by_level == {"dram": exact(128_000), "sram": exact(360_000)}
    assert result.terms_s["memory:dram"] == exact(128_000 / 50e9)
    assert result.terms_s["logic_ingress:matrix"] == exact(104_000 / 20e9)

    with pytest.raises(EvaluationError, match=r"no declared delivery route from hardware.memory.dram.owner"):
        evaluate(hw, wl, mapper="ideal", unit_for={"gather": hw.compute[0].name})


def test_vector_gather_reports_datapath_operand_intake():
    # The vector unit states no operand port. Its issue rates bound the datapath: every operand
    # port (add: 64 x 2 operands x 4 B) and one delivered value per lane (add: 64 x 4 B; the
    # bf16 convert ties at 128 x 2 B, and the first stated op names the basis).
    hw = gather_hw()
    vpu = replace(hw.compute[0], vector_rates={"add": 64, "fma": 32, "convert:bf16": 128})
    hw = replace(hw, compute=[vpu]).validate()
    result = evaluate(hw, gather_wl(), mapper="ideal", include_latency=False).ops[0]
    intake = result.operand_ingress["vpu"]
    assert intake["bytes"] == exact(100_000)
    assert intake["installed_bytes_per_s"] == exact(512e9)
    assert intake["active_bytes_per_s"] == exact(256e9)
    assert intake["seconds"] == exact(100_000 / 256e9)
    assert intake["effective_bytes_per_s"] == exact(256e9)
    assert intake["basis"].startswith("upper bound: datapath operand rate")
    assert "add rate x 1 delivered value per lane" in intake["basis"]
    assert result.terms_s["logic_ingress:vpu"] == exact(100_000 / 256e9)
    # The rows still arrive no faster than the DRAM serves them.
    assert result.terms_s["memory:dram"] > result.terms_s["logic_ingress:vpu"]


def test_vector_selection_without_output_leaves_intake_to_its_consumer():
    # Rows selected in place, with no output the vector unit writes, are taken in by the op that
    # consumes them, such as fused GEMMs reading selected expert weights, not by the vector lanes.
    hw = gather_hw()
    vpu = replace(hw.compute[0], vector_rates={"add": 64, "fma": 32, "convert:bf16": 128})
    hw = replace(hw, compute=[vpu]).validate()
    written = gather_wl()
    selection = replace(written.ops[0], accesses=written.ops[0].accesses[:1])
    result = evaluate(hw, replace(written, ops=[selection]), mapper="ideal", include_latency=False).ops[0]
    assert result.operand_ingress == {}
    assert not any(term.startswith("logic_ingress:") for term in result.terms_s)
    assert result.terms_s["memory:dram"] > 0


def test_vector_gather_without_issue_rates_reports_no_intake():
    # Only an aggregate FLOP rate: no operand port or issue width to bound intake from.
    result = evaluate(gather_hw(), gather_wl(), mapper="ideal", include_latency=False).ops[0]
    assert result.operand_ingress == {}
    assert not any(term.startswith("logic_ingress:") for term in result.terms_s)


@pytest.mark.parametrize("preset", ["tenstorrent_wormhole_n150", "tenstorrent_blackhole_p150"])
def test_tensix_mixed_embedding_uses_reader_and_sfpu(preset):
    tensix = load(preset)
    hw = replace(gather_hw(), compute=[tensix.unit("riscv_gather"), tensix.unit("sfpu")]).validate()
    model = Path(__file__).resolve().parents[1] / "fixtures" / "hf_configs" / "smollm2_135m"
    wl = build_workload(load_config(str(model)), Scenario(
        phase="decode", batch=1, seq_len=4096, precision=Precision(weights="int8", activations="bf16")))
    lookup, convert = (op for op in wl.ops if op.name in ("embed", "embed.convert"))
    wl = replace(gather_wl(), ops=[lookup, convert])
    result = evaluate(hw, wl, mapper="ideal", include_latency=False)
    reader, conversion = result.ops
    assert reader.units == ["riscv_gather"]
    assert conversion.units == ["sfpu"]
    assert conversion.start_s >= reader.start_s + reader.time_s
    row = lookup.gather_row_bytes
    assert reader.bytes_by_level["sram"] == row
    assert conversion.bytes_by_level["sram"] == 3 * row
    vector = tensix.unit("sfpu")
    cycles = row * (2 / vector.vector_rates["convert"] + 1 / vector.vector_rates["mul"])
    assert conversion.terms_s["compute:sfpu"] == exact(cycles / (vector.count * vector.freq_ghz * 1e9))


def test_quantized_ple_reads_private_table_before_vector_conversion():
    model = Path(__file__).resolve().parents[1] / "fixtures" / "hf_configs" / "qwen4_35b_a3b"
    built = build_workload(load_config(str(model)), Scenario(
        phase="decode", batch=1, seq_len=4096, precision=Precision(weights="int8", activations="bf16")))
    ops = {op.name: op for op in built.ops}
    lookup, convert = ops["L1.ple.gather"], ops["L1.ple.gather.convert"]
    table, indices, raw = lookup.accesses
    assert indices.tensor.address_index
    assert Access(indices.tensor, write_bytes=indices.read_bytes) in ops["L1.ple.hash"].accesses
    assert convert.accesses[0].tensor == raw.tensor
    assert convert.vector_conversions == (("int8", "bf16", raw.write_bytes, True),)

    hw = gather_hw()
    sram, dram = hw.memory
    matrix = ComputeUnit(name="matrix", kind="matrix", macs_per_s={"bf16": 1e12})
    vector = load("tenstorrent_wormhole_n150").unit("sfpu")
    dram = replace(dram, capacity_bytes=table.tensor.bytes, scope="per_unit", owner=matrix.name)
    hw = replace(hw, compute=[matrix, vector], memory=[sram, dram]).validate()
    wl = replace(gather_wl(), ops=[lookup, convert])
    read, cast = evaluate(hw, wl, mapper="ideal", include_latency=False).ops
    assert read.units == ["matrix"]
    assert cast.units == ["sfpu"]
    assert read.bytes_by_level == {"dram": table.read_bytes, "sram": indices.read_bytes + raw.write_bytes}
    assert read.terms_s["memory:dram"] == exact(table.read_bytes / 50e9)
    assert cast.start_s >= read.start_s + read.time_s
    assert cast.bytes_by_level == {"sram": 3 * raw.write_bytes}

    without_cast = replace(vector, vector_rates={key: value for key, value in vector.vector_rates.items()
                                                if key != "convert"})
    with pytest.raises(EvaluationError, match=r"ple\.gather\.convert.*needs 'convert' element-ops"):
        evaluate(replace(hw, compute=[matrix, without_cast]), wl, mapper="ideal", include_latency=False)


@pytest.mark.parametrize(("technology", "burst", "row_payload"), [
    ("hbm2", 32, 128), ("hbm2e", 32, 128), ("hbm3", 32, 128), ("hbm3e", 32, 128), ("hbm", None, 100),
])
def test_uncharacterized_hbm_gather_reports_conditional_supply(technology, burst, row_payload):
    hw = gather_hw(dram_granularity=None, dram_random_eff=None)
    sram, dram = hw.memory
    hw = replace(hw, memory=[sram, replace(dram, technology=technology, staged_through=("sram",))])
    with pytest.raises(GatherMemoryCharacterizationError) as error:
        evaluate(hw, gather_wl(), mapper="ideal")
    completion = error.value.memory_completion
    bound = completion["gather_hbm_bound"]
    assert completion["status"] == "incomplete"
    assert completion["added_kernel_s"] is None
    assert bound["burst_payload_bytes"] == burst
    assert bound["supply_s_if_full_row_reaches_hbm"] == exact(row_payload / dram.bandwidth_bytes_per_s)
    assert bound["staging_peak_bytes_per_s"] == {"sram": sram.bandwidth_bytes_per_s}


# 1000 rows of 100 B, dram granule 64 B: ceil(100/64) = 2 granules = 128 B per row
#   dram bytes = 1000 * 128 = 128,000 B (not the 100,000 B declared)
#   dram time  = 128,000 / (1e11 * 0.5) = 2.56e-6 s
#   sram       = 100,000 B written (100/4 = 25 whole granules, eff 1.0): 100,000 / 4e12 = 2.5e-8 s
#   => 2.56e-6 s, bound by memory:dram
# energy:
#   memory:dram  128,000 B * 8 = 1,024,000 b * 8.0 pJ = 8,192,000 pJ = 8.192e-6 J
#   link:ddr_phy 1,024,000 b * 2.0 pJ                 = 2,048,000 pJ = 2.048e-6 J
#   memory:sram  100,000 B * 8 = 800,000 b * 0.25 pJ  = 200,000 pJ   = 2.0e-7 J
#   total                                                            = 1.044e-5 J
def test_gather_pays_whole_granules_at_random_access_bandwidth():
    r = evaluate(gather_hw(), gather_wl(), mapper="ideal", include_latency=False)
    op = r.ops[0]
    assert {rec.tensor: rec.level for rec in r.residency} == {"table": "dram", "rows_out": "sram"}
    assert op.bytes_by_level.get("dram", 0.0) == exact(128_000)
    assert op.bytes_by_level.get("sram", 0.0) == exact(100_000)
    assert op.terms_s["memory:dram"] == exact(2.56e-6)
    assert op.time_s == exact(2.56e-6)
    assert op.bound_by == "memory:dram"


def test_same_shape_gathers_price_index_and_table_reads_separately():
    workload = gather_wl()
    lookup, = workload.ops
    table, output = lookup.accesses
    table = replace(table, tensor=replace(table.tensor, fmt="int32"))
    lookup = replace(lookup, accesses=(table, output))
    index_lookup = replace(lookup, name="index_lookup", accesses=(
        replace(table, tensor=replace(table.tensor, name="indices", address_index=True)),
        replace(output, tensor=replace(output.tensor, name="index_output")),
    ))
    result = evaluate(gather_hw(), replace(workload, ops=[lookup, index_lookup]),
                      mapper="ideal", include_latency=False)
    assert [op.bytes_by_level["dram"] for op in result.ops] == [128_000, 100_000]


def test_gather_energy_is_charged_on_the_rounded_bytes():
    r = evaluate(gather_hw(), gather_wl(), mapper="ideal")
    e = r.energy_by_component
    assert e.get("memory:dram", 0.0) == exact(8.192e-6)
    assert e.get("link:ddr_phy", 0.0) == exact(2.048e-6)
    assert e.get("memory:sram", 0.0) == exact(2.0e-7)
    assert r.chip_energy_j == exact(1.044e-5)


def test_scheduled_indexed_read_prices_installed_granules_and_reports_service(capsys):
    from noblewoods.cli import _print_detailed_memory

    base = gather_hw()
    level = replace(base.memory[1], technology="sram", indexed_read_issue_ns=3,
                    random_access_efficiency=None, source="Golden: one 64 B request every 3 ns")
    hw = replace(base, memory=[base.memory[0], level]).validate()
    with pytest.raises(ValueError, match="indexed_read_issue_ns requires a per-chip tier-wide schedule"):
        replace(hw, memory=[base.memory[0], replace(level, scope="per_unit")]).validate()
    with pytest.raises(ValueError, match="indexed_read_issue_ns is incompatible with random_row_max_bytes"):
        replace(hw, memory=[base.memory[0], replace(level, random_row_max_bytes=64)]).validate()
    wl = gather_wl(row_bytes=128)
    report = evaluate(hw, wl, mapper="ideal", include_latency=False)
    op = report.ops[0]
    assert op.bytes_by_level["dram"] == exact(128_000)
    assert op.terms_s["memory:dram"] == exact(6e-6)
    assert report.energy_by_component["memory:dram"] == exact(8.192e-6)
    faster = replace(hw, memory=[base.memory[0], replace(level, indexed_read_issue_ns=0.1)])
    result = evaluate(faster, wl, mapper="ideal", include_latency=False)
    assert result.ops[0].terms_s["memory:dram"] == exact(1.28e-6)
    with pytest.raises(GatherMemoryCharacterizationError, match="indexed row addresses are required") as err:
        evaluate(hw, gather_wl(row_bytes=100), mapper="ideal", include_latency=False)
    assert err.value.memory_completion["status"] == "incomplete"
    assert "memory.dram.indexed row addresses" in err.value.memory_completion["missing"]

    path = "memory.dram.indexed_read_issue_ns"
    assert path in sourced_params(hw)
    impact = sensitivity(hw, wl, [path], mapper="ideal", include_latency=False)
    assert impact[path]["tokens_per_s"] == pytest.approx(-1)

    entry = json.loads(report.to_json())["ops"][0]
    assert all("status" in model for model in entry["models"].values())
    assert "indexed reads" in entry["models"]["gather"]["model"]
    assert "schedule and installed supply time" in entry["models"]["gather"]["model"]
    assert "random-pattern efficiency" not in entry["models"]["gather"]["model"]
    data = entry["indexed_read_service"]["dram"]
    assert data["transactions"] == 2000
    assert data["nominal_issue_ns_per_scope"] == 3
    assert data["installed_supply_bytes_per_s"] == 1e11
    assert data["charged_service_s"] == op.terms_s["memory:dram"]
    assert data["source"] == level.source
    _print_detailed_memory([entry])
    console = capsys.readouterr().out
    assert "2000 transactions × 64 B" in console
    assert "nominal 3 ns per issue" in console
    assert "installed supply 1e+11 B/s" in console
    assert "charged service 6e-06 s" in console
    assert level.source in console


@pytest.mark.parametrize("row_bytes, dram_bytes", [
    (1, 64_000),       # a 1-byte row still costs one 64 B granule
    (64, 64_000),      # exactly one granule
    (65, 128_000),     # one byte over -> two granules
    (100, 128_000),
    (128, 128_000),
    (129, 192_000),    # three granules
])
def test_gather_granule_step_function(row_bytes, dram_bytes):
    r = evaluate(gather_hw(), gather_wl(rows=1000, row_bytes=row_bytes), mapper="ideal")
    assert r.ops[0].bytes_by_level.get("dram", 0.0) == exact(dram_bytes)


@pytest.mark.parametrize("eff, t", [
    (1.0, 1.28e-6),    # 128,000 / 1e11
    (0.5, 2.56e-6),    # 128,000 / 5e10
    (0.25, 5.12e-6),   # 128,000 / 2.5e10
])
def test_gather_time_scales_with_random_access_efficiency(eff, t):
    # The rate contract is checked on bandwidth service alone. Causal path
    # timing would add the final output granule's sram write after the rows.
    r = evaluate(gather_hw(dram_random_eff=eff), gather_wl(), mapper="ideal", include_latency=False)
    assert r.ops[0].terms_s["memory:dram"] == exact(t)
    assert r.ops[0].time_s == exact(t)
    assert r.chip_energy_j == exact(1.044e-5)          # efficiency is a rate, not an energy


def test_gather_on_level_without_granularity_is_an_error():
    with pytest.raises(GatherMemoryCharacterizationError,
                       match=r"missing random-read parameters: access_granularity_bytes$") as err:
        evaluate(gather_hw(dram_granularity=None), gather_wl(), mapper="ideal")
    completion = err.value.memory_completion
    assert completion["status"] == "incomplete"
    assert completion["added_kernel_s"] is None
    assert completion["gather_memory_bound"] == {
        "level": "dram", "technology": None, "installed_supply_bytes_per_s": 1e11,
        "supply_s_per_useful_row": 100 / 1e11,
    }


def test_gather_on_level_without_random_access_efficiency_is_an_error():
    with pytest.raises(EvaluationError, match=r"missing random-read parameters: random_access_efficiency$"):
        evaluate(gather_hw(dram_random_eff=None), gather_wl(), mapper="ideal")


def test_random_access_efficiency_is_a_fraction_of_peak_not_of_streaming():
    # Contract: gathers move at bandwidth * random_access_efficiency; spec.py defines
    # random_access_efficiency as a "fraction of peak bandwidth". So halving the dram's
    # streaming efficiency must not change the gather: still 128,000 / (1e11 * 0.5) = 2.56e-6 s
    # (5.12e-6 s would mean the two efficiencies were multiplied).
    r = evaluate(gather_hw(dram_stream_eff=0.5), gather_wl(), mapper="ideal", include_latency=False)
    assert r.ops[0].time_s == exact(2.56e-6)

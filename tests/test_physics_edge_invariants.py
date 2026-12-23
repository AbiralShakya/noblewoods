"""Physics and edge-case invariants of the simulator, rack, roofline, link and quantization engines.

Each block states a rule the physics fixes (conservation, monotonicity, a bound) and checks it on corner points of the
design space. Tests named after a bug keep it fixed. One-chip runs are cached per module, so a point is simulated once.
"""
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pytest

from vlsr import node_scaling, optical_link, rack, serdes_links, wide_io
from vlsr.design import _hardware_config, _load_design_hardware, evaluate_config
from vlsr.roofline import _require_feasible, _training_workload, report_from_result
from vlsr.run import ModelSource, make_scenario

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data" / "models"
SMOL, GDN, QWEN4, MIXTRAL, LLAMA70 = (str(MODELS / name / "config.json") for name in (
    "smollm2_135m", "qwen3_5_2b", "qwen4_35b_a3b", "mixtral_8x7b", "llama3_1_70b"))
INKLING = str(ROOT / "tests" / "fixtures" / "hf_configs" / "inkling_2_mini" / "config.json")
B200, MI300X, WSE3 = "nvidia_b200", "amd_mi300x", "cerebras_wse3"
TRAINING = ("train_fwd", "train_bwd", "train")


@lru_cache(maxsize=None)
def _run(chip, phase="decode", batch=16, context=1024, fmt=None, kv=None, model=SMOL, **parallelism):
    """(hardware, evaluate_config result) of one point."""
    workload = {"model": model, "phase": phase, "batch": batch, "context": context}
    if phase in TRAINING:
        workload.update(_training_workload())
    if fmt or kv:
        fmt = fmt or "bf16"
        workload["precision"] = {"weights": fmt, "activations": fmt, "compute": fmt, "kv_cache": kv or fmt}
    if parallelism:
        workload["parallelism"] = parallelism
    config = {"hardware": {"extends": chip}, "workload": workload, "options": {"estimate_range": False}}
    result = evaluate_config(config, detail="operation_times", config_dir=ROOT)
    return _load_design_hardware(_hardware_config(config, ROOT)), result


def _sum(result, field):
    """An operation ledger (bytes_by_level, energy_by_component) summed over the step."""
    out = defaultdict(float)
    for op in result["report"]["ops"]:
        for name, value in (op.get(field) or {}).items():
            out[name] += value
    return out


def _wire(result):
    return sum(path["wire_bytes"] for op in result["report"]["ops"]
               for path in (op.get("collective_by_link") or {}).values())


def _resident(result, cls):
    return sum(row["bytes"] for row in result["report"]["residency"] if row["cls"] == cls)


def _numbers(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _numbers(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _numbers(item, f"{path}[{i}]")
    elif isinstance(value, float):
        yield path, value


POINTS = {
    "b200 decode b1": (B200, dict(batch=1, context=128)),
    "b200 decode b256": (B200, dict(batch=256)),
    "b200 prefill": (B200, dict(phase="prefill", context=512)),
    "b200 decode 4-bit": (B200, dict(fmt="nvfp4")),
    "b200 decode tp3": (B200, dict(tp=3)),
    "b200 decode dp8": (B200, dict(dp=8)),
    "b200 forward": (B200, dict(phase="train_fwd", batch=1, context=512)),
    "b200 backward": (B200, dict(phase="train_bwd", batch=1, context=512)),
    "b200 train": (B200, dict(phase="train", batch=1, context=512)),
    "mi300x decode": (MI300X, dict()),
    "mi300x prefill": (MI300X, dict(phase="prefill", batch=1, context=512)),
    "wse3 decode": (WSE3, dict(batch=1)),
}


def _point(name):
    chip, point = POINTS[name]
    return _run(chip, **point)


# ---- 1: finite, non-negative, conserved ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", POINTS)
def test_every_number_is_finite_and_no_quantity_is_negative(name):
    _, result = _point(name)
    values = result["results"]
    assert values["tokens_per_s"] > 0 and values["step_time_s"] > 0
    assert all(math.isfinite(value) for _, value in _numbers({"results": values, "ops": result["report"]["ops"]}))
    for op in result["report"]["ops"]:
        assert op["time_s"] >= 0
        for field in ("terms_s", "bytes_by_level", "energy_by_component"):
            assert all(value >= 0 for value in (op.get(field) or {}).values()), (op["name"], field)


@pytest.mark.parametrize("name", [name for name in POINTS if "wse3" not in name])    # the WSE-3 states no energy
def test_power_is_rate_times_energy_per_token(name):
    """Tokens/s x J/token is the power of the board: every chip that works, and the idle power of those it installs."""
    hw, result = _point(name)
    values = result["results"]
    idle = ((values.get("thermal_detail") or {}).get("installed_idle") or {}).get("power_w") or 0.0
    assert values["tokens_per_s"] * values["j_per_token"] == pytest.approx(
        values["chips"] * values["power_w"] + idle, rel=1e-9)
    assert values["power_w"] <= hw.package.power_limit_w * (1 + 1e-9)


# ---- 2: the roofline is a lower bound, and its rows add up --------------------------------------------------------
def _report(name):
    hw, result = _point(name)
    chip, point = POINTS[name]
    return report_from_result(hw, result, model=SMOL, chip=chip, phase=point.get("phase", "decode"),
                              batch=point.get("batch", 16), context=point.get("context", 1024))


@pytest.mark.parametrize("name", POINTS)
def test_roofline_floors_are_below_what_the_engine_charges(name):
    """Bugs: a full-duplex link's time floor added its reads to its writes (the L2 crossbar's floor was 1.4 x its time in
    prefill), HBM writes were floored at the read energy, and prefetched transfers had bytes but no busy time."""
    report = _report(name)
    for row in report["boundaries"] + report["compute"]:
        for floor, actual in (("time_floor_s", "actual_time_s"), ("energy_floor_j", "actual_energy_j")):
            if row[floor] is not None and row[actual] is not None:
                assert row[floor] <= row[actual] * (1 + 1e-9) + 1e-18, (row.get("name") or row["unit"], floor)
    summary = report["summary"]
    assert summary["time_floor_s"] <= summary["step_time_s"]
    if summary["step_energy_j"] is not None:
        assert summary["energy_floor_j"] <= summary["step_energy_j"]


def test_rows_add_up_when_every_chip_makes_one_token():
    """Bug: with as many tokens as chips, one chip's joules were taken for joules per token and multiplied by the tokens:
    Llama-70B on 72 B200s got a 147 J energy floor for a 2.5 J step."""
    hw, result = _run(B200, batch=3, tp=3)
    assert result["results"]["chips"] == result["results"]["tokens_per_step_system"] == 3
    summary = report_from_result(hw, result, model=SMOL, chip=B200, phase="decode", batch=3, context=1024)["summary"]
    assert summary["energy_unattributed_j"] == pytest.approx(0, abs=1e-9 * summary["step_energy_j"])
    assert summary["energy_floor_j"] <= summary["step_energy_j"]


def test_an_unchecked_design_says_what_is_missing():
    """Bug: a training run without a power result was refused with the reason "None"."""
    unknown = {"feasible": None, "infeasibility_reasons": [], "metric_coverage": {"step_energy": ["a.limit not stated"]}}
    with pytest.raises(ValueError, match="Step energy unavailable. Missing a.limit not stated"):
        _require_feasible("chip", {"results": unknown})
    with pytest.raises(ValueError, match="gives no reason"):
        _require_feasible("chip", {"results": {"feasible": False}})


# ---- 3: monotonicity ----------------------------------------------------------------------------------------------
def test_fewer_bits_never_move_more_memory_bytes_or_energy():
    runs = [_run(B200, fmt=fmt)[1] for fmt in ("bf16", "fp8_e4m3", "nvfp4")]
    for read in (lambda r: _sum(r, "bytes_by_level")["hbm"], lambda r: _sum(r, "energy_by_component")["memory:hbm"],
                 lambda r: _resident(r, "kv_cache"), lambda r: _resident(r, "weight")):
        wide, half, quarter = map(read, runs)
        assert wide > half > quarter > 0


def test_a_narrower_kv_cache_alone_moves_fewer_bytes():
    wide, narrow = (_run(B200, fmt="bf16", kv=kv)[1] for kv in (None, "nvfp4"))
    assert _resident(narrow, "kv_cache") == pytest.approx(_resident(wide, "kv_cache") * 4.5 / 16)  # 8-bit scale per 16 values
    assert _sum(narrow, "bytes_by_level")["hbm"] < _sum(wide, "bytes_by_level")["hbm"]


def test_fewer_bits_never_put_more_bytes_on_the_links():
    def sent(fmt):
        formats = dict(weights=fmt, activations=fmt, compute=fmt, kv_cache=fmt)
        graph = ModelSource(SMOL).workload(make_scenario("decode", 16, 1024, formats, dict(tp=3), None))
        return sum(op.collective_bytes for op in graph.ops if op.collective == "all_reduce")
    sizes = [sent(fmt) for fmt in ("bf16", "fp8_e4m3", "nvfp4")]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > sizes[1] > sizes[2] > 0
    # The energy of a link is its bytes x a fixed energy per bit.
    hw, result = _point("b200 decode tp3")
    assert _sum(result, "energy_by_component")["interconnect"] == pytest.approx(
        _wire(result) * 8e-12 * hw.system.interconnect.energy_pj_per_bit)


def test_a_longer_context_never_shrinks_the_kv_cache_or_its_traffic():
    runs = [_run(B200, batch=16, context=context)[1] for context in (128, 1024, 4096)]
    kv = [_resident(run, "kv_cache") for run in runs]
    assert kv[1] == pytest.approx(8 * kv[0]) and kv[2] == pytest.approx(4 * kv[1])
    for read in (lambda r: _sum(r, "bytes_by_level")["hbm"], lambda r: r["results"]["step_time_s"],
                 lambda r: r["results"]["j_per_token"]):
        values = list(map(read, runs))
        assert values == sorted(values)


def test_a_larger_batch_costs_time_but_less_per_token():
    small, large = _run(B200, batch=16)[1]["results"], _run(B200, batch=256)[1]["results"]
    assert small["step_time_s"] < large["step_time_s"] < 16 * small["step_time_s"]
    assert large["j_per_token"] < small["j_per_token"]


def test_a_training_step_is_its_passes_and_the_update():
    runs = [_point(f"b200 {name}")[1] for name in ("forward", "backward", "train")]
    for read in (lambda r: r["results"]["step_time_s"], lambda r: r["results"]["j_per_token"],
                 lambda r: _sum(r, "bytes_by_level")["hbm"]):
        forward, backward, step = map(read, runs)
        assert 0 < forward < backward and step > forward + backward
    phases = defaultdict(float)
    for op in runs[2]["report"]["ops"]:
        phases[op["phase"]] += _sum({"report": {"ops": [op]}}, "bytes_by_level")["hbm"]
    # The rest is the update. The step holds both passes' activations at once, so a few rotary ones move from SRAM to HBM.
    passes = sum(_sum(run, "bytes_by_level")["hbm"] for run in runs[:2])
    assert passes <= phases["train_fwd"] + phases["train_bwd"] < 1.05 * passes and phases["optimizer"] > 0


@pytest.mark.parametrize("parallelism", [dict(tp=3), dict(dp=8)])
def test_more_chips_never_scale_superlinearly(parallelism):
    chips = math.prod(parallelism.values())
    one, many = _run(B200)[1], _run(B200, **parallelism)[1]
    assert many["results"]["chips"] == chips
    assert many["results"]["tokens_per_s"] <= chips * one["results"]["tokens_per_s"]
    assert all(op["time_s"] >= 0 for op in many["report"]["ops"] if op["kind"] == "collective")


# ---- 4: Gated DeltaNet training -----------------------------------------------------------------------------------
@pytest.mark.parametrize("phase", ("train_bwd", "train"))
def test_no_operation_splits_a_fused_backward_kernel(phase):
    """Bug: the sum of a query's two gradients sat inside the fused attention backward, which then waited for itself:
    Qwen3.5-2B could not train on any chip that fuses attention."""
    graph = ModelSource(GDN, build=_training_workload()["build"]).workload(
        make_scenario(phase, 1, 512, None, None, "adamw"))
    where = defaultdict(list)
    for i, op in enumerate(graph.ops):
        if op.fusion_kind == "attention_bwd":
            where[op.fusion_group].append(i)
    assert where and all(rows == list(range(rows[0], rows[-1] + 1)) for rows in where.values())
    # Every gradient sum still follows both of its inputs.
    written = set()
    for op in graph.ops:
        if ".accumulate." in op.name:
            partial = next(a.tensor.name for a in op.accesses if a.tensor.name.startswith("partial."))
            assert partial in written, op.name
        written.update(a.tensor.name for a in op.accesses if a.write_bytes)


def test_gated_deltanet_trains():
    result = _run(B200, model=GDN, phase="train_bwd", batch=1, context=256)[1]["results"]
    assert result["feasible"] and 0 < result["power_w"] <= 1000


# ---- 5: refusals --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("point,why", [
    (dict(context=1048576), "supports 8192"), (dict(tp=2), "cannot be split over tp=2"),
    (dict(tp=2, ep=2), "needs an MoE model"), (dict(batch=3, dp=2), "must be divisible by dp=2"),
    (dict(batch=4096, context=8192), "fits in no memory level"), (dict(fmt="int4"), "no matmul unit supports it"),
])
def test_an_impossible_point_is_refused_with_its_reason(point, why):
    with pytest.raises(ValueError, match=why):
        _run(B200, **point)


# ---- 6: the rack --------------------------------------------------------------------------------------------------
ONE = {"chip": "x", "step_s": 0.0137, "tokens_per_step": 16, "energy_j_per_step": 7.3, "static_w": 182.0}
CHIPS = (1, 2, 4, 8, 16, 32, 64, 72, 144, 256)


def _racks(model, fmt="bf16"):
    shape = rack.model_shape(model, fmt)
    for topology in rack.TOPOLOGIES:
        for strategy in rack.STRATEGIES:
            for algorithm in rack.ALGORITHMS:
                for chips in CHIPS:
                    try:
                        yield shape, rack.rack(shape, ONE, chips, topology, strategy, algorithm)
                    except ValueError:                        # a split or a board that does not exist
                        continue


@pytest.mark.parametrize("model", [LLAMA70, MIXTRAL, QWEN4, INKLING])
def test_rack_results_are_finite_conserved_and_never_superlinear(model):
    seen = 0
    for _, row in _racks(model):
        seen += 1
        assert all(math.isfinite(value) for _, value in _numbers(row))
        assert all(value >= 0 for level in row["levels"].values() for value in level.values()
                   if isinstance(value, (int, float)))
        assert row["comm_s"] >= 0 and 0 < row["scaling_efficiency"] <= 1 + 1e-12
        assert sum(row["energy_j_per_step"].values()) == pytest.approx(row["rack_power_w"] * row["step_s"])
        assert row["tokens_per_s"] * row["j_per_token"] == pytest.approx(row["rack_power_w"])
    assert seen > 100


@pytest.mark.parametrize("model", [LLAMA70, INKLING])
def test_rack_auto_is_the_fastest_and_fewer_bits_are_never_slower(model):
    rows = {(r["topology"], r["strategy"], r["algorithm"], r["gpus"]): r for _, r in _racks(model)}
    narrow = {(r["topology"], r["strategy"], r["algorithm"], r["gpus"]): r for _, r in _racks(model, "nvfp4")}
    assert rows.keys() == narrow.keys()
    for key, row in rows.items():
        assert rows[(*key[:2], "auto", key[3])]["comm_s"] <= row["comm_s"] * (1 + 1e-12)
        assert narrow[key]["comm_s"] <= row["comm_s"]
        for name, level in row["levels"].items():
            assert narrow[key]["levels"][name]["link_j"] <= level["link_j"]


def _engine(model, kind, batch, build=None, **parallelism):
    """(bytes, count) of one collective over a decode step in the simulator's own graph of one rank."""
    graph = ModelSource(model, build=build).workload(make_scenario("decode", batch, 1024, None, parallelism, None))
    sizes = [op.collective_bytes for op in graph.ops if op.collective == kind]
    return sum(sizes), len(sizes)


def test_a_looped_model_reduces_after_every_layer_run():
    """Bug: Inkling-2-Mini stores 24 layers and runs 48; the rack charged the collectives of 24."""
    shape = rack.model_shape(INKLING, "bf16")
    assert (shape["layers"], len(shape["schedule"]), shape["moe_runs"]) == (24, 48, 48)
    (kind, size, count), = rack.traffic(shape, "tp", 8, 16)["ops"]
    total, calls = _engine(INKLING, kind, 16, tp=8)
    assert count == 96 == calls - 1 and size * count == pytest.approx(total - size)    # the engine also sums the embedding


@pytest.mark.parametrize("model", [INKLING, QWEN4, MIXTRAL])
def test_expert_exchange_is_the_engine_graphs(model):
    """Bug: Inkling's experts (``n_routed_experts``) were not found, and expert parallelism was refused."""
    (kind, size, count), = rack.traffic(rack.model_shape(model, "bf16"), "ep", 8, 16)["ops"]
    total, calls = _engine(model, kind, 16 * 8, dp=8, ep=8)
    assert (count, size * count) == (calls, pytest.approx(total))


@pytest.mark.parametrize("model,vectors", [(LLAMA70, 1), (QWEN4, 4), (INKLING, 4)])
def test_a_pipeline_hop_sends_every_residual_vector(model, vectors):
    """Bug: a hop sent one hidden vector per token; Qwen4 has four residual streams and Inkling its saved block residuals."""
    shape = rack.model_shape(model, "bf16")
    (kind, size, hops), = rack.traffic(shape, "pp", 4, 16)["ops"]
    assert (kind, hops, size) == ("p2p", 4, 16 * shape["hidden"] * 2 * vectors)
    sent, calls = _engine(model, "p2p", 16 * 4, {"pp_stage": 0}, pp=4)
    assert calls == 1 and sent / 4 == pytest.approx(size)          # the engine's stage 0 sends all four chips' tokens


def test_pipeline_stages_of_a_looped_model():
    shape = rack.model_shape(INKLING, "bf16")
    assert rack.traffic(shape, "pp", 48, 16)["ops"]
    with pytest.raises(ValueError, match="49 stages > 48 layers"):
        rack.traffic(shape, "pp", 49, 16)
    memory = {"resident_bytes": {"weight": 24e9}, "reserved_bytes": 0.0, "level": "hbm", "capacity_bytes": 1e12}
    # Halves of the 48 runs: layers 0-17 and again 6-11, then 12-17 and again 6-17 and 18-23. Each stores 18 of the 24.
    assert rack.memory_per_chip(shape, memory, "pp", 2)["needed_bytes"] == pytest.approx(18e9)
    assert rack.memory_per_chip(rack.model_shape(LLAMA70), memory, "pp", 3)["needed_bytes"] == pytest.approx(24e9 * 27 / 80)


@pytest.mark.parametrize("chips", (0, -8, 2.5, True, float("nan"), None))
def test_a_chip_count_is_a_positive_integer(chips):
    """Bug: 0 chips divided by zero, -8 gave a negative time, and 2.5 chips and True were priced."""
    with pytest.raises(ValueError, match="gpus: a whole number"):
        rack.rack(rack.model_shape(LLAMA70), ONE, chips, "nvl72", "tp")


def test_an_unknown_algorithm_or_collective_is_refused():
    """Bug: any unknown algorithm was priced as a ring."""
    level, = rack.levels("nvl72", 8)
    for call in (lambda: rack.flat("all_reduce", 1e6, 8, level, "butterfly"),
                 lambda: rack.collective("all_reduce", 1e6, 8, [level], "butterfly"),
                 lambda: rack.rack(rack.model_shape(LLAMA70), ONE, 8, "nvl72", "tp", "butterfly")):
        with pytest.raises(ValueError, match="algorithm: one of ring, tree, switch, auto"):
            call()
    with pytest.raises(ValueError, match="collective: one of"):
        rack.flat("gossip", 1e6, 8, level)


# ---- 7: links and process nodes -----------------------------------------------------------------------------------
def test_a100_switch_latency_and_energy_are_per_link():
    """Bug: the GPU-to-GPU figures were stated per link, and a transfer through the NVSwitch crosses two links."""
    link = _load_design_hardware(_hardware_config({"hardware": {"extends": "nvidia_a100_sxm4_80gb"}}, ROOT)).system.interconnect
    assert link.topology == "switch"
    assert 2 * link.latency_us == pytest.approx(10.38) and 2 * 8 * link.energy_pj_per_bit == pytest.approx(214.03)


def test_optical_links_price_only_the_devices_they_know():
    """Bugs: an unknown modulator was priced as an MZM, an unknown laser as a comb, and a NaN rate as NaN."""
    for rate in (1, 53.125, 112, 448):
        for modulator in optical_link.MODULATORS:
            for laser in optical_link.LASERS:
                row = optical_link.link(rate, modulator, laser)
                assert all(math.isfinite(v) and v > 0 for v in row["parts_pj_per_bit"].values())
                assert row["total_pj_per_bit"] == pytest.approx(sum(row["parts_pj_per_bit"].values()))
    for bad in ((0,), (-112,), (math.nan,), (math.inf,), (112, "eam"), (112, "ring", "vcsel")):
        with pytest.raises(ValueError, match="rate_gbps|modulator|laser"):
            optical_link.link(*bad)
    with pytest.raises(ValueError, match="engine_pj_per_bit"):
        optical_link.link(112, engine_pj_per_bit=-1.0)
    with pytest.raises(ValueError, match="modulator"):
        optical_link.engine_from_parts(112, "eam")


def test_serdes_energy_grows_with_loss_and_refuses_gain():
    """Bug: a negative channel loss gave a negative energy per bit."""
    energy = [serdes_links.predict(loss) for loss in (0, 5, 15, 30, 40)]
    assert energy[0] > 0 and energy == sorted(energy)
    for bad in (-20, math.nan, math.inf):
        with pytest.raises(ValueError, match="loss_db"):
            serdes_links.predict(bad)


def test_wide_io_bandwidth_follows_the_pins_up_to_the_core():
    spec = {"signal_fraction": 0.5, "lane_rate_gbps": 8, "core_bandwidth": "20TB/s"}
    rates = [wide_io.wide_io_rates((11, 11), pitch, spec, "f") for pitch in (100, 50, 25)]
    pins = [row["data_io_bits"] for row in rates]
    assert pins == sorted(pins) and all(0 < row["bandwidth_bytes_per_s"] <= 20e12 for row in rates)
    for field, bad in (("lane_rate_gbps", math.inf), ("lane_rate_gbps", math.nan), ("signals_per_pg_pair", math.inf),
                       ("signal_fraction", 0), ("signal_fraction", 1.5)):
        with pytest.raises(ValueError, match="signal_fraction in"):         # Bug: an infinite lane rate was accepted
            wide_io.wide_io_rates((11, 11), 50, {**spec, field: bad}, "f")


def test_every_node_costs_less_than_45_nm():
    """Not a strict order from 7 to 5 nm: 7 nm is ASAP7 at 0.70 V and 5 nm the IRDS node at 0.75 V, so its V^2 is higher."""
    nodes = {node: node_scaling.scaling(node) for node in node_scaling.NODES}
    for name in node_scaling.CATEGORIES:
        assert nodes[45].f(name) == 1
        assert all(math.isfinite(nodes[node].f(name)) and 0 < nodes[node].f(name) < 1 for node in (16, 7, 5, 3))
    assert nodes[3].f("logic_energy") < nodes[5].f("logic_energy")
    assert nodes[3].f("logic_area") < nodes[5].f("logic_area") < nodes[7].f("logic_area") < nodes[16].f("logic_area")

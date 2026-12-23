"""Rack and roofline invariants on real multi-GPU presets, whose boards install eight GPUs. The toy one-chip hardware of
the other rack and roofline tests cannot show a neighbour's idle power charged to the one chip that runs."""
from pathlib import Path

import pytest

from vlsr import rack
from vlsr.roofline import rack_report, report_from_result, roofline_report

ROOT = Path(__file__).resolve().parents[1]
LLAMA8 = str(ROOT / "data/models/llama3_1_8b/config.json")
LLAMA70 = str(ROOT / "data/models/llama3_1_70b/config.json")
MIXTRAL = str(ROOT / "data/models/mixtral_8x7b/config.json")
QWEN4 = str(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
SMOL = str(ROOT / "data/models/smollm2_135m/config.json")
B200, A100 = "nvidia_b200", "nvidia_a100_sxm4_80gb"
BATCH, CONTEXT = 16, 4096
B200_IDLE_W, A100_IDLE_W = 182.0, 78.57          # package.static_power_w of the two presets


def _evaluate(model, chip, phase="decode", batch=BATCH, context=CONTEXT, **workload):
    from vlsr.design import _hardware_config, _load_design_hardware, evaluate_config
    config = {"hardware": {"extends": chip},
              "workload": {"model": model, "phase": phase, "batch": batch, "context": context, **workload}}
    result = evaluate_config(config, detail="operation_times", config_dir=ROOT)
    return _load_design_hardware(_hardware_config(config, ROOT)), result


@pytest.fixture(scope="module")
def b200():
    return roofline_report(LLAMA8, B200, batch=BATCH, context=CONTEXT)


@pytest.fixture(scope="module")
def a100():
    return roofline_report(SMOL, A100, batch=4, context=1024)


@pytest.fixture(scope="module")
def b200_tp8():
    hw, result = _evaluate(LLAMA8, B200, parallelism={"tp": 8})
    return result, report_from_result(hw, result, model=LLAMA8, chip=B200, phase="decode", batch=BATCH, context=CONTEXT)


def _rows_j(rep):
    rows = rep["boundaries"] + rep["compute"]
    return sum(r["actual_energy_j"] for r in rows if r["actual_energy_j"] is not None) + rep["background"]["energy_j"]


def _net(rep, level):
    return next(r for r in rep["boundaries"] if r["level"] == level)


# ---- 1: idle neighbours -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,static_w,limit_w", [("b200", B200_IDLE_W, 1000), ("a100", A100_IDLE_W, 400)])
def test_one_chip_rows_sum_to_its_step_energy(name, static_w, limit_w, request):
    rep = request.getfixturevalue(name)
    s = rep["summary"]
    assert rep["chips"] == 1 and not _net(rep, "scale_up")["present"]
    assert _rows_j(rep) == pytest.approx(s["step_energy_j"], rel=1e-9)
    assert s["energy_unattributed_j"] == pytest.approx(0, abs=1e-9 * s["step_energy_j"])
    assert rep["background"]["energy_j"] == pytest.approx(static_w * s["step_time_s"])     # one GPU's idle power, not 8
    assert static_w < s["power_w"] <= limit_w
    assert any("7 idle ones" in a for a in rep["assumptions"])


@pytest.mark.parametrize("strategy,chips,topology", [("tp", 8, "nvl72"), ("pp", 16, "dgx_h100_nvswitch"),
                                                     ("dp", 72, "nvl72")])
def test_n_chip_rows_sum_to_the_step_energy_and_nothing_is_hidden(b200, strategy, chips, topology):
    rep = rack_report(b200, LLAMA8, chips=chips, topology=topology, strategy=strategy, algorithm="ring")
    s = rep["summary"]
    assert _rows_j(rep) == pytest.approx(s["step_energy_j"], rel=1e-9)
    assert s["energy_unattributed_j"] == pytest.approx(0, abs=1e-9 * s["step_energy_j"])
    assert 0 < s["energy_floor_j"] <= s["step_energy_j"]
    assert s["energy_gap_j"] == pytest.approx(s["step_energy_j"] - s["energy_floor_j"])


def test_rack_baseline_is_the_roofline_chip(b200):
    one = rack.chip_baseline(LLAMA8, B200, batch=BATCH, context=CONTEXT, phase="decode")
    assert one["energy_j_per_step"] == pytest.approx(b200["summary"]["step_energy_j"], rel=1e-9)
    assert one["static_w"] == pytest.approx(B200_IDLE_W)
    assert one["activation_format"] == b200["hooks"]["precision"]["activations"]


def test_a_step_already_on_eight_chips_is_not_split_again(b200_tp8):
    _, rep = b200_tp8
    assert rep["chips"] == 8
    assert _rows_j(rep) == pytest.approx(rep["summary"]["step_energy_j"], rel=1e-9)         # per chip
    assert rep["summary"]["power_w"] == pytest.approx(
        8 * rep["summary"]["step_energy_j"] / rep["summary"]["step_time_s"])
    with pytest.raises(ValueError, match="already runs on 8 chips"):
        rack_report(rep, LLAMA8, chips=8)


# ---- 2 and 3: static power ----------------------------------------------------------------------------------------
def test_prefill_static_power_is_physical():
    one = rack.chip_baseline(LLAMA8, B200, batch=1, context=CONTEXT, phase="prefill")
    assert one["static_w"] == pytest.approx(B200_IDLE_W)                # was x 4096 tokens
    assert one["energy_j_per_step"] / one["step_s"] <= 1000.01          # inside the 1 kW part
    row = rack.rack(rack.model_shape(LLAMA8, one["activation_format"]), one, 32, "nvl72", "tp", "switch")
    assert 32 * B200_IDLE_W < row["rack_power_w"] < 32 * 1000 + 72 * 1000


def test_nvl72_prefill_rack_power():
    """The audited point (Llama-3.1-70B, B200, batch 1, 4096 tokens: 182.43 J in 182.43 ms, bf16 buffers): 35.6 kW over
    72 chips, not 48 MW. The shape states no head count: TP=72 is refused for this 64-head model."""
    one = {"chip": B200, "step_s": 0.18243, "tokens_per_step": 4096, "energy_j_per_step": 182.43, "static_w": 182.0}
    shape = {k: v for k, v in rack.model_shape(LLAMA70).items() if k != "heads"}
    assert rack.rack(shape, one, 72, "nvl72", "tp", "switch")["rack_power_w"] == pytest.approx(35.6e3, rel=0.01)


def test_gpu_chip_spec_keeps_its_static_energy():
    chip = str(ROOT / "examples/chips/a100_class.yaml")
    one = rack.chip_baseline(SMOL, chip, batch=4, context=1024, phase="decode")
    assert one["static_w"] == pytest.approx(A100_IDLE_W)
    assert A100_IDLE_W < one["energy_j_per_step"] / one["step_s"] < 400
    assert one["power_w"] == pytest.approx(one["energy_j_per_step"] / one["step_s"])


# ---- 4: gradient ring over the switch -----------------------------------------------------------------------------
def test_dp_gradient_round_uses_the_whole_switch_port():
    from vlsr.design import _hardware_config, _load_design_hardware
    from vlsr.evaluate import resolved_interconnect
    from vlsr.fabric_collectives import ring_round
    hw = _load_design_hardware(_hardware_config({"hardware": {"extends": B200}}, ROOT))
    ic = resolved_interconnect(hw)
    assert (ic.topology, ic.links_per_chip, ic.link_bandwidth_bytes_per_s) == ("switch", 18, 50e9)
    payload = 4.015e9
    got = ring_round(hw, ic, payload, {"ring_scope": "direct", "group_size": 8, "package_stripes": 1})
    assert got.serialization_s == pytest.approx(payload / 900e9)
    assert got.path.seconds == pytest.approx(payload / 900e9 + 2 * ic.latency_us * 1e-6)
    assert got.path.wire_bytes == 2 * payload                           # more links, the same bits


def test_backward_pass_gradient_sync_in_the_engine():
    hw, result = _evaluate(SMOL, B200, phase="train_bwd", batch=8, context=256, optimizer="adamw",
                           parallelism={"dp": 8})
    rounds = [o for o in result["report"]["ops"] if o["kind"] == "collective"]
    latency = 2 * 1e-6 * hw.system.interconnect.latency_us
    sent = sum(o["collective_by_link"]["switch"]["wire_bytes"] for o in rounds) / 2
    assert rounds and sent > 0
    assert sum(o["time_s"] for o in rounds) == pytest.approx(sent / 900e9 + len(rounds) * latency, rel=1e-6)


# ---- 5 and 9: scale-out attribution -------------------------------------------------------------------------------
@pytest.mark.parametrize("chips,crossings", [(16, 1), (32, 3), (72, 8)])
def test_pp_hops_between_domains_are_scale_out(chips, crossings):
    shape = rack.model_shape(LLAMA70)
    one = {"chip": "x", "step_s": 0.0137, "tokens_per_step": 16, "energy_j_per_step": 7.3, "static_w": 182.0}
    levels = rack.rack(shape, one, chips, "dgx_h100_nvswitch", "pp")["levels"]
    up, out = levels["dgx_h100_nvswitch"], levels["scale_out"]
    buffer = 16 * 8192 * 2                                              # 262 KB: batch x hidden x bf16
    assert out["bytes_per_gpu"] == pytest.approx(crossings * buffer)
    assert up["bytes_per_gpu"] + out["bytes_per_gpu"] == pytest.approx(chips * buffer)
    hop = rack.flat("p2p", buffer, 2, rack.levels("dgx_h100_nvswitch", chips)[1])["seconds"]
    assert out["seconds"] == pytest.approx(crossings * hop) and out["link_j"] > 0


def test_pp_inside_one_domain_has_no_scale_out():
    assert set(rack.collective("p2p", 1e6, 8, rack.levels("dgx_h100_nvswitch", 8))) == {"dgx_h100_nvswitch"}


@pytest.mark.parametrize("chips", (16, 32, 64))
def test_hierarchical_ep_charges_each_level_its_own_time(chips):
    size = 16 * 8 * 2048 * 2
    lv = rack.levels("dgx_h100_nvswitch", chips)
    rows = rack.collective("all_to_all", size, chips, lv)
    for level in lv:
        row = rows[level.name]
        assert row["seconds"] >= row["bytes_per_gpu"] / level.bytes_per_s > 0
    # The transfers run at once: the step still pays the latency once and the slower transfer.
    a0, a1, _ = rack._terms("all_to_all")
    slower = max(row["bandwidth_s"] for row in rows.values())
    assert rack.elapsed(rows) == pytest.approx(a0 + a1 * (chips - 1) + slower)
    one = {"chip": "x", "step_s": 0.05, "tokens_per_step": 16, "energy_j_per_step": 2.0, "static_w": 60.0}
    r = rack.rack(rack.model_shape(QWEN4), one, chips, "dgx_h100_nvswitch", "ep")
    assert r["levels"]["scale_out"]["seconds"] > 0
    assert r["comm_s"] == pytest.approx(80 * rack.elapsed(rows))


# ---- 6 and 7: network bytes ---------------------------------------------------------------------------------------
def test_activation_format_sets_the_rack_network_bytes():
    def sent(fmt):
        plan = rack.traffic(rack.model_shape(LLAMA70, fmt), "tp", 8, 16)
        up = rack.levels("nvl72", 8)
        return sum(count * rack.collective(kind, size, 8, up, "switch")["nvl72"]["bytes_per_gpu"]
                   for kind, size, count in plan["ops"])
    assert sent(None) == sent("bf16") == pytest.approx(41.94e6, rel=1e-3)
    assert sent("nvfp4") == pytest.approx(11.80e6, rel=1e-3)            # 4 bits and an 8-bit scale per 16 elements
    with pytest.raises(ValueError, match="activation format"):
        rack.model_shape(LLAMA70, "nf4")


def test_precision_option_reaches_the_network_of_both_tools(b200):
    formats = {"weights": "nvfp4", "activations": "nvfp4", "kv_cache": "nvfp4", "compute": "nvfp4"}
    kw = dict(batch=BATCH, context=CONTEXT, topology="nvl72", strategy="tp")
    rep = roofline_report(LLAMA8, B200, precision=formats, chips=8, algorithm="in_switch", **kw)
    want = 64 * 16 * 4096 * 4.5 / 8                                     # 2 x 32 layers, batch x hidden, bytes each
    assert _net(rep, "scale_up")["bytes_per_step"] == pytest.approx(want)
    row, = rack.sweep(LLAMA8, B200, precision=formats, gpus=[8], algorithm="switch", **kw)
    assert row["levels"]["nvl72"]["bytes_per_gpu"] == pytest.approx(want)
    default = rack_report(b200, LLAMA8, chips=8, algorithm="in_switch")      # the checkpoint's own: bf16
    assert _net(default, "scale_up")["bytes_per_step"] == pytest.approx(want * 16 / 4.5)


def test_engine_tp8_scale_up_row_has_bytes_and_floors(b200_tp8):
    result, rep = b200_tp8
    row = _net(rep, "scale_up")
    wire = sum(p["wire_bytes"] for o in result["report"]["ops"] for p in (o.get("collective_by_link") or {}).values())
    assert row["present"] and row["bytes_per_step"] == pytest.approx(wire / 2) and wire > 0
    assert 0 < row["time_floor_s"] <= row["actual_time_s"]
    assert row["energy_floor_j"] == pytest.approx(row["actual_energy_j"])    # the engine charges wire bits x pJ/bit


# ---- 8 and 10: model limits ---------------------------------------------------------------------------------------
def test_mixtral_expert_parallelism():
    shape = rack.model_shape(MIXTRAL)
    assert (shape["experts"], shape["top_k"]) == (8, 2)
    one = {"chip": "x", "step_s": 0.01, "tokens_per_step": 16, "energy_j_per_step": 2.0, "static_w": 60.0}
    r = rack.rack(shape, one, 8, "nvl72", "ep")
    assert r["levels"]["nvl72"]["bytes_per_gpu"] == pytest.approx(64 * 7 / 8 * 16 * 2 * 4096 * 2)
    with pytest.raises(ValueError, match="16 chips > 8 experts"):
        rack.traffic(shape, "ep", 16, 16)


def test_tp_is_checked_against_the_heads(b200):
    shape = rack.model_shape(LLAMA70)
    with pytest.raises(ValueError, match="72 chips > 64 attention heads"):
        rack.traffic(shape, "tp", 72, 16)
    with pytest.raises(ValueError, match="cannot be split"):
        rack.traffic(shape, "tp", 6, 16)
    for n in (1, 2, 4, 8, 16, 32, 64):
        assert rack.traffic(shape, "tp", n, 16)["ops"]
    with pytest.raises(ValueError, match="72 chips > 32 attention heads"):
        rack_report(b200, LLAMA8, chips=72)


# ---- 11: the energy floor -----------------------------------------------------------------------------------------
def test_energy_floor_is_below_the_energy(a100, b200, b200_tp8):
    for rep in (a100, b200, b200_tp8[1]):
        assert rep["summary"]["energy_floor_j"] <= rep["summary"]["step_energy_j"]
        for row in rep["boundaries"] + rep["compute"]:
            if row["energy_floor_j"] is not None and row["actual_energy_j"] is not None:
                assert row["energy_floor_j"] <= row["actual_energy_j"] * (1 + 1e-9), row.get("name") or row["unit"]


def test_a100_l2_fill_is_one_array_access(a100):
    rows = {r["name"]: r for r in a100["boundaries"]}
    l2 = rows["l2"]
    assert l2["energy_floor_j"] == pytest.approx(l2["actual_energy_j"], rel=1e-6)
    assert l2["energy_floor_j"] < 0.6 * l2["bytes_per_step"] * 8 * l2["energy_per_bit_j"]
    # The same bytes cross the L2-to-SM crossbar once, not once per ledger entry.
    assert rows["l2_crossbar"]["time_floor_s"] <= rows["l2_crossbar"]["actual_time_s"] * (1 + 1e-9)


# ---- stored one-chip results ---------------------------------------------------------------------------------------
def test_configs_with_one_file_name_keep_their_own_stored_results(tmp_path, monkeypatch):
    """Every Hugging Face config is named config.json, and chip files repeat names too: neither may share a result."""
    ran = []

    def simulate(model, chip, point):
        ran.append(model)
        return {"feasible": True, "step_s": float(len(ran))}
    monkeypatch.setattr(rack, "_serving_baseline", simulate)
    cache, chip = tmp_path / "cache.json", tmp_path / "chip.yaml"
    chip.write_text("hardware: {extends: nvidia_b200}\n")

    def step(model, chip=str(chip)):
        return rack.chip_baseline(str(model), chip, batch=1, context=8, phase="decode", cache=cache)["step_s"]
    assert [step(LLAMA8), step(SMOL), step(LLAMA8), step(SMOL)] == [1, 2, 1, 2]
    # The same folder name with other contents, and an edited chip file, are other points.
    other = tmp_path / "llama3_1_8b" / "config.json"
    other.parent.mkdir()
    other.write_text(Path(SMOL).read_text())
    assert step(other) == 3 and step(LLAMA8) == 1
    chip.write_text("hardware: {extends: nvidia_a100_sxm4_80gb}\n")
    assert step(LLAMA8) == 4
    assert step(LLAMA8, B200) == 5 and step(LLAMA8, B200) == 5
    assert rack.model_name(LLAMA8) == "llama3_1_8b" and rack.model_name(QWEN4) == "qwen4_35b_a3b_config"


# ---- models larger than one chip ----------------------------------------------------------------------------------
NW7 = str(ROOT / "examples/chips/nw7_filled.yaml")                   # a die with simulated DRAM timing
BF16 = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")


@pytest.fixture(scope="module")
def big():
    """Llama-3.1-70B in bf16 (141 GB of weights) on an 80 GB A100."""
    return rack.chip_baseline(LLAMA70, A100, batch=BATCH, context=CONTEXT, phase="decode", precision=BF16)


def _rack70(big, n, strategy="tp"):
    return rack.rack(rack.model_shape(LLAMA70, "bf16"), big, n, "dgx_h100_nvswitch", strategy, "auto")


@pytest.mark.parametrize("chip,phase", [(B200, "decode"), (B200, "train"), (NW7, "decode"), (NW7, "train_bwd")],
                         ids=("b200-decode", "b200-train", "nw7-decode", "nw7-train_bwd"))
def test_more_memory_alone_changes_no_number(chip, phase):
    from vlsr.roofline import _one_chip_report
    point = dict(phase=phase, batch=1, context=64, build=None, options=None, precision=None)
    fits, enlarged = (_one_chip_report(SMOL, chip, enlarge=e, **point) for e in (False, True))
    assert "memory" in enlarged["hooks"] and "memory" not in fits["hooks"]
    assert enlarged["summary"] == fits["summary"]
    assert enlarged["boundaries"] == fits["boundaries"] and enlarged["compute"] == fits["compute"]


def test_a_model_larger_than_one_chip_runs_where_its_shards_fit(big):
    assert big["feasible"] and big["memory"]["capacity_bytes"] == pytest.approx(80 * 2 ** 30)
    with pytest.raises(ValueError, match="1 chip: each chip needs 162.5 GB of hbm and has 85.9 GB"):
        _rack70(big, 1)
    with pytest.raises(ValueError, match="pp on 2 chips: each chip needs 92.0 GB"):      # half the weights, whole KV
        _rack70(big, 2, "pp")
    with pytest.raises(ValueError, match="dp on 8 chips"):
        _rack70(big, 8, "dp")
    two, eight, stages = _rack70(big, 2), _rack70(big, 8), _rack70(big, 4, "pp")
    assert eight["compute_s"] == pytest.approx(big["step_s"] / 8) == pytest.approx(two["compute_s"] / 4)
    # 141 GB of weights read at no more than the A100's 2.04 TB/s: the unsplit step cannot be shorter.
    assert big["step_s"] > 141e9 / 2.04e12
    for row in (two, eight, stages):
        held = row["memory_per_chip"]
        assert held["needed_bytes"] <= held["capacity_bytes"] < held["one_chip_bytes"]
        assert 0 < row["scaling_efficiency"] < 1
        assert row["gpus"] * A100_IDLE_W < row["rack_power_w"] < row["gpus"] * 500 + 4 * 1000
        assert any("enough memory" in note for note in row["assumptions"])


def test_shard_size_is_the_engines_own_tp2_residency(big, monkeypatch):
    """Against the simulator's residency planner on a real TP=2 run, stopped once every tensor is placed."""
    import vlsr.evaluate as engine

    class Placed(BaseException):
        pass
    plan = engine.plan_residency

    def placed(*args, **kwargs):
        raise Placed(plan(*args, **kwargs)[2])
    monkeypatch.setattr(engine, "plan_residency", placed)
    with pytest.raises(Placed) as stopped:
        _evaluate(LLAMA70, A100, precision=BF16, parallelism={"tp": 2})
    used = stopped.value.args[0]["hbm"]
    assert _rack70(big, 2)["memory_per_chip"]["needed_bytes"] == pytest.approx(used, rel=1e-3)


def test_expert_shards_shrink_the_weights_only():
    held = {"weight": 93.1e9, "kv_cache": 5e9}
    memory = {"level": "hbm", "capacity_bytes": 80e9, "reserved_bytes": 0.0, "resident_bytes": held, "phase": "decode",
              "batch": 1, "context": 256, "build": {}}
    need = rack.memory_per_chip(rack.model_shape(MIXTRAL), memory, "ep", 8)["needed_bytes"]
    # 8 experts x 32 layers x 3 x 4096 x 14336 x 2 B = 90.2 GB, an eighth of it per chip; the other 2.9 GB and the KV whole.
    assert need == pytest.approx(90.2e9 / 8 + 2.9e9 + 5e9, rel=0.01)


def test_oversized_model_in_both_tools(big):
    from vlsr.mappers.base import CapacityError
    point = dict(batch=BATCH, context=CONTEXT, precision=BF16)
    with pytest.raises(CapacityError, match="fits in no memory level"):
        roofline_report(LLAMA70, A100, **point)
    rep = roofline_report(LLAMA70, A100, chips=8, topology="dgx_h100_nvswitch", algorithm="auto", **point)
    row = _rack70(big, 8)
    assert rep["summary"]["step_time_s"] == pytest.approx(row["step_s"])
    assert rep["rack"]["j_per_token_full_switch_power"] == pytest.approx(row["j_per_token"])
    assert _rows_j(rep) == pytest.approx(rep["summary"]["step_energy_j"], rel=1e-9)
    assert rep["rack"]["memory_per_chip"] == row["memory_per_chip"]
    with pytest.raises(ValueError, match="pp on 2 chips: each chip needs"):
        rack_report({**rep, "chips": 1, "hooks": {**rep["hooks"]}}, LLAMA70, chips=2, strategy="pp")


# ---- training -----------------------------------------------------------------------------------------------------
TRAIN = dict(batch=1, context=1024)


@pytest.fixture(scope="module")
def passes():
    return {phase: roofline_report(LLAMA8, B200, phase=phase, **TRAIN) for phase in ("train", "train_fwd", "train_bwd")}


def test_training_step_is_its_passes(passes):
    parts = passes["train"]["hooks"]["training"]["passes"]
    whole, fwd, bwd = (passes[p]["summary"] for p in ("train", "train_fwd", "train_bwd"))
    assert set(parts) == {"train_fwd", "train_bwd", "optimizer"}
    assert sum(row["time_s"] for row in parts.values()) == pytest.approx(whole["step_time_s"])
    assert parts["train_fwd"]["time_s"] == pytest.approx(fwd["step_time_s"], rel=0.02)
    assert parts["train_bwd"]["time_s"] == pytest.approx(bwd["step_time_s"], rel=0.02)
    # The backward pass forms two products (input and weight gradients) for the forward pass's one.
    flops = {p: sum(c["flops_per_step"] for c in passes[p]["compute"] if c["unit"] == "sm_tensor") for p in passes}
    assert flops["train_bwd"] / flops["train_fwd"] == pytest.approx(2, rel=0.02)
    assert 1.5 < bwd["step_time_s"] / fwd["step_time_s"] < 3 and 1.5 < bwd["step_energy_j"] / fwd["step_energy_j"] < 3
    for rep in passes.values():
        assert _rows_j(rep) == pytest.approx(rep["summary"]["step_energy_j"], rel=1e-9)
        assert rep["tokens_per_step"] == 1024 and B200_IDLE_W < rep["summary"]["power_w"] <= 1000.01
    # 8.03e9 parameters x 4 bytes of fp32 gradient; the forward pass has none.
    assert passes["train"]["hooks"]["training"]["gradient_bytes"] == pytest.approx(8.03e9 * 4, rel=1e-3)
    assert passes["train_fwd"]["hooks"]["training"]["gradient_bytes"] == 0


def _engine_collectives(model, phase, batch, context, **parallelism):
    """(bytes, count) by collective in the simulator's own graph of one rank."""
    from vlsr.run import ModelSource, make_scenario
    graph = ModelSource(model, build={"hybrid_training": True}).workload(
        make_scenario(phase, batch, context, None, parallelism, "adamw"))
    out = {}
    for op in graph.ops:
        if op.kind == "collective" and op.collective_bytes > 1e6:          # not the loss's 12 bytes a token
            size, count = out.get(op.collective, (0.0, 0))
            out[op.collective] = size + op.collective_bytes, count + 1
    return out


@pytest.mark.parametrize("phase", ("train_fwd", "train_bwd", "train"))
def test_training_traffic_is_the_engine_graphs(phase, passes):
    training = passes["train"]["hooks"]["training"]
    shape, tokens = rack.model_shape(LLAMA8, "bf16"), 8 * 2048
    plan = rack.traffic(shape, "tp", 8, tokens, phase, training)
    size, count = _engine_collectives(LLAMA8, phase, 8, 2048, tp=8)["all_reduce"]
    assert (sum(c for _, _, c in plan["ops"]), sum(s * c for _, s, c in plan["ops"])) == (count, pytest.approx(size))
    # One gradient sum per backward pass over DP: the engine's ring sends 2 x 7/8 of the gradients.
    ring = _engine_collectives(LLAMA8, phase, 8, 2048, dp=8).get("p2p", (0.0, 0))[0]
    ops = rack.traffic(shape, "dp", 8, tokens, phase, training)["ops"]
    sent = sum(c * rack.flat(k, s, 8, rack.levels("nvl72", 8)[0])["bytes_per_gpu"] for k, s, c in ops)
    assert sent == pytest.approx(ring, rel=1e-3) and bool(ops) == (phase != "train_fwd")


def test_expert_parallel_training_traffic_is_the_engine_graphs():
    shared = 6.4225e9                                                        # Mixtral's fp32 gradients outside the experts
    plan = rack.traffic(rack.model_shape(MIXTRAL, "bf16"), "ep", 8, 2048, "train_bwd", {"shared_gradient_bytes": shared})
    engine = _engine_collectives(MIXTRAL, "train_bwd", 8, 2048, dp=8, ep=8)
    (kind, size, count), (reduce, reduced, once) = plan["ops"]
    assert (kind, count, size * count) == ("all_to_all", 64, pytest.approx(engine["all_to_all"][0]))
    assert (reduce, once, 2 * 7 / 8 * reduced) == ("all_reduce", 1, pytest.approx(engine["p2p"][0], rel=1e-3))


@pytest.mark.parametrize("phase", ("train_fwd", "train_bwd", "train"))
@pytest.mark.parametrize("strategy,chips", [("tp", 8), ("dp", 72), ("pp", 8)])
def test_training_at_n_chips(passes, phase, strategy, chips):
    one = passes[phase]
    rep = rack_report(one, LLAMA8, chips=chips, strategy=strategy, algorithm="auto")
    s, k = rep["summary"], rep["rack"]
    assert _rows_j(rep) == pytest.approx(s["step_energy_j"], rel=1e-9)
    assert 0 < s["energy_floor_j"] <= s["step_energy_j"] and s["time_floor_s"] <= s["step_time_s"]
    assert k["step_s"] == pytest.approx(k["compute_s"] + k["comm_s"] + k["bubble_s"])
    assert sum(p["compute_s"] for p in k["phases"].values()) == pytest.approx(k["compute_s"])
    assert sum(p["comm_s"] for p in k["phases"].values()) == pytest.approx(k["comm_s"])
    assert 0 < k["scaling_efficiency"] <= 1 and chips * B200_IDLE_W < k["rack_power_w"] < chips * 1000 * 1.5
    if strategy == "pp":
        # n microbatches through n stages take 2n - 1 stage times; the optimizer runs once, after them.
        update = k["phases"].get("optimizer", {"compute_s": 0.0})["compute_s"]
        assert k["bubble_s"] == pytest.approx((k["compute_s"] - update) * 7 / 8)
    else:
        assert k["bubble_s"] == 0
    row = rack.rack(rack.model_shape(LLAMA8, "bf16"), rack.baseline_of(one), chips, "nvl72", strategy, "auto")
    assert (row["step_s"], row["phase"]) == (pytest.approx(s["step_time_s"]), phase)


def test_training_baseline_and_command_lines(passes, capsys):
    from vlsr.cli import main
    one = rack.chip_baseline(LLAMA8, B200, phase="train_bwd", **TRAIN)
    assert one == {**rack.baseline_of(passes["train_bwd"]), "mapper": one["mapper"]}
    args = ["--phase", "train_fwd", "--batch", "2", "--context", "256"]
    assert main(["rack", SMOL, B200, "--gpus", "1,3", "--topology", "nvl72", *args]) == 0
    out = capsys.readouterr().out
    assert "smollm2_135m on nvidia_b200: train_fwd" in out and "J/tok" in out and "skipped" not in out
    assert main(["roofline", SMOL, B200, "--chips", "3", *args]) == 0
    assert "passes, ms: train_fwd" in capsys.readouterr().out


def test_rack_model_shape_handles_all_catalog_models():
    """Every bundled catalog model (including Mamba-2/attention-only layers with mlp=None) parses cleanly in rack.model_shape."""
    import json
    catalog = json.loads((ROOT / "data/models/catalog.json").read_text())["models"]
    for entry in catalog:
        shape = rack.model_shape(ROOT / entry["path"])
        assert shape["hidden"] > 0 and shape["layers"] > 0 and shape["heads"] > 0
        if entry["id"] == "nemotron_cascade3_30b_a3b":
            assert shape["moe_runs"] > 0 and shape["experts"] == 128

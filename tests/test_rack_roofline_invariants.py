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
    default = rack_report(b200, LLAMA8, chips=8, algorithm="in_switch")      # the presets' default: int8
    assert _net(default, "scale_up")["bytes_per_step"] == pytest.approx(want * 8 / 4.5)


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

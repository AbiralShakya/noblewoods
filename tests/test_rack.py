"""Rack scale: each expected value is the hand derivation in docs/predictions/rack_scale.md or a measurement."""
import json
import statistics
from pathlib import Path

import pytest

from vlsr import rack

ROOT = Path(__file__).resolve().parents[1]
QWEN4 = str(ROOT / "examples/chips/qwen4_35b_a3b_config.json")
QWEN3 = str(ROOT / "examples/chips/qwen3_8b_config.json")
S_TP8_B16 = 16 * 2048 * 2          # batch x hidden x bf16 bytes


def test_tp8_ring_allreduce_on_900gbs_switch():
    # 2 (7/8) 65,536 / (0.601 x 450e9) = 0.42 us; 6.94 + 6.76 x 7 = 54.26 us (prediction point 1)
    up = rack.levels("dgx_h100_nvswitch", 8)[0]
    row = rack.flat("all_reduce", S_TP8_B16, 8, up)
    assert row["bytes_per_gpu"] == 2 * 7 / 8 * S_TP8_B16
    assert row["latency_s"] == pytest.approx(54.26e-6, rel=1e-3)
    assert row["bandwidth_s"] == pytest.approx(0.424e-6, rel=1e-2)
    assert row["seconds"] == pytest.approx(54.7e-6, rel=5e-3)


def test_tree_and_switch_reduction_latency_forms():
    up = rack.levels("dgx_h100_nvswitch", 8)[0]
    # tree: 6.94 + 2 log2(8) x 6.76/2 = 27.22 us + 0.42 us; switch: 6.94 + 6.76 + 65,536 / (0.601 x 450e9)
    assert rack.flat("all_reduce", S_TP8_B16, 8, up, "tree")["seconds"] == pytest.approx(27.64e-6, rel=5e-3)
    sw = rack.flat("all_reduce", S_TP8_B16, 8, up, "switch")
    assert sw["seconds"] == pytest.approx(13.94e-6, rel=5e-3)
    assert sw["bytes_per_gpu"] == S_TP8_B16          # "N+1 send" per GPU: the whole buffer once


def test_switch_reduction_refused_without_a_reducing_switch():
    with pytest.raises(ValueError):
        rack.flat("all_reduce", S_TP8_B16, 4, rack.levels("nv4_a100", 4)[0], "switch")


def test_nv4_board_tp4_allreduce():
    # B_inj = 3 x 100 GB/s; 2 (3/4) 65,536 / (0.601 x 300e9) = 0.545 us; 6.94 + 6.76 x 3 = 27.22 us
    row = rack.flat("all_reduce", S_TP8_B16, 4, rack.levels("nv4_a100", 4)[0])
    assert row["seconds"] == pytest.approx(27.77e-6, rel=5e-3)


def test_ep8_all_to_all():
    # 16 x 8 x 4,096 B = 524,288 B; 8.92 + 5.45 x 7 = 47.07 us + 458,752 / (0.555 x 450e9) = 1.84 us
    row = rack.flat("all_to_all", 16 * 8 * 2048 * 2, 8, rack.levels("dgx_h100_nvswitch", 8)[0])
    assert row["seconds"] == pytest.approx(48.91e-6, rel=5e-3)


def test_tp16_two_domains_hierarchical():
    # reduce-scatter + all-gather in the domain (7.70 + 5.68 x 7 and 7.55 + 5.65 x 7), all-reduce of S/8 over 2
    # domains (6.94 + 6.76): about 0.11 ms (point 3 said ~108 us from rounded terms)
    out = rack.collective("all_reduce", S_TP8_B16, 16, rack.levels("dgx_h100_nvswitch", 16))
    assert sum(v["seconds"] for v in out.values()) == pytest.approx(108e-6, rel=0.05)
    assert out["scale_out"]["bytes_per_gpu"] == pytest.approx(2 * 1 / 2 * S_TP8_B16 / 8)


def test_tp_traffic_from_qwen4_config():
    plan = rack.traffic(rack.model_shape(QWEN4), "tp", 8, 16)
    assert plan["ops"] == [("all_reduce", S_TP8_B16, 80)]
    assert S_TP8_B16 * 80 / 16 == 327_680       # all-reduce payload per token per step


def test_dense_model_has_no_expert_parallelism():
    with pytest.raises(ValueError):
        rack.traffic(rack.model_shape(QWEN3), "ep", 8, 16)


def test_nvswitch_power_is_the_lane_scaled_qm9700():
    watts, how = rack.switch_power_w("nvswitch_nvlink4")
    assert watts == pytest.approx(747 * 128 / 256)
    assert "ASSUMPTION" in how


def test_efficiency_formula_with_a_given_one_chip_step():
    one = {"chip": "given", "step_s": 0.085, "tokens_per_step": 16, "energy_j_per_step": 6.0, "static_w": 20.0}
    row = rack.rack(rack.model_shape(QWEN4), one, 8, "dgx_h100_nvswitch", "tp")
    t_comm = 80 * rack.flat("all_reduce", S_TP8_B16, 8, rack.levels("dgx_h100_nvswitch", 8)[0])["seconds"]
    assert row["scaling_efficiency"] == pytest.approx((0.085 / 8) / (0.085 / 8 + t_comm))
    # energy: chips 6 J + 8 x 20 W x t_comm; 4 switches x 373.5 W x step; links 2.94 pJ/b
    step = 0.085 / 8 + t_comm
    expected = 6.0 + 8 * 20.0 * t_comm + 4 * 373.5 * step + 8 * 114_688 * 80 * 8 * 2 * rack.copper_pj_per_bit() * 1e-12
    # always-on lanes: 18 ports x 2 lanes x 100 Gb/s per chip at 1.47 pJ/b, less the bits that moved
    expected += (8 * 36 * 100e9 * step - 8 * 114_688 * 80 * 8) * rack.copper_pj_per_bit() * 1e-12
    assert row["j_per_token"] * 16 == pytest.approx(expected, rel=1e-9)


def test_calibrated_level_against_held_out_nccl_tests():
    """The NV4 level against our nccl-tests (parsed by repro/rack_a100_check.py): held-out median error within
    the fit's stated 15 % on 2, 3 and 4 GPUs. The model is recomputed here, not read from the file."""
    data = json.loads((ROOT / "data/rack/a100_nccl_check.json").read_text())
    for g in (2, 3, 4):
        rows = [r for r in data["rows"] if r["gpus"] == g and r["held_out"]]
        level = rack.levels("nv4_a100", g)[0]
        errs = [abs(rack.flat(r["collective"], r["bytes"], g, level)["seconds"] / r["measured_s"] - 1) for r in rows]
        assert len(errs) > 40
        assert statistics.median(errs) < 0.15


def test_network_inventory_counts_every_domain():
    # one chip installs nothing; 32 GPUs on 8-GPU DGX H100 domains = 4 domains x 4 NVSwitches + 1 QM9700 (32 NICs)
    assert rack.levels("dgx_h100_nvswitch", 1)[0].switches == 0
    up, out = rack.levels("dgx_h100_nvswitch", 32)
    assert up.switches == 16 and out.switches == 1 and out.nics == 32


def test_switch_reduction_inside_the_domain_and_across():
    # Round 2 point 1: switch reduce-scatter (7.70 + 5.68/2) + 65,536/(0.555 x 450e9), switch all-gather
    # (7.55 + 5.65/2) + 65,536/(0.493 x 450e9), switch all-reduce of 8,192 B across (6.94 + 6.76) at 50 GB/s
    for n in (16, 72):
        out = rack.collective("all_reduce", S_TP8_B16, n, rack.levels("dgx_h100_nvswitch", n), "switch")
        assert sum(v["seconds"] for v in out.values()) == pytest.approx(35.4e-6, rel=5e-3)


def test_tree_at_72_and_extrapolation_label():
    # Round 2 point 2: 6.94 + 2 x 7 x 3.38 + 2 (71/72) 65,536/(0.601 x 900e9) = 54.6 us
    row = rack.flat("all_reduce", S_TP8_B16, 72, rack.levels("nvl72", 72)[0], "tree")
    assert row["seconds"] == pytest.approx(54.6e-6, rel=5e-3)
    assert "extrapolated (measured up to 3 peers)" in row["label"]
    assert "extrapolated" not in rack.flat("all_reduce", S_TP8_B16, 4, rack.levels("nv4_a100", 4)[0])["label"]
    auto = rack.collective("all_reduce", S_TP8_B16, 72, rack.levels("nvl72", 72), "auto")
    assert auto["nvl72"]["algorithm"] == "switch"       # 13.8 us < tree 54.6 us < ring 487 us


def test_pro_rata_switch_ports():
    # 450 GB/s per GPU over 25 GB/s ports = 18 ports per GPU; N=8: 144 of 4 x 64; N=2 uses 36 of one switch's 64
    assert rack.levels("dgx_h100_nvswitch", 8)[0].ports_used == 144
    up = rack.levels("dgx_h100_nvswitch", 2)[0]
    assert (up.switches, up.ports_used, up.radix) == (1, 36, 64)


def test_rack_matches_the_simulators_tp2_layer_allreduces():
    """Check of the rack model against the simulator's own TP=2 run (data/rack/sim_a100_hgx4_tp2.json, written by
    repro/rack_from_tp_run.py from the run): the 80 layer all-reduces' total time agrees within 1 %."""
    sim = json.loads((ROOT / "data/rack/sim_a100_hgx4_tp2.json").read_text())["collectives"]
    layer = sum(sim[k]["seconds"] for k in ("attn.tp_allreduce", "gdn.tp_allreduce", "moe.tp_allreduce"))
    assert sum(sim[k]["count"] for k in ("attn.tp_allreduce", "gdn.tp_allreduce", "moe.tp_allreduce")) == 80
    plan = rack.traffic(rack.model_shape(QWEN4), "tp", 2, 16)
    (kind, size, count), = plan["ops"]
    model = count * rack.flat(kind, size, 2, rack.levels("nv4_a100", 2)[0])["seconds"]
    assert model == pytest.approx(layer, rel=0.01)


@pytest.mark.parametrize("name", ["a100_hgx4_tp2_decode", "nw45_final_decode", "nw45_final_prefill",
                                  "nw45_final_fast_decode", "nw45_final_fast_prefill"])
def test_published_sweeps_are_what_the_rack_model_returns(name, monkeypatch):
    """data/rack/sweep_*.json is the rack model on the one-chip steps of data/rack/one_chip.json. Stale after a change of
    the model: run repro/rack_sweep.py or repro/rack_a100_tp2.py again."""
    monkeypatch.syspath_prepend(str(ROOT / "repro"))
    import rack_sweep

    from vlsr import strict_json

    chip, phase = name.rsplit("_", 1)
    published = json.loads((ROOT / f"data/rack/sweep_{name}.json").read_text())
    store = json.loads((ROOT / "data/rack/one_chip.json").read_text())
    rows = []
    for label in dict.fromkeys(row["model_label"] for row in published):
        config = rack_sweep.MODELS[label]
        (one,) = [step for key, step in store.items()
                  if key.startswith(f"{chip}@") and f"|{Path(config).stem}@" in key and f"|{phase}|" in key]
        shape = rack.model_shape(str(ROOT / "examples/chips" / config), one.get("activation_format"))
        rows += rack_sweep.plan_rows(label, shape, one)
    assert len(rows) == len(published)
    for row, stored in zip(json.loads(strict_json.dumps(rows)), published):
        where = [stored[key] for key in ("model_label", "topology", "strategy", "algorithm", "gpus")]
        now, then = _flat(row), _flat(stored)
        numbers = {path for path, value in now.items() if isinstance(value, float)}
        assert {p: v for p, v in now.items() if p not in numbers} == {p: v for p, v in then.items() if p not in numbers}, where
        assert {p: now[p] for p in numbers} == pytest.approx({p: then[p] for p in numbers}, rel=1e-9), where


def _flat(node, path=""):
    """{path: leaf} of nested JSON; the notes, whose wording may change, are left out."""
    if isinstance(node, dict):
        return {k: v for key, item in node.items() if key not in ("assumptions", "notes")
                for k, v in _flat(item, f"{path}/{key}").items()}
    return {path: node}


ONE = {"chip": "x", "step_s": 0.0256, "tokens_per_step": 16, "energy_j_per_step": 2.0, "static_w": 60.0}
SHAPE = {"hidden": 2048, "layers": 40, "experts": 0, "top_k": 0, "kv_heads": 8, "bytes": 2, "name": "m"}


def test_installed_lanes_stay_on():
    """8 chips x 72 lanes x 100 Gb/s x copper pJ/bit on the chips' side, less the bits that moved; its own line."""
    r = rack.rack(SHAPE, ONE, 8, "nvl72", "tp", "switch")
    level = r["levels"]["nvl72"]
    capacity = 8 * 36 * 2 * 100e9 * r["step_s"]
    moved = level["bytes_per_gpu"] * 8 * 8
    assert level["lanes_idle_j"] == pytest.approx((capacity - moved) * rack.copper_pj_per_bit() * 1e-12)
    assert r["energy_j_per_step"]["nvl72_lanes_idle_j"] == level["lanes_idle_j"]
    # every other line is what it was: switches at full power, both copper traversals of the moved bits
    assert level["switch_j"] == pytest.approx(5 * 373.5 * r["step_s"])
    assert level["link_j"] == pytest.approx(moved * 2 * rack.copper_pj_per_bit() * 1e-12)


def test_no_lanes_without_a_network_and_none_added_to_the_measured_board():
    for gpus, topology in ((1, "nvl72"), (4, "nv4_a100")):
        r = rack.rack(SHAPE, ONE, gpus, topology, "tp", "ring")
        assert all(level["lanes_idle_j"] == 0 for level in r["levels"].values())


def test_optical_engines_of_the_scale_out_stay_on():
    """16 GPUs in two DGX domains: 16 optical NIC cables to one leaf, two directions each, 400 Gb/s."""
    out = rack.levels("dgx_h100_nvswitch", 16)[1]
    assert out.idle_bits_per_s == 16 * 2 * 400e9
    assert out.lanes_idle_w(0) == pytest.approx(16 * 2 * 0.4 * rack.optical_pj_per_bit())


def test_port_fraction_scales_bandwidth_lanes_and_switches():
    full, eighth = rack.scaleup_level("nvl72", 8), rack.scaleup_level("nvl72", 8, 1 / 8)
    assert (full.switches, full.ports_used) == (5, 8 * 36)
    assert eighth.bytes_per_s == full.bytes_per_s / 8
    assert (eighth.switches, eighth.ports_used) == (1, 8 * 5)            # 4.5 ports round up to 5
    assert eighth.idle_bits_per_s == 8 * 5 * 2 * 100e9
    assert rack.scaleup_level("dgx_h100_nvswitch", 8, 0.5).switches == 2
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="port_fraction"):
            rack.scaleup_level("nvl72", 8, bad)
    with pytest.raises(ValueError, match="measured board"):
        rack.scaleup_level("nv4_a100", 4, 0.5)

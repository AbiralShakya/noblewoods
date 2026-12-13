"""Miller factors of measured link data (noblewoods.derivations.link_coupling) and their opt-in use."""

import dataclasses
import json
import math
import shutil

import numpy as np
import pytest

from noblewoods.derivations import link_coupling as lc
from noblewoods.derivations import link_activity as la


def _stats(bits, topology="line", **kw):
    bits = np.asarray(bits, dtype=np.uint8)
    return lc.coupling_stats(bits, lc.neighbour_pairs(bits.shape[1], topology, **kw))


def test_hand_cases_same_quiet_opposite():
    same = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]]
    s = _stats(same)
    assert s["miller_energy"] == 0.0 and s["miller_delay_worst"] == 0.0 and s["joint"]["same"] == 1.0
    opposite = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]]
    s = _stats(opposite)
    assert s["miller_energy"] == 2.0 and s["miller_delay_worst"] == 2.0 and s["joint"]["opposite"] == 1.0
    one = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]          # middle lane alone toggles: quiet neighbours
    s = _stats(one)
    assert s["miller_energy"] == 1.0 and s["miller_delay_worst"] == 1.0


def test_random_bits_give_the_default():
    w = lc.random_words(1024 // 8 * 2049, 8, seed=5)
    for topo, kw in (("line", {}), ("grid", {"c_axial": 1.0, "c_diag": 0.3})):
        s = lc.stream_coupling(w, 8, 1024, topo, **kw)
        assert abs(s["miller_energy"] - 1.0) < 0.01
        assert abs(s["joint"]["one"] - 0.5) < 0.01 and abs(s["joint"]["opposite"] - 0.125) < 0.01
        assert s["miller_delay_worst"] == pytest.approx(2.0)


def test_energy_miller_matches_the_capacitance_matrix_energy():
    """Independent check: supply energy V_new^T C_T dV of workloads.weight_stats over a long stream; its coupling
    part over that of quiet neighbours (C_c to ground) is the derived energy Miller factor."""
    from workloads.weight_stats import build_1d_ct_matrix, compute_ct_transition_energy

    rng = np.random.default_rng(2)
    n = 16
    base = rng.integers(0, 2, size=(20001, 1))
    bits = np.where(rng.random((20001, n)) < 0.7, base, rng.integers(0, 2, size=(20001, n))).astype(np.uint8)
    v0, v1 = bits[:-1].astype(float), bits[1:].astype(float)
    e = lambda ct: float(np.sum(compute_ct_transition_energy(v0, v1, ct)))
    e_none = e(build_1d_ct_matrix(n, 1.0, 0.0))
    e_coup = e(build_1d_ct_matrix(n, 1.0, 1.0)) - e_none
    quiet = np.diag([1.0 + (int(i > 0) + int(i < n - 1)) for i in range(n)])
    e_quiet = e(quiet) - e_none
    assert e_coup / e_quiet == pytest.approx(_stats(bits)["miller_energy"], rel=2e-3)


def test_bit_plane_packing_matches_weight_stats():
    from workloads.weight_stats import _pack_beats

    w = lc.random_words(64 * 9, 8, seed=1)
    bits = ((w[:, None] >> np.arange(8)) & 1).astype(np.uint8)
    for pk in lc.PACKINGS:
        assert np.array_equal(lc.lane_bits(w, 8, 64, pk), _pack_beats(bits, 64, pk))


def test_bus_invert_never_toggles_more_than_half_a_word():
    w = lc.random_words(64 * 300, 8, seed=4)
    tx = lc.bus_invert_bits(lc.lane_bits(w, 8, 64), 8)
    d = np.abs(np.diff(tx.astype(int), axis=0)).reshape(-1, 8, 9)[:, :, :8].sum(axis=2)
    assert d.max() <= 4


def test_published_values_and_random_control():
    pub = json.loads(lc.JSON_PATH.read_text())
    tab = lc.table_from_json()
    assert set(tab["weight"]) >= {"int8", "fp8_e4m3", "bf16"}
    for cls in ("kv_cache", "activation"):
        assert set(tab[cls]) == set(lc.RUNTIME_FMTS), cls
        assert set(pub["delay"][cls]["bf16"]) == set(lc.TOPOLOGIES), cls
    for cls in ("weight", "kv_cache", "activation"):
        for fmt, per in pub["detail"][cls].items():
            for key, cell in per.items():
                assert abs(cell["random_control"]["miller_energy"] - 1.0) < 0.02, (cls, fmt, key)
                assert cell["miller_energy_real_minus_random"] == pytest.approx(
                    cell["real"]["miller_energy"] - cell["random_control"]["miller_energy"], abs=2e-4)


def test_runtime_record_is_compact_and_from_the_pinned_model():
    from noblewoods.derivations import link_activity as la

    rt = json.loads(lc.RUNTIME_PATH.read_text())
    assert lc.RUNTIME_PATH.stat().st_size < 1_000_000
    prov = json.loads(la.RAW_PATH.read_text())["_provenance"]["Qwen/Qwen3-0.6B"]
    assert rt["_provenance"]["checkpoint_sha256"] == prov["checkpoint_sha256"]
    assert rt["_provenance"]["tokenizer_sha256"] == prov["tokenizer_sha256"]
    for cls in ("kv_cache", "activation"):
        assert {r["text"] for r in rt[cls]["streams"]} == {"prose", "code"}
        for r in rt[cls]["streams"]:
            assert set(r["fmt"]) == set(lc.RUNTIME_FMTS)
            cell = r["fmt"]["int8"]["sram_bus_2d"]["word_contiguous"]
            assert set(cell) == set(lc.CELL_KEYS)                     # statistics only, no tensors
    pub = json.loads(lc.JSON_PATH.read_text())
    assert lc.publish(json.loads(lc.RAW_PATH.read_text()), rt)["evaluator"] == pub["evaluator"]


def test_runtime_records_of_captured_arrays():
    rng = np.random.default_rng(3)
    T, L, d, h, hd = 16, 2, 64, 2, 32
    dims = {"attn_in": d, "q": 2 * d, "k": d, "v": d, "o_in": 2 * d, "o_out": d, "mlp_in": d, "down_in": 3 * d,
            "down_out": d}
    A = {f"{li}.{n}": rng.standard_normal((T, w)).astype(np.float32) for li in range(L) for n, w in dims.items()}
    kv = [(rng.standard_normal((h, T, hd)).astype(np.float32),) * 2 for _ in range(L)]
    r = lc.runtime_records(A, kv, L, layer_every=1, n_tok=2, max_beats=16, links=("hbm_phy",), grid_c=(1.0, 0.0),
                           log=lambda *_: None)
    assert [x["layer"] for x in r["kv_cache"]] == [0, 1] and len(r["activation"]) == 2
    assert all(t >= T // 4 for t in (x["token"] for x in r["activation"]))
    ctrl = lc.runtime_controls(max_beats=16, links=("hbm_phy",), grid_c=(1.0, 0.0))
    raw = {"weights": {"tensors": [], "random_control": ctrl}}
    rt = {c: {"streams": r[c], "random_control": ctrl} for c in ("kv_cache", "activation")}
    summ = lc.summarize(raw, rt)
    assert set(summ) == {"kv_cache", "activation"}
    cell = summ["kv_cache"]["nvfp4"]["line/word_contiguous"]
    assert 0.0 < cell["real"]["miller_energy"] < 2.0 and "random_control" in cell


def test_spice_check_agrees_without_fitting():
    pub = json.loads(lc.JSON_PATH.read_text())
    sc = pub["spice_check"]
    for name in ("real", "random_control"):
        for variant, r in sc[name].items():
            assert r["miller_energy_spice"] == pytest.approx(r["miller_energy_derived"], abs=0.05), (name, variant)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not installed")
def test_spice_bus_check_runs_a_short_stream(tmp_path):
    bits = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0], [0, 1, 1], [1, 1, 1], [0, 0, 0]] * 3, dtype=np.uint8)
    r = lc.spice_bus_check(bits, workdir=tmp_path, length_um=500.0)
    assert r["e_coupling_spice_pj"] == pytest.approx(r["e_coupling_derived_pj"], rel=0.15)


# ---- silicon.links: miller_delay and the coupling split ------------------------------------------------------

def test_links_default_is_unchanged_and_split_is_linear():
    from silicon.links import characterize_link_detailed

    lm, _ = characterize_link_detailed("x", "45nm_freepdk45_vtl", "wire_2d", length_mm=2.0)
    assert "miller_delay" not in lm.derived_from and lm.miller == 1.0 and lm.coupling_topology == "line"
    lm2, d2 = characterize_link_detailed("x", "45nm_freepdk45_vtl", "wire_2d", length_mm=2.0, miller=0.8,
                                         miller_delay=1.0)
    assert lm2.switching_pj_per_toggle == pytest.approx(lm.switching_pj_per_toggle - 0.2 * lm.coupling_pj_per_toggle)
    assert lm2.lane_rate_gbps == lm.lane_rate_gbps and lm2.latency_ns == lm.latency_ns
    worst, dw = characterize_link_detailed("x", "45nm_freepdk45_vtl", "wire_2d", length_mm=2.0, miller_delay=2.0)
    assert worst.switching_pj_per_toggle > lm.switching_pj_per_toggle      # drivers sized for opposite neighbours
    with pytest.raises(ValueError, match="miller_delay"):
        characterize_link_detailed("x", "45nm_freepdk45_vtl", "hybrid_bond_3d", pitch_um=4.0, miller_delay=2.0,
                                   calibrate="spice")


def test_evaluator_link_miller_is_opt_in():
    from noblewoods.evaluate import _link_access_energy_pj, _miller_for
    from noblewoods.spec import LinkModel

    lk = LinkModel(name="l", kind="wire_2d", energy_pj_per_bit=0.2, activity=0.5, fixed_pj_per_bit=0.0,
                   switching_pj_per_toggle=0.4, coupling_pj_per_toggle=0.2, miller=1.0, coupling_topology="line")
    assert _miller_for(lk, None) is None
    assert _miller_for(lk, {"grid": 0.5}) is None and _miller_for(lk, {"line": 0.5}) == 0.5
    plain = dataclasses.replace(lk, coupling_pj_per_toggle=None)
    assert _miller_for(plain, 0.5) is None


@pytest.mark.parametrize("clock, closes", [(2, True), (4, False)])
def test_evaluator_resizes_the_wire_at_the_same_clock_for_miller_two(clock, closes):
    from noblewoods.evaluate import evaluate
    from silicon.links import characterize_link_detailed
    from test_evaluate_helpers import gemm, toy_hw, wl_of

    args = ("phy", "45nm_freepdk45_vtl", "wire_2d")
    params = {"length_mm": 2, "clock_ghz": clock, "activity": 0.5}
    link, quiet = characterize_link_detailed(*args, miller=1, **params)
    opposite_link, opposite = characterize_link_detailed(*args, miller=2, **params)
    assert quiet.lane_rate_gbps == clock
    assert (opposite.lane_rate_gbps == clock) is closes
    assert (opposite.n_repeaters, opposite.repeater_size) != (quiet.n_repeaters, quiet.repeater_size)

    hw = dataclasses.replace(toy_hw(), links={"phy": link})
    wl = wl_of([gemm("matmul", 1, 128, 128)])
    options = {"pin": {"matmul.w": "dram"}}
    baseline = evaluate(hw, wl, **options)
    quiet_report = evaluate(hw, wl, link_miller={"cls:weight": 1}, **options)
    opposite_report = evaluate(hw, wl, link_miller={"cls:weight": {"line": 2}}, **options)
    term = "link:phy"
    assert quiet_report.energy_by_component[term] == baseline.energy_by_component[term]
    assert opposite_report.step_time_s == baseline.step_time_s
    assert opposite_report.feasible is closes
    if not closes:
        assert any("installed 4 Gb/s per lane" in reason for reason in opposite_report.infeasibility_reasons)
    assert opposite_report.energy_by_component[term] == pytest.approx(
        baseline.energy_by_component[term] * opposite_link.energy_pj_per_bit / link.energy_pj_per_bit)
    assert opposite_report.options["link_activity"]["phy"]["miller_sizing"]["matmul.w"] == {
        "miller": 2, "repeater_count": opposite.n_repeaters, "repeater_size": opposite.repeater_size,
        "lane_rate_gbps": opposite.lane_rate_gbps,
    }


def test_miller_sizing_uses_hot_wire_resistance():
    from noblewoods.thermal_links import reprice
    from silicon.links import characterize_link, resize_link_miller

    wire = characterize_link("phy", "45nm_freepdk45_vtl", "wire_2d", length_mm=2, clock_ghz=4)
    hot_wire, _ = reprice(wire, 100)
    _, cold = resize_link_miller(wire, 2)
    _, hot = resize_link_miller(hot_wire, 2)
    assert hot.delay_ps > cold.delay_ps
    assert hot.lane_rate_gbps < cold.lane_rate_gbps


def test_miller_map_by_class_and_format():
    from types import SimpleNamespace as NS

    t = NS(name="w0", cls="weight", fmt="int8")
    u = NS(name="x", cls="recurrent_state", fmt="bf16")
    wl = NS(ops=[NS(accesses=[NS(tensor=t), NS(tensor=u)])])
    m = lc.miller_map(wl, {"weight": {"int8": {"line": 0.8, "grid": 0.9}}})
    assert m == {"w0": {"line": 0.8, "grid": 0.9}}


def test_miller_map_takes_the_class_each_tensor_is():
    from types import SimpleNamespace as NS

    tab = lc.table_from_json()
    ts = [NS(name="w", cls="weight", fmt="int8"), NS(name="kv", cls="kv_cache", fmt="int8"),
          NS(name="x", cls="activation", fmt="int8")]
    m = lc.miller_map(NS(ops=[NS(accesses=[NS(tensor=t) for t in ts])]), tab)
    assert m == {"w": tab["weight"]["int8"], "kv": tab["kv_cache"]["int8"], "x": tab["activation"]["int8"]}
    assert m["kv"] != m["w"] and m["x"] != m["w"]

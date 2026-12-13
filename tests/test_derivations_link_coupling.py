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
    for fmt, per in pub["detail"]["weight"].items():
        for key, cell in per.items():
            assert abs(cell["random_control"]["miller_energy"] - 1.0) < 0.02, (fmt, key)
            assert cell["miller_energy_real_minus_random"] == pytest.approx(
                cell["real"]["miller_energy"] - cell["random_control"]["miller_energy"], abs=2e-4)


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


def test_miller_map_by_class_and_format():
    from types import SimpleNamespace as NS

    t = NS(name="w0", cls="weight", fmt="int8")
    u = NS(name="x", cls="recurrent_state", fmt="bf16")
    wl = NS(ops=[NS(accesses=[NS(tensor=t), NS(tensor=u)])])
    m = lc.miller_map(wl, {"weight": {"int8": {"line": 0.8, "grid": 0.9}}})
    assert m == {"w0": {"line": 0.8, "grid": 0.9}}

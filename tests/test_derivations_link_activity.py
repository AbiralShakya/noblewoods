"""noblewoods.derivations.link_activity: toggle statistics, stream orders, and the published JSON."""

import json

import numpy as np
import pytest

from noblewoods.derivations import link_activity as la


def test_constant_stream_never_toggles():
    for wb, dt in ((8, np.uint8), (16, np.uint16), (32, np.uint32)):
        s = la.toggle_stats(np.full(4096, 0x5A, dtype=dt), wb, 256)
        assert s["toggle"] == 0.0
        assert s["iid_toggle"] == 0.0


def test_iid_uniform_bits_toggle_half():
    rng = np.random.default_rng(1)
    for wb, dt in ((8, np.uint8), (16, np.uint16)):
        s = la.toggle_stats(rng.integers(0, 2 ** wb, 1 << 17, dtype=dt), wb, 1024)
        assert s["toggle"] == pytest.approx(0.5, abs=0.005)
        assert s["iid_toggle"] == pytest.approx(0.5, abs=0.002)
    nib = la.toggle_stats(rng.integers(0, 16, 1 << 16, dtype=np.uint8), 4, 1024)
    assert nib["toggle"] == pytest.approx(0.5, abs=0.01)


def test_alternating_lane_pattern_and_packing():
    # beats alternate all-zeros / all-ones: every lane toggles every beat
    w = np.tile(np.array([0x00] * 4 + [0xFF] * 4, dtype=np.uint8), 100)
    assert la.toggle_stats(w, 8, 32)["toggle"] == 1.0
    # the same words on a link twice as wide put 0x00 and 0xFF in one beat: no lane ever changes
    assert la.toggle_stats(w, 8, 64)["toggle"] == 0.0


def test_matches_weight_stats_link_bit_statistics():
    """Same words, same packing: the exact per-lane toggle rate of workloads.weight_stats."""
    from workloads.weight_stats import link_bit_statistics

    rng = np.random.default_rng(2)
    w = rng.standard_normal((64, 256)) * np.exp(rng.standard_normal((64, 1)))
    # Build values exactly representable in BF16 so truncation and rounding agree.
    w = (w.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    for fmt in ("int8", "bf16"):
        ours = la.toggle_stats(la.encode_words(w, fmt).reshape(-1), la.WORD_BITS[fmt], 512)["toggle"]
        ref = link_bit_statistics(w, fmt, np.eye(512), payload_lanes=512, vdd=1.0)["toggle_rate"]
        assert ours == pytest.approx(ref, abs=1e-12)


def test_weight_stream_orders_are_permutations():
    w = np.arange(512 * 384, dtype=np.uint32).reshape(512, 384)
    for o in la.WEIGHT_ORDERS:
        s = la.weight_stream(w, o)
        assert np.array_equal(np.sort(s), w.reshape(-1))
    s = la.weight_stream(w, "ws_tile")
    # first array row of the first tile: k = 0, output channels 0..255
    assert np.array_equal(s[:256], w[:256, 0])
    k = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    assert np.array_equal(np.sort(la.kv_stream(k, k, "token_major")), np.sort(la.kv_stream(k, k, "head_major")))


def test_bus_invert_never_exceeds_half_per_word():
    rng = np.random.default_rng(3)
    w = rng.integers(0, 256, 1 << 15, dtype=np.uint8)
    bi = la.bus_invert_toggle(w, 8, 256)
    assert 0.35 < bi < la.toggle_stats(w, 8, 256)["toggle"]


def test_activity_map_uses_class_and_format():
    from noblewoods.ir import Access, Op, Tensor, Workload

    t_w = Tensor("L0.attn.q_proj", "weight", 100.0, "int8")
    t_kv = Tensor("L0.kv", "kv_cache", 100.0, "bf16", shared_across_batch=False)
    t_x = Tensor("buf.x", "activation", 10.0, "fp16", shared_across_batch=False)
    op = Op(name="mm", kind="matmul", phase="decode", flops=1.0, compute_fmt="int8",
            accesses=(Access(t_w, read_bytes=100.0), Access(t_kv, read_bytes=100.0), Access(t_x, read_bytes=10.0)))
    wl = Workload(name="w", phase="decode", batch=1, seq_len=1, tokens_per_step=1, ops=[op])
    table = {"weight": {"int8": 0.49}, "kv_cache": {"bf16": 0.38}, "activation": {"bf16": 0.4}}
    assert la.activity_map(wl, table) == {"L0.attn.q_proj": 0.49, "L0.kv": 0.38}
    with pytest.raises(KeyError):
        la.activity_map(wl, table, strict=True)


def test_published_json_matches_function_on_cached_slice():
    d = json.loads(la.JSON_PATH.read_text())
    assert d["check"]["slice_sha256"] == la.sha256_file(la.CHECK_SLICE_PATH)
    got = la.check_slice_stats(np.load(la.CHECK_SLICE_PATH))
    for fmt, per in d["check"]["toggle_ws_tile"].items():
        for ln, v in per.items():
            assert got[fmt][ln] == pytest.approx(v, abs=1e-6)
    # every evaluator value is a probability and the headline formats are present
    tab = la.table_from_json()
    for cls, fmt in (("weight", "int8"), ("weight", "bf16"), ("kv_cache", "bf16"), ("activation", "bf16")):
        assert 0.0 < tab[cls][fmt] <= 0.5 + 1e-3
    for k, v in la.scenario_activity("int8", "bf16", "bf16", tab).items():
        assert 0.0 < v < 1.0, k


def test_bf16_rounds_ties_to_even_and_fp8_preserves_sign():
    bf16_ties = np.array([0x3F808000, 0x3F818000, 0x80000000], dtype=np.uint32).view(np.float32)
    np.testing.assert_array_equal(la.encode_words(bf16_ties, "bf16"), [0x3F80, 0x3F82, 0x8000])
    np.testing.assert_array_equal(la.encode_words([448, -448, 0, -0.0, 1], "fp8_e4m3"),
                                  [0x7E, 0xFE, 0x00, 0x80, 0x38])

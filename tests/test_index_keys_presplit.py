"""fp32 matmuls on arrays without fp32 (BuildOptions.fp32_matmul_lowering): the dtype lowering splits only operands
whose dtype needs it; legacy_resplit widens and splits every operand (runs before Dec 20 2026). Qwen4's indexer is the
case: both operands are stored bf16, so the dtype lowering is one bf16 array pass with fp32 accumulation."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "tests/fixtures/hf_configs/qwen4_35b_a3b/config.json"


def _bf16(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16 << 16).astype(np.uint32).view(np.float32)


def _split(x):
    hi = _bf16(x)
    return hi, _bf16((x - hi).astype(np.float32))


def _acc(*passes):
    s = np.zeros((passes[0][0].shape[0], passes[0][1].shape[0]), np.float32)
    for a, b in passes:
        s = (s + (a.astype(np.float64) @ b.astype(np.float64).T).astype(np.float32)).astype(np.float32)
    return s


def test_bf16_operands_need_no_split_scores_bit_identical():
    # legacy: q.k ~ qh.kh + qh.kr + qr.kh in fp32, in that order. A bf16 value widened to fp32 splits into itself and an
    # exact zero residual, so for bf16 q and k (Qwen4's index_qk and index-key cache) the legacy result equals the single
    # bf16 x bf16 pass with fp32 accumulation (dtype lowering); with an fp32 query it equals the two passes qh.k + qr.k.
    rng = np.random.default_rng(0)
    k = _bf16(rng.normal(0, 1, (64, 128)).astype(np.float32))
    for q in (_bf16(rng.normal(0, 1, (8, 128)).astype(np.float32)), rng.normal(0, 1, (8, 128)).astype(np.float32)):
        qh, qr = _split(q); kh, kr = _split(k)
        assert np.array_equal(kh, k) and not np.any(kr)
        legacy = _acc((qh, kh), (qh, kr), (qr, kh))
        dtype = _acc((q, k)) if not np.any(qr) else _acc((qh, k), (qr, k))
        assert np.array_equal(legacy, dtype)


def _workload(lowering, batch=16, ctx=32768):
    from vlsr.ir import Scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    return build_workload(load_config(str(MODEL)), Scenario(phase="decode", batch=batch, seq_len=ctx),
                          BuildOptions(fp32_matmul_lowering=lowering))


def _lowered(lowering):
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import hardware_spec
    from vlsr.vector import lower_matrix_emulation
    hw = hardware_spec(compile_chip(ROOT / "examples/chips/nw45_final.yaml"), str(MODEL), 16, 32768)
    return lower_matrix_emulation(_workload(lowering), hw, {}, {})


def test_dtype_lowering_is_one_array_pass_and_legacy_reproduces_the_old_lowering():
    dtype, legacy = _lowered("dtype"), _lowered("legacy_resplit")
    ix = lambda w: [o for o in w.ops if o.name.startswith("L3.indexer")]
    # legacy: widen of 16 x 4 x 128 query + 16 x 8,192 x 128 key words, a split of both, three bf16 array passes
    conv = next(o for o in ix(legacy) if o.name == "L3.indexer_operand_convert")
    assert conv.vector_ops["convert"] == 16 * 4 * 128 + 16 * 8192 * 128
    assert [o.name for o in ix(legacy) if o.name.endswith("split_bf16")] == ["L3.indexer_scores.split_bf16"]
    assert len([o for o in ix(legacy) if o.name.startswith("L3.indexer_scores") and o.kind == "matmul"]) == 3
    # dtype: no widen, no split, one pass; the key bytes it reads are the cache's bf16 bytes
    assert not any(o.name in ("L3.indexer_operand_convert",) or o.name.endswith("split_bf16") for o in ix(dtype))
    passes = [o for o in ix(dtype) if o.name.startswith("L3.indexer_scores") and o.kind == "matmul"]
    assert len(passes) == 1 and passes[0].compute_fmt == "bf16"
    key = next(a for a in passes[0].accesses if a.tensor.name == "L3.index_k")
    assert key.read_bytes == 16 * 8192 * 128 * 2


def test_chip_spec_reaches_the_legacy_lowering_and_records_it():
    from types import SimpleNamespace
    import yaml
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import _mutate
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_final.yaml").read_text())
    spec["choices"]["fp32_matmul_lowering"] = "legacy_resplit"
    e = compile_chip(spec).design_edits
    d = {"workload": {"phase": "decode", "build": {}}, "hardware": {}}
    assert e["fp32_matmul_lowering"] == "legacy_resplit"
    _mutate(d, SimpleNamespace(design_edits={"fp32_matmul_lowering": e["fp32_matmul_lowering"]}, spec={}), "m")
    assert d["workload"]["build"]["fp32_matmul_lowering"] == "legacy_resplit"
    w = _workload("legacy_resplit", batch=1, ctx=4096)
    assert w.meta["build_options"]["fp32_matmul_lowering"] == "legacy_resplit"     # in every run's provenance


def test_gdn_qk_l2norm_in_kernel_moves_the_arithmetic_and_drops_the_write_back():
    # With the fused recurrent update (as nw45's interposer base builds it), in_kernel moves the l2norm's operations
    # into state_fused unchanged and removes the standalone pass's bf16 read and write of q|k|v; separate_pass is the
    # old lowering.
    from vlsr.ir import Scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    cfg = load_config(str(MODEL))
    w = {m: build_workload(cfg, Scenario(phase="decode", batch=16, seq_len=4096),
                           BuildOptions(gdn_fused_decode=True, gdn_qk_l2norm=m)) for m in ("in_kernel", "separate_pass")}
    get = lambda wl, n: next((o for o in wl.ops if o.name == n), None)
    old_l2, new_gates = get(w["separate_pass"], "L0.qk_l2norm_gates"), get(w["in_kernel"], "L0.qk_gates")
    assert get(w["in_kernel"], "L0.qk_l2norm_gates") is None and new_gates is not None
    assert not any(a.tensor.name.endswith("gdn_qkv") for a in new_gates.accesses)
    fused_old, fused_new = get(w["separate_pass"], "L0.state_fused"), get(w["in_kernel"], "L0.state_fused")
    for k in set(old_l2.vector_ops) | set(fused_old.vector_ops):
        total_old = old_l2.vector_ops.get(k, 0) + fused_old.vector_ops.get(k, 0)
        assert total_old == pytest.approx(new_gates.vector_ops.get(k, 0) + fused_new.vector_ops.get(k, 0))
    assert w["in_kernel"].meta["build_options"]["gdn_qk_l2norm"] == "in_kernel"

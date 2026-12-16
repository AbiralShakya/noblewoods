"""Hand-built hardware and workloads for the evaluator tests (no tests in this file).

Numbers here are test fixtures, not literature constants: they are chosen so every
expected answer can be computed by hand in the tests.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from noblewoods.ir import Access, Op, Tensor, Workload
from noblewoods.spec import HardwareSpec, _hardware_from_rates

TOY: Dict[str, Any] = {
    "name": "toy",
    "compute": [
        {"name": "mxu", "kind": "systolic", "count": 1, "shape": [256, 256], "freq_ghz": 1.0,
         "macs_per_pe_per_cycle": {"bf16": 1}, "energy_pj_per_mac": {"bf16": 1.0},
         "dataflow": "weight_stationary", "fold_pipelining": "double_buffered", "accumulator_fmt": {"bf16": "fp32"}},
        {"name": "vpu", "kind": "vector", "count": 1, "freq_ghz": 1.0, "flops_per_cycle": 256,
         "vector_rates": {c: 256 for c in ("fma", "add", "mul", "compare", "reduce", "convert", "rotate",
                                            "exp", "rsqrt", "div")},
         "energy_pj_per_flop": 1.0,
         "energy_pj_per_vector_op": {c: 1.0 for c in ("compare", "convert", "rotate", "exp", "rsqrt", "div")},
         "executes": ["vector", "gather"]},
    ],
    "memory": [
        {"name": "sram", "capacity": "16MiB", "bandwidth": "4TB/s", "energy_pj_per_bit": 0.25,
         "access_granularity_bytes": 8, "random_access_efficiency": 1.0, "stream_efficiency": 1.0},
        {"name": "dram", "capacity": "8GB", "bandwidth": "100GB/s", "energy_pj_per_bit": 4.0,
         "location": "off_package", "link": "phy", "access_granularity_bytes": 32, "random_access_efficiency": 1.0,
         "stream_efficiency": 1.0, "staged_through": [], "io_included": True},
    ],
    "links": {"phy": {"kind": "offchip", "energy_pj_per_bit": 1.0, "activity": 0.5}},
    "fusion": {"patterns": ["attention", "gemm_epilogue", "norm"],
               "overlap": {"attention": True, "gemm_epilogue": True, "norm": True}},
    # The hand-computed answers in the tests are for the analytic mapper; pin it so an
    # installed Timeloop (the default matmul mapper when available) does not change them.
    "meta": {"thermal_attribution": {"link_die_fraction": 0.5}, "mapper": "analytic"},
    "package": {"area_mm2": 100.0},
    "thermal": {"max_w_per_mm2": 10.0, "policy": "throttle"},
}


def toy_hw(**patch: Any) -> HardwareSpec:
    d = copy.deepcopy(TOY)
    for k, v in patch.items():
        d[k] = v
    return _hardware_from_rates(d)


def gemm(name: str, m: int, n: int, k: int, w: Optional[Tensor] = None, fmt: str = "bf16",
         layer: Optional[int] = None, deps=()) -> Op:
    """One GEMM C[m,n] = A[m,k] W[k,n], bf16 operands, every byte declared once."""
    w = w or Tensor(f"{name}.w", "weight", k * n * 2, fmt)
    a = Tensor(f"{name}.x", "activation", m * k * 2, fmt, shared_across_batch=False)
    c = Tensor(f"{name}.y", "activation", m * n * 2, fmt, shared_across_batch=False)
    return Op(name, "matmul", "decode", 2.0 * m * n * k, fmt,
              (Access(w, w.bytes), Access(a, a.bytes), Access(c, 0.0, c.bytes)), m=m, n=n, k=k, layer=layer,
              deps=tuple(deps))


def wl_of(ops: List[Op], tokens: int = 1, **meta: Any) -> Workload:
    return Workload("test", ops[0].phase if ops else "decode", 1, 1, tokens, list(ops), meta=dict(meta))


def attention_decode(S: int, heads: int = 32, head_dim: int = 128, batch: int = 1, group: str = "L0.attention",
                     exp_per_score: float = 1.0) -> List[Op]:
    """QK^T -> softmax -> PV for one decode token per sequence, scores/probs transient."""
    G = batch * heads
    q = Tensor("q", "activation", G * head_dim * 2, "bf16", False)
    kc = Tensor("k_cache", "kv_cache", G * S * head_dim * 2, "bf16", False)
    vc = Tensor("v_cache", "kv_cache", G * S * head_dim * 2, "bf16", False)
    sc = Tensor("scores", "activation", G * S * 2, "bf16", False, transient=True)
    pr = Tensor("probs", "activation", G * S * 2, "bf16", False, transient=True)
    o = Tensor("attn_out", "activation", G * head_dim * 2, "bf16", False)
    qk = Op("qk", "matmul", "decode", 2.0 * G * S * head_dim, "bf16",
            (Access(q, q.bytes), Access(kc, kc.bytes), Access(sc, 0.0, sc.bytes)),
            m=1, n=S, k=head_dim, count=G, fusion_group=group)
    n = G * S
    sm = Op("softmax", "vector", "decode", 4.0 * n, "bf16", (Access(sc, sc.bytes), Access(pr, 0.0, pr.bytes)),
            vector_ops={"compare": n, "exp": exp_per_score * n, "add": n, "div": n}, fusion_group=group)
    pv = Op("pv", "matmul", "decode", 2.0 * G * S * head_dim, "bf16",
            (Access(pr, pr.bytes), Access(vc, vc.bytes), Access(o, 0.0, o.bytes)),
            m=1, n=head_dim, k=S, count=G, fusion_group=group)
    return [qk, sm, pv]


def tiny_decoder(layers: int = 4, d: int = 1024, ffn: int = 3072, vocab: int = 32000, batch: int = 1,
                 seq: int = 4096, kv_heads: int = 8, heads: int = 16, head_dim: int = 64,
                 fmt: str = "bf16") -> Workload:
    """A small dense decoder decode step, hand-built (stand-in until workloads.builders lands)."""
    bpe = 2.0
    ops: List[Op] = []
    B = batch
    emb = Tensor("embed", "embedding_table", vocab * d * bpe, fmt)
    h = Tensor("h0", "activation", B * d * bpe, fmt, False)
    ops.append(Op("embed", "gather", "decode", 0.0, fmt, (Access(emb, B * d * bpe), Access(h, 0.0, h.bytes)),
                  gather_rows=B, gather_row_bytes=d * bpe))
    for L in range(layers):
        x = Tensor(f"L{L}.x", "activation", B * d * bpe, fmt, False)
        ops.append(Op(f"L{L}.norm1", "vector", "decode", 4.0 * B * d, fmt, (Access(x, x.bytes), Access(x, 0.0, x.bytes)),
                      vector_ops={"fma": B * d, "reduce": B * d, "rsqrt": B, "mul": B * d}, layer=L))
        qkv_n = (heads + 2 * kv_heads) * head_dim
        wqkv = Tensor(f"L{L}.wqkv", "weight", d * qkv_n * bpe, fmt)
        qkv = Tensor(f"L{L}.qkv", "activation", B * qkv_n * bpe, fmt, False)
        ops.append(Op(f"L{L}.qkv", "matmul", "decode", 2.0 * B * d * qkv_n, fmt,
                      (Access(x, x.bytes), Access(wqkv, wqkv.bytes), Access(qkv, 0.0, qkv.bytes)),
                      m=B, n=qkv_n, k=d, layer=L))
        kc = Tensor(f"L{L}.k_cache", "kv_cache", B * seq * kv_heads * head_dim * bpe, fmt, False)
        vc = Tensor(f"L{L}.v_cache", "kv_cache", B * seq * kv_heads * head_dim * bpe, fmt, False)
        G = B * heads
        sc = Tensor(f"L{L}.scores", "activation", G * seq * bpe, fmt, False, transient=True)
        pr = Tensor(f"L{L}.probs", "activation", G * seq * bpe, fmt, False, transient=True)
        ao = Tensor(f"L{L}.attn_out", "activation", B * heads * head_dim * bpe, fmt, False)
        grp = f"L{L}.attention"
        ops.append(Op(f"L{L}.qk", "matmul", "decode", 2.0 * G * seq * head_dim, fmt,
                      (Access(qkv, qkv.bytes), Access(kc, kc.bytes), Access(sc, 0.0, sc.bytes)),
                      m=1, n=seq, k=head_dim, count=G, layer=L, fusion_group=grp))
        n = G * seq
        ops.append(Op(f"L{L}.softmax", "vector", "decode", 4.0 * n, fmt, (Access(sc, sc.bytes), Access(pr, 0.0, pr.bytes)),
                      vector_ops={"compare": n, "exp": n, "add": n, "div": n}, layer=L, fusion_group=grp))
        ops.append(Op(f"L{L}.pv", "matmul", "decode", 2.0 * G * seq * head_dim, fmt,
                      (Access(pr, pr.bytes), Access(vc, vc.bytes), Access(ao, 0.0, ao.bytes)),
                      m=1, n=head_dim, k=seq, count=G, layer=L, fusion_group=grp))
        wo = Tensor(f"L{L}.wo", "weight", heads * head_dim * d * bpe, fmt)
        x2 = Tensor(f"L{L}.x2", "activation", B * d * bpe, fmt, False)
        ops.append(Op(f"L{L}.o_proj", "matmul", "decode", 2.0 * B * heads * head_dim * d, fmt,
                      (Access(ao, ao.bytes), Access(wo, wo.bytes), Access(x2, 0.0, x2.bytes)),
                      m=B, n=d, k=heads * head_dim, layer=L))
        ops.append(Op(f"L{L}.norm2", "vector", "decode", 4.0 * B * d, fmt, (Access(x2, x2.bytes), Access(x2, 0.0, x2.bytes)),
                      vector_ops={"fma": B * d, "reduce": B * d, "rsqrt": B, "mul": B * d}, layer=L))
        wup = Tensor(f"L{L}.w_up", "weight", d * 2 * ffn * bpe, fmt)
        u = Tensor(f"L{L}.up", "activation", B * 2 * ffn * bpe, fmt, False)
        ops.append(Op(f"L{L}.up", "matmul", "decode", 2.0 * B * d * 2 * ffn, fmt,
                      (Access(x2, x2.bytes), Access(wup, wup.bytes), Access(u, 0.0, u.bytes)), m=B, n=2 * ffn, k=d,
                      layer=L))
        g = Tensor(f"L{L}.act", "activation", B * ffn * bpe, fmt, False)
        ops.append(Op(f"L{L}.swiglu", "vector", "decode", 4.0 * B * ffn, fmt, (Access(u, u.bytes), Access(g, 0.0, g.bytes)),
                      vector_ops={"exp": B * ffn, "div": B * ffn, "mul": 2 * B * ffn}, layer=L))
        wdn = Tensor(f"L{L}.w_down", "weight", ffn * d * bpe, fmt)
        y = Tensor(f"L{L + 1}.x", "activation", B * d * bpe, fmt, False)
        ops.append(Op(f"L{L}.down", "matmul", "decode", 2.0 * B * ffn * d, fmt,
                      (Access(g, g.bytes), Access(wdn, wdn.bytes), Access(y, 0.0, y.bytes)), m=B, n=d, k=ffn, layer=L))
    xf = Tensor(f"L{layers}.x", "activation", B * d * bpe, fmt, False)
    lm = Tensor("lm_head", "weight", d * vocab * bpe, fmt)
    lo = Tensor("logits", "activation", B * vocab * bpe, fmt, False)
    ops.append(Op("lm_head", "matmul", "decode", 2.0 * B * d * vocab, fmt,
                  (Access(xf, xf.bytes), Access(lm, lm.bytes), Access(lo, 0.0, lo.bytes)), m=B, n=vocab, k=d))
    return Workload(f"tiny_decoder_L{layers}_d{d}", "decode", batch, seq, batch, ops,
                    meta={"builder": "tests/test_evaluate_helpers.tiny_decoder (hand-built)",
                          "layers": layers, "d_model": d})


# The tile presets must load (their links derive through silicon.links): no skip guard, so a
# broken loader fails the tests instead of hiding them (review B7).
TILE_SKIP = None

# The tile presets state thermal.model hotspot (HotSpot 7.0 junction temperatures). Where the
# pinned HotSpot is not installed, tests that are not about thermal run the presets' stated
# first-order alternative instead (thermal.max_w_per_mm2, backend w_per_mm2); the HotSpot tests
# themselves skip.
from noblewoods.backends import is_available  # noqa: E402

HOTSPOT = is_available("thermal", "hotspot")
NO_HOTSPOT = None if HOTSPOT else ("HotSpot 7.0 not installed (third_party/hotspot/install.sh; "
                                   "$NOBLEWOODS_HOTSPOT)")
TILE_THERMAL: Dict[str, Any] = {} if HOTSPOT else {"backends": {"thermal": "w_per_mm2"}}
TILE_THERMAL_CLI: List[str] = [] if HOTSPOT else ["--backend", "thermal=w_per_mm2"]


# The H100 preset declares its L2 staging reservation unpublished, so an evaluation of the
# bare preset is refused and names memory.hbm.staging_buffer_bytes.l2. Tests of other behaviour
# assert a reservation through the general asserted-input mechanism.
H100_TEST_STAGING: Dict[str, Any] = {"asserted": {"memory.hbm.staging_buffer_bytes.l2": {
    "value": "4KiB", "source": "Test fixture: asserted L2 transfer buffer", "scope": "memory.hbm"}}}


# fabric_hbm characterizes only the paired analog idle of its KR4 lanes, so the complete PHY
# standby is a declared gap and thermal and board power stay unchecked. Tests of limit decisions
# declare a complete-PHY standby for the fixture.
FABRIC_TEST_KR4_STANDBY: Dict[str, Any] = {"system": {"between": {"endpoint_characterization": {
    "leakage_w_per_lane": {"value": 0.02, "basis": "complete_phy_idle",
                           "source": "Test fixture: declared complete KR4 PHY standby",
                           "scope": "One direction and one paired TX/RX lane."}}}}}


def without_gathers(wl: Workload) -> Workload:
    """``wl`` without its indexed gathers, for tiers whose indexed service is a declared gap."""
    from dataclasses import replace

    return replace(wl, ops=[op for op in wl.ops if op.kind != "gather"])


def fabric_test_hbm_circuit(dq: bool = False) -> Dict[str, Any]:
    """A synthetic HBM circuit assertion for fabric tests whose assertions need DRAM array energy.

    ``dq``: also price the DQ lanes, for a tier whose attachment has no clocked DQ characterization.
    """
    from test_dram_energy_paths import _reference_dram_circuit

    circuit = {key: value for key, value in _reference_dram_circuit().items() if dq or key != "dq"}
    return {"asserted": {"memory.hbm.dram_circuit": {
        "scope": "memory.hbm", "value": circuit, "source": "Synthetic HBM circuit fixture."}}}


def characterized_fabric(hardware: Dict[str, Any], *, dq: bool = False) -> Dict[str, Any]:
    """A fabric hardware mapping with the fixture HBM circuit and, on a board network, KR4 standby.

    For tests whose subject needs complete energy and power coverage.
    """
    out = copy.deepcopy(hardware)
    out["asserted"] = {**out.get("asserted", {}), **fabric_test_hbm_circuit(dq)["asserted"]}
    system = out.setdefault("system", {})
    if "between" not in system or system["between"] is not None:
        between = system.setdefault("between", {}) or {}
        characterization = between.setdefault("endpoint_characterization", {})
        characterization.update(copy.deepcopy(
            FABRIC_TEST_KR4_STANDBY["system"]["between"]["endpoint_characterization"]))
        system["between"] = between
    return out


def h100_test_hw() -> HardwareSpec:
    """The H100 preset with the test fixture's asserted L2 staging reservation."""
    from noblewoods.run import load_hw

    return load_hw("nvidia_h100_sxm", patch=H100_TEST_STAGING)


def tile_opts(name: str) -> Dict[str, Any]:
    """evaluate() options for preset ``name``: TILE_THERMAL for the tile presets, else none."""
    return dict(TILE_THERMAL) if name.startswith("tile_45nm") else {}


def _git_timeout(*_args, **_kwargs):
    import subprocess
    raise subprocess.TimeoutExpired("git", 10)


def test_git_guard_waits_out_an_overloaded_host_only(monkeypatch, tmp_path):
    import os
    import subprocess

    import pytest

    from noblewoods import evaluate as ev

    calls = []

    def slow_then_answer(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            _git_timeout()
        return subprocess.CompletedProcess(args, 0, stdout="abc\n")

    monkeypatch.setattr(ev.subprocess, "run", slow_then_answer)
    monkeypatch.setattr(os, "getloadavg", lambda: (10_000.0, 0.0, 0.0))
    assert ev._git(tmp_path, "rev-parse", "HEAD") == "abc"
    assert len(calls) == 2
    monkeypatch.setattr(ev.subprocess, "run", _git_timeout)
    monkeypatch.setattr(os, "getloadavg", lambda: (0.0, 0.0, 0.0))
    with pytest.raises(TimeoutError, match=r"git rev-parse did not answer within the 10 s host hang guard \(one-minute load 0"):
        ev.git_info(tmp_path)
    ticks = iter(range(0, 1000, 30))
    monkeypatch.setattr(ev.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(os, "getloadavg", lambda: (10_000.0, 0.0, 0.0))
    with pytest.raises(TimeoutError, match="host hang guard"):
        ev._git(tmp_path, "status", "--porcelain")

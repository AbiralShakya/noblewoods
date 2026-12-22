"""Error of each SFU candidate on real Qwen4 decode operands, at the op outputs the model stores.

Data: the B300 capture ($VLSR_QWEN4_FWD, not distributed: layers 0 (GDN) and 3 (attention), 32 decode tokens after
a 4,096-token prefill; run_ece462_qwen4_fwd.py is the capture script) and the same file's weights.

For each op whose 1/x or 1/sqrt(x) the SFU would take, the output is computed twice in fp32 (numpy float32, every
other step exact as the reference GPU does it) and stored in the format the model stores it (bf16):
    ref: the reciprocal / rsqrt correctly rounded (float64 then fp32, as FPnew's IEEE div/sqrt gives),
    sfu: the reciprocal / rsqrt from sfu_model (bit-accurate to sfu.v),
then  SQNR = 10 log10(sum ref^2 / sum (sfu - ref)^2)  over the op's outputs, the share of stored bf16 words that
differ, and the raw relative error of the SFU result on these operands.

Operands marked "proxy" are not the exact tensor the op sees (the capture does not hold it); the proxy is named.

Usage: python measure_numerics.py OUT.json
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sfu_model as S  # noqa: E402

DATA = Path(os.environ.get("VLSR_QWEN4_FWD", HERE / "qwen4_fwd"))
EPS = 1e-6   # RMSNorm epsilon (assumption: the Qwen3.5/Qwen4 family default; only shifts the operand by <1e-6)


def load(path, keys):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n)); base = 8 + n
        out = {}
        for k in keys:
            v = h[k]; s, e = v["data_offsets"]; f.seek(base + s); b = f.read(e - s)
            if v["dtype"] == "BF16":
                a = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                a = np.frombuffer(b, {"F32": np.float32, "I16": np.int16, "I32": np.int32, "BOOL": np.bool_}[v["dtype"]])
            out[k] = a.reshape(v["shape"])
        return out


def bf16(x):
    """Round fp32 to bf16 (RNE), returned as fp32."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16 << 16
    return b.astype(np.uint32).view(np.float32)


def rcp_ref(x):
    return (1.0 / np.asarray(x, np.float64)).astype(np.float32)


def rsqrt_ref(x):
    return (1.0 / np.sqrt(np.asarray(x, np.float64))).astype(np.float32)


class Op:
    def __init__(self, name, fn, operand, build, proxy=None):
        self.name, self.fn, self.operand, self.build, self.proxy = name, fn, np.asarray(operand, np.float32), build, proxy

    def run(self, cfg):
        ref_r = rcp_ref(self.operand) if self.fn == "rcp" else rsqrt_ref(self.operand)
        sfu_r = S.apply(self.fn, cfg, self.operand)
        y_ref = bf16(self.build(ref_r)).astype(np.float64)
        y_sfu = bf16(self.build(sfu_r)).astype(np.float64)
        err = y_sfu - y_ref
        nsr = float((err ** 2).sum() / (y_ref ** 2).sum())
        rel = np.abs(sfu_r.astype(np.float64) - ref_r) / np.abs(ref_r)
        return {"sqnr_db": (float(-10 * np.log10(nsr)) if nsr > 0 else float("inf")), "nsr": nsr,
                "bf16_words_differ": float((err != 0).mean()), "outputs": int(y_ref.size),
                "sfu_operands": int(self.operand.size), "sfu_rel_err_rms": float(np.sqrt((rel ** 2).mean())),
                "sfu_rel_err_max": float(rel.max())}


def ops():
    f0, f3 = DATA / "tensors_l0.safetensors", DATA / "tensors_l3.safetensors"
    W = DATA / "weights_l0_l3.safetensors"
    out = []
    for L, f in ((0, f0), (3, f3)):
        t = load(f, ["moe.router_logits", "moe.topk_expert_ids", "moe.topk_expert_weights", "moe.routed_gate_up_in",
                     "moe.routed_down_in", "moe.shared_gate_up_in", "moe.shared_expert_gate_out",
                     "hc.attn_in_streams", "hc.mlp_in_streams", "hc.attn_mixed_out", "hc.mlp_mixed_out"])
        # router: softmax over 256 (fp32), top-8, renormalise (run_ece462_qwen4_fwd.py lines 278-282)
        lg = t["moe.router_logits"].astype(np.float32)
        e = np.exp(lg - lg.max(-1, keepdims=True)).astype(np.float32)
        den = e.sum(-1, keepdims=True).astype(np.float32)
        ids = t["moe.topk_expert_ids"].astype(np.int64)

        def router(r, e=e, ids=ids):
            p = (e * r).astype(np.float32)
            top = np.take_along_axis(p, ids, -1)
            return top
        out.append(Op(f"l{L}.router.softmax_den", "rcp", den, router))
        top = np.take_along_axis((e / den).astype(np.float32), ids, -1)
        s2 = top.sum(-1, keepdims=True).astype(np.float32)
        out.append(Op(f"l{L}.router.topk_renorm", "rcp", s2, lambda r, top=top: top * r))
        # routed experts SiLU: g = gate rows of gate_up_proj; silu(g) * u (stored bf16 as routed_down_in)
        x = t["moe.routed_gate_up_in"]
        tw = load(W, [f"l{L}.mlp.experts.{int(i)}.gate_up_proj" for i in np.unique(ids)
                      if f"l{L}.mlp.experts.{int(i)}.gate_up_proj" in _keys(W)])
        G, U, chk = [], [], []
        for tok in range(ids.shape[0]):
            for j, eid in enumerate(ids[tok]):
                k = f"l{L}.mlp.experts.{int(eid)}.gate_up_proj"
                if k not in tw:
                    continue
                gu = (tw[k].astype(np.float32) @ x[tok, j].astype(np.float32)).astype(np.float32)
                G.append(bf16(gu[:512])); U.append(bf16(gu[512:])); chk.append(t["moe.routed_down_in"][tok, j])
        G, U = np.array(G), np.array(U)
        ex = (1 + np.exp(-G.astype(np.float32))).astype(np.float32)
        out.append(Op(f"l{L}.experts.silu", "rcp", ex, lambda r, G=G, U=U: G * r * U))
        _sanity[f"l{L}.experts.silu"] = _db(np.array(chk), bf16(G * rcp_ref(ex) * U))
        # shared expert: silu(gate) * up, and sigmoid(shared_expert_gate)
        xs = t["moe.shared_gate_up_in"].astype(np.float32)
        sw = load(W, [f"l{L}.mlp.shared_expert.gate_proj.weight", f"l{L}.mlp.shared_expert.up_proj.weight"])
        gs = bf16(xs @ sw[f"l{L}.mlp.shared_expert.gate_proj.weight"].T.astype(np.float32))
        us = bf16(xs @ sw[f"l{L}.mlp.shared_expert.up_proj.weight"].T.astype(np.float32))
        exs = (1 + np.exp(-gs)).astype(np.float32)
        out.append(Op(f"l{L}.shared.silu", "rcp", exs, lambda r, g=gs, u=us: g * r * u))
        z = t["moe.shared_expert_gate_out"].astype(np.float32)
        out.append(Op(f"l{L}.shared.sigmoid_gate", "rcp", (1 + np.exp(-z)).astype(np.float32), lambda r: r))
        # hyper-connection RMSNorm over the 4 x 2048 streams (hc_norm.weight is [8192])
        for nm in ("attn", "mlp"):
            hs = t[f"hc.{nm}_in_streams"].reshape(32, -1).astype(np.float32)
            ms = ((hs * hs).mean(-1, keepdims=True) + EPS).astype(np.float32)
            out.append(Op(f"l{L}.hc_{nm}.rmsnorm", "rsqrt", ms, lambda r, hs=hs: hs * r))
            # block input RMSNorm (proxy: the HC mixed output, the stream the block's norm reads)
            hm = t[f"hc.{nm}_mixed_out"].astype(np.float32)
            mm = ((hm * hm).mean(-1, keepdims=True) + EPS).astype(np.float32)
            out.append(Op(f"l{L}.{nm}_norm.rmsnorm", "rsqrt", mm, lambda r, hm=hm: hm * r,
                          proxy="operand from hc mixed output"))
    # GDN (layer 0): beta = sigmoid(b); z gate silu(z) in the gated norm; q/k L2 norms; gated RMSNorm
    g = load(f0, ["gdn.in_proj_b.out", "gdn.in_proj_z.out", "gdn.in_proj_qkv.out", "gdn.out_proj.in"])
    b = g["gdn.in_proj_b.out"].astype(np.float32)
    out.append(Op("l0.gdn.beta_sigmoid", "rcp", (1 + np.exp(-b)).astype(np.float32), lambda r: r))
    zz = g["gdn.in_proj_z.out"].astype(np.float32)
    out.append(Op("l0.gdn.z_silu", "rcp", (1 + np.exp(-zz)).astype(np.float32), lambda r, zz=zz: zz * r))
    qk = g["gdn.in_proj_qkv.out"][:, :4096].reshape(32, 32, 128).astype(np.float32)
    ss = ((qk * qk).sum(-1, keepdims=True) + EPS).astype(np.float32)
    out.append(Op("l0.gdn.qk_l2norm", "rsqrt", ss, lambda r, qk=qk: qk * r, proxy="pre-conv q,k (in_proj_qkv.out)"))
    o = g["gdn.out_proj.in"].reshape(32, 32, 128).astype(np.float32)
    mo = ((o * o).mean(-1, keepdims=True) + EPS).astype(np.float32)
    out.append(Op("l0.gdn.gated_rmsnorm", "rsqrt", mo, lambda r, o=o: o * r, proxy="post-norm out_proj.in"))
    # attention (layer 3): q/k RMSNorm per 256-wide head and softmax denominators over the selected positions
    a = load(f3, ["attn.q_proj.out", "attn.k_proj.out", "attn.kv_read_k", "attn.kv_read_v", "attn.indexer_valid_mask"])
    q = a["attn.q_proj.out"].reshape(32, 32, 256)[:, ::2].astype(np.float32)     # proxy: q half of (q, gate) pairs
    k = a["attn.k_proj.out"].reshape(32, 2, 256).astype(np.float32)
    for nm, v in (("q", q), ("k", k)):
        mv = ((v * v).mean(-1, keepdims=True) + EPS).astype(np.float32)
        out.append(Op(f"l3.attn.{nm}_rmsnorm", "rsqrt", mv, lambda r, v=v: v * r, proxy="interleaved head layout assumed"))
    K = a["attn.kv_read_k"].astype(np.float32); V = a["attn.kv_read_v"].astype(np.float32)
    mask = a["attn.indexer_valid_mask"]
    qn = q / np.sqrt((q * q).mean(-1, keepdims=True) + EPS)
    s = np.einsum("thd,thpd->thp", qn, np.repeat(K, 8, 1)) / np.float32(16.0)
    s = np.where(mask[:, None, :], s, -np.inf).astype(np.float32)
    p = np.exp(s - s.max(-1, keepdims=True)).astype(np.float32)
    den = p.sum(-1, keepdims=True).astype(np.float32)
    num = np.einsum("thp,thpd->thd", p, np.repeat(V, 8, 1)).astype(np.float32)
    out.append(Op("l3.attn.softmax_den", "rcp", den, lambda r, num=num: num * r,
                  proxy="scores from q_proj.out (no RoPE, interleaved layout assumed) and the read K/V"))
    return out


_sanity = {}
_KEYS = {}


def _keys(path):
    if path not in _KEYS:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            _KEYS[path] = set(json.loads(f.read(n)))
    return _KEYS[path]


def _db(ref, var):
    ref = ref.astype(np.float64); var = var.astype(np.float64)
    return float(10 * np.log10((ref ** 2).sum() / max(((ref - var) ** 2).sum(), 1e-300)))


# Tolerance (ours, from the repository's own evidence: numerics/RESULTS.md B6): the summed op
# noise-to-signal ratio predicts decode KL (w8: summed NSR 0.0029 over 22 ops -> KL 0.0114, the smallest measured
# variant). The SFU may add at most 1 % of that budget, summed over every SFU op measured here: NSR <= 2.9e-5.
BUDGET_NSR = 0.01 * 0.0029


def main(path):
    O = ops()
    res = {"data": str(DATA), "budget_nsr": BUDGET_NSR, "budget_rule": "summed SFU-added NSR <= 1 % of the w8 "
           "summed op NSR (RESULTS.md B6: 0.0029 over 22 ops, decode KL 0.0114)",
           "sanity_reconstruction_db": _sanity, "ops": {o.name: {"fn": o.fn, "proxy": o.proxy} for o in O},
           "configs": {}}
    for cfg in S.CONFIGS:
        rows = {o.name: o.run(cfg) for o in O}
        tot = sum(r["nsr"] for r in rows.values())
        res["configs"][cfg] = {"ops": rows, "summed_nsr": tot,
                               "summed_db": float(-10 * np.log10(tot)) if tot else float("inf"),
                               "within_budget": bool(tot <= BUDGET_NSR),
                               "worst_op": min(rows, key=lambda k: rows[k]["sqnr_db"])}
        print(cfg, f"summed NSR {tot:.3g} ({res['configs'][cfg]['summed_db']:.1f} dB)",
              "PASS" if tot <= BUDGET_NSR else "FAIL", "worst", res["configs"][cfg]["worst_op"],
              f"{rows[res['configs'][cfg]['worst_op']]['sqnr_db']:.1f} dB")
    print("sanity", _sanity)
    Path(path).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

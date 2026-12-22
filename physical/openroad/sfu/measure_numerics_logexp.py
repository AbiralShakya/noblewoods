"""exp2 and log2 candidates of the SFU on real Qwen4 operands (see docs/predictions/sfu_log_exp_numerics.md).

exp sites: the 25 ops of measure_numerics.py that hold an exp (SiLU / sigmoid 1 + exp(-x), router and attention
softmax), recomputed with exp(z) = exp2(fp32(z * log2 e)) on the SFU, the SFU reciprocal (l12, the unit's decision)
kept where the op takes one; reference: correctly rounded fp32 exp and reciprocal. Metric: summed op NSR at bf16
outputs, budget 2.9e-5.

log sites: Gumbel-max over Qwen4 router logits (stand-in for vocabulary logits, which were not captured): token =
argmax(x log2 e - log2(-log2 u)) with both log2 on the SFU, against the float64 sampler argmax(x - ln(-ln u)) on
the same u; also the fp32 path the chip uses today (natural log by the FPnew recipe, modelled as the correctly
rounded fp32 log). Metric: total-variation distance between the samplers' token distributions and the flip rate.

    python measure_numerics_logexp.py OUT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_numerics as M  # noqa: E402
import sfu_model as S  # noqa: E402

LOG2E = np.float32(1.4426950408889634)
DRAWS = 1 << 16          # Gumbel draws per logit row
BUDGET_TV = 1e-3


def f32_exp(z):
    return np.exp(np.asarray(z, np.float64)).astype(np.float32)


def sfu_exp(cfg, z):
    t = (np.asarray(z, np.float32) * LOG2E).astype(np.float32)          # FPnew fp32 multiply, RNE
    return S.apply("exp2", cfg, t)


def exp_ops(cfg):
    """(name, reference output, SFU output) for each exp site, outputs stored bf16."""
    f0, f3 = M.DATA / "tensors_l0.safetensors", M.DATA / "tensors_l3.safetensors"
    W = M.DATA / "weights_l0_l3.safetensors"
    rcp = lambda x: S.apply("rcp", "l12", x)
    out = []

    def silu_pair(name, g, u=None):
        g = np.asarray(g, np.float32)
        ref = g * M.rcp_ref((1 + f32_exp(-g)).astype(np.float32)) * (1 if u is None else u)
        new = g * rcp((1 + sfu_exp(cfg, -g)).astype(np.float32)) * (1 if u is None else u)
        cur = g * rcp((1 + f32_exp(-g)).astype(np.float32)) * (1 if u is None else u)
        out.append((name, ref, new, cur))

    for L, f in ((0, f0), (3, f3)):
        t = M.load(f, ["moe.router_logits", "moe.topk_expert_ids", "moe.routed_gate_up_in", "moe.shared_gate_up_in",
                       "moe.shared_expert_gate_out"])
        lg = t["moe.router_logits"].astype(np.float32)
        z = (lg - lg.max(-1, keepdims=True)).astype(np.float32)
        for tag, e in (("ref", f32_exp(z)), ("new", sfu_exp(cfg, z))):
            p = (e * M.rcp_ref(e.sum(-1, keepdims=True).astype(np.float32))).astype(np.float32)
            if tag == "ref":
                pr = p
        cur = pr
        out.append((f"l{L}.router.softmax", pr, (sfu_exp(cfg, z) * rcp(sfu_exp(cfg, z).sum(-1, keepdims=True)
                                                                         .astype(np.float32))).astype(np.float32),
                    (f32_exp(z) * rcp(f32_exp(z).sum(-1, keepdims=True).astype(np.float32))).astype(np.float32)))
        ids = t["moe.topk_expert_ids"].astype(np.int64)
        names = [f"l{L}.mlp.experts.{int(i)}.gate_up_proj" for i in np.unique(ids)]
        tw = M.load(W, [n for n in names if n in M._keys(W)])
        x = t["moe.routed_gate_up_in"]
        G, U = [], []
        for tok in range(ids.shape[0]):
            for j, eid in enumerate(ids[tok]):
                k = f"l{L}.mlp.experts.{int(eid)}.gate_up_proj"
                if k in tw:
                    gu = (tw[k].astype(np.float32) @ x[tok, j].astype(np.float32)).astype(np.float32)
                    G.append(M.bf16(gu[:512])); U.append(M.bf16(gu[512:]))
        silu_pair(f"l{L}.experts.silu", np.array(G), np.array(U))
        xs = t["moe.shared_gate_up_in"].astype(np.float32)
        sw = M.load(W, [f"l{L}.mlp.shared_expert.gate_proj.weight", f"l{L}.mlp.shared_expert.up_proj.weight"])
        gs = M.bf16(xs @ sw[f"l{L}.mlp.shared_expert.gate_proj.weight"].T.astype(np.float32))
        us = M.bf16(xs @ sw[f"l{L}.mlp.shared_expert.up_proj.weight"].T.astype(np.float32))
        silu_pair(f"l{L}.shared.silu", gs, us)
        zz = t["moe.shared_expert_gate_out"].astype(np.float32)
        out.append((f"l{L}.shared.sigmoid_gate", M.rcp_ref(1 + f32_exp(-zz)), rcp(1 + sfu_exp(cfg, -zz)),
                    rcp(1 + f32_exp(-zz))))
    g = M.load(f0, ["gdn.in_proj_b.out", "gdn.in_proj_z.out"])
    b = g["gdn.in_proj_b.out"].astype(np.float32)
    out.append(("l0.gdn.beta_sigmoid", M.rcp_ref(1 + f32_exp(-b)), rcp(1 + sfu_exp(cfg, -b)), rcp(1 + f32_exp(-b))))
    silu_pair("l0.gdn.z_silu", g["gdn.in_proj_z.out"].astype(np.float32))
    # attention softmax (layer 3), the same score construction as measure_numerics.py
    a = M.load(f3, ["attn.q_proj.out", "attn.kv_read_k", "attn.kv_read_v", "attn.indexer_valid_mask"])
    q = a["attn.q_proj.out"].reshape(32, 32, 256)[:, ::2].astype(np.float32)
    K = a["attn.kv_read_k"].astype(np.float32); V = a["attn.kv_read_v"].astype(np.float32)
    qn = q / np.sqrt((q * q).mean(-1, keepdims=True) + M.EPS)
    s = (np.einsum("thd,thpd->thp", qn, np.repeat(K, 8, 1)) / np.float32(16.0)).astype(np.float32)
    mask = a["attn.indexer_valid_mask"][:, None, :]
    z = np.where(mask, s - s.max(-1, keepdims=True), -200).astype(np.float32)
    Vr = np.repeat(V, 8, 1)

    def attn(e, r):
        e = np.where(mask, e, 0).astype(np.float32)
        return (np.einsum("thp,thpd->thd", e, Vr) * r(e.sum(-1, keepdims=True).astype(np.float32))).astype(np.float32)
    out.append(("l3.attn.softmax", attn(f32_exp(z), M.rcp_ref), attn(sfu_exp(cfg, z), rcp), attn(f32_exp(z), rcp)))
    return out


def nsr(ref, var):
    r = M.bf16(ref).astype(np.float64); v = M.bf16(var).astype(np.float64)
    return float(((r - v) ** 2).sum() / (r ** 2).sum())


def uniforms(n, rng):
    w = rng.integers(0, 1 << 24, n)                                    # top 24 bits of a Philox word (assumption)
    return ((w + 0.5) * 2.0 ** -24).astype(np.float32)


def gumbel(cfg, seed=0):
    rows = []
    for f in ("tensors_l0.safetensors", "tensors_l3.safetensors"):
        rows.append(M.load(M.DATA / f, ["moe.router_logits"])["moe.router_logits"].astype(np.float32))
    X = np.concatenate(rows)                                           # 64 rows x 256
    rng = np.random.default_rng(seed)
    res = {"flip_sfu": [], "flip_fp32": [], "tv_sfu": [], "tv_fp32": []}
    for x in X:
        u = uniforms((DRAWS, x.size), rng)
        ud = u.astype(np.float64)
        exact = np.argmax(x.astype(np.float64) - np.log(-np.log(ud)), -1)
        l1 = np.log(u.astype(np.float64)).astype(np.float32)           # fp32 natural log of u (today's path)
        fp32 = np.argmax(x - np.log((-l1).astype(np.float64)).astype(np.float32), -1)
        t = S.apply("log2", cfg, u)                                    # SFU log2 u
        w = S.apply("log2", cfg, (-t).astype(np.float32))              # SFU log2(-log2 u)
        sfu = np.argmax((x * LOG2E).astype(np.float32) - w, -1)
        for tag, got in (("sfu", sfu), ("fp32", fp32)):
            res[f"flip_{tag}"].append(float((got != exact).mean()))
            pe = np.bincount(exact, minlength=x.size) / DRAWS
            pg = np.bincount(got, minlength=x.size) / DRAWS
            res[f"tv_{tag}"].append(float(0.5 * np.abs(pe - pg).sum()))
    return {k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in res.items()}


def main(path):
    out = {"budget_nsr": M.BUDGET_NSR, "budget_tv": BUDGET_TV, "draws_per_row": DRAWS, "exp": {}, "log": {}}
    for cfg in S.CONFIGS:
        rows = exp_ops(cfg)
        per = {n: {"nsr_sfu_exp": nsr(r, v), "nsr_today": nsr(r, c)} for n, r, v, c in rows}
        tot = sum(p["nsr_sfu_exp"] for p in per.values()); today = sum(p["nsr_today"] for p in per.values())
        out["exp"][cfg] = {"ops": per, "summed_nsr_exp_ops": tot, "summed_nsr_exp_ops_today": today}
        out["log"][cfg] = gumbel(cfg)
        print(cfg, f"exp ops NSR {tot:.3g} (today, exp unit + SFU recip: {today:.3g})",
              "log TV mean/max %.2e/%.2e flip %.2e (fp32 today TV %.2e)" % (
                  out["log"][cfg]["tv_sfu"]["mean"], out["log"][cfg]["tv_sfu"]["max"],
                  out["log"][cfg]["flip_sfu"]["mean"], out["log"][cfg]["tv_fp32"]["mean"]))
    Path(path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

"""Testbench vectors from real Qwen4 decode operands, for gate-level switching activity (energy per op).

The operands are those measure_numerics.py builds from the B300 capture (data/qwen4_fwd): for the reciprocal, the
1 + exp(-x) of SiLU and sigmoid in tensor order (routed experts, shared expert, GDN z gate, GDN beta); for rsqrt,
the per-row mean squares of every RMSNorm and L2 norm measured there. Expected results come from sfu_model, so
the same run also checks the routed netlist bit for bit.

    python qwen4_operands.py OUTDIR
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_numerics as M  # noqa: E402
import sfu_model as S  # noqa: E402


def main(out, n_rcp=20000):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ops = M.ops()
    rcp = np.concatenate([o.operand.ravel() for o in ops if o.fn == "rcp" and ("silu" in o.name or "sigmoid" in o.name)])
    rcp = rcp[np.isfinite(rcp)][:n_rcp]
    rsq = np.concatenate([o.operand.ravel() for o in ops if o.fn == "rsqrt"])
    # exp2: the SFU's exp operands z log2 e, z = -x of SiLU / sigmoid (as rcp above) and the router softmax's shifted
    # logits, in tensor order; log2: Gumbel noise operands, 24-bit uniforms u (assumption: top 24 bits of a Philox word)
    # and the outer operand -log2 u, interleaved per score as the sampler issues them.
    LOG2E = np.float32(1.4426950408889634)
    g = np.concatenate([o.operand.ravel() for o in ops if o.fn == "rcp" and ("silu" in o.name or "sigmoid" in o.name)])
    g = np.log((g[np.isfinite(g)] - 1).astype(np.float64).clip(1e-38)).astype(np.float32)   # recover -x = ln(e)
    lg = np.concatenate([M.load(M.DATA / f, ["moe.router_logits"])["moe.router_logits"] for f in
                         ("tensors_l0.safetensors", "tensors_l3.safetensors")]).astype(np.float32)
    z = (lg - lg.max(-1, keepdims=True)).ravel()
    exp_in = (np.concatenate([g[: n_rcp // 2], z])[:n_rcp] * LOG2E).astype(np.float32)
    rng = np.random.default_rng(5)
    u = ((rng.integers(0, 1 << 24, n_rcp // 2) + 0.5) * 2.0 ** -24).astype(np.float32)
    e = (-np.log2(u.astype(np.float64))).astype(np.float32)
    log_in = np.stack([u, e], 1).ravel()
    for op, fn, x in ((0, "rcp", rcp), (1, "rsqrt", rsq), (2, "log2", log_in), (3, "exp2", exp_in)):
        bits = S.as_bits(x.astype(np.float32))
        y = S.evaluate(fn, S.CONFIGS["l12"][fn], bits)
        (out / f"qwen4_{fn}.txt").write_text("".join(f"{op} {int(a):08x} {int(b):08x}\n" for a, b in zip(bits, y)))
        print(fn, len(x))


if __name__ == "__main__":
    main(sys.argv[1])

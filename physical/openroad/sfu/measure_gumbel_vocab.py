"""Gumbel-max at Qwen4's vocabulary size (248,320): argmax flips against the float64 sampler.

No vocabulary logits of Qwen4 were captured (only router logits, measure_numerics_logexp.py), so the logits here are
synthetic and labelled: flat (every token equal: the winner's -ln u is smallest, ~1/V) and Gaussian with standard
deviation 2 and 4. u = (w + 0.5) 2^-24 from 24 random bits (assumption), and 1 - u is exact in fp32.

Samplers, all on the same u: float64 reference argmax(x - ln(-ln u)), computed as ln(-log1p(-v)) with v = 1 - u;
today's FPnew natural-log recipe (vector_recipes.log_positive_sum, emulated in fp32, both logs);
SFU log2 for both logs (configurations l12 and q24); and the hybrid: the inner -log2 u by
log2e (v + v^2/2 + v^3/3 + v^4/4) in fp32 FMAs on the lanes when v < 2^-4, else the SFU, outer log2 on the SFU.

    python measure_gumbel_vocab.py DRAWS OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sfu_model as S  # noqa: E402
from vlsr.vector_recipes import RECIPES  # noqa: E402

V = 248320
LOG2E = np.float32(1.4426950408889634)
SERIES_BELOW = 2.0 ** -4
f32 = lambda w: np.asarray(w, np.uint32).view(np.float32)
u32 = lambda x: np.asarray(x, np.float32).view(np.uint32)


def _arith(op, a, b, c):
    shape = np.broadcast_shapes(np.shape(a), np.shape(b), np.shape(c))
    A, B, C = (np.broadcast_to(np.asarray(t, np.uint32), shape) for t in (a, b, c))
    if op == "int_and": return A & B
    if op == "int_add": return (A.astype(np.uint64) + B).astype(np.uint32)
    if op == "int_sub": return (A.astype(np.int64) - B.astype(np.int64)).astype(np.uint32)
    if op == "int_to_float": return u32(A.view(np.int32).astype(np.float32))
    x, y, z = f32(A), f32(B), f32(C)
    return u32({"mul": lambda: x * y, "add": lambda: x + y, "sub": lambda: x - y, "div": lambda: x / y,
                "fma": lambda: (x.astype(np.float64) * y + z).astype(np.float32)}[op]())


def ln_recipe(x):
    st = {"a": u32(x)}
    for res, op, *args in RECIPES["log_positive_sum"]:
        ws = [st[a] if isinstance(a, str) else np.uint32(a) for a in args] + [np.uint32(0)] * (3 - len(args))
        st[res] = _arith(op, *ws)
    return f32(st[res])


def series_log2(v):
    p = np.float32(0.25)
    for c in (np.float32(1 / 3), np.float32(0.5), np.float32(1.0)):
        p = (p * v + c).astype(np.float32)
    return (p * v * LOG2E).astype(np.float32)


def main(draws, out):
    rng = np.random.default_rng(7)
    cases = {"flat": np.zeros(V, np.float32), "gauss_sd2": rng.normal(0, 2, V).astype(np.float32),
             "gauss_sd4": rng.normal(0, 4, V).astype(np.float32)}
    names = ("fpnew_recipe_today", "sfu_l12", "sfu_q24", "sfu_l12_series")
    res = {}
    for case, x in cases.items():
        flips = dict.fromkeys(names, 0)
        xs = (x * LOG2E).astype(np.float32)
        for _ in range(draws):
            w = rng.integers(0, 1 << 24, V)
            u = ((w + 0.5) * 2.0 ** -24).astype(np.float32)
            v = (((1 << 24) - w - 0.5) * 2.0 ** -24).astype(np.float32)
            ex = np.argmax(x.astype(np.float64) - np.log(-np.log1p(-v.astype(np.float64))))
            got = {"fpnew_recipe_today": np.argmax(x - ln_recipe((-ln_recipe(u)).astype(np.float32)))}
            for c in ("l12", "q24"):
                got[f"sfu_{c}"] = np.argmax(xs - S.apply("log2", c, (-S.apply("log2", c, u)).astype(np.float32)))
            E = np.where(v < SERIES_BELOW, series_log2(v), -S.apply("log2", "l12", u)).astype(np.float32)
            got["sfu_l12_series"] = np.argmax(xs - S.apply("log2", "l12", E))
            for k in names:
                flips[k] += int(got[k] != ex)
        res[case] = {k: {"flips": n, "draws": draws, "rate": n / draws,
                         "upper95": (3.0 / draws if n == 0 else None)} for k, n in flips.items()}
        print(case, {k: n for k, n in flips.items()}, "of", draws, flush=True)
    Path(out).write_text(json.dumps({"vocabulary": V, "series_below": SERIES_BELOW, "cases": res}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])

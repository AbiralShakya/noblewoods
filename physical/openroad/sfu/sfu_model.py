"""Bit-accurate model of the special-function unit (SFU): fp32 reciprocal and reciprocal square root.

Method: Oberman and Siu, "A High-Performance Area-Efficient Multifunction Interpolator", ARITH-17 (2005),
Sec. 2.2: the significand is split into Xu (upper m bits, a table index) and Xl (the rest); a table returns
C0, C1, C2 and the unit evaluates f(X) ~ C0 + C1*Xl + C2*Xl^2 (their eq. 1) in one pass, fully pipelined.
Their Table 1 uses m = 7 for 1/X on [1,2) and m = 6 for 1/sqrt(X) on [1,4) (128 entries each: the exponent's
parity picks the octave), with C0/C1/C2 widths 26/16/10 bits. The linear configurations here drop C2 (a
first-order table interpolation), the cheaper end of the same family.

Coefficients: our own per-interval fit in the spirit of their three-step hybrid (Sec. 2.2.1): fit and round C2,
refit and round C1 with C2 fixed, then centre C0 on the residual of the *integer* datapath, so the truncations
are inside the fit. (Their Enhanced Minimax [Pineiro & Oberman] is not reproduced; the accuracy we get is
measured exhaustively, not claimed from the paper.)

Spec (documented in README.md beside this file):
  * fp32 in, fp32 out. Subnormal inputs are flushed to signed zero (as the routed fdiv and cvt units do).
  * rcp: +-0 -> +-inf; +-inf -> +-0; results below 2^-126 flush to signed zero; NaN -> canonical qNaN 0x7fc00000.
  * rsqrt: +0 -> +inf, -0 -> -inf; x < 0 (incl. -inf) -> qNaN; +inf -> +0; NaN -> qNaN.
  * Rounding: the polynomial sum is rounded to 24 significand bits (round half up). Not correctly rounded;
    the error in ulps is measured exhaustively by `accuracy()`.

Everything here is integer arithmetic on numpy int64 arrays, identical to sfu.v (the RTL generator reads the
tables this module builds).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from functools import lru_cache

import numpy as np

QNAN = 0x7FC00000
INF = 0x7F800000


@dataclass(frozen=True)
class Config:
    name: str
    m: int          # significand index bits (rsqrt adds the exponent parity bit on top)
    F: int          # fraction bits of the sum (C0 weight)
    p: int          # fraction bits of |C1|
    q: int          # fraction bits of C2 (0 = linear, no C2)
    sq: int         # bits kept of Xl^2 (top bits)

    @property
    def k(self):    # bits of Xl
        return 23 - self.m

    @property
    def quadratic(self):
        return self.q > 0


CONFIGS = {
    # Oberman & Siu Table 1 widths (C0 26 / C1 16 / C2 10), m = 7 (rcp), 6 (rsqrt, + parity), 6 (2^X on [0,1),
    # log2 X on [1,2)).
    "q24": {"rcp": Config("q24", 7, 26, 16, 10, 16), "rsqrt": Config("q24", 6, 26, 16, 10, 16),
            "exp2": Config("q24", 6, 26, 16, 10, 16), "log2": Config("q24", 6, 26, 16, 10, 16)},
    # Linear interpolation (C2 dropped), m = 7: truncation error 2/8 * 2^-14 = 2^-16 for 1/X.
    "l16": {"rcp": Config("l16", 7, 20, 12, 0, 0), "rsqrt": Config("l16", 7, 20, 12, 0, 0),
            "exp2": Config("l16", 7, 20, 12, 0, 0), "log2": Config("l16", 7, 20, 12, 0, 0)},
    # Linear, m = 5: 2/8 * 2^-10 = 2^-12.
    "l12": {"rcp": Config("l12", 5, 16, 9, 0, 0), "rsqrt": Config("l12", 5, 16, 9, 0, 0),
            "exp2": Config("l12", 5, 16, 9, 0, 0), "log2": Config("l12", 5, 16, 9, 0, 0)},
}
# Decreasing functions subtract the C1 term, increasing ones add it (C1 is stored as a magnitude).
SLOPE_SIGN = {"rcp": -1, "rsqrt": -1, "exp2": 1, "log2": 1}
# Error the coefficient fit minimises: relative for results used as factors, absolute for log2 (O&S Table 1
# reports log2 accuracy in good bits of the absolute error; its result is a sum, not a factor).
_RELATIVE = {"rcp": True, "rsqrt": True, "exp2": True, "log2": False}


def _interval(fn, cfg, i):
    """(X0, scale): significand X = scale*(1 + (i_low*2^k + xl)*2^-23) for table entry i."""
    if fn in ("rcp", "log2"):
        return 1.0 + i * 2.0 ** -cfg.m, 1.0
    if fn == "exp2":
        return i * 2.0 ** -cfg.m, 1.0
    par, low = i >> cfg.m, i & ((1 << cfg.m) - 1)
    return 1.0 + low * 2.0 ** -cfg.m, 2.0 if par else 1.0


def _f(fn, X):
    return {"rcp": lambda: 1.0 / X, "rsqrt": lambda: 1.0 / np.sqrt(X), "log2": lambda: np.log2(X),
            "exp2": lambda: np.exp2(X)}[fn]()


def _sq_int(cfg, xl):
    return (xl * xl) >> (2 * cfg.k - cfg.sq)


def _poly_int(cfg, c0, c1, c2, xl, sign=-1):
    """Y = C0 -+ (C1*xl >> s1) + (C2*sq >> s2), F fraction bits (sign: SLOPE_SIGN). Matches sfu.v."""
    s1 = cfg.p + 23 - cfg.F
    y = c0 + sign * ((c1 * xl) >> s1)
    if cfg.quadratic:
        # sq has (46 - (2k - sq)) fraction bits; C2 has q.
        s2 = cfg.q + 46 - (2 * cfg.k - cfg.sq) - cfg.F
        y = y + ((c2 * _sq_int(cfg, xl)) >> s2)
    return y


@lru_cache
def table(fn, cfg: Config):
    """Per-entry integer coefficients (C0, C1 magnitude, C2)."""
    n = 1 << (cfg.m + (fn == "rsqrt"))
    xl = np.arange(1 << cfg.k, dtype=np.int64)
    u = xl.astype(np.float64) * 2.0 ** -23
    rows = []
    for i in range(n):
        X0, s = _interval(fn, cfg, i)
        X = s * (X0 + u)
        y = _f(fn, X)
        w = 1.0 / y if _RELATIVE[fn] else np.ones_like(y)    # relative- or absolute-error weight
        if cfg.quadratic:
            A = np.stack([np.ones_like(u), u, u * u], 1)
            a = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            c2 = int(round(a[2] * 2 ** cfg.q))
            r = y - c2 * 2.0 ** -cfg.q * u * u
        else:
            c2 = 0
            r = y
        A = np.stack([np.ones_like(u), u], 1)
        a = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)[0]
        c1 = int(round(abs(a[1]) * 2 ** cfg.p))
        # centre C0 on the residual of the integer datapath
        part = _poly_int(cfg, np.int64(0), np.int64(c1), np.int64(c2), xl, SLOPE_SIGN[fn]).astype(np.float64) * 2.0 ** -cfg.F
        res = (y - part) / y
        # choose c0 to minimise max relative error: c0 ~ y*(1-e) - part; centre on y - part weighted
        d = y - part
        lo, hi = d.min(), d.max()
        c0 = int(round((lo + hi) / 2 * 2 ** cfg.F))
        rows.append((c0, c1, c2))
    return tuple(rows)


def table_bits(fn, cfg):
    t = np.array(table(fn, cfg))
    w = [int(np.abs(t[:, j]).max()).bit_length() for j in range(3)]
    return {"entries": len(t), "c0_bits": w[0], "c1_bits": w[1], "c2_bits": w[2] if cfg.quadratic else 0,
            "bits": len(t) * (w[0] + w[1] + (w[2] if cfg.quadratic else 0))}


def _round_to_float(sign, a, frac_bits):
    """Positive integer magnitude a with frac_bits fraction bits -> fp32 fields, round half up to 24 bits."""
    a = np.asarray(a, dtype=np.int64)
    L = np.zeros_like(a)
    t = a.copy()
    for sh in (32, 16, 8, 4, 2, 1):                     # floor(log2 a) for a > 0
        big = t >= (np.int64(1) << sh)
        L = np.where(big, L + sh, L); t = np.where(big, t >> sh, t)
    down = np.maximum(L - 23, 0); up = np.maximum(23 - L, 0)
    half = np.where(down > 0, np.int64(1) << np.maximum(down - 1, 0), 0)
    m24 = np.where(down > 0, (a + half) >> down, a << up)
    carry = m24 >= (1 << 24)
    m24 = np.where(carry, m24 >> 1, m24)
    E = L + carry - frac_bits + 127
    return (sign << 31) | (E << 23) | (m24 & 0x7FFFFF), E


def _evaluate_log2(cfg, b):
    sign = b >> 31; E = (b >> 23) & 0xFF; f = b & 0x7FFFFF
    T = np.array(table("log2", cfg), dtype=np.int64)
    idx = f >> cfg.k; xl = f & ((1 << cfg.k) - 1)
    Y = _poly_int(cfg, T[idx, 0], T[idx, 1], T[idx, 2], xl, 1)        # log2(1.f), F fraction bits
    R = ((E - 127) << cfg.F) + Y                                       # log2 x = e + log2(1.f)
    neg = (R < 0).astype(np.int64)
    a = np.abs(R)
    res, _ = _round_to_float(neg, np.maximum(a, 1), cfg.F)
    res = np.where(a == 0, 0, res)                                     # +0 for an exact zero sum
    zero_in = E == 0; inf_in = (E == 255) & (f == 0); nan_in = (E == 255) & (f != 0)
    res = np.where(zero_in, (1 << 31) | INF, res)                      # log2(+-0) = -inf (FTZ inputs too)
    res = np.where(inf_in & (sign == 0), INF, res)
    res = np.where(nan_in | ((sign == 1) & ~zero_in), QNAN, res)      # NaN, and x < 0 (incl. -inf)
    return res.astype(np.uint32)


def _evaluate_exp2(cfg, b):
    sign = b >> 31; E = (b >> 23) & 0xFF; f = b & 0x7FFFFF
    M = f | (1 << 23)
    # fixed point x * 2^23, floor; |x| < 128 here (E <= 133), larger magnitudes are specials below
    sh = 127 - E                                                       # right shift when E < 127
    A = np.where(sh <= 0, M << np.clip(-sh, 0, 6), M >> np.clip(sh, 0, 40))
    sticky = np.where(sh > 0, (M & ((np.int64(1) << np.clip(sh, 0, 40)) - 1)) != 0, False)
    X = np.where(sign == 1, -(A + sticky.astype(np.int64)), A)
    n = X >> 23; fr = X & 0x7FFFFF
    T = np.array(table("exp2", cfg), dtype=np.int64)
    idx = fr >> cfg.k; xl = fr & ((1 << cfg.k) - 1)
    Y = _poly_int(cfg, T[idx, 0], T[idx, 1], T[idx, 2], xl, 1)        # 2^fr in [1, 2), F fraction bits
    res, Ef = _round_to_float(np.zeros_like(Y), Y, cfg.F)
    Er = Ef + n
    res = np.where(Er <= 0, 0, np.where(Er >= 255, INF, (res & 0x807FFFFF) | (np.clip(Er, 0, 255) << 23)))
    big = E >= 134                                                     # |x| >= 128
    res = np.where(big & (sign == 0), INF, np.where(big & (sign == 1), 0, res))
    res = np.where(E == 0, 0x3F800000, res)                            # 2^(+-0) = 1 (FTZ inputs too)
    res = np.where((E == 255) & (f != 0), QNAN, res)
    return res.astype(np.uint32)


def evaluate(fn, cfg: Config, bits):
    """fp32 bit patterns (uint32 array) -> result bit patterns (uint32). Bit-exact to sfu.v."""
    b = np.asarray(bits, dtype=np.int64) & 0xFFFFFFFF
    if fn == "log2":
        return _evaluate_log2(cfg, b)
    if fn == "exp2":
        return _evaluate_exp2(cfg, b)
    sign = b >> 31
    E = (b >> 23) & 0xFF
    f = b & 0x7FFFFF
    T = np.array(table(fn, cfg), dtype=np.int64)
    if fn == "rcp":
        idx = f >> cfg.k
        odd = np.zeros_like(E)
    else:
        odd = (E + 1) & 1            # unbiased exponent e = E - 127 odd  <=>  E even
        idx = (odd << cfg.m) | (f >> cfg.k)
    xl = f & ((1 << cfg.k) - 1)
    c0, c1, c2 = T[idx, 0], T[idx, 1], T[idx, 2]
    Y = _poly_int(cfg, c0, c1, c2, xl)
    one = np.int64(1) << cfg.F
    # normalise y in (0.5, 1]: mant24 = round(2Y) to 23 fraction bits; y >= 1 -> exactly 1.0
    sh = cfg.F - 23
    m24 = (((2 * Y) + (np.int64(1) << (sh - 1))) >> sh) if sh > 0 else ((2 * Y) << -sh)
    ge1 = (Y >= one) | (m24 >= (1 << 24))
    mant = np.where(ge1, 0, m24 & 0x7FFFFF)
    if fn == "rcp":
        Er = np.where(ge1, 254 - E, 253 - E)
    else:
        # x = 2^e X; e' = e - odd (even); result exponent = -e'/2 - 1 (+1 if y = 1)
        e = E - 127
        ep = e - odd
        Er = np.where(ge1, -ep // 2, -ep // 2 - 1) + 127
    res = (sign << 31) | (Er << 23) | mant
    # specials
    zero_in = (E == 0)                                   # zero or subnormal (FTZ)
    inf_in = (E == 255) & (f == 0)
    nan_in = (E == 255) & (f != 0)
    if fn == "rcp":
        res = np.where(Er <= 0, sign << 31, res)        # underflow -> signed zero
        res = np.where(zero_in, (sign << 31) | INF, res)
        res = np.where(inf_in, sign << 31, res)
        res = np.where(nan_in, QNAN, res)
    else:
        neg = (sign == 1) & ~zero_in
        res = np.where(zero_in, (sign << 31) | INF, res)
        res = np.where(inf_in & (sign == 0), 0, res)
        res = np.where(neg | nan_in, QNAN, res)
    return res.astype(np.uint32)


def as_float(bits):
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


def as_bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def apply(fn, name, x):
    """SFU result for float32 array x under configuration name."""
    x = np.asarray(x, dtype=np.float32)
    return as_float(evaluate(fn, CONFIGS[name][fn], as_bits(x).ravel())).reshape(x.shape)


def accuracy(fn, cfg):
    """Exhaustive over every significand (and both exponent parities for rsqrt), against float64."""
    f = np.arange(1 << 23, dtype=np.int64)
    exps = [127] if fn == "rcp" else [127, 128]
    worst_ulp, exact, total, worst_rel = 0.0, 0, 0, 0.0
    hist = {}
    for E in exps:
        bits = (E << 23) | f
        r = as_float(evaluate(fn, cfg, bits)).astype(np.float64)
        x = as_float(bits.astype(np.uint32)).astype(np.float64)
        ref = 1.0 / x if fn == "rcp" else 1.0 / np.sqrt(x)
        ulp = np.ldexp(1.0, np.floor(np.log2(ref)).astype(int) - 23)
        e_ulp = np.abs(r - ref) / ulp
        worst_ulp = max(worst_ulp, float(e_ulp.max()))
        rel = np.abs(r - ref) / ref
        worst_rel = max(worst_rel, float(rel.max()))
        rn = as_float(as_bits(ref.astype(np.float32))).astype(np.float64)   # correctly rounded fp32
        exact += int((r == rn).sum()); total += len(f)
        for lim in (0.5, 1, 2, 4, 16, 64, 256):
            hist[lim] = hist.get(lim, 0) + int((e_ulp <= lim).sum())
    return {"max_ulp": worst_ulp, "max_rel": worst_rel, "good_bits": float(-np.log2(worst_rel)),
            "exactly_rounded_frac": exact / total, "frac_within_ulp": {str(k): v / total for k, v in hist.items()}}


if __name__ == "__main__":
    out = {}
    for name, d in CONFIGS.items():
        for fn, cfg in d.items():
            out[f"{name}.{fn}"] = dict(config=asdict(cfg), table=table_bits(fn, cfg), accuracy=accuracy(fn, cfg))
            print(name, fn, out[f"{name}.{fn}"]["table"], {k: v for k, v in out[f"{name}.{fn}"]["accuracy"].items()
                                                         if k != "frac_within_ulp"})
    print(json.dumps(out, indent=1))


def accuracy_log_exp(fn, cfg):
    """log2: absolute error over every significand at exponents 0 and -1 (x in [0.5, 2), where the sum e + log2 m
    cancels) and relative error elsewhere; exp2: relative error over every 2^-23 step of x in [-1, 1) and over 2^20
    random x in (-126, 128). Against float64."""
    f = np.arange(1 << 23, dtype=np.int64)
    out = {}
    if fn == "log2":
        for E, tag in ((127, "x_in_1_2"), (126, "x_in_half_1"), (200, "x_2^73")):
            bits = (E << 23) | f
            x = as_float(bits.astype(np.uint32)).astype(np.float64)
            r = as_float(evaluate("log2", cfg, bits)).astype(np.float64)
            ref = np.log2(x)
            ab = np.abs(r - ref)
            out[tag] = {"max_abs": float(ab.max()), "rms_abs": float(np.sqrt((ab ** 2).mean())),
                        "max_rel": float((ab / np.maximum(np.abs(ref), 1e-300)).max())}
        out["good_bits_abs"] = float(-np.log2(max(out["x_in_1_2"]["max_abs"], out["x_in_half_1"]["max_abs"])))
    else:
        xs = np.concatenate([(f - (1 << 23)) * 2.0 ** -23, f * 2.0 ** -23]).astype(np.float32)
        rng = np.random.default_rng(0)
        xs = np.concatenate([xs, rng.uniform(-126, 128, 1 << 20).astype(np.float32)])
        r = as_float(evaluate("exp2", cfg, as_bits(xs))).astype(np.float64)
        ref = np.exp2(xs.astype(np.float64))
        ok = ref >= 2.0 ** -126
        rel = np.abs(r[ok] - ref[ok]) / ref[ok]
        out = {"max_rel": float(rel.max()), "rms_rel": float(np.sqrt((rel ** 2).mean())),
               "good_bits": float(-np.log2(rel.max()))}
    return out

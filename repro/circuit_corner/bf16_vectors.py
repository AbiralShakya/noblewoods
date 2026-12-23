"""Operands and exact results for tb_bf16.v. usage: python bf16_vectors.py OUT STAGES. Results come from exact fractions, rounded once to FP32."""
import os, sys
from fractions import Fraction
import numpy as np
out, L = sys.argv[1], int(sys.argv[2]) + 1; N = 300; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
bf = lambda x: (np.float32(x).view(np.uint32) + 0x8000 >> 16).astype(np.uint32)                 # good enough rounding for operands
val = lambda h: float(np.uint32(int(h) << 16).view(np.float32))
bits = lambda x: int(np.float32(x).view(np.uint32))


def r32(f):
    """A fraction rounded to the nearest FP32, ties to even."""
    if f == 0: return np.float32(0)
    c = np.float32(float(f)); cand = [np.nextafter(c, np.float32(-np.inf)), c, np.nextafter(c, np.float32(np.inf))]
    return min(cand, key=lambda v: (abs(Fraction(float(v)) - f), int(np.float32(v).view(np.uint32)) & 1))


w = bf(rng.standard_normal((2, 2)) * .02); a = bf(rng.standard_normal((N + 60, 2))); s0 = np.float32(rng.standard_normal((N + 60, 2)) * .02 * 6)
s0[::7] *= np.float32(1e-6); s0[3::11] = 0
T = N + 60; A = np.zeros((T, 2), int); B = np.zeros((T, 2), int); Q = np.zeros((T, 2), int)
for n in range(N):                      # sum n enters row 0 of column c at clock n + c; a row takes L clocks
    for c in range(2):
        s = s0[n, c]; B[n + c, c] = bits(s)
        for r in range(2): s = r32(Fraction(float(s)) + Fraction(val(a[n, r])) * Fraction(val(w[r, c])))
        Q[n + c + 2 * L - 1, c] = bits(s)
    for r in range(2): A[n + r * L, r] = int(a[n, r])
hx = lambda v, k: "%x" % sum(int(x) << (i * k) for i, x in enumerate(v))
W = lambda f, rows, k: open(f"{out}/{f}.hex", "w").write("\n".join(hx(x, k) for x in rows))
W("a", A, 16); W("b", B, 32); W("q", Q, 32); W("d", w[::-1].astype(int), 32)

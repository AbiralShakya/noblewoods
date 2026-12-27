"""python3 exact_sums_bf16.py FOLDER B F M C [R] [wrong]: BF16 operands for tb_slice_bf16.v and the FP32 sums they must give.

Every product is exact and every addition is exact, then rounded once to FP32, ties to even: whole numbers times powers of two, no floating point of the host.
Operands: Gaussian weights and activations, one vector in seven a million times smaller, one weight in eleven a thousand times larger, some zeros of both signs.
``wrong`` flips the lowest bit of one activation in the expected sums' operands only, so that a check that passes with it checks nothing."""
import os
import random
import struct
import sys


def bf16(x):
    """Nearest BF16 of a host number, as bits (operands only: any nearby value serves)."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    return b >> 31 << 15 | min(((b & 0x7FFFFFFF) + 0x8000) >> 16, 0x7F7F)


def parts(bits, sig):
    """(m, e): the value is m 2^e. ``sig`` stored significand bits: 7 or 23."""
    s, e, f = bits >> (sig + 8), bits >> sig & 255, bits & ((1 << sig) - 1)
    m, e = (f, 1) if e == 0 else (f | 1 << sig, e)
    return (-m if s else m), e - 127 - sig


def fp32(m, e):
    """m 2^e rounded once to FP32 bits, ties to even; no infinities are reached here. An exact zero is +0."""
    if m == 0:
        return 0
    s, m = (0x80000000, -m) if m < 0 else (0, m)
    q = max(m.bit_length() + e - 24, -149)                      # exponent of the last place
    if q > e:
        d = q - e
        r = m & ((1 << d) - 1)
        m >>= d
        m += r > 1 << (d - 1) or (r == 1 << (d - 1) and m & 1)
    else:
        m <<= e - q
    if m == 1 << 24:
        m, q = m >> 1, q + 1
    return s | (m if m < 1 << 23 else (q + 150 << 23) + m - (1 << 23))


def fma(a, w, b):
    (ma, ea), (mw, ew), (mb, eb) = parts(a, 7), parts(w, 7), parts(b, 23)
    p, ep = ma * mw, ea + ew
    if p == 0 or mb == 0:
        if p == 0 and mb == 0:
            return 0x80000000 if b >> 31 and (a ^ w) >> 15 else 0
        return b if p == 0 else fp32(p, ep)
    low = min(ep, eb)
    return fp32((p << ep - low) + (mb << eb - low), low)


def main():
    out, B, F, M, C = sys.argv[1], *map(int, sys.argv[2:6])
    R = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    wrong = "wrong" in sys.argv[7:]
    g = random.Random(7)
    w = [bf16(0.0 if g.random() < .02 else g.gauss(0, .02) * (1e3 if n % 11 == 3 else 1)) for n in range(B * F * R * C)]
    x = [bf16((-0.0 if g.random() < .02 else g.gauss(0, 1)) * (1e-6 if n // R % 7 == 2 else 1)) for n in range(B * F * M * R)]
    y = list(x)
    if wrong:
        y[5] ^= 1
    e = [0] * (B * M * C)
    for k in range(B * F):
        for m in range(M):
            for c in range(C):
                i = ((k % B) * M + m) * C + c
                s = e[i]
                for r in range(R):
                    s = fma(y[(k * M + m) * R + r], w[(k * R + r) * C + c], s)
                e[i] = s
    os.makedirs(out, exist_ok=True)
    for name, v, d in (("w", w, 4), ("x", x, 4), ("e", e, 8)):
        open(f"{out}/{name}.hex", "w").write("\n".join(f"{a:0{d}x}" for a in v) + "\n")


if __name__ == "__main__":
    main()

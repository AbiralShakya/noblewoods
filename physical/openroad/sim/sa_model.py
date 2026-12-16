"""Exact binary arithmetic reference and hexadecimal stimulus writer."""

from __future__ import annotations

import struct
from fractions import Fraction
from typing import Iterable, Optional, Sequence


def int8_value(code: int) -> int:
    code &= 0xFF
    return code - 256 if code & 0x80 else code


def bf16_value(code: int) -> Optional[Fraction]:
    """Exact value of a bf16 bit pattern; None for Inf/NaN (not used as stimulus)."""
    code &= 0xFFFF
    s, e, m = code >> 15, (code >> 7) & 0xFF, code & 0x7F
    if e == 0xFF:
        return None
    if e == 0:
        v = Fraction(m, 1 << 7) * Fraction(2) ** (-126)
    else:
        v = (1 + Fraction(m, 1 << 7)) * Fraction(2) ** (e - 127)
    return -v if s else v


def round_to_f32_bits(v: Fraction) -> int:
    if v == 0:
        return 0
    sign = 1 if v < 0 else 0
    a = -v if sign else v
    # exponent e with 2^e <= a < 2^(e+1)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    elif Fraction(2) ** (e + 1) <= a:
        e += 1
    e = max(e, -126)                      # subnormal range shares the 2^-126 quantum scale
    q = Fraction(2) ** (e - 23)           # quantum (ulp) at this binade
    n = a / q                             # significand in units of ulp
    fl = n.numerator // n.denominator
    rem = n - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (fl & 1)):
        fl += 1
    if fl >= (1 << 24):                   # rounding carried into the next binade
        fl >>= 1
        e += 1
    if e > 127:
        return (sign << 31) | (0xFF << 23)  # +-inf
    if fl < (1 << 23):                    # subnormal (e == -126)
        return (sign << 31) | fl
    return (sign << 31) | ((e + 127) << 23) | (fl - (1 << 23))


def f32_bits_value(bits: int) -> Optional[Fraction]:
    bits &= 0xFFFFFFFF
    s, e, m = bits >> 31, (bits >> 23) & 0xFF, bits & 0x7FFFFF
    if e == 0xFF:
        return None
    v = Fraction(m, 1 << 23) * Fraction(2) ** (-126) if e == 0 else (1 + Fraction(m, 1 << 23)) * Fraction(2) ** (e - 127)
    return -v if s else v


def f32_bits_from_float(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def column_reference(fmt: str, acts: Sequence[int], weights: Sequence[int], p_top: int = 0) -> int:
    """Accumulate a Gemmini dot product with one FP32 rounding per BF16 MAC."""
    if fmt == "int8":
        acc = p_top
        for a, w in zip(acts, weights):
            acc = (acc + int8_value(a) * int8_value(w)) & 0xFFFFFFFF
        return acc
    if fmt != "bf16":
        raise ValueError(f"unsupported reference format {fmt!r}")
    p_bits = p_top
    for a, w in zip(acts, weights):
        av, wv, pv = bf16_value(a), bf16_value(w), f32_bits_value(p_bits)
        if av is None or wv is None or pv is None:
            raise ValueError("Inf/NaN operands are outside the reference model")
        p_bits = round_to_f32_bits(pv + av * wv)
    return p_bits


def write_hex(path: str, lines: Iterable[int], width_bits: int) -> None:
    nd = (width_bits + 3) // 4
    with open(path, "w") as fh:
        for v in lines:
            fh.write(f"{v:0{nd}x}\n")

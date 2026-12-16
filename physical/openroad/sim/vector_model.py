"""Exact binary32 lane reference using rational arithmetic."""

from decimal import Decimal, localcontext
from fractions import Fraction

from sa_model import f32_bits_value, round_to_f32_bits

LANE_OPS = {
    "fma": 1, "add": 2, "mul": 3, "max": 4, "int_to_float": 6,
    "float_to_int": 7, "bf16_to_float": 8, "float_to_bf16": 9, "compare": 11,
    "int_add": 12, "int_mul": 13, "int_max": 14, "select": 15,
    "int4_to_float": 16, "int8_to_float": 17, "float_to_int8": 19,
    "predicate": 20, "int_compare": 21, "int_min": 22, "int_shift_left": 23,
    "float_to_int_nearest_away": 24, "sub": 25, "int_and": 26, "int_sub": 27, "fmsub": 28,
}
DIVIDER_OPS = {"div": 2, "sqrt": 3}
BF16_OPS = {"bf16_fma": 29, "bf16_add": 30, "bf16_mul": 31}
NAN, INF, SIGN, ONE = 0x7FC00000, 0x7F800000, 0x80000000, 0x3F800000
MAG = SIGN - 1


def signed32(x):
    return x - (2 * SIGN if x & SIGN else 0)


def _round_bf16_aligned(value):
    if not value:
        return 0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    exponent -= magnitude < Fraction(2) ** exponent
    exponent = max(exponent, -126)
    significand = round(magnitude / Fraction(2) ** (exponent - 7))
    if significand == 256:
        significand = 128
        exponent += 1
    sign = SIGN if value < 0 else 0
    if exponent > 127:
        return sign | INF
    if significand < 128:
        return sign | (significand << 16)
    return sign | ((exponent + 127) << 23) | ((significand - 128) << 16)


def fused(a, b, c, rounding=round_to_f32_bits):
    amag, bmag, cmag = a & MAG, b & MAG, c & MAG
    product_sign = (a ^ b) & SIGN
    if max(amag, bmag, cmag) > INF or (max(amag, bmag) == INF and min(amag, bmag) == 0):
        return NAN
    if max(amag, bmag) == INF:
        return NAN if cmag == INF and (c & SIGN) != product_sign else product_sign | INF
    if cmag == INF:
        return c
    if (amag == 0 or bmag == 0) and cmag == 0:
        return product_sign & c
    return rounding(f32_bits_value(a) * f32_bits_value(b) + f32_bits_value(c))


def lane_result(op, a, b, c, d):
    if op in BF16_OPS:
        a, b, c = ((word & 0xFFFF) << 16 for word in (a, b, c))
        if op == "bf16_add":
            a, b, c = ONE, a, b
        elif op == "bf16_mul":
            c = (a ^ b) & SIGN
        return fused(a, b, c, _round_bf16_aligned) >> 16
    if op in ("fma", "fmsub"):
        return fused(a, b, c ^ SIGN if op == "fmsub" else c)
    if op in ("add", "reduce"):
        return fused(ONE, a, b)
    if op == "mul":
        return fused(a, b, (a ^ b) & SIGN)
    if op == "sub":
        return fused(ONE, a, b ^ SIGN)
    if op == "int_to_float":
        return round_to_f32_bits(Fraction(signed32(a)))
    if op in ("int4_to_float", "int8_to_float"):
        width = 4 if op == "int4_to_float" else 8
        mask = (1 << width) - 1
        n = (a >> (4 * (d & 1)) if width == 4 else a) & mask
        n -= (1 << width) if n >> (width - 1) else 0
        return round_to_f32_bits(Fraction(n))
    if op == "float_to_int8":
        return max(-128, min(127, signed32(lane_result("float_to_int", a, 0, 0, 0)))) & 0xff
    if op in ("float_to_int", "float_to_int_nearest_away"):
        v = f32_bits_value(a)
        if v is None:
            return SIGN if a == SIGN | INF else MAG
        integer = round(v)
        if op == "float_to_int_nearest_away":
            integer = int(abs(v) + Fraction(1, 2)) * (-1 if v < 0 else 1)
        return max(-SIGN, min(MAG, integer)) & (2 * SIGN - 1)
    if op == "bf16_to_float":
        return NAN if a & 0x7FFF > 0x7F80 else (a & 0xFFFF) << 16
    if op == "float_to_bf16":
        return 0x7FC0 if a & MAG > INF else (a + 0x7FFF + ((a >> 16) & 1)) >> 16
    if op in ("max", "compare"):
        nan_a, nan_b = a & MAG > INF, b & MAG > INF
        # Ordered integer keys include infinities and distinguish the two zeros.
        key_a = a ^ (0xFFFFFFFF if a & SIGN else SIGN)
        key_b = b ^ (0xFFFFFFFF if b & SIGN else SIGN)
        if op == "max":
            return (NAN if nan_b else b) if nan_a else a if nan_b or key_a >= key_b else b
        return int(not (nan_a or nan_b) and key_a < key_b and ((a | b) & MAG) != 0)
    if op == "int_add":
        return (a + b) & 0xFFFFFFFF
    if op == "int_mul":
        return (a * b) & 0xFFFFFFFF
    if op == "int_max":
        return a if signed32(a) >= signed32(b) else b
    if op == "int_min":
        return a if signed32(a) <= signed32(b) else b
    if op == "int_shift_left":
        return (a << (b & 31)) & 0xffffffff
    if op == "int_and":
        return a & b
    if op == "int_sub":
        return (a - b) & 0xffffffff
    if op == "predicate":
        return a & b & 1
    if op == "int_compare":
        return int(signed32(a) < signed32(b))
    if op == "select":
        return b if a & 1 else c
    raise ValueError(f"unknown lane operation {op!r}")


def divider_result(op, a, b, _c, _d):
    amag, bmag = a & MAG, b & MAG
    if op == "sqrt":
        if not amag:
            return a
        if a & SIGN or amag > INF:
            return NAN
        if a == INF:
            return INF
        value = f32_bits_value(a)
        with localcontext() as ctx:
            ctx.prec = 110
            return round_to_f32_bits(Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt()))
    sign = (a ^ b) & SIGN
    if max(amag, bmag) > INF or amag == bmag and amag in (0, INF):
        return NAN
    if amag == INF or not bmag:
        return sign | INF
    if bmag == INF or not amag:
        return sign
    return round_to_f32_bits(f32_bits_value(a) / f32_bits_value(b))

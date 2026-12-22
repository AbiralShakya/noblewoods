"""Check lowered vector functions against independent high-precision reference values."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vlsr.vector_recipes import execute_recipe
from sa_model import f32_bits_from_float, f32_bits_value, round_to_f32_bits
from vector_model import DIVIDER_OPS, INF, MAG, NAN, SIGN, divider_result, lane_result
from vector_stimulus import EDGES

LIMITS = {"exp": 2, "expm1": 2, "rsqrt": 1, "recip": 0, "log_positive_sum": 4}


def reference(op, bits):
    magnitude = bits & MAG
    if magnitude > INF:
        return NAN
    if op == "recip":
        if magnitude == INF:
            return bits & SIGN
        if not magnitude:
            return (bits & SIGN) | INF
        return round_to_f32_bits(1 / f32_bits_value(bits))
    if op == "rsqrt":
        if not magnitude:
            return (bits & SIGN) | INF
        if bits & SIGN:
            return NAN
        if magnitude == INF:
            return 0
    elif op == "expm1" and not magnitude:
        return bits
    elif magnitude == INF:
        return (0 if op == "exp" else 0xBF800000) if bits & SIGN else INF
    value = f32_bits_value(bits)
    with localcontext() as ctx:
        ctx.prec = 120
        x = Decimal(value.numerator) / Decimal(value.denominator)
        if op == "log_positive_sum":
            result = x.ln()
        elif op == "rsqrt":
            result = 1 / x.sqrt()
        elif x < -104:
            return 0 if op == "exp" else 0xBF800000
        elif x > 89:
            return INF
        else:
            result = x.exp() - (1 if op == "expm1" else 0)
    return round_to_f32_bits(Fraction(result))


def inputs(samples):
    cases = set(EDGES)
    for exponent, mantissa, sign in product(range(255), (0, 1, 0x400000, 0x7FFFFF), (0, SIGN)):
        cases.add(sign | (exponent << 23) | mantissa)
    # Probe range-reduction midpoints and domain transitions from both sides.
    for x in [*((n + 0.5) * math.log(2) for n in range(-151, 130)),
              -104, -150 * math.log(2), -126 * math.log(2), 128 * math.log(2), 89]:
        bits = f32_bits_from_float(x)
        cases.update(bits + delta for delta in range(-3, 4))
    rng = Random(0)
    cases.update(rng.getrandbits(32) for _ in range(samples))
    return sorted(cases)


def log_inputs(samples):
    first = f32_bits_from_float(1.0)
    cases = {first + offset for offset in range(32)}
    for exponent, mantissa in product(range(first >> 23, INF >> 23), (0, 1, 0x400000, 0x7FFFFF)):
        cases.add((exponent << 23) | mantissa)
    rng = Random(0)
    cases.update(rng.randrange(first, INF) for _ in range(samples))
    return sorted(cases)


def ordered(bits):
    return bits ^ (0xFFFFFFFF if bits & SIGN else SIGN)


def check(op, cases):
    max_ulp = 0
    worst = None
    exceptional = 0

    def arithmetic(opcode, *operands):
        ref = divider_result if opcode in DIVIDER_OPS else lane_result
        return ref(opcode, *operands)

    for bits in cases:
        want = reference(op, bits)
        got = execute_recipe(op, arithmetic, (bits, 0, 0, 0))
        if want & MAG in (0, INF) or want == NAN or got & MAG >= INF:
            exceptional += 1
            if want != got:
                raise ValueError(f"{op}({bits:08x}): expected classification {want:08x}, got {got:08x}")
        error = abs(ordered(want) - ordered(got))
        if error > max_ulp:
            max_ulp, worst = error, f"{bits:08x}"
    if max_ulp > LIMITS[op]:
        raise ValueError(f"{op}: {max_ulp} ULPs at {worst} exceeds {LIMITS[op]}")
    return {"cases": len(cases), "exceptional_cases": exceptional, "max_ulp": max_ulp,
            "worst_input_hex": worst, "limit_ulp": LIMITS[op]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--random", type=int, default=4096)
    args = parser.parse_args()
    cases = inputs(args.random)
    args.output.write_text(json.dumps({op: check(op, log_inputs(args.random) if op == "log_positive_sum" else cases)
                                      for op in LIMITS}, indent=2) + "\n")

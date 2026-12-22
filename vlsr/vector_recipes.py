"""Instruction sequences for operations without native bank instructions."""

from collections import Counter
from struct import pack, unpack

from vlsr.ir import FORMAT_BITS


def binary32(value):
    return unpack("<I", pack("<f", float.fromhex(value)))[0]


_ONE = binary32("0x1p0")
_NEG_ONE = binary32("-0x1p0")
_SIGN = _ONE ^ _NEG_ONE
_INF = binary32("inf")
_WORD_MASK = (_SIGN << 1) - 1
_FRACTION_BITS = 23
_EXPONENT_BIAS = _ONE >> _FRACTION_BITS
_INT4_LIMIT = 1 << (int(FORMAT_BITS["int4"]) - 1)
_OPERANDS = "abcd"
_LOG2E = binary32("0x1.715476p0")
_NEG_LN2_HI = binary32("-0x1.62e4p-1")
_NEG_LN2_LO = binary32("-0x1.7f7d1cp-20")
_LOG_SERIES_LAST_POWER = 13

# The coefficients and split ln(2) are from Arm Optimized Routines,
# copyright (c) 2019-2026, Arm Limited.
# math/aarch64/advsimd/la/{expf.c,v_expm1f_inline.h}, MIT license.
# Each row names one instruction and its actual dependencies. Integer results
# used as float operands are bit reinterpretations of the same 32-bit word.
def _exponential(minus_one):
    reduction = (
        ("over", "compare", binary32("0x1.64p6"), "a"),  # x > 89
        ("under", "compare", "a", binary32("-0x1.ap6")),  # x < -104
        ("bounded_hi", "select", "over", 0, "a"),
        ("x", "select", "under", 0, "bounded_hi"),
        ("q", "mul", "x", _LOG2E),
        ("n", "float_to_int_nearest_away", "q"),
        ("nf", "int_to_float", "n"),
        ("r0", "fma", "nf", _NEG_LN2_HI, "x"),
        ("r", "fma", "nf", _NEG_LN2_LO, "r0"),
        ("r2", "mul", "r", "r"),
    )
    if minus_one:
        c0, c1, c2, c3, c4 = map(binary32, (
            "0x1.fffffep-2", "0x1.5554aep-3", "0x1.555736p-5", "0x1.12287cp-7", "0x1.6b55a2p-10"))
        polynomial = (
            ("r4", "mul", "r2", "r2"),
            ("p01", "fma", "r", c1, c0),
            ("p23", "fma", "r", c3, c2),
            ("p0123", "fma", "r2", "p23", "p01"),
            ("p", "fma", "r4", c4, "p0123"),
            ("poly", "fma", "r2", "p", "r"),
        )
    else:
        c0, c1, c2, c3, c4 = map(binary32, (
            "0x1.0e4020p-7", "0x1.573e2ep-5", "0x1.555e66p-3", "0x1.fffdb6p-2", "0x1.ffffecp-1"))
        polynomial = (
            ("p01", "fma", "r", c0, c1),
            ("p23", "fma", "r", c2, c3),
            ("p", "fma", "r2", "p01", "p23"),
            ("linear", "mul", "r", c4),
            ("poly", "fma", "r2", "p", "linear"),
        )
    # Temporarily construct the scale as two normal floats when n is beyond
    # the normal scale's exponent interval, including when exp is subnormal.
    scaling = (
        ("n_lo", "int_max", "n", (1 - _EXPONENT_BIAS) & _WORD_MASK),
        ("n0", "int_min", "n_lo", _EXPONENT_BIAS),
        ("n1", "int_sub", "n", "n0"),
        ("e0", "int_shift_left", "n0", _FRACTION_BITS),
        ("s0", "int_add", "e0", _ONE),
        ("e1", "int_shift_left", "n1", _FRACTION_BITS),
        ("s1", "int_add", "e1", _ONE),
        ("partial", "fma", "s1", "poly", "s1"),
        ("scaled", "mul", "partial", "s0"),
    )
    if minus_one:
        reconstruction = (
            ("subtract", "sub", "s0", _ONE),
            ("local", "fma", "s0", "poly", "subtract"),
            ("split", "int_compare", _EXPONENT_BIAS, "n"),
            ("large", "sub", "scaled", _ONE),
            ("y", "select", "split", "large", "local"),
            ("abs", "int_and", "a", _SIGN - 1),
            ("small", "compare", "abs", binary32("0x1p-25")),
            ("small_adjusted", "select", "small", "a", "y"),
            ("under_adjusted", "select", "under", _NEG_ONE, "small_adjusted"),
        )
    else:
        reconstruction = (("under_adjusted", "select", "under", 0, "scaled"),)
    return reduction + polynomial + scaling + reconstruction + (("out", "select", "over", _INF, "under_adjusted"),)


def _log_positive_sum():
    """Log of a finite sum of max-shifted exponentials with at least one unit term."""
    mantissa_mask = (1 << _FRACTION_BITS) - 1
    exponent_mask = _INF & ~mantissa_mask
    to_exponent = binary32(f"0x1p-{_FRACTION_BITS}")
    reduction = (
        ("fraction", "int_and", "a", mantissa_mask),
        ("mantissa", "int_add", "fraction", _ONE),
        ("power_bits", "int_and", "a", exponent_mask),
        ("unbiased", "int_sub", "power_bits", _ONE),
        ("unscaled", "int_to_float", "unbiased"),
        ("exponent", "mul", "unscaled", to_exponent),
        ("numerator", "sub", "mantissa", _ONE),
        ("denominator", "add", "mantissa", _ONE),
        ("u", "div", "numerator", "denominator"),
        ("u2", "mul", "u", "u"),
    )
    # log(m) = 2u * (1 + u²/3 + u⁴/5 + ...) for u = (m - 1)/(m + 1).
    def coefficient(power):
        return binary32((1 / power).hex())

    polynomial = []
    previous = coefficient(_LOG_SERIES_LAST_POWER)
    for power in range(_LOG_SERIES_LAST_POWER - 2, 0, -2):
        term = f"series_{power}"
        polynomial.append((term, "fma", "u2", previous, coefficient(power)))
        previous = term
    return (*reduction, *polynomial,
            ("half", "mul", "u", previous),
            ("log_mantissa", "add", "half", "half"),
            ("correction", "fma", "exponent", _NEG_LN2_LO ^ _SIGN, "log_mantissa"),
            ("out", "fma", "exponent", _NEG_LN2_HI ^ _SIGN, "correction"))


RECIPES = {
    "exp": _exponential(False),
    "expm1": _exponential(True),
    "log_positive_sum": _log_positive_sum(),
    "rsqrt": (("root", "sqrt", "a"), ("out", "div", _ONE, "root")),
    "recip": (("out", "div", _ONE, "a"),),
    "rotate": (("product", "mul", "c", "d"), ("out", "fmsub", "a", "b", "product")),
    "float_to_int4": (
        ("value", "float_to_int", "a"),
        ("lo", "int_max", "value", -_INT4_LIMIT & _WORD_MASK),
        ("hi", "int_min", "lo", _INT4_LIMIT - 1),
        ("out", "int_and", "hi", (_INT4_LIMIT << 1) - 1),
    ),
}

RECIPE_COUNTS = {name: dict(Counter(step[1] for step in steps)) for name, steps in RECIPES.items()}

_LN2 = binary32("0x1.62e430p-1")
_ABS = _SIGN - 1
# Recipes for a unit with a special-function unit's log2 / exp2 instruction (physical/openroad/sfu). Chosen in place
# of the RECIPES entry when the unit has every instruction they use (steps_for).
#   ln(x): within |x - 1| < 2^-4, t - t^2/2 + t^3/3 - t^4/4 with t = x - 1 (exact by Sterbenz; truncation |t|^5/5 <
#   2^-21.3 relative), else log2(x) * ln 2. The SFU's log2 has an absolute error of 1.05e-4, which near x = 1 is a
#   large relative error; the series keeps the result accurate relative to itself there (measured on Gumbel-max at
#   Qwen4's vocabulary: physical/openroad/sfu/gumbel_vocab_measured.json).
#   exp(x) = exp2(fp32(x * log2 e)), for a unit without its own exp.
SFU_RECIPES = {
    "log_positive_sum": (
        ("t", "sub", "a", _ONE),
        ("p3", "fma", "t", binary32("-0x1p-2"), binary32("0x1.555556p-2")),
        ("p2", "fma", "t", "p3", binary32("-0x1p-1")),
        ("p1", "fma", "t", "p2", _ONE),
        ("near_value", "mul", "t", "p1"),
        ("l2", "log2", "a"),
        ("far_value", "mul", "l2", _LN2),
        ("abs_t", "int_and", "t", _ABS),
        ("near", "compare", binary32("0x1p-4"), "abs_t"),
        ("out", "select", "near", "near_value", "far_value"),
    ),
    "exp": (("t", "mul", "a", _LOG2E), ("out", "exp2", "t")),
}
_SFU_RECIPE_COUNTS = {name: dict(Counter(step[1] for step in steps)) for name, steps in SFU_RECIPES.items()}


def steps_for(name, instructions):
    """The instruction steps of recipe `name` on a unit with these native instructions: its SFU recipe when the unit
    has every instruction that recipe uses, else the RECIPES entry; None if `name` is not a recipe."""
    alt = SFU_RECIPES.get(name)
    if alt is not None and _SFU_RECIPE_COUNTS[name].keys() <= set(instructions):
        return alt
    return RECIPES.get(name)


def counts_for(name, instructions):
    """Instruction counts of recipe `name` on a unit with these native instructions ({} if not a recipe)."""
    steps = steps_for(name, instructions)
    return dict(Counter(step[1] for step in steps)) if steps else {}


def recipe_latency(steps, instruction_cycles):
    """Longest data dependency chain when issue ports are available."""
    ready = {}
    for result, op, *args in steps:
        ready[result] = instruction_cycles[op] + max(ready.get(arg, int()) for arg in args)
    return ready[result]


def execute_recipe(name, arithmetic, operands):
    """Run one instruction trace, returning the final 32-bit result."""
    state = dict(zip(_OPERANDS, operands))
    for result, opcode, *args in RECIPES[name]:
        words = tuple(state[arg] if isinstance(arg, str) else arg for arg in args)
        state[result] = arithmetic(opcode, *words, *(0,) * (len(_OPERANDS) - len(words)))
    return state[result]

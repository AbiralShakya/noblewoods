"""Cycle-level lane scoreboard and deterministic switching operands."""

from itertools import product
from random import Random

from sa_model import f32_bits_from_float, write_hex
from vector_model import BF16_OPS, INF, NAN, SIGN

EDGES = (
    0, SIGN, 1, SIGN | 1, 0x007FFFFF, 0x00800000, 0x3F000000, 0x3F800000, 0xBF800000,
    0x3FC00000, 0x40200000, 0x477F8000, 0x4EFFFFFF, 0x4F000000, 0xCF000000,
    0x7F7FFFFF, INF, INF | SIGN, NAN, 0xFF800001, 0x3F808000, 0x3F818000,
)


def random_operands(op, rng, *, bits):
    if bits:
        return tuple(rng.getrandbits(32) for _ in range(4))
    if op == "int_to_float":
        return rng.randint(-32768, 32767) & 0xFFFFFFFF, 0, 0, 0
    values = [f32_bits_from_float(rng.uniform(-1, 1)) for _ in range(4)]
    if op == "bf16_to_float":
        values[0] >>= 16
    return tuple(values)


def directed(op):
    if op in BF16_OPS:
        edges = tuple(word >> 16 for word in EDGES) + (1, 0x8001, 0x007F, 0x7F7F, 0xFF81)
        for a, b in product(edges, repeat=2):
            yield op, (a, b, a ^ 0x8000, b)
        if op == "bf16_fma":
            yield op, (0x3F81, 0x3F7E, 0xBF80, 0)
        return
    for a, b in product(EDGES, repeat=2):
        if op == "bf16_to_float":
            a >>= 16
        yield op, (a, b, a ^ SIGN, b)
    if op == "fma":
        # (1 + 2^-23)(1 - 2^-23) - 1 is -2^-46 with one rounding.
        yield op, (0x3F800001, 0x3F7FFFFE, 0xBF800000, 0)
    if op in ("int_add", "int_mul", "int_max", "int_compare", "select"):
        for a, b in product((0, 1, SIGN, SIGN - 1, -1 & 0xFFFFFFFF, 1 << 24, (1 << 24) + 1), repeat=2):
            yield op, (a, b, b ^ 0xFFFFFFFF, 0)
    if op == "int4_to_float":
        for byte, half in product(range(256), (0, 1)):
            yield op, (byte, 0, 0, half)


def lane_vectors(operations, count, rng, *, corners=False):
    stimulus = []
    for op in operations:
        if corners:
            stimulus.extend(directed(op))
        stimulus.extend((op, random_operands(op, rng, bits=corners)) for _ in range(count))
    if corners:
        rng.shuffle(stimulus)
    return stimulus


def write_stimulus(path, lines, lanes):
    write_hex(str(path), lines, 134 * lanes)

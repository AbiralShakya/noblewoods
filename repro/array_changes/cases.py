"""The changes, their three predictions, and the schedule that the RTL plays. docs/results/array_changes_blind.md says what came of them.

The chip is fixed: 32,768 INT8 cells, so 16, 8 or 4 arrays of 32, 64 or 128 rows by 64 columns, and 512 local SRAM macros of 8 bytes a clock, of which 256
(``ports`` 1) or all 512 (``ports`` 2) work in a clock. The work is fixed too: products of 2,048 inputs by 1,024 outputs, dealt out evenly. BF16 uses half of the columns."""
import math
from collections import namedtuple

Case = namedtuple("Case", "rows load ports tokens fmt experts")          # experts: how many take turns on an array (1 or 2)
K, N = 2048, 1024


def C(rows, load, ports, tokens, fmt="int8", experts=2):
    return Case(rows, load, ports, tokens, fmt, experts)


# One start for each number of tokens and format; every other case of the pair is compared with it.
BASES = [C(64, 8, 1, m) for m in (1, 2, 4, 16)] + [C(64, 8, 1, m, "bf16") for m in (1, 2, 4, 16)]
CHANGES = [C(64, 4, 1, 1), C(32, 4, 1, 1), C(32, 8, 1, 1), C(32, 16, 1, 1), C(32, 16, 2, 1), C(32, 16, 2, 1, experts=1), C(128, 8, 2, 1), C(128, 4, 1, 1), C(64, 16, 1, 1, experts=1), C(64, 16, 1, 1),
           C(64, 16, 1, 2), C(32, 8, 1, 2), C(32, 8, 2, 2), C(64, 4, 2, 2),
           C(64, 16, 1, 4), C(32, 4, 1, 4), C(32, 16, 2, 4), C(128, 8, 1, 4), C(128, 16, 1, 4), C(64, 8, 2, 4),
           C(32, 8, 1, 16), C(32, 8, 2, 16), C(64, 4, 2, 16), C(128, 4, 2, 16), C(128, 16, 2, 16),
           C(64, 16, 1, 1, "bf16", 1), C(64, 16, 1, 1, "bf16", 2), C(128, 8, 1, 1, "bf16"), C(32, 16, 1, 1, "bf16", 1),
           C(32, 16, 2, 2, "bf16", 1), C(32, 16, 2, 2, "bf16", 2), C(64, 4, 1, 2, "bf16"),
           C(128, 16, 1, 4, "bf16", 1), C(128, 16, 1, 4, "bf16", 2), C(64, 16, 2, 4, "bf16", 1), C(32, 8, 1, 4, "bf16"),
           C(32, 8, 1, 16, "bf16"), C(32, 8, 2, 16, "bf16"), C(128, 8, 1, 16, "bf16")]


def name(c):
    return f"{c.fmt} {c.rows} rows, {c.load} loaded, ports x{c.ports}, {c.tokens} tokens, {c.experts} in turn"


def base(c):
    return Case(64, 8, 1, c.tokens, c.fmt, 2)


def shape(c):
    """columns, arrays, products on one array, blocks of columns a product, folds of rows."""
    columns = 64 if c.fmt == "int8" else 32
    return columns, 512 // c.rows, (4 if c.tokens == 16 else 8) * c.rows // 128, N // columns, K // c.rows


def tiles(c):
    _, _, products, blocks, folds = shape(c)
    return products * blocks * folds


def roofline(c):                                    # (a)
    return tiles(c) * max(c.tokens, c.rows / c.load)


def spreadsheet(c):                                 # (b): t = max(M, R / r, 8 C M A / P)
    columns, arrays, *_ = shape(c)
    return tiles(c) * max(c.tokens, c.rows / c.load, 8 * columns * c.tokens * arrays / (2048 * c.ports))


def spreadsheet_and_wait(c):                        # (b) and one more line: a turn of the blocks that may be mixed lasts at least as long as a sum needs to come back
    _, _, products, blocks, folds = shape(c)
    mixed = products if c.tokens == 16 else min(products, c.experts)
    turn = mixed * blocks * spreadsheet(c) / tiles(c)
    return products // mixed * folds * max(turn, (1 if c.fmt == "int8" else 3) * c.rows + 2)

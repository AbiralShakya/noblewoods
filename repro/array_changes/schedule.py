"""The shortest table we know how to write for a case, and its replay. The table must obey the hardware; it does not look at any prediction.

Rules, from docs/results/tile_schedule.md and sum_ports.md: a sum read in clock t is written in t + L, L = h R + 3 (h = 1 for INT8, 3 for BF16; one added register), and can be read from
t + L + 1; one weight group a clock, in its window; the sum macros that may work in a clock. Each tile starts in the first clock that breaks none of them."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tile_schedule")]
from cases import K, N, shape  # noqa: E402
from full_rate import by_deadline  # noqa: E402
from replay import programme, run  # noqa: E402


def table(c, tokens_from=None, careless=False):
    """rows for replay.run, what each first read takes out, banks used. ``careless``: tiles follow each other without looking whether the sums are back."""
    columns, arrays, products, blocks, folds = shape(c)
    h, M = (1 if c.fmt == "int8" else 3), c.tokens
    L = h * c.rows + 3
    active = 256 * c.ports / arrays / (columns // 2)                    # macros a pair of columns that may work in a clock
    step = max(1, math.ceil(2 / active))                                # each token reads and writes a word a pair of columns
    grid = max(2, step)                                                 # starts on even clocks: L is odd, so a read never meets a write
    P = math.ceil(max(M * step, c.rows / c.load) / grid) * grid
    # As many blocks take turns as cover the wait for a sum, among those of the products that may be mixed.
    mixed = products if M == 16 else c.experts
    tiles = []
    for first in range(0, products, mixed):
        n = mixed * blocks
        tiles += [(first * blocks + b, f, s) for b, f, s in programme(n, folds, min(n, math.ceil((L + 1) / P)))]
    slots = 1 + max(s for *_, s in tiles)
    ready, starts, holder, t = {}, [], {}, P + 8 - (P + 8) % grid
    for b, f, s in tiles:
        t = max(t, 0 if careless else ready.get(s, 0))
        t += -t % grid
        starts.append(t)
        ready[s] = t + L + 1
        t += P
    out = []                                                            # the last sums leave
    for s in sorted(ready, key=ready.get):
        t = max(t, ready[s])
        t += -t % grid
        out.append((s, t))
        t += max(grid, M * step)
    rows = [{} for _ in range(t + 1)]
    before = [starts[0] - P, *starts[:-1]]
    bus = by_deadline([(p + g * h * c.load, s + g * h * c.load - 1, (k, g)) for k, (p, s) in enumerate(zip(before, starts)) for g in range(c.rows // c.load)])
    if bus is None:
        raise ValueError("the weight bus cannot carry this")
    for (k, g), at in bus.items():
        assert "weight" not in rows[at]
        rows[at]["weight"] = (g, *tiles[k][:2])
    banks = min(2, max(1, int(active)))
    drains = []
    for (b, f, s), start in [*zip(tiles, starts), *(((None, 0, s), a) for s, a in out)]:
        for m in range(M):
            at, place = start + m * step, (m % banks, s * math.ceil(M / banks) + m // banks)
            assert place[1] < 512 and "read" not in rows[at]
            rows[at]["read"] = (*place, int(f == 0))
            if f == 0:
                drains.append((holder[s], (m,)) if s in holder else None)
            if b is not None:
                rows[at]["vector"] = (b, f, m, int(m == 0))
                rows[at + L]["write"] = place
        if f == 0:
            holder[s] = b
    return rows, drains, dict(tile_clocks=P, turn=slots, step=step, banks=banks, waits=starts[-1] - starts[0] - P * (len(starts) - 1))


def play(c, simulator="verilator", careless=False):
    columns, _, products, blocks, folds = shape(c)
    rows, drains, found = table(c, careless=careless)
    rng = np.random.default_rng(17)
    w = rng.integers(-127, 128, (products * blocks, folds, c.rows, columns), dtype=np.int8)
    x = rng.integers(-127, 128, (products, folds, c.tokens, c.rows), dtype=np.int8)
    out = run(rows, w, x, columns=columns, load_rows=c.load, banks=found["banks"], hop=1 if c.fmt == "int8" else 3, extra=1, simulator=simulator, drains=drains)
    return {**found, **out, "expected": products * N * c.tokens}

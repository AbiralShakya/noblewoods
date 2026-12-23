"""Register-level simulation of a weight-stationary array whose next weights load while the current ones compute.

Every value sits in a register and moves once a clock: activations one column right, partial sums one row down (``hop``
clocks a row, because a multiplier-adder with internal pipeline stages takes longer). Each cell holds two weights, the one
in use and a shadow. A swap bit enters with a tile's first activation and travels with it, so a cell changes weight exactly
when the new tile's wave reaches it. This is the TPU's scheme (US patent 10,049,322: a control signal shifted through the
array moves the shadow weight into use) and Gemmini's c1/c2 with its propagate bit.

What differs is when the shadow register is written:

* ``together``: a row's weights reach all columns in one clock (a bus along the rows, one write enable a row). This is the
  circuit of ch4_hand_022.json and of the routed column beside it.
* ``skewed``: the same bus, with delay registers so that column c sees its weight c clocks later, and row i of the group
  written together hop x i clocks later.
* ``chain``: no bus. Weights shift down the columns, one row a clock (Gemmini).

The outputs are compared with the exact matrix product, so a weight overwritten too early or arriving too late shows as a
wrong number. ``least_spacing`` finds the smallest start-to-start spacing of tiles for which some write schedule is right.
"""
from __future__ import annotations

import math

import numpy as np


def run(rows, columns, per_clock, hop, spacing, scheme, starts, vectors=1, tiles=None, seed=0):
    """True for each row whose contribution to every output is exact. ``starts``: clock, from a tile's first activation, at
    which each group of ``per_clock`` rows leaves the bus (negative: before)."""
    groups = math.ceil(rows / per_clock)
    lead = max(0, -min(starts)) + spacing
    tiles = tiles or 3 + math.ceil((hop * rows + columns + max(starts) + lead) / spacing)
    rng = np.random.default_rng(seed)
    weights = rng.integers(1, 1 << 20, (tiles, rows, columns))
    inputs = rng.integers(1, 1 << 20, (tiles, vectors, rows))
    begin = [lead + f * spacing for f in range(tiles)]
    use, shadow = np.zeros((rows, columns), np.int64), np.zeros((rows, columns), np.int64)
    value, valid, swap = np.zeros((rows, columns), np.int64), np.zeros((rows, columns), bool), np.zeros((rows, columns), bool)
    tile_of = np.zeros((rows, columns), np.int64)          # which tile and vector a value belongs to: for the check only
    vector_of = np.zeros((rows, columns), np.int64)
    enter = {}
    for f, t0 in enumerate(begin):
        for m in range(vectors):
            for r in range(rows):
                enter.setdefault(t0 + m + hop * r, []).append((r, f, m))
    bus = {}
    for f, t0 in enumerate(begin):
        for g in range(groups):
            bus.setdefault(t0 + starts[g], []).append((g, f))
    if any(len(v) > 1 for v in bus.values()):
        return np.zeros(rows, bool)                        # two groups on one bus in one clock
    depth = columns + hop * per_clock if scheme == "skewed" else 1
    line = np.zeros((depth, per_clock, columns), np.int64)      # delay registers: line[d] is d clocks old
    where = np.full((depth, per_clock, columns), -1)            # the row each travelling weight is for
    delay = (np.arange(columns)[None, :] + hop * np.arange(per_clock)[:, None]) if scheme == "skewed" \
        else np.zeros((per_clock, columns), int)
    lane, column = np.indices((per_clock, columns))
    good = np.ones(rows, bool)
    for clock in range(begin[-1] + vectors + hop * rows + columns + 1):
        # what each register shows this clock
        value[:, 1:], valid[:, 1:], swap[:, 1:] = value[:, :-1].copy(), valid[:, :-1].copy(), swap[:, :-1].copy()
        tile_of[:, 1:], vector_of[:, 1:] = tile_of[:, :-1].copy(), vector_of[:, :-1].copy()
        valid[:, 0] = swap[:, 0] = False
        for r, f, m in enter.get(clock, ()):
            value[r, 0], valid[r, 0], swap[r, 0], tile_of[r, 0], vector_of[r, 0] = inputs[f, m, r], True, m == 0, f, m
        working = np.where(swap, shadow, use)
        wrong = valid & (value * working != value * weights[tile_of, np.arange(rows)[:, None], np.arange(columns)[None, :]])
        good &= ~wrong.any(1)
        # the clock edge
        use = working
        line[1:], where[1:] = line[:-1].copy(), where[:-1].copy()
        line[0], where[0] = 0, -1
        for g, f in bus.get(clock, ()):
            n = min(per_clock, rows - g * per_clock)
            line[0, :n], where[0, :n] = weights[f, g * per_clock:g * per_clock + n], np.arange(g * per_clock, g * per_clock + n)[:, None]
        out, row = line[delay, lane, column], where[delay, lane, column]
        hit = row >= 0
        shadow[row[hit], column[hit]] = out[hit]
    return good


def chain(rows, columns, spacing, vectors=1, tiles=5, seed=0):
    """Gemmini's own path: two registers a cell, one computing while the other passes weights down; the roles follow a
    propagate bit that travels with the wave. True when every product is right."""
    rng = np.random.default_rng(seed)
    weights = rng.integers(1, 1 << 20, (tiles, rows, columns))
    bank, pipe = np.zeros((2, rows, columns), np.int64), np.zeros((rows, columns), np.int64)
    r, c = np.indices((rows, columns))
    for clock in range((tiles + 1) * spacing + rows + columns):
        tile, step = np.divmod(clock - r - c, spacing)      # the tile whose weights are passing this cell, and its clock
        above = np.zeros((rows, columns), np.int64)
        above[1:] = pipe[:-1]
        row = spacing - 1 - step[0]                         # the last row's weight enters first
        feed = (tile[0] >= 0) & (tile[0] < tiles) & (row < rows)
        above[0] = np.where(feed, weights[np.clip(tile[0], 0, tiles - 1), np.minimum(row, rows - 1), np.arange(columns)], 0)
        bit = tile % 2                                      # the propagate bit
        busy = (tile >= 1) & (tile <= tiles) & (step < vectors)      # the tile before it computes
        if (busy & (bank[1 - bit, r, c] != weights[np.clip(tile - 1, 0, tiles - 1), r, c])).any():
            return False
        pipe = bank[bit, r, c]
        bank[bit, r, c] = above
    return True


def least_spacing(rows, columns, per_clock, hop, scheme, vectors=1, below=True):
    """(spacing, group starts) of the smallest spacing that computes the right product, by trying every start for every
    group at each spacing, from the bus's own limit up. ``below`` False skips the proof that smaller ones fail."""
    groups = math.ceil(rows / per_clock)
    bound = max(vectors, groups)
    guess = max(bound, columns + hop * (per_clock - 1)) if scheme == "together" else bound
    for spacing in range(bound if below else guess, hop * rows + columns + per_clock + 1):
        fits = [set() for _ in range(groups)]
        for start in range(-spacing - 1, hop * rows + columns + 1):
            starts = [start + g * (hop * per_clock) for g in range(groups)]      # only to try all groups in one run
            if len({s % spacing for s in starts}) < groups:
                good = [run(rows, columns, per_clock, hop, spacing, scheme, _alone(starts, g, spacing), vectors)
                        for g in range(groups)]
                good = np.any([np.where(np.arange(rows) // per_clock == g, ok, False) for g, ok in enumerate(good)], axis=0)
            else:
                good = run(rows, columns, per_clock, hop, spacing, scheme, starts, vectors)
            for g in range(groups):
                if good[g * per_clock:(g + 1) * per_clock].all():
                    fits[g].add(starts[g])
        chosen = _assign(fits, spacing)
        if chosen is not None and run(rows, columns, per_clock, hop, spacing, scheme, chosen, vectors, tiles=8).all():
            return spacing, chosen
    raise AssertionError("no spacing works")


def _alone(starts, g, spacing):
    """The same start for group g with the others moved out of its way."""
    taken, out = {starts[g] % spacing}, list(starts)
    for i, s in enumerate(starts):
        if i != g:
            while s % spacing in taken:
                s += 1
            taken.add(s % spacing)
            out[i] = s
    return out


def _assign(fits, spacing):
    """One start for each group so that no two use the bus in the same clock of the period."""
    order = sorted(range(len(fits)), key=lambda g: len(fits[g]))

    def place(i, taken, out):
        if i == len(order):
            return out
        for s in sorted(fits[order[i]]):
            if s % spacing not in taken:
                done = place(i + 1, taken | {s % spacing}, {**out, order[i]: s})
                if done is not None:
                    return done
        return None
    done = place(0, frozenset(), {})
    return None if done is None else [done[g] for g in range(len(fits))]

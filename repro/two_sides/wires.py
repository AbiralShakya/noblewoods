"""How many bus wires reach the arrays from HBM stacks on one side of the die, or on two (docs/results/two_sides.md).

    python repro/two_sides/wires.py        some seconds; writes wires.json

A linear program on a grid to scale. Each stack's wires start in the block of its interface and controllers, as wide as the stack; they run up and down on one pair of metals and sideways on another, at most ``SHARE``
of the tracks anywhere; each array takes the same number, spread over its width. The program finds the most wires, then the shortest way to lay that many. No placement, no vias, no detail: a bound, not a layout."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

HERE = Path(__file__).resolve().parent
SHARE = 0.5                                      # of the tracks of a layer, as the engine has it
STACK = 12.8                                     # mm along the die, HBM4, JESD270-4A (vlsr/presets/fabric/link_phy.yaml)
CLEAR = 0.5                                      # mm between two stacks, vlsr/presets/fabric/catalog.yaml
PHY = 8.0                                        # mm2 of interface a stack, the repository's own chip floorplan (data/derivations/chip_grid.json)
# Tracks a mm. 45 nm: NanGate45's metals 8 and 10 run up and down, 7 and 9 sideways; pitches 0.8 and 1.6 um. 7 nm: ASAP7's M9 and M8 at 0.32 um (0.16 wide), the wire the engine's 7 nm bus has.
NODES = {45: {"up": 1000 / 0.8 + 1000 / 1.6, "side": 1000 / 0.8 + 1000 / 1.6, "under": 1000 / 0.28, "controllers": 21.0}, 7: {"up": 1000 / 0.32, "side": 1000 / 0.32, "under": 0.0, "controllers": 2.05}}


def slots(width, height, rows, edge):
    """Array rectangles: ``rows`` lists how many stand in each row, bottom first, between the strips of depth ``edge`` = (bottom, top)."""
    tall = (height - sum(edge)) / len(rows)
    return [(i * width / n, edge[0] + j * tall, (i + 1) * width / n, edge[0] + (j + 1) * tall) for j, n in enumerate(rows) for i in range(n)]


def lines(size, step, marks):
    """Grid lines at the marks and in between, no further apart than ``step``."""
    marks = sorted({round(m, 4) for m in marks + [0.0, size] if 0 <= m <= size})
    out = [0.0]
    for a, b in zip(marks, marks[1:]):
        n = max(1, int(np.ceil((b - a) / step - 1e-9)))
        out += [a + (b - a) * (i + 1) / n for i in range(n)]
    return np.array(out)


def solve(width, height, stacks, arrays, node=45, step=0.5, own=None, under=0.0, share=SHARE, spread=False, length=True):
    """``stacks``: [(side, x of its left end)], side "bottom" or "top". ``own``: for each array the stack that feeds it, else half from each. ``under``: depth in mm of the strips at the edge that hold no arrays, where
    metal 5 is free as well. ``spread``: each stack's wires start along the whole side (what the engine assumes). Returns the wires in all, their mean length and the fullest cut."""
    tech = NODES[node]
    deep = depth(node)
    xs = lines(width, step, [x for _, left in stacks for x in (left, left + STACK)] + [x for a in arrays for x in (a[0], a[2])])
    ys = lines(height, step, [deep, height - deep] + [y for a in arrays for y in (a[1], a[3])])
    DX, DY = np.diff(xs), np.diff(ys)
    X, Y, nx, ny = xs[:-1] + DX / 2, ys[:-1] + DY / 2, len(DX), len(DY)
    at = lambda i, j: i + nx * j
    edges = [(at(i, j), at(i + 1, j), "side", j) for j in range(ny) for i in range(nx - 1)] + [(at(i, j), at(i, j + 1), "up", j) for j in range(ny - 1) for i in range(nx)]
    span = [X[a % nx + 1] - X[a % nx] if way == "side" else Y[j + 1] - Y[j] for a, _, way, j in edges]
    limit = []
    for a, b, way, j in edges:
        c = tech[way] * (DY[j] if way == "side" else DX[a % nx])
        if way == "side" and under and (Y[j] < under or Y[j] > height - under):
            c += tech["under"] * DY[j]
        limit.append(c * share)
    E, K, N = len(edges), len(stacks), nx * ny
    # variables: flow (stack, edge, forward), flow (.., back), landings (stack, array, tile), and the wires in all
    lands = []
    for q, (x0, y0, x1, y1) in enumerate(arrays):
        cols = [i for i in range(nx) if x0 <= X[i] < x1]
        rows = [j for j in range(ny) if y0 <= Y[j] < y1]
        for k in range(K):
            if own is None or own[q] == k:
                lands += [(k, q, i, at(i, j), DX[i] / DX[cols].sum(), (1.0 if own else 1.0 / K) / len(arrays)) for i in cols for j in rows]
    F = 2 * K * E
    size = F + len(lands) + 1
    r, c, v = [], [], []

    def put(row, col, val):
        r.append(row); c.append(col); v.append(val)
    for k in range(K):
        for e, (a, b, _, _) in enumerate(edges):
            for back in (0, 1):
                col = 2 * (k * E + e) + back
                put(k * N + a, col, 1.0 if back == 0 else -1.0)
                put(k * N + b, col, -1.0 if back == 0 else 1.0)
    for n, (k, q, i, tile, _, _) in enumerate(lands):
        put(k * N + tile, F + n, 1.0)
    part = [0.0] * K
    for q in range(len(arrays)):
        for k in range(K):
            part[k] += (1.0 / len(arrays)) * ((own[q] == k) if own is not None else 1.0 / K)
    for k, (side, left) in enumerate(stacks):
        tall = [j for j in range(ny) if (Y[j] < deep if side == "bottom" else Y[j] > height - deep)] or [0 if side == "bottom" else ny - 1]
        wide = [i for i in range(nx) if spread or left <= X[i] < left + STACK]
        if spread:
            tall = [0 if side == "bottom" else ny - 1]
        for j in tall:
            for i in wide:
                put(k * N + at(i, j), size - 1, -part[k] * DY[j] * DX[i] / (DY[tall].sum() * DX[wide].sum()))
    top = K * N
    groups = {}
    for n, (k, q, i, tile, each, whole) in enumerate(lands):
        g = groups.setdefault((k, q, i), (top + len(groups), each * whole))
        put(g[0], F + n, 1.0)
    for g, w in groups.values():
        put(g, size - 1, -w)
    Aeq = coo_matrix((v, (r, c)), shape=(top + len(groups), size)).tocsr()
    rr = [e for k in range(K) for e in range(E) for _ in (0, 1)]
    Aub = coo_matrix((np.ones(F), (rr, range(F))), shape=(E, size)).tocsr()
    cost = np.zeros(size); cost[-1] = -1.0
    # wires in thousands, so the program is well scaled
    lim = np.array(limit) / 1e3
    one = linprog(cost, A_ub=Aub, b_ub=lim, A_eq=Aeq, b_eq=np.zeros(Aeq.shape[0]), bounds=(0, None), method="highs-ipm")
    if one.status:
        raise RuntimeError(one.message)
    most = one.x[-1]
    out = {"wires": most * 1e3}
    if length:
        way = np.zeros(size)
        way[:F] = np.repeat(span, 2).tolist() * K
        two = linprog(way, A_ub=Aub, b_ub=lim, A_eq=Aeq, b_eq=np.zeros(Aeq.shape[0]), bounds=[(0, None)] * (size - 1) + [(most * 0.995, most)], method="highs-ipm")
        used = np.zeros(E)
        np.add.at(used, rr, two.x[:F])
        half = int(np.argmin(abs(ys[1:-1] - height / 2)))
        middle = [e for e, (_, _, w, j) in enumerate(edges) if w == "up" and j == half]
        out.update(xs=xs.tolist(), ys=ys.tolist(), mean_mm=float(two.fun / two.x[-1]), middle_share=float(share * used[middle].sum() / lim[middle].sum()),
                   use={"up": [[float(share * used[e] / lim[e]) for e in range(E) if edges[e][2] == "up" and edges[e][3] == j] for j in range(ny - 1)]})
    return out


def depth(node):
    """Of a stack's interface and controllers, as wide as the stack. The strip beside them holds shared SRAM and lanes, no arrays."""
    return (PHY + NODES[node]["controllers"]) / STACK


def middle(width, n=1):
    """Left ends of ``n`` stacks centred on a side."""
    whole = n * STACK + (n - 1) * CLEAR
    return [(width - whole) / 2 + i * (STACK + CLEAR) for i in range(n)]


def cases():
    """{name: arguments of solve}. 45 nm: eleven arrays, 4 + 3 + 4, the shared SRAM in the twelfth place. 7 nm: sixteen, 4 x 4."""
    d45, d7 = depth(45), depth(7)
    out = {}
    for name, w, h in (("29.0 x 29.0", 29.0, 29.0), ("32.3 x 26.0", 32.3, 26.0), ("26.0 x 32.3", 26.0, 32.3)):
        put = lambda top: [a for n, a in enumerate(slots(w, h, (4, 4, 4), (d45, top))) if n != 5]
        if 2 * STACK + CLEAR <= w:
            out[f"45 nm, {name}, one side"] = dict(width=w, height=h, stacks=[("bottom", x) for x in middle(w, 2)], arrays=put(0.0))
        out[f"45 nm, {name}, two sides"] = dict(width=w, height=h, stacks=[("bottom", middle(w)[0]), ("top", middle(w)[0])], arrays=put(d45))
    for mm2, side in ((202, 14.2), (400, 20.0), (840, 29.0)):
        if 2 * STACK + CLEAR <= side:
            out[f"7 nm, {mm2}, one side"] = dict(width=side, height=side, stacks=[("bottom", x) for x in middle(side, 2)], arrays=slots(side, side, (4, 4, 4, 4), (d7, 0.0)), node=7)
        out[f"7 nm, {mm2}, two sides"] = dict(width=side, height=side, stacks=[("bottom", middle(side)[0]), ("top", middle(side)[0])], arrays=slots(side, side, (4, 4, 4, 4), (d7, d7)), node=7)
    printed, square = ("45 nm, 32.3 x 26.0, ", "45 nm, 29.0 x 29.0, ")
    for name in (square, printed):
        out[name + "two sides, metal 5"] = dict(out[name + "two sides"], under=d45)
    out[square + "two sides, each half its own stack"] = dict(out[square + "two sides"], own=[0] * 6 + [1] * 5)
    out["7 nm, 202, two sides, each half its own stack"] = dict(out["7 nm, 202, two sides"], own=[0] * 8 + [1] * 8)
    out[square + "four stacks"] = dict(out[square + "two sides"], stacks=[(s, x) for s in ("bottom", "top") for x in middle(29.0, 2)])
    out["7 nm, 840, four stacks"] = dict(out["7 nm, 840, two sides"], stacks=[(s, x) for s in ("bottom", "top") for x in middle(29.0, 2)])
    return out


def longest(k):
    """The farthest corner of an array from the nearest place its bytes can start, along x and y, mm."""
    far = 0.0
    for q, a in enumerate(k["arrays"]):
        for s, (side, left) in enumerate(k["stacks"]):
            if k.get("own") and k["own"][q] != s:
                continue
            across = max(left - a[0], a[2] - left - STACK, 0.0)
            far = max(far, across + (a[1] if side == "bottom" else k["height"] - a[3]))
    return far


def engine(width, node):
    """The engine's count for one side of this width."""
    return SHARE * NODES[node]["up"] * width


def at_one_mm(k):
    return solve(**k, step=1.0)


def main():
    rows = {}
    todo = cases()
    with ProcessPoolExecutor(2) as pool:
        found = dict(zip(todo, pool.map(at_one_mm, todo.values())))
    for name, k in todo.items():
        r = found[name]
        rows[name] = {**{a: b for a, b in r.items() if a not in ("use", "xs", "ys")}, "longest_mm": longest(k), "over_engine": r["wires"] / engine(k["width"], k.get("node", 45))}
        print(f"{name:52s} {r['wires']:8.0f} wires, {rows[name]['over_engine']:.2f} of the engine's one side; mean {r['mean_mm']:.1f} mm; middle cut {100 * r['middle_share']:.0f}% full", flush=True)
    (HERE / "wires.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()

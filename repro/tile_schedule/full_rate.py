"""Three products that press on the sums' ports: BF16, activations read from the same macros, and 16 rows of weights a clock into 64.

usage: python repro/tile_schedule/full_rate.py [WORDS]  cases whose name has WORDS, or all: a minute or two after the builds; all of them write full_rate.json
       python repro/tile_schedule/full_rate.py both [WORDS]     each case, shortened, in Verilator and in Icarus 12

One array of 64 rows; 64-bit single-port macros, two columns a word, two banks a pair of columns. L is the clocks from a sum's read to its write."""
import heapq
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from replay import operands, programme, run
from sum_ports import BANKS

HERE = Path(__file__).resolve().parent
R = 64


def by_deadline(jobs):
    """jobs: (first clock, last clock, name). One a clock, the nearest deadline first. name -> clock, or None if some job finds no clock."""
    jobs, ready, out, t = sorted(jobs), [], {}, 0
    i = 0
    while i < len(jobs) or ready:
        if not ready and jobs[i][0] > t:
            t = jobs[i][0]
        while i < len(jobs) and jobs[i][0] <= t:
            heapq.heappush(ready, (jobs[i][1], jobs[i][2]))
            i += 1
        last, name = heapq.heappop(ready)
        if last < t:
            return None
        out[name] = t
        t += 1
    return out


def lay(tiles, *, tokens, spacing, latency, bank, load, hop=1, gap=0, ahead=0, reads=None, experts=1, blocks=1):
    """The table of ``tiles`` (block, fold, slot). ``gap``: idle clocks once for the tiles in a row that use the same activations, ``ahead`` tiles before the next ones start. ``reads``: None, "tile" (activations read
    for every tile) or "turn" (once for the tiles in a row that use the same). Returns rows, drains, and what was found on the way."""
    groups = R // load
    owner = lambda b: b * experts // blocks
    starts, t, keys = [], 2 * spacing + 8, [(owner(b), f) for b, f, _ in tiles]
    for k in range(len(tiles)):
        t += gap if k and 0 < k + ahead < len(keys) and keys[k + ahead] != keys[k + ahead - 1] else 0
        starts.append(t)
        t += spacing
    ends = starts[-1] + spacing
    slots = 1 + max(s for *_, s in tiles)
    # the last sums leave after the last tile
    tail = [ends + j * spacing for j in range(slots)]
    tail = [a + max(0, latency + 1 - (tail[0] - min(starts[-slots:]))) for a in tail]
    tail = [a + a % 2 - starts[0] % 2 for a in tail] if spacing % 2 == 0 else tail
    rows = [{} for _ in range(tail[-1] + tokens + latency + 2)]
    early = 0
    # weights: group g after the tile before has passed its rows and before this one does
    previous = [starts[0] - spacing, *starts[:-1]]
    bus = by_deadline([(p + g * hop * load, s + g * hop * load - 1, (k, g)) for k, (p, s) in enumerate(zip(previous, starts)) for g in range(groups)])
    if bus is None:
        raise ValueError("the weight bus cannot carry this")
    for (k, g), at in bus.items():
        rows[at]["weight"] = (g, tiles[k][0], tiles[k][1])
    taken, written, holder, drains = {0: set(), 1: set()}, {}, {}, []
    loads, key = [], None                    # activation loads: (key, first start, last start)
    for (b, f, s), start in zip(tiles, starts):
        if reads and (reads == "tile" or key != (owner(b), f)):
            loads.append([(owner(b), f), start, start])
        key = (owner(b), f)
        if reads:
            loads[-1][2] = start
        for m in range(tokens):
            rows[start + m]["vector"] = (b, f, m, int(m == 0), (len(loads) - 1) % 2 if reads else 0)
    for (b, f, s), start in [*zip(tiles, starts), *(((None, 0, j), a) for j, a in enumerate(tail))]:
        for m in range(tokens):
            at, place = start + m, (m % 2, s * ((tokens + 1) // 2) + m // 2) if bank == "token bit 0" else BANKS[bank](s, m)
            assert place[1] < (256 if reads else 512), "the sums need more words than a macro has"
            rows[at]["read"] = (*place, int(f == 0))
            taken[place[0]].add(at)
            if f == 0:
                drains.append((holder[s], (m,)) if s in holder else None)
            elif written.get(place, -1) >= at:
                early += 1
            if b is not None:
                rows[at + latency]["write"] = place
                taken[place[0]].add(at + latency)
                written[place] = at + latency
        if f == 0 and b is not None:
            holder[s] = b
    found = {"sums_read_too_early": early}
    if reads:
        # words q (tokens 4 q to 4 q + 3) of a load: after the last of the 8 rows that use a word of the buffer's load before, four clocks before their own first token
        words, wanted = math.ceil(tokens / 4), {0: [], 1: []}
        for i, (_, first, _) in enumerate(loads):
            free = loads[i - 2][2] if i >= 2 else -7
            for q in range(words):
                wanted[q % 2].append((free + 4 * q + 7, first + 4 * q - 4, (i, q)))
        for side in (0, 1):
            heap, k, jobs = [], 0, sorted(wanted[side])
            for at in range(len(rows)):
                while k < len(jobs) and jobs[k][0] <= at:
                    heapq.heappush(heap, jobs[k][1:])
                    k += 1
                if at in taken[side] or not heap or "activations" in rows[at]:
                    if heap and heap[0][0] < at + 1:                 # out of time: ask anyway, and collide
                        last, (i, q) = heapq.heappop(heap)
                        put(rows, at, side, loads[i][0], i, q, tiles)
                        found["activation_reads_that_collide"] = found.get("activation_reads_that_collide", 0) + 1
                    continue
                last, (i, q) = heapq.heappop(heap)
                put(rows, at, side, loads[i][0], i, q, tiles)
        found["activation_reads"] = sum("activations" in r for r in rows)
    first, last = starts[0] + 8 * spacing, starts[-1] - 8 * spacing          # the steady part: how many of the two banks work
    window = range(first, last) if last > first else range(starts[0], starts[-1])
    busy = sum(("read" in rows[t]) + ("write" in rows[t]) + ("activations" in rows[t]) for t in window)
    found.update(share_of_macro_clocks_used=round(busy / (2 * len(window)), 4), clocks_of_tiles=starts[-1] + spacing - starts[0],
                 share_of_bus_clocks_used=round(sum("weight" in rows[t] for t in window) / len(window), 4))
    return rows, drains, found


def address(key, q, folds):
    return 256 + 2 * (key[0] * folds + key[1]) + q // 2


def put(rows, at, side, key, i, q, tiles):
    folds = 1 + max(f for _, f, _ in tiles)
    rows[at]["activations"] = (side, address(key, q, folds), i % 2, q)


def filling(x):
    """Activations [expert, fold, token, row] as the macros hold them: pair u, words q: 8 rows from 8 (u // 4) of token 4 q + u % 4."""
    experts, folds, tokens, _ = x.shape
    out = {}
    for e in range(experts):
        for f in range(folds):
            for q in range(math.ceil(tokens / 4)):
                for u in range(32):
                    m = 4 * q + u % 4
                    lane = x[e, f, m, 8 * (u // 4):8 * (u // 4) + 8] if m < tokens else np.zeros(8, dtype=np.int8)
                    out[u, q % 2, address((e, f), q, folds)] = lane.astype(np.uint8).tobytes()
    return out


def case(name, *, tokens=16, spacing=16, blocks=16, folds=32, together=None, extra=1, bank="token bit 0", load=8, bf16=False, gap=0, ahead=0, reads=None, experts=1, wait=False,
         simulator="verilator"):
    hop, columns = (3, 32) if bf16 else (1, 64)
    latency = hop * R + 2 + extra
    least = math.ceil((latency + 1) / spacing)
    tiles = programme(blocks, folds, together or least)
    rows, drains, found = lay(tiles, tokens=tokens, spacing=spacing, latency=latency, bank=bank, load=load, hop=hop, gap=gap, ahead=ahead, reads=reads, experts=experts, blocks=blocks)
    w, _ = operands(blocks, folds, tokens, R, columns)
    x = np.random.default_rng(11).integers(-127, 128, (experts, folds, tokens, R), dtype=np.int8)
    out = run(rows, w, x, columns=columns, load_rows=load, hop=hop, extra=extra, wait=wait, simulator=simulator, drains=drains, filling=filling(x) if reads else None)
    return {"case": name, "tokens": tokens, "tile_clocks": spacing, "L": latency, "bank": bank, "blocks": blocks, "folds": folds, "waits": wait, "tiles": len(tiles), **found, **out}


CASES = [("BF16, lowest bit, L 194", dict(bf16=True, blocks=32, extra=0)), ("BF16, lowest bit, L 194, waits", dict(bf16=True, blocks=32, extra=0, wait=True)),
         ("BF16, second bit, L 194", dict(bf16=True, blocks=32, extra=0, bank="token bit 1")), ("BF16, lowest bit, L 195", dict(bf16=True, blocks=32)),
         ("INT8, activations from elsewhere", {}),
         ("INT8, activations each tile, 16 clocks", dict(reads="tile")), ("INT8, activations each tile, 18 clocks", dict(reads="tile", spacing=18)),
         ("INT8, activations once a turn, no gap", dict(reads="turn")), ("INT8, activations once a turn, 2 idle clocks", dict(reads="turn", gap=2)),
         ("16 rows a clock, dense, 16 tokens", dict(load=16)), ("16 rows a clock, dense, activations once a turn", dict(load=16, reads="turn", gap=2)),
         ("16 rows a clock, expert alone, 1 token", dict(load=16, tokens=1, spacing=4, together=16, reads="turn")),
         ("16 rows a clock, expert alone, 1 token, 6 clocks", dict(load=16, tokens=1, spacing=6, together=16, reads="turn")),
         ("16 rows a clock, two experts, 1 token", dict(load=16, tokens=1, spacing=4, blocks=32, experts=2, together=32, reads="turn")),
         ("8 rows a clock, two experts, 1 token", dict(load=8, tokens=1, spacing=8, blocks=32, experts=2, together=32, reads="turn")),
         ("16 rows a clock, two experts, 4 tokens", dict(load=16, tokens=4, spacing=4, blocks=32, experts=2, together=32, reads="turn")),
         ("16 rows a clock, two experts, 4 tokens, 2 idle clocks", dict(load=16, tokens=4, spacing=4, blocks=32, experts=2, together=32, reads="turn", gap=2, ahead=2))]


def main():
    both = sys.argv[1:2] == ["both"]

    def one(c):
        if not both:
            return case(c[0], **c[1])
        short = {**c[1], "folds": 3, "blocks": 16 if c[1].get("bf16") else c[1].get("blocks", 16) if "together" in c[1] else 5}
        return case(c[0], **short), case(c[0], **short, simulator="icarus")

    words = sys.argv[-1] if sys.argv[1:] and sys.argv[-1] != "both" else ""
    with ThreadPoolExecutor(3) as pool:
        found = []
        for f in pool.map(one, [c for c in CASES if words in c[0]]):
            if both:
                a, b = f
                same = all(a[k] == b[k] for k in ("clocks", "conflicts", "checked", "wrong"))
                print(f"{'same' if same else 'DIFFERENT'}  {a['case']:52s} clocks {a['clocks']} {b['clocks']}  conflicts {a['conflicts']} {b['conflicts']}  wrong {a['wrong']} {b['wrong']} of {a['checked']}", flush=True)
                continue
            found.append(f)
            print(f"{f['case']:52s} L {f['L']} clocks {f['clocks']:6,} (tiles {f['clocks_of_tiles']:6,}) conflicts {f['conflicts']:8,} early {f['sums_read_too_early']:5} macros {f['share_of_macro_clocks_used']:.1%} "
                  f"bus {f['share_of_bus_clocks_used']:.0%} wrong {f['wrong']:6,} of {f['checked']:,}", flush=True)
    if not both and not words:
        (HERE / "full_rate.json").write_text(json.dumps(found, indent=1) + "\n")


if __name__ == "__main__":
    main()

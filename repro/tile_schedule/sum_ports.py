"""Can every sum macro be busy in every clock? One dense product on one 64 x 64 array, by how the sums lie in single-port macros.

usage: python repro/tile_schedule/sum_ports.py        about a minute; needs verilator 5 and g++. Writes sum_ports.json
       python repro/tile_schedule/sum_ports.py both   every layout on a short product in Verilator and in Icarus 12: clocks, conflicts and wrong sums must be equal"""
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replay import operands, programme, run

R, C, G = 64, 64, 8
HERE = Path(__file__).resolve().parent
# where a sum lies: bank and word from the slot of its block and its token. Two banks, up to 32 tokens.
BANKS = {"token bit 0": lambda s, m: (m & 1, s << 4 | m >> 1), "token bit 1": lambda s, m: (m >> 1 & 1, s << 4 | (m >> 2) << 1 | m & 1),
         "block": lambda s, m: (s & 1, (s >> 1) << 5 | m), "pair of tokens, one macro": lambda s, m: (0, s << 4 | m >> 1)}


def group_clocks(spacing, groups=G, load_rows=R // G):
    """The clock of each weight group after its tile's first. Group g must land after the tile before has taken over its rows and before its own tile does:
    in [g h, g h + P - 1] for h rows a group. Groups of following tiles share the bus, so no two may be equal modulo P. h + 1 apart where that works, else the earliest free."""
    even = [g * (load_rows + 1) for g in range(groups)]
    if len({x % spacing for x in even}) == groups:
        return even
    used, out = set(), []
    for g in range(groups):
        at = next(x for x in range(g * load_rows, g * load_rows + spacing) if x % spacing not in used)
        used.add(at % spacing)
        out.append(at)
    return out


def schedule(tiles, tokens, spacing, latency, bank, gap, org, step=1):
    """One row a clock. Tile k: weight group g on the bus in clock k P + group_clocks[g], token m in clock (k + 1) P + m step, its old sum read in the
    same clock and its new one written ``latency`` later. ``gap``: idle tiles at the end that only take sums out."""
    tail = [("out", j) for j in range(gap)]
    n = (len(tiles) + gap + 1) * spacing + latency + 2
    rows, bus = [{} for _ in range(n)], group_clocks(spacing)
    holder, drains = {}, []
    for k, tile in enumerate(tiles + tail):
        start = (k + 1) * spacing
        if tile is None:
            continue
        real = tile[0] != "out"
        slot = tile[2] if real else tile[1]
        first = not real or tile[1] == 0
        if real:
            for g in range(G):
                at = k * spacing + bus[g]
                assert "weight" not in rows[at], "two weight groups in one clock"
                rows[at]["weight"] = (g, tile[0], tile[1])
        for m in range(tokens):
            t = start + m * step
            if real:
                rows[t]["vector"] = (tile[0], tile[1], m, m == 0)
            if org == 2 and m % 2:
                continue
            place = BANKS[bank](slot, m)
            rows[t]["read"] = (*place, int(first))
            if first:
                drains.append((holder[slot], (m, m + 1) if org == 2 else (m,)) if slot in holder else None)
            if real:
                rows[t + latency]["write"] = place
        if first and real:
            holder[slot] = tile[0]
    return rows, drains


def case(name, org, extra, bank, *, spacing=16, step=1, wait=False, blocks=16, folds=32, tokens=16, simulator="verilator"):
    latency = R + (1 if org == 0 else 2) + extra
    together = max(1, math.ceil((latency + 1) / spacing))
    tiles = programme(blocks, folds, together)
    slots = 1 + max(t[2] for t in tiles)
    rows, drains = schedule(tiles, tokens, spacing, latency, bank, slots, org, step)
    w, x = operands(blocks, folds, tokens, R, C)
    asked = sum(bool(r.get("read") and r.get("write") and r["read"][0] == r["write"][0]) for r in rows)
    found = run(rows, w, x, banks=1 if "one macro" in bank else 2, org=org, extra=extra, wait=wait, simulator=simulator, drains=drains)
    return {"case": name, "org": org, "extra_registers": extra, "bank": bank, "waits": wait, "latency": latency, "together": together, "tile_clocks": spacing, "tiles": len(tiles),
            "clocks_with_a_conflict": asked, "clocks_with_a_read_and_a_write": sum(bool(r.get("read") and r.get("write")) for r in rows), "simulator": simulator, **found}


CASES = [("one access a clock, today", 1, 1, "token bit 0", dict(spacing=32, step=2)),
         ("32-bit macros", 0, 0, "token bit 0", {}),
         ("a pair of columns a word", 1, 0, "token bit 0", {}), ("a pair of columns a word", 1, 0, "token bit 0", dict(wait=True)),
         ("a pair of columns a word", 1, 0, "token bit 1", {}),
         ("a pair of columns a word", 1, 0, "block", {}), ("a pair of columns a word", 1, 0, "block", dict(wait=True)),
         ("a pair of columns a word", 1, 1, "token bit 0", {}),
         ("two tokens a word", 2, 0, "pair of tokens, one macro", {}), ("two tokens a word", 2, 1, "pair of tokens, one macro", {}),
         ("17 tokens, 17 clocks a tile", 1, 1, "token bit 0", dict(tokens=17, spacing=17, blocks=5, folds=8)), ("17 tokens, 18 clocks a tile", 1, 1, "token bit 0", dict(tokens=17, spacing=18, blocks=5, folds=8)),
         ("18 tokens, 18 clocks a tile", 1, 1, "token bit 0", dict(tokens=18, spacing=18, blocks=5, folds=8)), ("18 tokens, 18 clocks a tile", 1, 0, "token bit 1", dict(tokens=18, spacing=18, blocks=5, folds=8))]


def both():
    """Every case at 5 blocks and 2 folds in the two simulators."""
    def one(c):
        options = {**c[4], "blocks": 5, "folds": 2}
        return c[0], c[2], [{k: f[k] for k in ("clocks", "conflicts", "checked", "wrong")} for f in (case(*c[:4], **options, simulator=s) for s in ("verilator", "icarus"))]

    with ThreadPoolExecutor(3) as pool:
        for name, extra, (a, b) in pool.map(one, CASES):
            print(f"{'same' if a == b else 'DIFFERENT'}  {name}, {extra} added registers: {a}" + ("" if a == b else f" and {b}"), flush=True)


def main():
    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(lambda c: case(*c[:4], **c[4]), CASES))
    for f in found:
        print(f"{f['case']:28s} {f['bank']:26s} L {f['latency']} {'waits' if f['waits'] else '     '} clocks {f['clocks']:6,} conflicts {f['conflicts']:8,} "
              f"({f['clocks_with_a_conflict']}/{f['clocks_with_a_read_and_a_write']} clocks) wrong {f['wrong']:6,} of {f['checked']:,}", flush=True)
    (HERE / "sum_ports.json").write_text(json.dumps(found, indent=1) + "\n")


if __name__ == "__main__":
    both() if sys.argv[1:] == ["both"] else main()

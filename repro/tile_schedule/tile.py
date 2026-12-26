"""One dense tile and one expert tile, clock by clock: the schedule that fails and the one that works, as CSV, replayed in RTL.

usage: python repro/tile_schedule/tile.py                      writes schedules/*.csv and results.json, replays every one; about a minute after the first build
       python repro/tile_schedule/tile.py replay FILE.csv      plays a table of your own (edit one of ours) and says which sums come out wrong

A row is a clock. Columns: clock; weight_group, weight_tile (what is on the weight bus; two entries with a semicolon ask for the bus at once); vector, vector_tile;
read_enable, read_bank, read_address, read_opens (1: the block's first fold, the array gets zero); write_enable, write_bank, write_address, write_tile; stall (1: no tile may start its
next clock of work here) and because. Times are those of column 0; column c is c clocks later. A tile is block.fold."""
import csv
import heapq
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replay import operands, run

HERE = Path(__file__).resolve().parent
OUT = HERE / "schedules"
C = 64
FIELDS = ("clock", "weight_group", "weight_tile", "vector", "vector_tile", "read_enable", "read_bank", "read_address", "read_opens", "write_enable", "write_bank", "write_address", "write_tile",
          "stall", "because")
# tokens a tile, rows, rows loaded a clock, sum accesses a clock, clocks a tile, latency from a sum's read to its write (32-bit macros: rows + 1)
KINDS = {"expert_64": dict(tokens=1, rows=64, load=8, accesses=1, tile=8), "expert_128": dict(tokens=1, rows=128, load=16, accesses=2, tile=8),
         "dense_64": dict(tokens=16, rows=64, load=8, accesses=1, tile=32), "dense_128": dict(tokens=16, rows=128, load=16, accesses=2, tile=16)}


def bus_by_deadline(starts, groups, load, tile):
    """A clock on the weight bus for every group, or None. Group g of a tile that starts in clock s may go in [s - P + g h, s + g h - 1]: after the tile before has
    taken over those rows, before this one does. In each clock the group whose last clock is nearest goes first, which finds an answer if there is one."""
    waiting = sorted((s - tile + g * load, s + g * load - 1, key, g) for key, s in starts.items() for g in range(groups))
    out, ready, t = {}, [], 0
    while waiting or ready:
        while waiting and waiting[0][0] <= t:
            _, last, key, g = waiting.pop(0)
            heapq.heappush(ready, (last, g, key))
        if ready:
            last, g, key = heapq.heappop(ready)
            if last < t:
                return None
            out[key, g] = t
        t += 1
    return out


def build(kind, blocks, *, folds=2, wait=0, group_gap=None, deadline=False):
    """``blocks`` output blocks take turns for ``folds`` folds. ``wait``: clocks every later fold starts late. ``group_gap``: clocks between a tile's weight groups,
    or with ``deadline`` each group by its last possible clock (None where no order of the bus works)."""
    k = KINDS[kind]
    M, R, h, a, P = (k[x] for x in ("tokens", "rows", "load", "accesses", "tile"))
    L, G, gap = R + 1, R // h, h + 1 if group_gap is None else group_gap
    starts = {}                                                                          # tile -> its first vector's clock
    for f in range(folds):
        for b in range(blocks):
            starts[b, f] = P + f * (blocks * P + wait) + b * P
    last = max(starts.values())
    tail = {b: max(last + P + b * P, starts[b, folds - 1] + L + 1) for b in range(blocks)}     # reads that take the results out
    n = max(tail.values()) + M * (2 // a) + 1
    rows = [dict.fromkeys(FIELDS, "") | {"clock": t, "read_enable": 0, "write_enable": 0, "stall": 0} for t in range(n)]
    bus = bus_by_deadline(starts, G, h, P) if deadline else {(key, g): start - P + g * gap for key, start in starts.items() for g in range(G)}
    if bus is None:
        return None
    place = lambda b, m: (m % a, b * math.ceil(M / a) + m // a)

    def ask(t, field, value, tile):
        row = rows[t]
        row[field] = value if row[field] == "" else f"{row[field]};{value}"
        row[field.split("_")[0] + "_tile"] = tile if row[field.split("_")[0] + "_tile"] == "" else f"{row[field.split('_')[0] + '_tile']};{tile}"

    for (b, f), start in starts.items():
        for g in range(G):
            ask(bus[(b, f), g], "weight_group", g, f"{b}.{f}")
        for m in range(M):
            t = start + m * (2 // a)
            rows[t].update(vector=m, vector_tile=f"{b}.{f}")
            bank, address = place(b, m)
            rows[t].update(read_enable=1, read_bank=bank, read_address=address, read_opens=int(f == 0))
            rows[t + L].update(write_enable=1, write_bank=bank, write_address=address, write_tile=f"{b}.{f}")
    for b, t0 in tail.items():
        for m in range(M):
            bank, address = place(b, m)
            rows[t0 + m * (2 // a)].update(read_enable=1, read_bank=bank, read_address=address, read_opens=1)
    if wait:
        for f in range(1, folds):
            for t in range(starts[0, f] - wait, starts[0, f]):
                write = starts[0, f - 1] + L
                ready = write + 1
                rows[t].update(stall=1, because=f"tile 0.{f} needs the sum of tile 0.{f - 1}, vector 0: written at the end of clock {write}, readable from {ready}" if t < ready else
                               f"readable since clock {ready}, but with groups {gap} clocks apart a start here would put two on the weight bus at once")
    return rows


def check(rows, kind):
    """Rules a table breaks, found without the RTL: (clock, what)."""
    k = KINDS[kind]
    M, R, h, P = (k[x] for x in ("tokens", "rows", "load", "tile"))
    found, written, starts = [], {}, {}
    for row in rows:
        if row["vector"] != "" and int(row["vector"]) == 0:
            starts[row["vector_tile"]] = int(row["clock"])
    order = sorted(starts, key=starts.get)
    before = {tile: starts[order[i - 1]] if i else -10**6 for i, tile in enumerate(order)}
    pending = {}
    for row in rows:
        t = int(row["clock"])
        if ";" in str(row["weight_group"]):
            found.append((t, f"weight groups {row['weight_group']} of tiles {row['weight_tile']} ask for the bus at once"))
        for g, tile in zip(str(row["weight_group"]).split(";"), str(row["weight_tile"]).split(";")):
            if g == "":
                continue
            # Lands in row g h + i at t + 1 + i; the tile before takes its weights over there at start + 1 + g h + i, this one at its own start + 1 + g h + i.
            if t < before[tile] + int(g) * h:
                found.append((t, f"group {g} of tile {tile} overwrites weights the tile before has not taken over (not before clock {before[tile] + int(g) * h})"))
            if t >= starts[tile] + int(g) * h:
                found.append((t, f"group {g} of tile {tile} comes after the tile needs it (clock {starts[tile] + int(g) * h - 1} at the latest)"))
        if int(row["read_enable"]):
            at = (row["read_bank"], row["read_address"])
            if not int(row["read_opens"] or 0) and pending.get(at, 0) > t:
                found.append((t, f"reads bank {at[0]} word {at[1]} before the sum it needs is written (readable from clock {pending[at]})"))
            if row["vector"] != "":
                pending[at] = t + R + 2
        if int(row["read_enable"]) and int(row["write_enable"]) and str(row["read_bank"]) == str(row["write_bank"]):
            found.append((t, f"bank {row['read_bank']} is read and written at once"))
    return found


def replay(rows, kind, simulator="verilator"):
    k = KINDS[kind]
    tiles = sorted({row["vector_tile"] for row in rows if row["vector"] != ""}, key=lambda x: tuple(map(int, x.split("."))))
    blocks, folds = 1 + max(int(x.split(".")[0]) for x in tiles), 1 + max(int(x.split(".")[1]) for x in tiles)
    w, x = operands(blocks, folds, k["tokens"], k["rows"], C)
    table, drains, owner = [], [], {}
    for row in rows:
        out = {}
        if row["weight_group"] != "":                                       # one bus: of two groups that ask at once only the last gets through
            g, tile = str(row["weight_group"]).split(";")[-1], str(row["weight_tile"]).split(";")[-1]
            out["weight"] = (int(g), *map(int, tile.split(".")))
        if row["vector"] != "":
            out["vector"] = (*map(int, row["vector_tile"].split(".")), int(row["vector"]), int(int(row["vector"]) == 0))
        if int(row["read_enable"]):
            at = (int(row["read_bank"]), int(row["read_address"]))
            first = int(row["read_opens"] or 0)
            out["read"] = (*at, first)
            if first:
                drains.append((owner[at][0], (owner[at][1],)) if at in owner else None)
            if row["vector"] != "":
                owner[at] = (int(row["vector_tile"].split(".")[0]), int(row["vector"]))
        if int(row["write_enable"]):
            out["write"] = (int(row["write_bank"]), int(row["write_address"]))
        table.append(out)
    return run(table, w, x, load_rows=k["load"], banks=k["accesses"], org=0, simulator=simulator, drains=drains)


def cases():
    """name -> (kind, table, what it shows)."""
    out = {}
    for kind, k in KINDS.items():
        R, P = k["rows"], k["tile"]
        few = (R + 2 - 1) // P                                              # the most blocks that do not cover the wait
        out[f"{kind}_read_too_early"] = (kind, build(kind, few), f"{few} blocks take turns: a sum is asked for {R + 2 - few * P} clocks before it is there")
        out[f"{kind}_one_more_block"] = (kind, build(kind, few + 1), f"{few + 1} blocks take turns: no stall")
        # The shortest wait that breaks no rule: the bus decides whether that is the 2 clocks the sum needs or a whole tile.
        need = R + 2 - few * P
        wait = next(w for w in range(need, 4 * P) if not check(build(kind, few, wait=w), kind))
        out[f"{kind}_stall"] = (kind, build(kind, few, wait=wait), f"{few} blocks, each later fold {wait} clocks late, the loader's steps unchanged")
        wait = next(w for w in range(need, 4 * P) if (t := build(kind, few, wait=w, deadline=True)) and not check(t, kind))
        out[f"{kind}_shortest_stall"] = (kind, build(kind, few, wait=wait, deadline=True), f"{few} blocks, each later fold {wait} clocks late, weight groups by their last possible clock")
    for kind in ("expert_64", "expert_128"):
        few, h = (KINDS[kind]["rows"] + 1) // 8 + 1, KINDS[kind]["load"]
        out[f"{kind}_groups_together"] = (kind, build(kind, few, group_gap=h), f"weight groups {h} clocks apart: eight tiles want the bus in the same clock")
        out[f"{kind}_groups_at_once"] = (kind, build(kind, few, group_gap=1), "weight groups 1 clock apart: weights overwritten before the tile before has used them")
    return out


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        table = csv.DictWriter(f, FIELDS, lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def main():
    if sys.argv[1:2] == ["replay"]:
        path = Path(sys.argv[2])
        kind = sys.argv[3] if len(sys.argv) > 3 else "_".join(path.stem.split("_")[:2])
        rows = list(csv.DictReader(open(path, newline="")))
        for clock, what in check(rows, kind)[:20]:
            print(f"clock {clock}: {what}")
        print(json.dumps(replay(rows, kind)))
        return
    made = cases()
    for name, (_, rows, _) in made.items():
        write(name, rows)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda x: replay(list(csv.DictReader(open(OUT / f"{x[0]}.csv", newline=""))), x[1][0]), made.items()))       # from the file, as a reader would
    out = {}
    for (name, (kind, rows, says)), r in zip(made.items(), results):
        broken = check(rows, kind)
        out[name] = {"what": says, "rules_broken": len(broken), "first_broken": f"clock {broken[0][0]}: {broken[0][1]}" if broken else None, **r}
        print(f"{name:28s} {r['clocks']:5d} clocks  wrong {r['wrong']:5d} of {r['checked']:5d}  rules broken {len(broken):4d}  {says}", flush=True)
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

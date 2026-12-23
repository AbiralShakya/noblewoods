"""The HBM4 table (vlsr/backends/ramulator_data/hbm4.json) from Ramulator 2.1's own HBM4 model.

    RAMULATOR_PYTHON=<ramulator2>/python python physical/ramulator/hbm4_sweep.py run CASE [CASE ...]    one line of JSON a case
    python physical/ramulator/hbm4_sweep.py cases                                                       every case of the table
    python physical/ramulator/hbm4_sweep.py table RUNS.jsonl                                            write the table
    python physical/ramulator/hbm4_sweep.py stack RATE DICE GIBIT CASE [CASE ...]                       the same at another pin rate (Mb/s), height and die

Ramulator 2.1, github.com/CMU-SAFARI/ramulator2, commit 7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da, with readwrite_trace_addr.patch from this folder: without it
the controller merges every write of a trace that gives bank addresses. The HBM4 model itself is not touched: python/ramulator/dram/hbm4.py has two bank groups of eight banks in each stack ID, tCCDS 2 clocks and tCCDL max(4 clocks, 2.5 ns), as JESD270-4A. Three things are set through its
own override arguments: 3 stack IDs for 12 dice, tCCDR (its preset guesses 4 clocks), and, for the timing sets below, row timings.

CASE is timing:tccdr:mapping:queue:pattern. One channel (two pseudochannels) at 8 Gb/s, which is also our chip file's rate. FR-FCFS with row hits first, open rows, all-bank
refresh. ``queue`` is the read buffer and the write buffer of the channel; 128 is what this repository's other Ramulator tables use.

Timing sets: ``ramulator``, the stock HBM4_8000Mbps preset, 12 dice of 32 Gb; ``engine``, this engine's row budgets in the same device; ``spire``, SPIRE-HBM's Table I in the stock
16-high device.

Mapping of consecutive 32-byte bursts in one pseudochannel (the engine spreads tensors over pseudochannels in 256-byte stripes before this):
``page`` fills a 1 KiB page, then goes to the other bank group, then the next stack ID: what the engine assumes. ``group`` alternates the two groups burst by burst; ``sid`` groups, then stack IDs; ``four`` moves on every 4 bursts.

Patterns, sizes in bytes within one pseudochannel: ``read``, ``write``: one endless stream. ``runs_<n>``: contiguous pieces of n bytes at random places. ``mix_<r>``: a read stream and a write
stream elsewhere, r percent of the bursts read. ``state_<n>``: n bytes read, then the same n written, then the next. ``step_<users>_<i>``: request group i of a real decode step, from hbm_requests.json.
"""
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE.parents[1] / "vlsr/backends/ramulator_data/hbm4.json"
CK, PSEUDOCHANNELS, BURST, STRIPE = 0.5, 128, 32, 256
COMMIT = "7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da"
ENGINE_ROWS = dict(nRCDRD=40, nRCDWR=40, nRAS=80, nRP=40, nRC=120, nRTP=20, nWR=60, nCL=40, nCWL=30, nFAW=80, nRRDS=10, nRRDL=20, nWTRS=10, nWTRL=20)
SPIRE_ROWS = dict(nRCDRD=32, nRCDWR=32, nRAS=58, nRP=32, nRC=90, nRTP=15, nWR=60, nCL=32, nCWL=28, nFAW=32, nRRDS=4, nRRDL=8, nWTRS=5, nWTRL=20)
RUNS = (32, 64, 128, 256, 512, 1024, 2048, 8192, 24576)
MIXES = (25, 50, 75, 90, 97, 99)


TRFC_NS = {24: {4: 360, 8: 410, 12: 450, 16: 490}, 32: {4: 400, 8: 450, 12: 490, 16: 530}}      # by Gibit a die and dice: hbm4.py, after JESD270-4A Table 108
IN_CLOCKS = {"rate", "tCK_ps", "nBL", "nCCDS", "nPPD"}


def other_device(tccdr, rate, dice, gibit):
    """The stock 8 Gb/s row timings, held in nanoseconds, at another pin rate, stack height or die size."""
    from ramulator.dram import HBM4
    stock = HBM4.timing_presets["HBM4_8000Mbps"]
    ck = round(4e6 / rate)                                                                          # ps; four transfers a clock
    rows = {name: value if name in IN_CLOCKS else math.ceil(value * stock["tCK_ps"] / ck - 1e-9) for name, value in stock.items()}
    rows.update(rate=rate, tCK_ps=ck, nCCDL=max(4, math.ceil(2500 / ck - 1e-9)), nCCDR=tccdr, nRFC=math.ceil(TRFC_NS[gibit][dice] * 1000 / ck - 1e-9),
                nREFI=HBM4._resolve_nREFI(ck), nRTW=HBM4._resolve_nRTW(rows, ck), nRREFD=HBM4._resolve_nRREFD(ck))      # else they stay at the preset's clock
    return HBM4(org_preset="HBM4_32Gb_8Hi", timing_preset="HBM4_8000Mbps", sid=dice // 4, stack_height=dice, die_density=gibit * 1024,
                channel_density=dice * gibit * 32, **rows)


def device(timing, tccdr):
    from ramulator.dram import HBM4
    rows = {"ramulator": {}, "engine": ENGINE_ROWS, "spire": SPIRE_ROWS}[timing]
    if rows:                                   # read to write: JESD270-4A Table 108 note 18, as hbm4.py computes it
        rows = {**rows, "nRTW": rows["nCL"] + 2 - rows["nCWL"] + math.ceil((5 * 500 + 10 * 2400) / 5000)}
    if timing == "spire":
        return HBM4(org_preset="HBM4_32Gb_16Hi", timing_preset="HBM4_8000Mbps", nCCDR=tccdr, **rows)
    return HBM4(org_preset="HBM4_32Gb_8Hi", timing_preset="HBM4_8000Mbps", sid=3, stack_height=12, channel_density=12288, nCCDR=tccdr, **rows)


def place(burst, sids, mapping, groups=2, banks=8, page=32):
    """Stack ID, bank group, bank, row, column of a pseudochannel's burst number."""
    if mapping == "four":
        piece, low = divmod(burst, 4)
        ways = groups * sids
        block, inside = divmod(piece, ways * page // 4)
        way, column = inside % ways, inside // ways * 4 + low
        index = block * ways + way
    else:
        ways = {"page": 1, "group": groups, "sid": groups * sids}[mapping]
        block, inside = divmod(burst, page * ways)
        way, column = inside % ways, inside // ways
        index = block * ways + way
    group, rest = index % groups, index // groups
    sid, rest = rest % sids, rest // sids
    return sid, group, rest % banks, (rest // banks) % (1 << 14), column


def interleave(parts, count):
    """(is write, burst) from several streams side by side, each at its own share of the requests."""
    total = sum(n for n, _, _ in parts)
    done, out = [0] * len(parts), []
    for k in range(1, count + 1):
        i = max(range(len(parts)), key=lambda j: parts[j][0] * k / total - done[j])
        out.append((parts[i][1], parts[i][2](done[i])))
        done[i] += 1
    return out


def requests(pattern, seed, count):
    """The bursts one pseudochannel serves, in order: (is write, burst number)."""
    rng, space = random.Random(seed), 1 << 22

    def stream():
        start = rng.randrange(space // 32) * 32
        return lambda k: (start + k) % space

    def pieces(n):
        starts = {}
        return lambda k: starts.setdefault(k // n, rng.randrange(space // n) * n) + k % n
    kind, *rest = pattern.split("_")
    if kind in ("read", "write"):
        return interleave([(1, kind == "write", stream())], count)
    if kind == "runs":
        return interleave([(1, False, pieces(int(rest[0]) // BURST))], count)
    if kind == "mix":
        return interleave([(int(rest[0]), False, stream()), (100 - int(rest[0]), True, stream())], count)
    if kind == "state":
        n, at = int(rest[0]) // BURST, stream()
        return [((k // n) % 2 == 1, at(k // (2 * n) * n + k % n)) for k in range(count)]
    group = json.loads((HERE / "hbm_requests.json").read_text())["groups"][rest[0]][int(rest[1])]
    if group["pattern"] == "random":
        row = group["row_bytes"]
        run = row / PSEUDOCHANNELS if row >= STRIPE * PSEUDOCHANNELS else min(row, STRIPE)
        return interleave([(1, False, pieces(max(1, int(run) // BURST)))], count)
    return interleave([(size, write, stream()) for part in group["allocations"] for size, write in zip(part, (False, True)) if size], count)


def run(case, count=60000, stack=None, seed=1000):
    """One case; ``stack`` is (Mb/s a pin, dice, Gibit a die) where it is not the table's own device."""
    sys.path.insert(0, os.environ["RAMULATOR_PYTHON"])
    import ramulator
    timing, tccdr, mapping, queue, pattern = case.split(":")
    dram = other_device(int(tccdr), *stack) if stack else device(timing, int(tccdr))
    org, resolved = dram.resolve()
    lines = []
    for pair in zip(*(requests(pattern, seed + pc, count // 2) for pc in range(2))):
        lines += [("W " if write else "R ") + ",".join(map(str, (0, pc, *place(b, org["sid"], mapping)))) for pc, (write, b) in enumerate(pair)]
    with tempfile.NamedTemporaryFile("w", suffix=".trace", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    controller = ramulator.controller.HBM34(
        dram=dram, scheduler=ramulator.scheduler.FRFCFSRowHit(), refresh_manager=ramulator.refresh_manager.AllBank(), row_policy=ramulator.row_policy.Open(),
        addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper(), read_buffer_size=int(queue), write_buffer_size=int(queue))
    memory = ramulator.memory_system.GenericDRAM(clock_ratio=1, controllers=[controller], channel_mapper=ramulator.channel_mapper.CacheLineInterleave())
    sim = ramulator.Simulation(ramulator.frontend.ReadWriteTrace(clock_ratio=4, path=f.name), memory)
    sim.run()
    os.unlink(f.name)
    s = sim.stats["memory_system"]["controller"]
    s = s[0] if isinstance(s, list) else s
    served = s["num_read_reqs_served"] + s["num_write_reqs_served"]
    return {"timing": timing, "tccdr": int(tccdr), "mapping": mapping, "queue": int(queue), "pattern": pattern,
            "share": round(served * BURST / (s["cycles"] * CK / 2) / 64, 4),           # the controller ticks on both clock edges; CK cancels at other rates
            "activates_per_burst": round((s["row_conflicts"] + s["row_misses"]) / served, 4),
            "clocks": {k: resolved[k] for k in ("nCCDS", "nCCDL", "nCCDR", "nRCDRD", "nRP", "nRAS", "nFAW", "nRFC", "nREFI")}}


def run_stack(case, stack, starts=5):
    """A mix's read and write streams share a bank from about one starting place in eight, and lose up to a quarter there: its middle run of five."""
    runs = [run(case, stack=stack, seed=1000 + 977 * k) for k in range(starts if ":mix_" in case and stack != (8000, 12, 32) else 1)]
    return sorted(runs, key=lambda r: r["share"])[len(runs) // 2]


def cases():
    shapes = ["read", "write", *(f"runs_{n}" for n in RUNS), *(f"mix_{m}" for m in MIXES), "state_16384", "state_1024"]
    out = [f"{t}:{g}:page:128:{p}" for g in (3, 2) for t in ("ramulator", "engine") for p in shapes]
    few = ("read", "runs_24576", "runs_256", "mix_50")
    out += [f"ramulator:{g}:{m}:128:{p}" for g in (3, 2) for m in ("group", "sid", "four") for p in few]
    out += [f"ramulator:{g}:page:{q}:{p}" for g in (3, 2) for q in (32, 64, 256) for p in few]
    out += [f"spire:3:page:{q}:{p}" for q in (128, 64, 256) for p in ("runs_256", "runs_4096", "runs_65536", "read")]
    groups = json.loads((HERE / "hbm_requests.json").read_text())["groups"]
    return out + [f"ramulator:{g}:page:128:step_{users}_{i}" for g in (3, 2) for users in groups for i in range(len(groups[users]))]


def write_table(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.startswith("{")]
    order = {case: i for i, case in enumerate(cases())}
    rows.sort(key=lambda r: order[f"{r['timing']}:{r['tccdr']}:{r['mapping']}:{r['queue']}:{r['pattern']}"])
    clocks = {f"{r['timing']}:{r['tccdr']}": r.pop("clocks") for r in rows}
    missing = set(order) - {f"{r['timing']}:{r['tccdr']}:{r['mapping']}:{r['queue']}:{r['pattern']}" for r in rows}
    assert not missing, sorted(missing)
    head = {"standard": "hbm4", "tool": f"Ramulator 2.1, CMU-SAFARI/ramulator2 commit {COMMIT}, with physical/ramulator/readwrite_trace_addr.patch", "script": "physical/ramulator/hbm4_sweep.py",
            "device": "one channel of a 12-high stack of 32 Gb dice, 8 Gb/s, 2 pseudochannels, 3 stack IDs of 2 bank groups of 8 banks (spire: 16 high, 4 stack IDs)",
            "share": "bytes moved over what the pins could move in the same time, refresh included", "clocks": clocks}
    TABLE.write_text(json.dumps(head, indent=1)[:-2] + ',\n "rows": [\n' + ",\n".join("  " + json.dumps(r) for r in rows) + "\n ]\n}\n")
    print(len(rows), "rows")


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        print("\n".join(cases()))
    elif sys.argv[1] == "table":
        write_table(sys.argv[2])
    elif sys.argv[1] == "stack":
        for case in sys.argv[5:]:
            print(json.dumps(run_stack(case, tuple(map(int, sys.argv[2:5])))), flush=True)
    else:
        for case in sys.argv[2:]:
            print(json.dumps(run(case)), flush=True)

"""Attention's value product on one array in RTL: what the wait for a sum costs, and what keeping several sums buys.

usage: python repro/architecture_review/attention_rtl.py        about a minute after the builds; needs verilator 5 and g++

Qwen3-8B, one head of 4 queries over 4,096 keys on a BF16 mesh of 32 columns. Steady clocks a wave: (4 waves - 2 waves) / 2."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from array_rtl import CACHE, CLOCK_S
from points import HERE, REAL, load

SHAPES = {64: (64, 32, 8, 2), 128: (128, 32, 16, 2)}         # rows, BF16 columns, rows loaded a clock, sum accesses a column a clock
WAVES = {64: 16, 128: 32}                                  # 16 users x 8 heads over 8 or 4 arrays
PLACE = 4 * 32 * 4                                         # bytes of one block's sums: 4 queries, 32 columns, 32 bits


def build(job):
    rows, hop = job
    out = CACHE / f"attention_{rows}_{hop}"
    source = max((HERE / "rtl" / f).stat().st_mtime for f in ("array_top.sv", "harness_attention.cpp"))
    if not (out / "sim").exists() or (out / "sim").stat().st_mtime < source:
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["sh", str(HERE / "rtl/build.sh"), *map(str, (*SHAPES[rows], 64, 1024, out, hop, "harness_attention.cpp"))], check=True)


def run(job):
    rows, hop, waves, sums, heads, scores, *ignore = job
    r = subprocess.run([str(CACHE / f"attention_{rows}_{hop}" / "sim"), *map(str, (waves, sums, heads, scores, *ignore))], check=True, capture_output=True, text=True)
    return job, json.loads(r.stdout)


def main():
    cases = [(3, s, h) for h, many in ((1, (1, 2, 3, 4, 5, 6, 7, 8, 13)), (2, (1, 2)), (4, (1, 2)), (8, (1,))) for s in many] + [(1, s, 1) for s in (1, 2, 3, 5)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(build, [(r, h) for r in SHAPES for h in (3, 1)]))
        n = lambda heads: (2 * max(1, heads), 4 * max(1, heads))
        jobs = [(r, hop, w, s, h, 1) for r in SHAPES for hop, s, h in cases for w in n(h)]
        got = dict(pool.map(run, jobs))
        broken = dict(pool.map(run, [(r, 3, 2, 1, 1, 1, "ignore") for r in SHAPES]))
    assert all(x["wrong"] == 0 and x["checked"] == x["expected"] and not x["bus_clash"] and not x["port_clash"] for x in got.values())
    print(f"{sum(x['checked'] for x in got.values()):,} sums checked in {len(got)} runs, 0 wrong. Distance ignored: " +
          "; ".join(f"{r} rows, {x['wrong']:,} of {x['checked']:,} wrong, all {x['wrong_values']:,} values" for (r, *_), x in broken.items()))
    wave = {}
    for r in SHAPES:
        for hop, s, h in cases:
            a, b = (got[r, hop, w, s, h, 1] for w in n(h))
            wave[r, hop, s, h] = {"clocks": (b["clocks"] - b["readout_clocks"] - a["clocks"] + a["readout_clocks"]) / (n(h)[1] - n(h)[0]), "distance": b["distance"], "places": b["places"],
                                  "running_sums": b["running_sums"], "readout_clocks": b["readout_clocks"], "value_bytes": s * h * 4 * PLACE}
    least = {r: 4096 * 64 // r for r in SHAPES}
    for hop, name in ((1, "one clock a row (INT8), the count by hand"), (3, "three clocks a row (BF16)")):
        print(f"\n{name}\n{'sums a block':>13}{'heads':>7}" + "".join(f"{f'{r} rows, clocks a wave':>26}{'over least':>12}{'sum places':>12}" for r in SHAPES))
        for hp, s, h in cases:
            if hp == hop:
                print(f"{s:>13}{h:>7}" + "".join(f"{wave[r, hop, s, h]['clocks']:>26,.0f}{wave[r, hop, s, h]['clocks'] / least[r] - 1:>+12.1%}{wave[r, hop, s, h]['places']:>12}" for r in SHAPES))
    # one line for all of it: chains of folds that wait for each other, then the last round
    rule = lambda r, hop, s: max(least[r], (-(-(4096 // r) // s) - 1) * (-(-(hop * r + 2) // 8) * 8) + ((4096 // r - 1) % s + 1) * 32)
    off = max(abs(wave[r, hop, s, 1]["clocks"] / rule(r, hop, s) - 1) for r in SHAPES for hop, s, h in cases if h == 1)
    print(f"\nthe rule max(no waiting, (ceil(F / S) - 1) D + last round) is within {off:.1%} of every one-head run")
    print("\nQwen3-8B, 16 users, if attention takes the RTL's clocks (overlapped folds, fused stages in series), tok/s")
    speed = {}
    for s, h in ((1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1)):
        row = []
        for r, name in ((64, REAL + "+att"), (128, REAL + "+128+att")):
            d = load(f"{name}:qwen3_8b:16")
            more = sum(max(0.0, WAVES[r] * wave[r, 3, s, h]["clocks"] * CLOCK_S - o["time_s"]) for o in d["ops"] if o["name"].endswith(".attention"))
            row.append(16 / (d["step_time_s"] + more))
        speed[f"{s} sums, {h} heads"] = row
        print(f"  {s} sums a block: 64x64 {row[0]:6.1f}, 128x64 {row[1]:6.1f}")
    (HERE / "attention_rtl.json").write_text(json.dumps({"waves": {"|".join(map(str, k)): v for k, v in wave.items()}, "tokens_per_s": speed}, indent=1) + "\n")


if __name__ == "__main__":
    main()

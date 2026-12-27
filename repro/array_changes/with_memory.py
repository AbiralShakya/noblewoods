"""The same test with the memory in it: repro/architecture_review/rtl/array_top.sv has its own sequencer, loader, stripe buffer and HBM model with refresh, so its clocks come from no table.

usage: python repro/array_changes/with_memory.py predict      writes with_memory_predictions.json (needs no RTL)
       python repro/array_changes/with_memory.py              builds and runs 14 INT8 cases, about two minutes on 4 cores; needs verilator 5 and g++"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from cases import C, name, shape, tiles  # noqa: E402

CLOCK_S, BUS = 3.13800e-9 * 1.92, 1.127e12                     # as in repro/architecture_review/array_rtl.py
STARTS = [C(64, 8, 1, m) for m in (1, 4, 16)]
CASES = STARTS + [C(64, 16, 1, 1), C(64, 16, 1, 1, experts=1), C(64, 4, 1, 1), C(32, 8, 1, 1), C(32, 16, 2, 1), C(128, 8, 1, 1), C(64, 16, 2, 4), C(32, 8, 1, 4), C(128, 16, 1, 4), C(32, 8, 2, 16), C(64, 4, 2, 16)]
RTL = HERE.parent / "architecture_review/rtl"
CACHE = Path(os.environ.get("VLSR_RTL_BUILD", Path(tempfile.gettempdir()) / "vlsr_array_changes"))


def predict(c):
    import predict as first
    from vlsr.hbm_accuracy import refresh_wait_s
    _, arrays, products, blocks, folds = shape(c)
    n = tiles(c)
    bus = BUS * CLOCK_S / arrays                               # bytes a clock for one array
    a = max(c.tokens, c.rows / c.load, c.rows * 64 / bus)
    b = max(a, 8 * 64 * c.tokens * arrays / (2048 * c.ports))
    mixed = products if c.tokens == 16 else min(products, c.experts)
    waits = products // mixed * folds * max(mixed * blocks * b, c.rows + 2)
    _, hw = first.hardware(c.rows, c.load, c.ports, hbm_refresh_gap="counted")
    level = next(m for m in hw.memory if m.name == "hbm")
    size = n * c.rows * 64
    clocks = max(first.engine(c, mixed), size / bus)
    clocks += refresh_wait_s(level.dram_timing["refresh_gap"], size * arrays, clocks * CLOCK_S, size * arrays / level.bandwidth_bytes_per_s) / CLOCK_S
    return {"case": name(c), "tokens": c.tokens, "a": n * a, "b": n * b, "b_and_wait": waits, "c": clocks}


def build(key):
    rows, load, accesses, ring = key
    out = CACHE / "_".join(map(str, key))
    if not (out / "sim").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        # build.sh of that folder unrolls loops of up to 9 steps; 16 groups a tile (4 rows a clock into 64, 8 into 128) need 17
        text = (RTL / "build.sh").read_text().replace("--unroll-count 9", "--unroll-count 17").replace('here=$(cd "$(dirname "$0")" && pwd)', f'here="{RTL}"')
        subprocess.run(["sh", "-c", text, "build", str(rows), "64", str(load), str(accesses), str(ring), "1024", str(out)], check=True)
    return out / "sim"


def kind(c):
    return c.rows, c.load, 2 if c.ports * c.rows >= 128 else 1, 262144 // shape(c)[1] // (c.load * 64)          # 256 KiB of stripe buffer on the chip


def play(c):
    _, arrays, products, blocks, _ = shape(c)
    accesses = kind(c)[2]
    step = max(1, 2 * 64 // (c.ports * c.rows))
    spacing = max(c.tokens * step, c.rows // c.load)
    mixed = blocks * (products if c.tokens == 16 else c.experts)
    turn = min(mixed, -(-(c.rows + 2) // spacing))
    out = subprocess.run([str(build(kind(c))), *map(str, (c.tokens, 2048, blocks, products, spacing, step, turn, BUS * CLOCK_S / arrays, 17, 1, accesses, 1))], check=True, capture_output=True, text=True).stdout
    return name(c), json.loads(out)


def main():
    frozen = HERE / "with_memory_predictions.json"
    if sys.argv[1:] == ["predict"]:
        with ProcessPoolExecutor(4) as pool:
            out = list(pool.map(predict, CASES))
        frozen.write_text(json.dumps(out, indent=1) + "\n")
        for p in out:
            print(f"{p['case']:58s}" + "".join(f"  {k} {p[k]:8,.0f}" for k in ("a", "b", "b_and_wait", "c")))
        return
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(build, dict.fromkeys(map(kind, CASES))))
        rtl = dict(pool.map(play, CASES))
    (HERE / "with_memory_rtl.json").write_text(json.dumps(rtl, indent=1) + "\n")
    from run import factor, way
    out = json.loads(frozen.read_text())
    start = {p["tokens"]: p for p in out if p["case"] in map(name, STARTS)}
    print("| Case | RTL | (a) | (b) | (b) and wait | (c) | stalls | wrong sums |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for p in out:
        r = rtl[p["case"]]
        print(f"| {p['case']} | {r['clocks']:,} | " + " | ".join(f"{p[k]:,.0f}" for k in ("a", "b", "b_and_wait", "c")) + f" | {r['stalls']:,} | {r['wrong']} of {r['checked']:,} |")
    changes = [p for p in out if p not in start.values()]
    score = {}
    for k in ("a", "b", "b_and_wait", "c"):
        e = [factor(p[k], rtl[p["case"]]["clocks"]) for p in changes]
        right = sum(way(p[k] / (s := start[p["tokens"]])[k]) == way(rtl[p["case"]]["clocks"] / rtl[s["case"]]["clocks"]) for p in changes)
        score[k] = {"median": round(statistics.median(e), 4), "worst": round(max(e), 4), "direction_right": right, "cases": len(changes)}
        print(f"{k:12s} median {statistics.median(e):.3f} worst {max(e):.3f} at {changes[e.index(max(e))]['case']}; direction {right} of {len(changes)}")
    (HERE / "with_memory_score.json").write_text(json.dumps(score, indent=1) + "\n")
    assert all(r["wrong"] == 0 and r["checked"] == r["expected"] and not r["bus_clash"] and not r["port_clash"] for r in rtl.values())


if __name__ == "__main__":
    main()

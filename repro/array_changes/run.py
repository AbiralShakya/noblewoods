"""Plays every case in RTL, checks every sum, and scores the frozen predictions. docs/results/array_changes_blind.md

usage: python repro/array_changes/run.py            both sets and the controls, then the scores. About ten minutes on 4 cores with the builds; needs verilator 5 and g++. Finished cases are kept in rtl.json:
                                                    delete it to run all again
       python repro/array_changes/run.py score      the score alone, from rtl.json and predictions.json
       python repro/array_changes/run.py icarus     six cases again in Icarus Verilog 12"""
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tile_schedule")]
import replay  # noqa: E402
import schedule  # noqa: E402
import with_memory  # noqa: E402
from cases import BASES, CHANGES, C, base, name, spreadsheet  # noqa: E402

SAME = 0.03                                         # a change of less than this is "no change"
ROOT = replay.CACHE
MODELS = {"a": "(a) roofline", "b": "(b) with sum ports", "b_and_wait": "(b) and the wait", "c": "(c) engine", "c_as_shipped": "(c) as shipped"}
FEW = [C(64, 16, 1, 1, experts=1), C(32, 16, 2, 1, experts=1), C(32, 8, 1, 2), C(64, 16, 1, 1, "bf16", 1), C(32, 16, 2, 2, "bf16", 1), C(64, 16, 1, 4)]


def play(job):
    c, careless, simulator = job
    replay.CACHE = ROOT / f"{simulator}_{c.fmt}_{c.rows}_{c.load}_{min(2, c.ports * c.rows // 32)}"         # one lock for each kind of array, so builds of different ones run side by side
    return name(c) + (" careless" if careless else "") + (" icarus" if simulator == "icarus" else ""), schedule.play(c, simulator, careless)


def factor(a, b):
    return max(a / b, b / a)


def way(ratio):
    return 0 if abs(ratio - 1) < SAME else 1 if ratio > 1 else -1


def score():
    rtl = json.loads((HERE / "rtl.json").read_text())
    frozen = {p["case"]: p for p in json.loads((HERE / "predictions.json").read_text())}
    new = [name(c) for c in CHANGES if name(c) in rtl]
    everything = [name(c) for c in BASES + CHANGES if name(c) in rtl]
    pairs = [(x, y) for i, x in enumerate(everything) for y in everything[:i]
             if (frozen[x]["tokens"], frozen[x]["fmt"]) == (frozen[y]["tokens"], frozen[y]["fmt"])]
    out = {"cases": len(new), "pairs": len(pairs)}
    for m, label in MODELS.items():
        errors = [factor(frozen[n][m], rtl[n]["clocks"]) for n in new]
        effect = [factor(frozen[n][m] / frozen[frozen[n]["base"]][m], rtl[n]["clocks"] / rtl[frozen[n]["base"]]["clocks"]) for n in new]
        right = sum(way(frozen[n][m] / frozen[frozen[n]["base"]][m]) == way(rtl[n]["clocks"] / rtl[frozen[n]["base"]]["clocks"]) for n in new)
        ordered = sum(way(frozen[x][m] / frozen[y][m]) == way(rtl[x]["clocks"] / rtl[y]["clocks"]) for x, y in pairs)
        opposite = sum(way(frozen[x][m] / frozen[y][m]) * way(rtl[x]["clocks"] / rtl[y]["clocks"]) < 0 for x, y in pairs)
        out[m] = {"median": round(statistics.median(errors), 4), "worst": round(max(errors), 4), "worst_case": new[errors.index(max(errors))], "median_effect": round(statistics.median(effect), 4),
                  "worst_effect": round(max(effect), 4), "direction_right": right, "pairs_right": ordered, "pairs_opposite": opposite}
        print(f"{label:22s} median {out[m]['median']:.3f} worst {out[m]['worst']:.2f}  effect median {out[m]['median_effect']:.3f} worst {out[m]['worst_effect']:.2f}  direction {right} of {len(new)}  "
              f"pairs {ordered} of {len(pairs)}, opposite {opposite}   worst at {out[m]['worst_case']}")
    (HERE / "score.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n| Case | RTL clocks | (a) | (b) | (b) and wait | (c) | Against its start: RTL | (a) | (b) | (c) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in everything:
        p, b = frozen[n], frozen[n]["base"]
        effects = " | ".join("start" if n == b else f"{y / x:.2f}" for x, y in ((rtl[n]["clocks"], rtl[b]["clocks"]), *((p[m], frozen[b][m]) for m in "abc")))
        print(f"| {n} | {rtl[n]['clocks']:,} | {p['a']:,.0f} | {p['b']:,.0f} | {p['b_and_wait']:,.0f} | {p['c']:,.0f} | {effects} |")


def main():
    path = HERE / "rtl.json"
    if sys.argv[1:] != ["score"]:
        found = json.loads(path.read_text()) if path.exists() else {}
        jobs = [(c, False, "icarus") for c in FEW] if sys.argv[1:] == ["icarus"] else \
            [(c, False, "verilator") for c in sorted(BASES + CHANGES, key=spreadsheet)] + [(c, True, "verilator") for c in CHANGES if c.experts == 1]
        jobs = [j for j in jobs if name(j[0]) + (" careless" if j[1] else "") + (" icarus" if j[2] == "icarus" else "") not in found]
        with ProcessPoolExecutor(4) as pool:
            for f in as_completed([pool.submit(play, j) for j in jobs]):
                n, r = f.result()
                found[n] = r
                print(f"{n:72s} {r['clocks']:7,} clocks, waits {r['waits']:6,}, conflicts {r['conflicts']}, wrong {r['wrong']} of {r['checked']}", flush=True)
                path.write_text(json.dumps(dict(sorted(found.items())), indent=1) + "\n")
        for n, r in found.items():
            assert r["checked"] == r["expected"] and (r["wrong"] > 0 if "careless" in n else r["wrong"] == r["conflicts"] == 0), n
    score()
    if not sys.argv[1:]:
        with_memory.main()


if __name__ == "__main__":
    main()

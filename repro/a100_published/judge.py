"""Score the blind tests: python repro/a100_published/judge.py [after | second]      a second

Reads predictions.json (frozen before answers.json was opened) or, with ``after``, prices the same rules from steps_after.json, which is not blind.
``second`` scores the second test, repro/a100_published_2."""
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECOND = HERE.parent / "a100_published_2"


def load(after=False, folder=HERE):
    """[(id, kind, published ratio, VLSR's, the plain roofline's)], ratios of time after over before."""
    kinds = {c["id"]: c["kind"] for c in json.loads((folder / "setups.json").read_text())["changes"]}
    known = json.loads((folder / "answers.json").read_text())
    known = {a["id"]: a.get("ratio", a.get("ratio_after_over_before_as_time")) for a in known.get("answers") or known["changes"]}
    said = json.loads((folder / "predictions.json").read_text())
    ours = ratios(json.loads((HERE / "steps_after.json").read_text())) if after else said["vlsr"]
    return [(i, kinds[i], known[i], ours.get(i), said["roofline"].get(i)) for i in sorted(known)]


def ratios(t):
    """The rules of RULES.md, 2 to 5 and D, on step times in seconds."""
    call = lambda c, steps: steps * t[c] + t[c + "p"]
    train = lambda c, micro, passes, update: micro * (passes * t[c + "fwd"] + t[c + "bwd"]) + t[update] / 8
    return {"c01": call("c01a", 100) / call("c01b", 100) / 128, "c03": t["c03a"] / t["c03b"], "c04": call("c04a", 2048) / (2048 * t["c04b"]),
            "c05": train("c05a", 2, 2, "c05o") / train("c05b", 2, 2, "c05o"), "c06": t["c06a"] / t["c06b"], "c07": train("c07a", 8, 2, "c07o") / train("c07b", 8, 2, "c07o"),
            "c08": train("c08a", 6, 1, "c08ao") / train("c08b", 4, 1, "c08bo") / 1.5, "c09": t["c09a"] / t["c09b"], "c10": t["c10a"] / t["c03a"], "c11": t["c11a"] / t["c11b"],
            "c15": t["c15a"] / t["c15b"], "c16": t["c16a"] / t["c16b"], "c19": t["c19a"] / t["c19b"], "c20": call("c20a", 2048) / call("c20b", 2048), "c22": t["c22a"] / t["c22b"],
            "c26": t["c26a"] / t["c19b"], "c27": call("c27a", 100) / call("c27b", 100), "c28": t["c28a"] / t["c28b"]}


def score(rows, column):
    """Median and worst factor, how many within 1.25, and how many of the changes over 5% go the right way."""
    pairs = [(r[2], r[column]) for r in rows if r[3] is not None]
    off = [abs(math.log(x / real)) for real, x in pairs]
    way = [(x - 1) * (real - 1) > 0 for real, x in pairs if abs(math.log(real)) > math.log(1.05)]
    return math.exp(statistics.median(off)), math.exp(max(off)), sum(o <= math.log(1.25) for o in off), sum(way), len(way)


if __name__ == "__main__":
    rows = load("after" in sys.argv[1:], SECOND if "second" in sys.argv[1:] else HERE)
    print("| | Change | Published | VLSR | Off | Plain roofline | Off |\n|---|---|---:|---:|---:|---:|---:|")
    show = lambda x, real: " | |" if x is None else f" {x:.3g} | x {math.exp(abs(math.log(x / real))):.2f} |"
    for i, kind, real, ours, plain in rows:
        print(f"| {i} | {kind} | {real:.3g} |{show(ours, real)}{show(plain if ours is not None else None, real)}")
    for who, column in (("VLSR", 3), ("Plain roofline", 4)):
        print("\n{}: median x {:.2f}, worst x {:.2f}, within 1.25 on {}, right way on {} of {}.".format(who, *score(rows, column)))

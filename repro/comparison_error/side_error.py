"""How large is the error of its own that each side of a comparison needs?   python repro/comparison_error/side_error.py [--points]      about 15 s

Sizes it on one held-out set of published changes, tests it on the other, then the other way round; then on both, leaving out one source at a time.
The setups, their prices and the measurements are those of repro/range_coverage. Runs no engine."""
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vlsr import compare as c  # noqa: E402

_spec = importlib.util.spec_from_file_location("range_coverage_score", ROOT / "repro/range_coverage/score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)
interval = score.interval
STEP = 0.01


def logs(over, under):
    """A change of setup in every draw, in logs about the predicted ratio, without an error of its own for each side; and whether two machines are built differently."""
    d, builds = score.Draws(), defaultdict(set)
    for _, s in over + under:
        for k, v in score.STEPS[s]["kinds"].items():
            builds[k].add(v[1])
    own = {k for k, v in builds.items() if len(v) > 1}
    total = lambda side: sum(w * d.time(score.STEPS[s], own) for w, s in side)
    plain = lambda side: sum(w * score.STEPS[s]["step_s"] for w, s in side)
    return np.log(total(over) / total(under)) - math.log(plain(over) / plain(under)), bool(own)


def points():
    """(set, source, point, log of measured over predicted, draws of the shared errors, two machines?) for the 35 published changes that have an answer."""
    judge = score.load("repro/a100_published/judge.py")
    for group, folder in ((1, judge.HERE), (2, judge.SECOND)):
        found = json.loads((folder / "answers.json").read_text())
        sources = {x["id"]: x.get("full_title") or x.get("source_full_title") for x in found.get("answers") or found["changes"]}
        for name, _, real, ours, _ in judge.load(folder=folder):
            if ours is not None and all("refused" not in score.STEPS.get(s, {"refused": 1}) for side in score.SUMS[name] for _, s in side):
                yield group, sources[name], name, math.log(real / ours), *logs(*score.SUMS[name])


# The two sides' own errors together, for x e a side: exact quantiles of a normal law in random order. Plain draws move a size by up to 0.05.
GAP = math.sqrt(2) * np.random.default_rng(c.SEED).permutation([NormalDist().inv_cdf((i + 0.5) / score.DRAWS) for i in range(score.DRAWS)])


def held(row, g):
    """Is the measurement inside the 90% range when each side has an error of x g of its own? Two machines never get less than the machine's error."""
    size = max(g, c._row("time", "machine", {})["factor"]) if row[5] else g
    low, high = np.quantile(row[4] + GAP * math.log(size), (0.05, 0.95))
    return low - 1e-12 <= row[3] <= high + 1e-12


def size(rows, share=0.9):
    """The smallest error, in steps of 0.01, that holds this share of the points."""
    g = 1.0
    while sum(held(r, g) for r in rows) < share * len(rows) - 1e-9:
        g = round(g + STEP, 2)
    return g


def said(k, n):
    low, high = interval(k, n)
    return f"{k} of {n} ({k / n:.0%}, {low:.0%} to {high:.0%})"


def main():
    rows = list(points())
    one, two = ([r for r in rows if r[0] == s] for s in (1, 2))
    a, b, both = size(one), size(two), size(rows)
    count = lambda some, g: said(sum(held(r, g) for r in some), len(some))
    print(f"Network row: x{c._row('time', 'network', {})['factor']}\n")
    print("| Error a side | Sized on | Set 1 inside | Set 2 inside | Both inside |\n|---|---|---:|---:|---:|")
    for g, name in ((1.0, "none"), (1.04, "our own changes"), (1.10, "shown for our chips"), (1.22, "eight accelerators"), (b, "**set 2**"), (both, "**both sets**"), (a, "**set 1**")):
        print(f"| x{g:.2f} | {name} | {count(one, g)} | {count(two, g)} | {count(rows, g)} |")
    inside, sizes = 0, []
    for source in dict.fromkeys(r[1] for r in rows):
        g = size([r for r in rows if r[1] != source])
        sizes.append(g)
        inside += sum(held(r, g) for r in rows if r[1] == source)
    print(f"\nOne source left out at a time, {len(sizes)} sources: sizes x{min(sizes):.2f} to x{max(sizes):.2f}, points of the source left out inside: {said(inside, len(rows))}.")
    if "--points" in sys.argv:
        for r in rows:
            low, high = np.quantile(r[4] + GAP * math.log(both), (0.05, 0.95))
            print(f"set {r[0]}  {r[2]}  measured/predicted {math.exp(r[3]):6.3f}   range {math.exp(low):5.2f} to {math.exp(high):5.2f}  {'in' if held(r, both) else 'OUT'}")


if __name__ == "__main__":
    main()

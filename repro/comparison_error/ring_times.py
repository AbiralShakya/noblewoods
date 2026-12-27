"""Does the network's error hold published ring times it was not sized from?   python repro/comparison_error/ring_times.py      1 s
Our time is vlsr.rack.flat with the default latency (four A100s of ours, carried over). The times are in data/rack/ring_published.json."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlsr import rack  # noqa: E402

FACTORS = (1.5, 2.4)


def points():
    """(set, GPUs, bytes, measured over ours)"""
    level = rack.scaleup_level("dgx_h100_nvswitch", 8)                 # the messages on the A100 are so small that the rate of its links does not show
    for s in json.loads((ROOT / "data/rack/ring_published.json").read_text())["sets"]:
        for gpus, times in s["us"].items():
            for size, us in zip(s["bytes"], times):
                yield s["name"], int(gpus), size, us * 1e-6 / rack.flat("all_reduce", size, int(gpus), level)["seconds"]


def inside(rows, factor, z=1.645):
    return sum(abs(math.log(r[3])) <= z * math.log(factor) for r in rows)


if __name__ == "__main__":
    from side_error import interval
    rows = list(points())
    print("| Published ring times | Points | Measured over ours | Inside x1.5 to the 1.645 (90%) | Inside x2.4 to the 1.645 (90%) | Inside x2.4 (one standard error) | Root mean square error |\n|---|---:|---:|---:|---:|---:|---:|")
    for name in [*dict.fromkeys(r[0] for r in rows), "all"]:
        some = [r for r in rows if name in ("all", r[0])]
        ratio = [r[3] for r in some]
        print(f"| {name} | {len(some)} | {min(ratio):.2f} to {max(ratio):.2f} | {inside(some, 1.5)} | {inside(some, 2.4)} | {inside(some, 2.4, 1)} | x{math.exp(math.sqrt(sum(math.log(x)**2 for x in ratio) / len(ratio))):.2f} |")
    low, high = interval(inside(rows, 2.4), len(rows))
    print(f"\n90% interval of the last share inside the 90% range: {low:.0%} to {high:.0%}. By GPUs, measured over ours: " + ", ".join(
        f"{g}: {min(x):.2f} to {max(x):.2f}" for g in sorted({r[1] for r in rows}) for x in [[r[3] for r in rows if r[1] == g]]))

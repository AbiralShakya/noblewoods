"""CXL memory under load: vlsr.memory_tiers.loaded_latency against four measured devices. Prints the table of docs/results/memory_tiers.md."""
import json
import statistics
from pathlib import Path

from vlsr.memory_tiers import loaded_latency


def rows():
    data = json.loads((Path(__file__).resolve().parents[1] / "data" / "validation" / "cxl_loaded_latency.json").read_text())
    for name, d in data["devices"].items():
        tier = {"latency_s": d["latency_ns"] * 1e-9, "read_bytes_per_s": d["peak_gb_s"] * 1e9, "channels": d["channels"], "granule_bytes": 64, "refresh": d["refresh"]}
        for rate, measured in d["points"]:
            used = rate / d["peak_gb_s"]
            predicted = loaded_latency(tier, used)["mean_s"] * 1e9
            yield {"device": name, "used": used, "measured_ns": measured, "predicted_ns": predicted, "error": predicted / measured - 1, "scored": "note" not in d}


if __name__ == "__main__":
    found = list(rows())
    print("| Device | Share of its peak | Measured, ns | Predicted, ns | Error |\n|---|---:|---:|---:|---:|")
    for r in found:
        if r["used"] > 0.45:
            print(f"| {r['device']}{'' if r['scored'] else ', not scored'} | {r['used']:.0%} | {r['measured_ns']:.0f} | {r['predicted_ns']:.0f} | {r['error']:+.0%} |")
    scored = [r for r in found if r["scored"]]
    for what, some in (("all points", scored), ("from half the peak up", [r for r in scored if r["used"] >= 0.5])):
        errors = [r["error"] for r in some]
        print(f"{what}: {len(some)} points, median error {statistics.median(map(abs, errors)):.1%}, from {min(errors):+.0%} to {max(errors):+.0%}")

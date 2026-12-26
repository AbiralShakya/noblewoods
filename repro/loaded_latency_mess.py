"""LPDDR5X, DDR5 and HBM under load: vlsr.memory_tiers.loaded_latency against the curves of the Mess benchmark, read-only traffic."""
import json
import statistics
from pathlib import Path

from vlsr.memory_tiers import loaded_latency

# unloaded latency and peak read rate are the curve's own ends, given to the model; channels of the standard's width, 64-byte lines; refresh of all banks, 16 Gb dies
SYSTEMS = {"NVIDIA Grace, LPDDR5X": {"latency_s": 169.9e-9, "read_bytes_per_s": 483.4e9, "channels": 32, "refresh": {"busy_s": 280e-9, "every_s": 3.906e-6}},
           "Xeon 8480+, DDR5-4800": {"latency_s": 117.2e-9, "read_bytes_per_s": 240.6e9, "channels": 8, "refresh": {"busy_s": 295e-9, "every_s": 3.9e-6}},
           "Xeon Max 9480, HBM2e": {"latency_s": 153.5e-9, "read_bytes_per_s": 606.3e9, "channels": 64, "refresh": {"busy_s": 350e-9, "every_s": 3.9e-6}},
           "NVIDIA H100, HBM3": {"latency_s": 363.5e-9, "read_bytes_per_s": 1571.3e9, "channels": 160, "refresh": {"busy_s": 350e-9, "every_s": 3.9e-6}}}
SHARES = (0.5, 0.7, 0.8, 0.9, 0.95)


def predicted(name: str, used: float) -> float:
    s = SYSTEMS[name]
    return loaded_latency({**s, "granule_bytes": 64}, used, s["refresh"])["mean_s"] * 1e9


def rows():
    path = Path(__file__).resolve().parents[1] / "data" / "validation" / "loaded_latency_mess.json"
    for name, points in (json.loads(path.read_text())["points"] if path.exists() else {}).items():
        for rate, measured in points:
            used = rate * 1e9 / SYSTEMS[name]["read_bytes_per_s"]
            if 0.5 <= used <= 0.97:
                yield {"system": name, "used": used, "measured_ns": measured, "predicted_ns": predicted(name, used), "error": predicted(name, used) / measured - 1}


if __name__ == "__main__":
    print("| System | Unloaded, given | Peak, given | " + " | ".join(f"{u:.0%} of peak" for u in SHARES) + " |\n|---|---:|---:|" + "---:|" * len(SHARES))
    for name, s in SYSTEMS.items():
        print(f"| {name} | {s['latency_s'] * 1e9:.0f} ns | {s['read_bytes_per_s'] / 1e9:.0f} GB/s | " + " | ".join(f"{predicted(name, u):.0f} ns" for u in SHARES) + " |")
    found = list(rows())
    if found:
        print("\n| System | Points | Median error | Range | " + " | ".join(f"measured near {u:.0%}" for u in SHARES) + " |\n|---|---:|---:|---:|" + "---:|" * len(SHARES))
    for name in SYSTEMS:
        mine = [r for r in found if r["system"] == name]
        if mine:
            near = [min(mine, key=lambda r: abs(r["used"] - u)) for u in SHARES]
            print(f"| {name} | {len(mine)} | {statistics.median(abs(r['error']) for r in mine):.0%} | {min(r['error'] for r in mine):+.0%} to {max(r['error'] for r in mine):+.0%} | "
                  + " | ".join(f"{r['measured_ns']:.0f} ns, {r['error']:+.0%}" if abs(r["used"] - u) < 0.03 else "-" for r, u in zip(near, SHARES)) + " |")

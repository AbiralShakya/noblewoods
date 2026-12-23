"""How deep must the weight buffer be when HBM channels refresh together, or each on its own? The array in RTL answers.

usage: python repro/architecture_review/buffer_rtl.py        about a minute (builds four rings)

64x64, 76 experts of one token each, all-bank refresh of 410 ns every 3.9 us on each of the 16 pseudochannels that feed one array."""
import json
from concurrent.futures import ThreadPoolExecutor

from array_rtl import HERE, build, run

RINGS = (32, 64, 128, 256, 512)

if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n: build("64x64", n), RINGS))
        jobs = [(n, f) for n in RINGS for f in ("none", "together", "apart")]
        rows = dict(zip(jobs, pool.map(lambda j: run("64x64", "L0.experts.gate_up.rest", j[1], j[0]), jobs)))
    assert all(r["wrong"] == 0 for r in rows.values())
    print(f"{'buffer an array':>16}{'all eight':>11}{'no refresh':>12}{'together':>10}{'apart':>8}   clocks lost beyond no refresh")
    best = rows[512, "none"]["clocks"]
    out = {}
    for n in RINGS:
        lost = {f: rows[n, f]["clocks"] / best - 1 for f in ("none", "together", "apart")}
        out[n * 512] = lost
        print(f"{n * 512:>14,} B{n * 512 * 8 / 1024:>7,.0f} KiB" + "".join(f"{100 * v:>{w}.1f}%" for v, w in zip(lost.values(), (11, 9, 7))))
    (HERE / "buffer_rtl.json").write_text(json.dumps(out, indent=1) + "\n")

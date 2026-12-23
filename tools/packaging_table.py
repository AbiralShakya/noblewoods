"""Tables of the packaging study from its run files (python tools/packaging_study.py table)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "docs/results/packaging_split_runs"
STACKS = {"stacks4": 4}
BONDED = {"sram", "sram512", "sramw", "sram512w", "onio"}
NODE = {"nw45_vlsr": 45, "nw7_vlsr": 7}


def rows():
    return {r["key"]: r for r in (json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json")))}


def price(r, **kw):
    from vlsr.chiplets import package_price
    bonded = sum(d["area_mm2"] for d in r["dies"] if d["role"] == "io") if r["package"] in BONDED else 0.0
    return package_price(r, r["chiplets"], NODE[r["chip"]], STACKS.get(r["package"], 2), bonded, **kw)


def big_die(one, split, node, d0=None, scenario="central"):
    """$/Mtok of a full 840 mm2 die and of its N parts at a node's wafer price, at the two rows' own rate and power.
    Interposer: the evaluated outline plus the logic area the evaluated dies fall short of."""
    from vlsr.chiplets import package_price
    over = {} if d0 is None else {"defect_density_per_cm2": d0}
    out = []
    for r in (one, split):
        n, area = r["chiplets"], r["dies"][0]["area_mm2"]
        row = {**r, "interposer_outline_mm2": r["interposer_outline_mm2"] + 840 - n * area}
        out.append(package_price(row, n, node, 2, die_mm2=840 / n, scenario=scenario, overrides=over))
    return out


def flip_d0(one, split, node):
    from vlsr.dollar_model import flip_point
    f = lambda i: lambda d0: big_die(one, split, node, d0)[i]["usd_per_mtok"]
    return flip_point(f(0), f(1), 0.01, 3.0)


def main():
    R, out = rows(), {"ladder": [], "nodes": []}
    print("| point | tok/s | against one die | J/token | peak C | package $ | $/Mtok |\n|---|---:|---:|---:|---:|---:|---:|")
    for k, r in R.items():
        one = R.get(f"{r['chip']}_one_b{r['batch']}_{r['heat']}")
        if not r["tokens_per_s"] or not one:
            print(f"| {k} | refused: {(r['error'] or str(r.get('unverified')))[:160]} |")
            out["ladder"].append({"key": k, "refused": r["error"] or r.get("unverified")})
            continue
        p, t = price(r), r["thermal"] or {}
        row = {"key": k, "tokens_per_s": r["tokens_per_s"], "speed": r["tokens_per_s"] / one["tokens_per_s"],
               "j_per_token": r["energy_j_per_token"], "energy": r["energy_j_per_token"] / one["energy_j_per_token"],
               "power_w": r["tokens_per_s"] * r["energy_j_per_token"], "peak_c": t.get("peak_tj_c"),
               "peak_die": t.get("peak_die"), "die_mm2": [d["area_mm2"] for d in r["dies"]], **p}
        out["ladder"].append(row)
        print(f"| {k} | {row['tokens_per_s']:.1f} | {row['speed']:.3f}x | {row['j_per_token']:.4f} ({row['energy']-1:+.1%}) | "
              f"{row['peak_c']:.0f} | {p['usd']:.0f} | {p['usd_per_mtok']:.4f} |")
    print("\n840 mm2 of logic at each node's wafer price, nw7_vlsr's rate and power\n\n"
          "| node | batch | N | $ one | $ split | $/Mtok one | split | split pays above D0 (/cm2) |\n|---|---|---|---:|---:|---:|---:|---:|")
    for node in (45, 7, 5, 3):
        for b in (1, 16):
            for n in (2, 4, 8):
                chip = "nw45_vlsr" if node == 45 else "nw7_vlsr"
                one, split = (R.get(f"{chip}_{p}_b{b}_fixed25") for p in ("one", f"split{n}"))
                if not one or not split or not split["tokens_per_s"]:
                    continue
                a, z = big_die(one, split, node)
                flip = flip_d0(one, split, node)
                out["nodes"].append({"node": node, "batch": b, "chiplets": n, "one": a, "split": z, "flip_d0": flip})
                print(f"| {node} | {b} | {n} | {a['usd']:.0f} | {z['usd']:.0f} | {a['usd_per_mtok']:.4f} | "
                      f"{z['usd_per_mtok']:.4f} | {'never below 3' if flip is None else format(flip, '.2f')} |")
    (REPO / "docs/results/packaging_split.json").write_text(json.dumps(out, indent=1) + "\n")

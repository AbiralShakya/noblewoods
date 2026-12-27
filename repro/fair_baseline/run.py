"""The best plain chip against the best rebalanced one on one 840 mm2 die (docs/results/fair_baseline.md; the rules are in docs/predictions/fair_baseline.md).

    python repro/fair_baseline/run.py screen      every design at 16 users -> screen.json; some ten minutes on 5 cores
    python repro/fair_baseline/run.py finals      the chosen chips at 1, 16, 64 users with both mappers -> finals.json
    python repro/fair_baseline/run.py             the tables

A simulation by this repository's engine. No chip exists."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B"}
PINS = [{"class": "recurrent_state", "level": "hbm"}, {"class": "kv_cache", "level": "hbm"}]
JOBS = int(os.environ.get("JOBS", 5))
# EPILOGUE=faster: each product planned with its activation function or apart, whichever is faster (vlsr/epilogue.py). Its runs are kept beside the first ones, which had every pair fused.
EPILOGUE = os.environ.get("EPILOGUE", "fused")
TAG = "" if EPILOGUE == "fused" else "_faster"


def designs():
    """name -> (family, arguments of repro/fixed_area/study.py design())."""
    out = {}
    for arrays in (8, 9, 10, 11):
        for shared in (2, 4, 8):
            for lanes in (8, 12, 16, 20):
                size = dict(arrays=arrays, local=arrays / 4, shared=shared, vector=lanes)
                out[f"{arrays} arrays, {shared} MiB, lanes {lanes / 8:g}"] = ("plain", dict(size, ports=32 * arrays))
                for ports, load in ((64, 8), (32, 16), (64, 16)):
                    out[f"{arrays} arrays, {shared} MiB, lanes {lanes / 8:g}, {'ports' if ports == 64 else ''}{'+' if ports == 64 and load == 16 else ''}{'loader' if load == 16 else ''}"] = (
                        "rebalanced", dict(size, ports=ports * arrays, load=load))
    # The edge of the first screen: its fastest chips for dense models had the fewest lanes and the most arrays.
    for arrays in (9, 10, 11, 12, 13):
        for lanes in (4, 6):
            size = dict(arrays=arrays, local=arrays / 4, shared=2, vector=lanes)
            for tag, ports, load in (("", 32, 8), (", ports", 64, 8), (", loader", 32, 16), (", ports+loader", 64, 16)):
                out[f"{arrays} arrays, 2 MiB, lanes {lanes / 8:g}{tag}"] = ("rebalanced" if tag else "plain", dict(size, ports=ports * arrays, load=load))
    # From nine arrays on, the die's eight SRAM regions are shared, or there is one an array. Which is faster depends on the model, so both are tried.
    out.update({f"{n}, a region an array": (family, dict(a, regions=a["arrays"])) for n, (family, a) in list(out.items()) if a["arrays"] > 8})
    for arrays in (4, 5):
        for lanes in (8, 12, 16):
            out[f"{arrays} arrays of 128x64, 2 MiB, lanes {lanes / 8:g}, ports+loader"] = ("rebalanced", dict(arrays=arrays, rows=128, local=arrays / 2, shared=2, vector=lanes, ports=128 * arrays, load=16))
    return out


def spec(arguments, pinned, mapper=None):
    import study
    s = study.design(**arguments, mapper=mapper)
    if pinned:
        s["memory"]["placement"] = PINS
    if EPILOGUE != "fused":
        s.setdefault("choices", {})["epilogue"] = EPILOGUE
    return s


def area(job):
    import study
    name, arguments = job
    found = study.area(spec(arguments, False))
    return name, found.get("used"), found.get("error")


def price(job):
    import study
    name, arguments, pinned, model, users, mapper = job
    try:
        p = study.point((spec(arguments, pinned, mapper), model, "decode", users))
    except Exception as error:          # a design the engine has no plan for is reported, not hidden
        return [name, pinned, model, users, mapper, None, repr(error)[:160]]
    return [name, pinned, model, users, mapper, None if "refused" in p else users / p["step_s"], p.get("refused", "")[:160]]


def screen():
    """Resumes: what screen.json holds is not run again."""
    all_, held = designs(), HERE / f"screen{TAG}.json"
    old = json.loads(held.read_text()) if held.exists() else {"area_mm2": {}, "rows": []}
    done = {(r[0], r[1], r[2]) for r in old["rows"]}
    with ProcessPoolExecutor(JOBS) as pool:
        sizes = {n: (used, error) for n, used, error in pool.map(area, [(n, a) for n, (_, a) in all_.items() if n not in old["area_mm2"]], chunksize=4)}
        sizes.update({n: (used, None if used and used <= 840 else "too large") for n, used in old["area_mm2"].items()})
        fits = {n for n, (used, error) in sizes.items() if not error}
        print(len(all_), "designs,", len(fits), "fit", flush=True)
        rows = old["rows"]
        for row in pool.map(price, [(n, all_[n][1], pin, m, 16, None) for n in all_ if n in fits for m in MODELS for pin in ((False, True) if m.startswith("qwen4") else (False,)) if (n, pin, m) not in done]):
            rows.append(row)
            if len(rows) % 40 == 0:
                print(len(rows), flush=True)
                held.write_text(json.dumps({"area_mm2": {n: s[0] for n, s in sizes.items()}, "rows": rows}, indent=0) + "\n")
    held.write_text(json.dumps({"area_mm2": {n: s[0] for n, s in sizes.items()}, "refused_area": sorted(set(all_) - fits), "rows": rows}, indent=0) + "\n")


def best(rows, family, model, users=16, mapper=None):
    all_ = designs()
    found = [r for r in rows if r[5] and r[2] == model and r[3] == users and r[4] == mapper and all_[r[0]][0] == family]
    return max(found, key=lambda r: r[5])


def finals():
    """The fastest of each family for each model, and the best all-round of each, at three numbers of users and with both mappers."""
    held = json.loads((HERE / f"screen{TAG}.json").read_text())
    all_, rows = designs(), held["rows"]
    chosen = {best(rows, f, m)[0] for f in ("plain", "rebalanced") for m in MODELS} | {n for n in allround(rows).values()}
    jobs = [(n, all_[n][1], pin, m, u, k) for n in sorted(chosen) for m in MODELS for pin in ((False, True) if m.startswith("qwen4") else (False,)) for u in (1, 16, 64) for k in (None, "analytic")
            if not (u == 16 and k is None)]
    with ProcessPoolExecutor(JOBS) as pool:
        found = list(pool.map(price, jobs))
    (HERE / f"finals{TAG}.json").write_text(json.dumps({"chips": sorted(chosen), "rows": found + [r for r in rows if r[0] in chosen]}, indent=0) + "\n")


def allround(rows):
    """family -> the chip whose worst model is least far behind the fastest rebalanced chip of that model."""
    top = {m: best(rows, "rebalanced", m)[5] for m in MODELS}
    all_, share = designs(), {}
    for n, _, m, u, k, v, _ in rows:
        if v:
            share.setdefault(n, {})[m] = max(share.get(n, {}).get(m, 0), v / top[m])
    return {f: max((n for n in share if all_[n][0] == f and len(share[n]) == len(MODELS)), key=lambda n: min(share[n].values())) for f in ("plain", "rebalanced")}


PAIR = ("11 arrays, 2 MiB, lanes 1, a region an array", "11 arrays, 2 MiB, lanes 1, ports, a region an array")


def tables():
    """{name: Markdown} from the stored runs with the better plans."""
    screened = json.loads((HERE / "screen_faster.json").read_text())
    fastest = {}
    for n, _, m, u, k, t, _ in json.loads((HERE / "finals_faster.json").read_text())["rows"] + screened["rows"]:
        if t:
            fastest[n, m, u, k] = max(fastest.get((n, m, u, k), 0), t)
    pair = ["| 11 arrays, 2 MiB shared, as many lanes on the die as the published chip, 835 mm2 | Users | 32 ports an array | 64 ports | Times as fast | With the analytic mapper |", "|---|---:|---:|---:|---:|---:|"]
    for m, said in MODELS.items():
        for u in (1, 16, 64):
            x, y = (fastest[n, m, u, None] for n in PAIR)
            k = fastest[PAIR[1], m, u, "analytic"] / fastest[PAIR[0], m, u, "analytic"]
            pair.append(f"| {said if u == 1 else ''} | {u} | {x:.1f} | {y:.1f} | {'**' * (u == 16)}{y / x:.2f}{'**' * (u == 16)} | {k:.2f} |")
    each = ["| | Best plain chip | mm2 | tokens/s | Best rebalanced chip | mm2 | tokens/s | Ratio |", "|---|---|---:|---:|---|---:|---:|---:|"]
    for m, said in MODELS.items():
        x, y = (best(screened["rows"], f, m) for f in ("plain", "rebalanced"))
        name = lambda n: n.replace(", a region an array", "").replace("ports+loader", "ports and loader")
        each.append(f"| {said} | {name(x[0])} | {screened['area_mm2'][x[0]]:.0f} | {x[5]:.1f} | {name(y[0])} | {screened['area_mm2'][y[0]]:.0f} | {y[5]:.1f} | **{y[5] / x[5]:.2f}** |")
    top, share = {m: best(screened["rows"], "rebalanced", m)[5] for m in MODELS}, {}
    for n, (family, _) in designs().items():
        if family == "plain" and all((n, m, 16, None) in fastest for m in MODELS):
            share[n] = min(fastest[n, m, 16, None] / top[m] for m in MODELS)
    tie = ["| Plain chip | mm2 | Its worst model, of the best rebalanced chip's speed | Twice the ports: Qwen4-35B-A3B, Qwen3-8B, Muse Glimmer |", "|---|---:|---:|---:|"]
    for n in sorted(share, key=share.get, reverse=True)[:4]:
        fed = n.replace(", a region an array", ", ports, a region an array")
        tie.append(f"| {n.replace(', a region an array', '')} | {screened['area_mm2'][n]:.0f} | {100 * share[n]:.1f}% | " + ", ".join(f"{fastest[fed, m, 16, None] / fastest[n, m, 16, None]:.2f}" for m in MODELS) + " |")
    return {"pair": "\n".join(pair), "each": "\n".join(each), "tie": "\n".join(tie)}


def write():
    import re
    page = ROOT / "docs/results/fair_baseline.md"
    text = page.read_text()
    for name, made in tables().items():
        text = re.sub(rf"(<!-- table:{name} -->\n\n).*?(\n\n<!-- end -->)", lambda m: m[1] + made + m[2], text, flags=re.S)
        print(made, end="\n\n")
    page.write_text(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["screen"]:
        screen()
    elif sys.argv[1:] == ["finals"]:
        finals()
    else:
        write()

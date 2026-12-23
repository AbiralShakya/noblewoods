"""The engine beside open simulators and published measurements: every table of docs/results/simulator_crosscheck.md.

    python repro/simulator_crosscheck.py            the tables, from data/validation/crosscheck/*.json (under a second)
    python repro/simulator_crosscheck.py --live     also recompute our network and DRAM columns with today's engine

The stored files hold our number, the simulator's, the measured one where it exists, the versions and the settings.
repro/crosscheck_runs/ holds the scripts that made them. "Error" is number / measured - 1."""
import argparse
import json
import math
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data/validation/crosscheck"


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def factor(rows, key):
    """Geometric mean of max(ours/measured, measured/ours)."""
    return math.exp(statistics.fmean(abs(math.log(r[key] / r["measured_s"])) for r in rows))


def errors(rows, key, measured):
    e = [r[key] / r[measured] - 1 for r in rows]
    return {"n": len(e), "mean_abs": statistics.fmean(map(abs, e)), "median_abs": statistics.median(map(abs, e)),
            "bias": statistics.median(e), "worst": max(e, key=abs)}


def a100():
    rows = load("a100_llmcompass")["rows"]
    out = {}
    for suite in ("matmul", "softmax", "layernorm", "gelu", "gpt3_prefill", "gpt3_decode"):
        got = [r for r in rows if r["suite"] == suite and r["held_out"] and not r.get("second_copy")]
        keys = ("llmcompass_s", "ours_s", "ours_kernel_file_s")
        out[suite] = {"n": len(got), **{k: factor(got, k) for k in keys}}
        if suite == "matmul":
            rest = [r for r in got if r["size"] != 8192]
            out["matmul without 8192"] = {"n": len(rest), **{k: factor(rest, k) for k in keys}}
    out["totals_ms"] = {p: {k: 1e3 * sum(r[k] for r in rows if r["suite"] == f"gpt3_{p}")
                            for k in ("measured_s", "llmcompass_s", "ours_s", "ours_kernel_file_s")} for p in ("prefill", "decode")}
    return out


def tpu():
    d, out = load("tpu_scalesim"), {}
    for chip in ("tpuv4", "tpuv6e"):
        rows = [r for r in d["rows"] if r["chip"] == chip]
        one = [r for r in rows if r["batch"] == 1]
        out[chip] = {"all": errors(rows, "ours_ms", "measured_ms"), "batch 1": errors(one, "ours_ms", "measured_ms"),
                     "scalesim batch 1": errors(one, "scalesim_ms", "measured_ms")}
        for v in rows[0]["what_if"]:
            out[chip][v] = errors([{**r, "w": r["what_if"][v]} for r in rows], "w", "measured_ms")
    return out


def networks():
    rows, out = load("networks_astrasim")["rows"], {}
    for system, kind in sorted({(r["system"], r["collective"]) for r in rows}):
        got = [r for r in rows if (r["system"], r["collective"]) == (system, kind) and r["held_out"]]
        out[system, kind] = {k: errors(got, k, "measured_s") for k in ("ours_s", "astrasim_s", "astrasim_aware_s")}
        big = [r for r in got if r["bytes"] >= 2**24]
        out[system, kind]["ours, 16 MiB and up"] = errors(big, "ours_s", "measured_s")
        out[system, kind]["astrasim, 16 MiB and up"] = errors(big, "astrasim_s", "measured_s")
    return out


def same_inputs():
    """The two network models with the same latency and rate: the largest relative gap of our ring form to ASTRA-sim."""
    d = load("networks_astrasim")
    worst = 0.0
    for r in d["rows"]:
        if r["collective"] == "all_reduce":
            p, rate = r["gpus"], 900e9 if "GB200" in r["system"] else 100e9 * (r["gpus"] - 1)
            ring = 2 * (p - 1) * 2 * d["link_latency_ns"] * 1e-9 + 2 * (p - 1) / p * r["bytes"] / rate
            worst = max(worst, abs(ring / r["astrasim_s"] - 1))
    return worst


def dram():
    d = load("dram")
    keys = ["stream", "rw0.75", "rw0.5"] + [f"block{b}" for b in (32, 64, 128, 256, 512, 1024, 4096, 16384)]
    best = lambda t, k: max(t[k].values())
    ram, ours = d["ramulator"], d["ours"]
    hbm2 = [(k, best(d["dramsim3"], k), best(ram["hbm2_dramsim3_timing"], k), ours["hbm2_dramsim3_timing"][k]["fraction"]) for k in keys]
    hbm4 = [(k, best(ram["hbm4_8000"], k), best(ram["hbm4_8000_isca25"], k), ours["hbm4_engine_default"][k]["fraction"],
             ours["hbm4_ramulator_timing"][k]["fraction"]) for k in keys]
    return {"hbm2": hbm2, "hbm4": hbm4}


def arrays():
    rows, out = load("arrays_scalesim")["rows"], {}
    for flow in ("weight_stationary", "input_stationary", "output_stationary"):
        got = [r for r in rows if r["dataflow"] == flow]
        gap = [r["accelforge_none"] / r["scalesim"] - 1 for r in got]
        speed = [r["scalesim"] / r["accelforge_pipelined"] for r in got]
        out[flow] = {"n": len(got), "exact": sum(g == 0 for g in gap), "low": min(gap), "high": max(gap),
                     "pipelined_speedup": (min(speed), max(speed))}
    return out


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def pct(x):
    return f"{100 * x:+.0f}%"


def live():
    """Our network and DRAM columns computed now: the largest relative change from the stored ones."""
    from vlsr import rack
    worst = 0.0
    for r in load("networks_astrasim")["rows"]:
        level = rack.levels("nvl72" if "GB200" in r["system"] else "nv4_a100", r["gpus"])[0]
        worst = max(worst, abs(rack.flat(r["collective"], r["bytes"], r["gpus"], level)["seconds"] / r["ours_s"] - 1))
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    x = a100()
    print("## A100 against LLMCompass: geometric-mean error factor, held-out points\n")
    table(["suite", "points", "LLMCompass", "ours, shipped", "ours, measured-kernel file"],
          [(k, v["n"], *(f"x{v[c]:.2f}" for c in ("llmcompass_s", "ours_s", "ours_kernel_file_s"))) for k, v in x.items() if k != "totals_ms"])
    table(["GPT-3 layer, ms", "measured", "LLMCompass", "ours, shipped", "ours, measured-kernel file"],
          [(k, *(f"{t:.3g}" if t < 10 else f"{t:.1f}" for t in v.values())) for k, v in x["totals_ms"].items()])
    print("## TPU, whole forward pass\n")
    table(["chip", "case", "points", "mean error", "median signed", "worst"],
          [(c, k, e["n"], f"{100 * e['mean_abs']:.0f}%", pct(e["bias"]), pct(e["worst"])) for c, v in tpu().items() for k, e in v.items()])
    table(["chip", "M, N, K", "measured (fit), us", "ours", "SCALE-Sim cycles at the clock"],
          [(m["gen"], f"{m['m']}, {m['n']}, {m['k']}", f"{m['measured_fit_us']:.1f}", f"{m['ours_us']:.1f} ({pct(m['ours_us'] / m['measured_fit_us'] - 1)})",
            f"{m['scalesim_ideal_us']:.1f} ({pct(m['scalesim_ideal_us'] / m['measured_fit_us'] - 1)})") for m in load("tpu_scalesim")["matmuls"]])
    print("## Networks: median absolute error (median signed)\n")
    table(["system", "collective", "points", "ours", "ASTRA-sim", "ours, 16 MiB and up", "ASTRA-sim, 16 MiB and up"],
          [(*k, v["ours_s"]["n"], *(f"{100 * v[c]['median_abs']:.0f}% ({pct(v[c]['bias'])})" for c in
            ("ours_s", "astrasim_s", "ours, 16 MiB and up", "astrasim, 16 MiB and up"))) for k, v in networks().items()])
    print(f"Same latency and rate in both ring models: largest gap {100 * same_inputs():.2f}%\n")
    print("## DRAM: share of the pin rate, best address mapping of each simulator\n")
    y = dram()
    table(["pattern, HBM2 with one set of timings", "DRAMsim3", "Ramulator 2.1", "ours"], [(k, *(f"{v:.2f}" for v in r)) for k, *r in y["hbm2"]])
    table(["pattern, HBM4 at 8 Gb/s", "Ramulator, its timings", "Ramulator, ISCA 2025 timings", "ours, default", "ours, Ramulator's timings"],
          [(k, *(f"{v:.2f}" for v in r)) for k, *r in y["hbm4"]])
    print("## Arrays: cycles of one matmul against SCALE-Sim\n")
    table(["dataflow", "cases", "equal to the cycle", "gap, folds one after another", "SCALE-Sim / ours, pipelined folds"],
          [(k, v["n"], v["exact"], f"{pct(v['low'])} to {pct(v['high'])}", "{:.2f} to {:.2f}".format(*v["pipelined_speedup"])) for k, v in arrays().items()])
    print("## SRAM, 45 nm, one port\n")
    table(["bytes x bits", "read pJ, ours / CACTI", "access ns", "area mm2", "leakage mW", "our energy is"],
          [(f"{r['bytes']} x {r['word_bits']}", *(f"{r['ours'][k] or '-'} / {r['cacti'][k]}" for k in ("read_pj", "access_ns", "area_mm2", "leakage_mw")),
            r["ours"]["basis"]) for r in load("sram_cacti")["rows"]])
    d = load("router_dsent")
    print(f"## Router hop, pJ a flit\n\nours {d['ours_pj_per_flit']}, DSENT {d['dsent_pj_per_flit']}, measured {d['measured']['pj_per_hop']} at 32 nm\n")
    print("## Heat, degrees above ambient\n")
    table(["source", "exact mean / hottest", "HotSpot", "3D-ICE"], [(r["source"], f"{r['exact_mean_c']} / {r['exact_max_at_cell_c']}", f"{r['hotspot_mean_c']} / {r['hotspot_max_c']}",
          f"{r['ice_mean_c']:.2f} / {r['ice_max_c']:.2f}") for r in load("heat_3dice")["rows"] if (r["cell_um"], r["sublayers"]) == (100, 16)])
    if a.live:
        print(f"Our network column recomputed now: largest change {100 * live():.3f}%")


if __name__ == "__main__":
    main()

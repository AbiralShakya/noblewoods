"""Energy-optimal supply voltage per batch, on the engine's own terms (item 4 of the idle-power study).

Not an engine run: nw45's die clock is derived from its routed timing and has no chip-spec knob. Instead each engine
result (power_runs/pw_*_b*.json) is re-priced along our ngspice supply sweep (vdd_sweep.json, 25 C):
  * clock factor k(V) = f_max(V) / f_max(1.1 V) from the FO4 delay;
  * step time t(V) = t_clocked / k + t_memory: the time bound by compute and logic ingress scales with the clock,
    the time bound by memory and links does not (the engine's bound_s split of the step);
  * dynamic logic energy (compute:mxu, compute:vpu) per token x the FO4 stage's switching energy E_sw(V);
  * clock energy: powered-idle clock power scales as E_dff_clock(V) x k (energy per cycle x cycles per second), so
    per token clock = clock_0 x E_dff_clock(V) x k x t(V) / t_0;
  * logic and SRAM leakage (6.21 W at 25 C in the nw45 runs, minus what power gating removed) x L(V) x t(V), L the
    DFF_X1 leakage ratio; HBM standby, refresh and controller static (the rest of `static`) x t(V), no V dependence;
  * memory and link energy per token unchanged.
Voltage range: the sweep's 0.70-1.25 V; timing is closed only in the typical library at 1.10 V, so a
point below 0.95 V is marked extrapolated (its clock comes from SPICE FO4 scaling, not STA).

    python operating_point.py RUN.json [RUN.json ...] > table
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEP = json.loads((HERE / "vdd_sweep.json").read_text())["rows"]
LOGIC_LEAK_W = 4.1048 + 0.1519 + 1.7343 + 0.2168     # mxu, vpu, sram, local at 25 C (nw45_final fixed-25, b16 probe)
CLOCKED = ("compute:", "logic_ingress:")


def reprice(run):
    e = run["energy_j_per_token_by_component"]
    t0 = run["step_time_s"]; tokens = run["batch"]
    b = run["bound_s"]
    t_clk = sum(v for k, v in b.items() if k.startswith(CLOCKED))
    t_mem = t0 - t_clk
    dyn = e.get("compute:mxu", 0) + e.get("compute:vpu", 0)
    clk = e.get("clock:mxu", 0) + e.get("clock:vpu", 0)
    static_w = e.get("static", 0) * tokens / t0
    leak_w = min(LOGIC_LEAK_W, static_w) if run.get("power_gated_leak_w") is None else run["power_gated_leak_w"]
    hbm_w = static_w - leak_w
    other = sum(v for k, v in e.items() if not (k.startswith("compute:") or k.startswith("clock:") or k == "static"))
    rows = []
    for r in SWEEP:
        k = r["rel"]["fmax"]
        t = t_clk / k + t_mem
        E = (dyn * r["rel"]["stage_j_per_cycle"] + clk * r["rel"]["dff_clock_j_per_cycle"] * k * t / t0
             + (leak_w * r["rel"]["dff_w"] + hbm_w) * t / tokens + other)
        rows.append({"vdd": r["vdd"], "clock_factor": k, "tokens_per_s": tokens / t, "j_per_token": E,
                     "timing": "typical library" if r["vdd"] == 1.10 else f"typical SPICE at {r['vdd']:g} V, 25 C" if r["vdd"] in (0.95, 1.25)
                     else ("typical SPICE, scaled" if 0.95 < r["vdd"] < 1.25 else "extrapolated (below 0.95 V)")})
    best = min(rows, key=lambda x: x["j_per_token"])
    nom = next(x for x in rows if x["vdd"] == 1.10)
    return {"t_clocked_s": t_clk, "t_memory_s": t_mem, "leak_w": leak_w, "hbm_static_w": hbm_w, "rows": rows,
            "best": best, "nominal": nom, "best_in_corners": min((x for x in rows if x["vdd"] >= 0.95),
                                                                 key=lambda x: x["j_per_token"])}


if __name__ == "__main__":
    if len(sys.argv) < 2:   # with no runs it would overwrite operating_point.json with {}
        raise SystemExit("usage: python operating_point.py RUN.json [RUN.json ...]")
    out = {}
    for p in sys.argv[1:]:
        run = json.loads(Path(p).read_text())
        res = reprice(run)
        out[Path(p).stem] = res
        b, n, c = res["best"], res["nominal"], res["best_in_corners"]
        print(f"{Path(p).stem}: nominal {n['j_per_token']:.4f} J/token {n['tokens_per_s']:.1f} tok/s; optimum "
              f"{b['vdd']:.2f} V {b['j_per_token']:.4f} J ({100 * (b['j_per_token'] / n['j_per_token'] - 1):+.1f} %) "
              f"{b['tokens_per_s']:.1f} tok/s [{b['timing']}]; within 0.95-1.25 V: {c['vdd']:.2f} V "
              f"{c['j_per_token']:.4f} J ({100 * (c['j_per_token'] / n['j_per_token'] - 1):+.1f} %)")
    json.dump(out, sys.stdout if False else open(HERE / "operating_point.json", "w"), indent=1)

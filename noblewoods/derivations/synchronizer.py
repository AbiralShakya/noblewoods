"""Metastability of the Nangate45 DFF_X1 in ngspice, and the synchronizer depth it implies.

docs/backends/CLOCK_DOMAINS.md defines the scope. The failure model is the standard one (Ginosar,
"Metastability and Synchronizers: A Tutorial", IEEE Design & Test of Computers 28(5), 2011, p. 27):

    MTBF = exp(S / tau) / (T_W F_C F_D)

with S the resolution time a synchronizer stage leaves after the flop's own clock-to-Q and the next flop's
setup, tau the regeneration time constant and T_W the metastability window, both properties of the flop.

Both come from a transistor-level DFF_X1 here, not from a datasheet: the cell's CDL netlist
(``silicon/cards/freepdk45/nangate45_cells.sp``) on the FreePDK45 VTL nominal cards, driving the D pin of a
second DFF_X1. The data edge is moved towards the balance point delta* found by bisection; past the region
where the edge still meets setup, the clock-to-Q delay grows as t_cq = a - tau ln|delta - delta*|. The slope
gives tau. A data edge |delta - delta*| from the balance point leaves the flop unresolved later than
t_pCQ + S when |delta - delta*| < exp((a - t_pCQ - S) / tau), so summing both sides of the balance point,

    T_W = exp((a_rise - t_pCQ) / tau) + exp((a_fall - t_pCQ) / tau),

with t_pCQ the clock-to-Q delay of an edge that meets setup comfortably. The fit uses offsets from 1e-13 to
1e-14 s of the balance point; offsets of 1e-15 and 1e-16 s are held out and predicted.

``python -m noblewoods.derivations.synchronizer`` reruns the bench and writes
``data/derivations/synchronizer.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from noblewoods._resources import resource_path

REPO = Path(__file__).resolve().parents[2]
CARDS = REPO / "silicon" / "cards" / "freepdk45"
JSON_PATH = resource_path("data", "derivations", "synchronizer.json")
VDD = 1.1                       # NanGate45 typical corner, as the clock tree card
SECONDS_PER_YEAR = 365.25 * 24 * 3600
# Design target: one synchronizer bit fails less often than once in this many years. A chip carries many
# synchronized bits; the study reports the MTBF it gets, so a stricter target is a rerun.
MTBF_TARGET_YEARS = 1e4

FIT_OFFSETS_S = (1e-13, 3e-14, 1e-14)
HELD_OUT_OFFSETS_S = (1e-15, 1e-16)


def _cell(name: str) -> str:
    text = (CARDS / "nangate45_cells.sp").read_text()
    start = text.index(f".SUBCKT {name} ")
    return text[start:text.index(".ENDS", start) + len(".ENDS")]


def _ramp(t50_ps: float, edge_ps: float, v0: float, v1: float, points: int = 16) -> List[str]:
    """A raised-cosine edge sampled as PWL points: no slope corner for the step control to stall on."""
    out = []
    for i in range(points + 1):
        x = i / points
        out.append(f"{t50_ps - edge_ps / 2 + x * edge_ps:.9f}p {v0 + (v1 - v0) * (1 - math.cos(math.pi * x)) / 2:.9g}")
    return out


def _pwl(edges: List[List[str]], v_start: float) -> str:
    return "PWL(0 " + f"{v_start:.9g} " + " ".join(p for edge in edges for p in edge) + ")"


def bench(offset_s: float, data_rises: bool, *, clock_edge_ps: float = 20.0, data_edge_ps: float = 20.0,
          step_ps: float = 1.0, load_flops: int = 1, abstol: float = 1e-16) -> str:
    """One capture: data edge `offset_s` before the clock's 50 % point; Q loads one DFF_X1 D pin per load flop."""
    t_clk = 400.0                                    # ps, clock 50 % crossing
    t_data = t_clk - offset_s * 1e12                 # ps, data 50 % crossing
    lo, hi = (0.0, VDD) if data_rises else (VDD, 0.0)
    dv = _pwl([_ramp(t_data, data_edge_ps, lo, hi)], lo)
    cv = _pwl([_ramp(100, clock_edge_ps, 0, VDD), _ramp(250, clock_edge_ps, VDD, 0), _ramp(t_clk, clock_edge_ps, 0, VDD)], 0)
    loads = "\n".join(f"XL{i} q 0 qx{i} qnx{i} vdd 0 DFF_X1" for i in range(load_flops))
    # Q is first set to the opposite value by an early clock edge so every capture starts from the same state.
    return f"""* DFF_X1 capture, offset {offset_s:.3e} s, data {'rise' if data_rises else 'fall'}
.include {CARDS / 'NMOS_VTL_nom.inc'}
.include {CARDS / 'PMOS_VTL_nom.inc'}
{_cell('DFF_X1')}
VDD vdd 0 {VDD}
VD d 0 {dv}
VC ck 0 {cv}

X1 d ck q qn vdd 0 DFF_X1
{loads}
.options reltol=1e-8 abstol={abstol:g} vntol=1e-10 method=gear
.tran {step_ps}p 900p 0 {step_ps / 4}p
.meas tran tcq trig v(ck) val={VDD / 2} rise=2 targ v(q) val={VDD / 2} td=350p {'rise' if data_rises else 'fall'}=1
.end
"""


def capture(offset_s: float, data_rises: bool, **kw) -> Optional[float]:
    """Clock-to-Q delay in seconds, or None when the flop kept its old value."""
    from silicon.spice_runner import run_ngspice_cir

    # The tight-tolerance step control can still stall ("Timestep too small") on some offsets: retry with a
    # relaxed current tolerance (vntol and reltol stay tight, so node voltages keep their precision), then
    # additionally with a finer maximum step.
    step = kw.get("step_ps", 1.0)
    ladder = [{}, {"abstol": 1e-14}, {"abstol": 1e-14, "step_ps": step / 4}]
    out, errors = None, []
    for extra in ladder:
        try:
            out = run_ngspice_cir(bench(offset_s, data_rises, **{**kw, **extra}))
        except RuntimeError as exc:
            errors.append(str(exc)[-300:])
            continue
        if "aborted" in out or "Timestep too small" in out:
            errors.append("aborted")
            out = None
            continue
        break
    if out is None:
        raise RuntimeError(f"synchronizer bench: offset {offset_s:.3e} s failed every retry: {errors[-1]}")
    for line in out.splitlines():
        parts = line.replace("=", " = ").split()
        if parts[:2] == ["tcq", "="]:
            try:
                return float(parts[2])
            except ValueError:
                return None
    return None


def balance(data_rises: bool, **kw) -> float:
    """Offset (s) at which the flop just captures: bisection to 1e-17 s, about the simulator's resolution."""
    captured, missed = 60e-12, -15e-12
    if capture(captured, data_rises, **kw) is None or capture(missed, data_rises, **kw) is not None:
        raise RuntimeError("synchronizer bench: the offsets do not bracket the balance point")
    while captured - missed > 1e-17:
        mid = (captured + missed) / 2
        if capture(mid, data_rises, **kw) is None:
            missed = mid
        else:
            captured = mid
    return captured


def characterize(**kw) -> Dict[str, Any]:
    sides = {}
    for rises in (True, False):
        star = balance(rises, **kw)
        nominal = capture(200e-12, rises, **kw)
        points = {d: capture(star + d, rises, **kw) for d in FIT_OFFSETS_S + HELD_OUT_OFFSETS_S}
        xs = [math.log(d) for d in FIT_OFFSETS_S]
        ys = [points[d] for d in FIT_OFFSETS_S]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        tau = -slope
        a = my - slope * mx
        held = {f"{d:.0e}": {"spice_s": points[d], "predicted_s": a - tau * math.log(d)} for d in HELD_OUT_OFFSETS_S}
        # Setup: the offset at which clock-to-Q is 10 % above its nominal value (a standard definition).
        lo, hi = star, 200e-12
        while hi - lo > 1e-13:
            mid = (lo + hi) / 2
            t = capture(mid, rises, **kw)
            if t is not None and t <= 1.1 * nominal:
                hi = mid
            else:
                lo = mid
        sides["rise" if rises else "fall"] = {"balance_offset_s": star, "t_pcq_s": nominal, "tau_s": tau, "a_s": a,
                                             "setup_s": hi,
                                             "points_s": {f"{d:.0e}": points[d] for d in points}, "held_out": held}
    tau = max(side["tau_s"] for side in sides.values())
    t_pcq = max(side["t_pcq_s"] for side in sides.values())
    window = sum(math.exp((side["a_s"] - t_pcq) / tau) for side in sides.values())
    return {"sides": sides, "tau_s": tau, "t_pcq_s": t_pcq, "t_w_s": window,
            "setup_s": max(side["setup_s"] for side in sides.values())}


@lru_cache(maxsize=None)
def flop() -> Dict[str, float]:
    record = json.loads(JSON_PATH.read_text())
    return {key: record["nominal"][key] for key in ("tau_s", "t_pcq_s", "t_w_s", "setup_s")}


def mtbf_years(stages: int, f_capture_hz: float, f_data_hz: float, *, record: Optional[Dict[str, float]] = None) -> float:
    """MTBF of an `stages`-flop synchronizer: each stage after the first adds a period of resolution time."""
    r = record or flop()
    slack = (stages - 1) * (1 / f_capture_hz - r["t_pcq_s"] - r["setup_s"])
    if slack <= 0:
        return 0.0
    exponent = slack / r["tau_s"]
    if exponent > 700:
        return math.inf
    return math.exp(exponent) / (r["t_w_s"] * f_capture_hz * f_data_hz) / SECONDS_PER_YEAR


def stages_for(f_capture_hz: float, f_data_hz: float, target_years: float = MTBF_TARGET_YEARS) -> int:
    """Fewest flops (at least two) whose MTBF meets the target."""
    stages = 2
    while mtbf_years(stages, f_capture_hz, f_data_hz) < target_years:
        stages += 1
        if stages > 8:
            raise ValueError(f"synchronizer: no depth up to 8 meets {target_years:g} years at {f_capture_hz:g} Hz")
    return stages


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m noblewoods.derivations.synchronizer")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    from silicon.spice_runner import ngspice_version

    from concurrent.futures import ThreadPoolExecutor

    variations = {"nominal": {}, "clock_edge_40ps": {"clock_edge_ps": 40.0}, "data_edge_40ps": {"data_edge_ps": 40.0},
                  "two_loads": {"load_flops": 2}}
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = dict(zip(variations, pool.map(lambda kw: characterize(**kw), variations.values())))
    nominal = runs.pop("nominal")
    sensitivity = {name: {key: run[key] / nominal[key] - 1 for key in ("tau_s", "t_pcq_s", "t_w_s", "setup_s")}
                   for name, run in runs.items()}
    record = {"simulator": ngspice_version(), "cell": "DFF_X1 (silicon/cards/freepdk45/nangate45_cells.sp)",
              "models": "FreePDK45 VTL nominal (NMOS_VTL_nom.inc, PMOS_VTL_nom.inc)", "vdd": VDD,
              "stimulus": ("20 ps raised-cosine data and clock edges (17-point PWL); Q preset by an earlier clock edge; Q drives one DFF_X1 D pin"),
              "strobe": "clock 50 % to Q 50 % on the capture edge",
              "window": "0.9 ns transient, preset clock edge at 0.1 ns, capture clock edge at 0.4 ns",
              "fit": {"offsets_s": list(FIT_OFFSETS_S), "held_out_offsets_s": list(HELD_OUT_OFFSETS_S)},
              "nominal": nominal, "bench_sensitivity": sensitivity,
              "mtbf_formula": "Ginosar, IEEE Design & Test 28(5), 2011, p. 27: MTBF = exp(S/tau) / (T_W F_C F_D)"}
    JSON_PATH.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: nominal[k] for k in ("tau_s", "t_pcq_s", "t_w_s", "setup_s")}), json.dumps(sensitivity))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

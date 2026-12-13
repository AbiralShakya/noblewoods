"""Analytical-vs-ngspice error of characterize_link over full sweeps, per technology.

``run_validation(techs)`` sizes each link with the analytical model, simulates exactly that circuit
in ngspice, and tabulates the relative error of delay and energy per bit, and whether each design that
the analytical model (with the tech's timing guard band) says meets the clock does so in SPICE. It also
reports the LEGACY hiraki95/zhang98 curve fits (silicon/analytical.py) against the current benches.
``python -m silicon.validation`` writes results/silicon_validation.json with its provenance (git commit,
ngspice version, sha256 of every model file) and, per row, the sha256 of the exact netlist simulated, so a
test can tell whether every row still describes the current code and cards without re-running ngspice.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from silicon.links import design_link, link_rate_gbps, resolve_params
from silicon.tech import load_tech

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "silicon_validation.json"
TECHS = ("45nm_freepdk45_vtl", "45nm_ptm", "22nm_ptm", "45nm_legacy")
HW_PRESETS = ROOT / "noblewoods" / "presets" / "hw"
# Sweep grids (validation coverage choices). Wires run to 12 mm, past the longest link a hardware preset derives.
WIRE_LENGTHS_MM = (0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0)
GLOBAL_LENGTHS_MM = (1.0, 3.0, 5.0, 8.0, 10.0, 12.0)
INTERPOSER_LENGTHS_MM = (1.0, 2.0, 4.0, 8.0)
# Extend the nominal geometry grid to cover physically longer fabric routes.
PRESET_WIRE_LENGTHS_MM = GLOBAL_LENGTHS_MM + (14.0, 16.0)
PRESET_INTERPOSER_LENGTHS_MM = INTERPOSER_LENGTHS_MM + (12.0, 16.0, 20.0)
BOND_PITCHES_UM = (1.0, 2.0, 4.0, 10.0, 20.0)
# Sweep-point keys that are bookkeeping, not characterize_link parameters.
META_KEYS = ("preset_link",)


def netlist_sha256(bench: Any) -> str:
    """sha256 of a bench's ngspice text with every included file reduced to its name (checkout- and
    fetch-location-independent; the files' contents are pinned by model_files)."""
    lines = []
    for line in bench.ngspice().splitlines():
        if line.startswith(".include "):
            line = ".include " + Path(line.split(None, 1)[1].strip().strip('"')).name
        lines.append(line)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def model_files(tech: str) -> Dict[str, str]:
    """Every model / cell file a tech's benches include (by file name) -> its sha256 ('missing' if absent)."""
    t = load_tech(tech)
    files = list(t.card.files) + [f for c in t.corners.values() for f in c.card_paths]
    cell = (t.circuits.get("boundary_ff") or {}).get("cell_netlist")
    if cell:
        files.append(cell)
    out = {}
    for f in files:
        p = Path(f)
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
    return out


def provenance(techs: Sequence[str]) -> Dict[str, Any]:
    from silicon.spice_runner import ngspice_version

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"command": "python -m silicon.validation", "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty_silicon": bool(git("status", "--porcelain", "--", "silicon", "noblewoods/backends/fastercap.py",
                                          "data/fastercap")),
            "ngspice": ngspice_version(), "python": platform.python_version(),
            "model_files_sha256": {t: model_files(t) for t in techs}}


def preset_links(tech: str) -> List[Dict[str, Any]]:
    """Characterization inputs for the actual derived links of compiled hardware references."""
    from noblewoods.spec import load_hardware

    wanted = load_tech(tech).name
    out = []
    for path in sorted(HW_PRESETS.glob("*.yaml")):
        hardware = load_hardware(path)
        for name, link in hardware.links.items():
            parameters = link.derived_from
            if not parameters or load_tech(parameters.get("tech", hardware.tech)).name != wanted:
                continue
            physical = {key: value for key, value in parameters.items()
                        if key != "tech" and value is not None}
            out.append({**physical, "preset_link": f"{path.stem}.{name}"})
    return out


def sweep_points(tech: str, include_presets: bool = True) -> List[Dict[str, Any]]:
    """The grid every tech is validated on, plus (include_presets) every link a hardware preset derives from this
    tech, exactly as the preset asks for it, with the preset's layer / kind swept over the grid at its clock."""
    t = load_tech(tech)
    lay = t.roles["semi_global"]
    glob = t.roles.get("global", lay)
    vlo = t.units.fit_vdd_min + 0.5 * (t.vdd_nom - t.units.fit_vdd_min)
    pts: List[Dict[str, Any]] = []
    for L in WIRE_LENGTHS_MM:
        pts.append({"kind": "wire_2d", "layer": lay, "length_mm": L})
    for L in (0.5, 2.0, 5.0):
        pts.append({"kind": "wire_2d", "layer": lay, "length_mm": L, "sizing": "delay_optimal"})
    if glob != lay:
        for L in GLOBAL_LENGTHS_MM:
            pts.append({"kind": "wire_2d", "layer": glob, "length_mm": L})
        pts.append({"kind": "wire_2d", "layer": glob, "length_mm": 8.0, "sizing": "delay_optimal"})
    for L in INTERPOSER_LENGTHS_MM:
        pts.append({"kind": "interposer_25d", "length_mm": L})
    for p in BOND_PITCHES_UM:
        pts.append({"kind": "hybrid_bond_3d", "pitch_um": p})
    for p in (t.microbump.pitch_min_um, t.microbump.pitch_max_um):          # the model's own range
        pts.append({"kind": "microbump_3d", "pitch_um": p})
    for L in (0.5, 2.0, 5.0):
        pts.append({"kind": "wire_2d", "layer": lay, "length_mm": L, "receiver": "strongarm"})
    for p in (2.0, 10.0):
        pts.append({"kind": "hybrid_bond_3d", "pitch_um": p, "receiver": "strongarm"})
    for extra in ({"kind": "wire_2d", "layer": lay, "length_mm": 2.0}, {"kind": "hybrid_bond_3d", "pitch_um": 4.0},
                  {"kind": "interposer_25d", "length_mm": 4.0}):
        pts.append({**extra, "vdd": round(vlo, 3)})
    if include_presets:
        for q in preset_links(tech):
            pts.append(q)
            ctx = {k: v for k, v in q.items() if k in ("clock_ghz", "activity", "vdd", "receiver", "sizing")}
            if q["kind"] == "wire_2d":
                pts += [{"kind": "wire_2d", "layer": q.get("layer", lay), "length_mm": L, **ctx}
                        for L in PRESET_WIRE_LENGTHS_MM]
            elif q["kind"] == "interposer_25d":
                pts += [{"kind": "interposer_25d", "length_mm": L, **ctx} for L in PRESET_INTERPOSER_LENGTHS_MM]
            elif q["kind"] in ("hybrid_bond_3d", "microbump_3d"):
                grid = BOND_PITCHES_UM if q["kind"] == "hybrid_bond_3d" else (t.microbump.pitch_min_um,
                                                                               t.microbump.pitch_max_um)
                pts += [{"kind": q["kind"], "pitch_um": p, **ctx} for p in grid]
    out, seen = [], set()
    for q in pts:                                        # one row per parameter set (the preset-tagged one first)
        key = tuple(sorted((k, v) for k, v in q.items() if k not in META_KEYS))
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out


def analytical_side(tech: str, q: Dict[str, Any]):
    """(resolved params, analytical LinkDesign, the bench characterize_link(calibrate='spice') would simulate)."""
    from silicon.spice_gen import link_bench

    t = load_tech(tech)
    kind = q["kind"]
    p = resolve_params(t, kind, {k: v for k, v in q.items() if k != "kind" and k not in META_KEYS})
    d = design_link(t, kind, p)
    return p, d, link_bench(t, kind, p, d)


def _one(tech: str, q: Dict[str, Any]) -> Dict[str, Any]:
    from silicon.spice_runner import simulate_bench

    from silicon.spice_runner import _analytical_rx_clock

    t = load_tech(tech)
    p, d, bench = analytical_side(tech, q)
    r = simulate_bench(bench)
    a, vdd = float(p["activity"]), float(p["vdd"])
    mux = int(p["mux_ratio"]) if q["kind"] == "serdes" else 1
    clock = float(p["clock_ghz"]) * mux                      # the lane's own clock (SerDes: the line clock)
    rate_sp = link_rate_gbps(t, r.delay_ps, vdd, float(p["clock_margin_ps"]))       # measured delay, no guard
    # Flops (SerDes shift and parallel registers, boundary flops) are not in the bench: as in characterize_link
    # (calibrate='spice'), their clock and leakage from the calibrated flop model are added to the SPICE side, so the
    # error compares the simulated driver / channel / receiver only.
    n_ff = (2 * (2 * mux) if q["kind"] == "serdes" else 0) + (2 if p["include_boundary_ff"] else 0)
    e_ff_clk = d.e_clock_pj - _analytical_rx_clock(t, d)
    p_ff = t.leak_power_uw(n_ff * t.circuit("boundary_ff")["leak_units"], vdd) if n_ff else 0.0
    e_bit_sp = 0.5 * a * r.e_dyn_cycle_pj + r.e_clk_pj + e_ff_clk + d.e_ff_pj
    e_sp = e_bit_sp - d.e_ff_pj + (r.p_leak_uw + p_ff) * (1000.0 / min(rate_sp, clock)) * 1e-6
    e_an = d.e_total_pj - d.e_ff_pj
    return {"tech": tech, **q, "vdd": vdd, "activity": a, "n_rep": d.n_repeaters, "k": round(d.repeater_size, 3),
            "delay_an_ps": d.delay_ps, "delay_spice_ps": r.delay_ps, "delay_err": d.delay_ps / r.delay_ps - 1.0,
            "e_an_pj": e_an, "e_spice_pj": e_sp, "e_err": e_an / e_sp - 1.0,
            "e_clk_spice_pj": r.e_clk_pj, "e_clk_an_pj": d.e_clock_pj,
            # the LinkModel contract figure (fixed + activity x switching, leakage excluded) on both sides, and the
            # leakage that e_an_pj / e_spice_pj add over one bit period
            "e_bit_an_pj": d.e_per_bit_no_leak_pj, "e_bit_spice_pj": e_bit_sp,
            "p_leak_an_uw": d.p_leak_uw, "p_leak_spice_uw": r.p_leak_uw + p_ff,
            "clock_ghz": float(p["clock_ghz"]), "lane_clock_ghz": clock, "guard_frac": d.guard_frac, "rate_an_gbps": d.link_rate_gbps, "rate_spice_gbps": rate_sp,
            "meets_clock_an": d.link_rate_gbps >= clock, "meets_clock_spice": rate_sp >= clock,
            "netlist_sha256": netlist_sha256(bench)}


def delay_excess(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """tech -> receiver family -> largest (SPICE delay / analytical delay - 1): how much too short the analytical
    delay was at worst. The tech's timing.delay_guard must be at least this."""
    out: Dict[str, Dict[str, float]] = {}
    for r in rows:
        fam = "full_swing" if r.get("receiver", "full_swing") in ("full_swing", "serdes") else r["receiver"]
        ex = r["delay_spice_ps"] / r["delay_an_ps"] - 1.0
        cur = out.setdefault(r["tech"], {})
        cur[fam] = max(cur.get(fam, ex), ex)
    return out


def _legacy_fit_rows(tech: str = "45nm_legacy") -> List[Dict[str, Any]]:
    from silicon.analytical import eval_2d_wire_analytical, eval_3d_bond_analytical
    from silicon.spice_runner import simulate_hiraki95, simulate_zhang98

    rows = []
    for rx, sim in (("hiraki95_cs", simulate_hiraki95), ("zhang98_pd", simulate_zhang98)):
        for kind, x in (("2d_wire", 200.0), ("2d_wire", 1000.0), ("2d_wire", 5000.0), ("3d_bond", 4.0)):
            s = sim(kind, x, 1.0, tech=tech)
            a = (eval_2d_wire_analytical(x, 1.0, "M6", rx, 0.25, tech=tech) if kind == "2d_wire"
                 else eval_3d_bond_analytical(x, 1.0, rx, 0.25, tech=tech))
            rows.append({"tech": tech, "receiver": rx, "channel": kind, "param_um": x,
                         "delay_fit_ps": a.delay_ps, "delay_spice_ps": s.delay_ps, "delay_err": a.delay_ps / s.delay_ps - 1,
                         "e_fit_pj": a.e_total_pj, "e_spice_pj": s.e_random_bit_pj, "e_err": a.e_total_pj / s.e_random_bit_pj - 1})
    return rows


def run_validation(techs: Sequence[str] = TECHS, workers: Optional[int] = None,
                   legacy_fits: bool = True, keep_rows: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """Simulate the sweep of `techs`; `keep_rows` (rows of other techs from an earlier run) are kept as they are."""
    jobs = [(t, q) for t in techs for q in sweep_points(t)]
    with ThreadPoolExecutor(max_workers=workers or min(16, (os.cpu_count() or 2))) as ex:
        rows = [r for r in keep_rows if r["tech"] not in techs] + list(ex.map(lambda tq: _one(*tq), jobs))
    out = summarize(rows)
    if legacy_fits:
        out["legacy_fits_vs_current_benches"] = _legacy_fit_rows("45nm_legacy")
    return out


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The table (provenance, rows, per-group maxima, delay excess) for a set of rows."""
    techs = [t for t in TECHS if any(r["tech"] == t for r in rows)]
    summary: Dict[str, Any] = {}
    for t in techs:
        for grp in sorted({(r["kind"], r.get("receiver", "full_swing")) for r in rows if r["tech"] == t}):
            rs = [r for r in rows if r["tech"] == t and (r["kind"], r.get("receiver", "full_swing")) == grp]
            summary[f"{t}/{grp[0]}/{grp[1]}"] = {
                "n": len(rs), "max_abs_delay_err": max(abs(r["delay_err"]) for r in rs),
                "max_abs_energy_err": max(abs(r["e_err"]) for r in rs),
                "n_meet_clock_missed_in_spice": sum(1 for r in rs if r.get("sizing", "meet_clock") == "meet_clock"
                                                    and r["meets_clock_an"] and not r["meets_clock_spice"])}
    return {"provenance": provenance(techs), "rows": list(rows), "summary": summary,
            "delay_excess_by_tech": delay_excess(rows)}


def format_table(res: Dict[str, Any]) -> str:
    lines = [f"{'tech':9s} {'kind':15s} {'rx':10s} {'param':>9s} {'vdd':>5s} {'sizing':13s} {'n':>3s} "
             f"{'delay an/sp ps':>17s} {'err':>7s} {'E an/sp fJ':>17s} {'err':>7s}"]
    for r in res["rows"]:
        par = r.get("length_mm", r.get("pitch_um"))
        unit = "mm" if "length_mm" in r else "um"
        lines.append(f"{r['tech']:9s} {r['kind']:15s} {r.get('receiver', 'full_swing')[:10]:10s} {par:>7g}{unit} "
                     f"{r['vdd']:5.3g} {r.get('sizing', 'meet_clock'):13s} {r['n_rep']:3d} "
                     f"{r['delay_an_ps']:8.1f}/{r['delay_spice_ps']:8.1f} {100 * r['delay_err']:+6.1f}% "
                     f"{1e3 * r['e_an_pj']:8.2f}/{1e3 * r['e_spice_pj']:8.2f} {100 * r['e_err']:+6.1f}%")
    lines.append("summary (max |error| over each sweep):")
    for k, v in res["summary"].items():
        lines.append(f"  {k:42s} n={v['n']:2d} delay {100 * v['max_abs_delay_err']:5.1f}%  energy "
                     f"{100 * v['max_abs_energy_err']:5.1f}%  meet_clock missed in SPICE: "
                     f"{v.get('n_meet_clock_missed_in_spice', '?')}")
    for t, fam in res.get("delay_excess_by_tech", {}).items():
        lines.append(f"  largest SPICE/analytical delay excess {t}: " +
                     ", ".join(f"{k} {100 * v:+.1f}%" for k, v in sorted(fam.items())))
    sa = [r for r in res["rows"] if r.get("receiver") == "strongarm" and "e_clk_spice_pj" in r]
    if sa:
        share = [r["e_clk_spice_pj"] / r["e_spice_pj"] for r in sa]
        lines.append(f"  StrongARM rows: strobe (clock) energy = {100 * min(share):.0f}-{100 * max(share):.0f}% of the "
                     "SPICE energy; it is the calibrated e_clk_pj, so their energy agreement is near-circular")
    for r in res.get("legacy_fits_vs_current_benches", []):
        lines.append(f"  LEGACY FIT {r['receiver']:11s} {r['channel']} {r['param_um']:g}: delay {100 * r['delay_err']:+6.1f}% "
                     f"energy {100 * r['e_err']:+6.1f}%")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """`python -m silicon.validation` re-runs every tech; `python -m silicon.validation <tech> ...` re-runs those and
    keeps the other techs' rows of the existing table (provenance then describes the new run)."""
    import sys

    only = list(sys.argv[1:] if argv is None else argv)
    if only and RESULTS.is_file():
        res = run_validation(only, keep_rows=json.loads(RESULTS.read_text())["rows"])
    else:
        res = run_validation(only or TECHS)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1, default=str))
    print(format_table(res))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()

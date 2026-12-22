"""Package ladder and FPnew-bank sweep on the two general 45 nm chips (docs/results/package_ladder.md).

Same model (Qwen4-35B-A3B decode, 4k context), same compute architecture; only the package changes:

  1 interposer   2.5D interposer, HBM4 beside the die                       (package.kind interposer_25d)
  2 hybrid_sram  + a 64 MiB SRAM die hybrid-bonded on top, recurrent state pinned there (hybrid_bond_3d)
  3 stacked_hbm  HBM4 stacked on logic through 50 um microbumps, bank-local delivery, HBM4 pins (microbump_3d)
  4 wide_io      as 3, with the wide-I/O knob at the largest signal fraction the die-area check accepts
  5 four_chips   four identical chips on one interposer, UCIe-class ring, tensor parallel 4 (interposer_4chip)

Chips: nw45_final (examples/chips/nw45_final.yaml, evaluated through its chip spec) and final_45nm (the logic
generator's defaults plus the pipelined dividers and port converters, evaluated as a plain design, which is
examples/process_packs/final_45nm.yaml; check with ``python tools/package_ladder.py check-final45``).

Every number comes from one full simulator run; each run is written to OUT/<key>.json with its key.
usage:
  python tools/package_ladder.py probe-wide-io            # largest accepted signal fraction per chip
  python tools/package_ladder.py run KEY [KEY ...]        # run points (keys: see ``list``)
  python tools/package_ladder.py list
  python tools/package_ladder.py table                    # build docs/results/package_ladder.{json,md}
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "tests/fixtures/hf_configs/qwen4_35b_a3b/config.json"
CONTEXT = 4096
OUT = Path(os.environ.get("LADDER_OUT", "/tmp/ladder-v1/runs"))
RESULTS = REPO / "docs/results"

# Wide-I/O inputs other than the signal fraction (the same as docs/predictions/stacked_dram_delivery.md's
# measured run): HBM4 8 Gb/s pins (JEDEC JESD270-4) and a DRAM core of 8.192 TB/s per stack, SMLA's ~4x
# multi-layer access on the HBM4 core (Lee et al., ACM TACO 12(4) 2015): an extrapolation, labelled.
WIDE_IO = {"lane_rate_gbps": 8, "core_bandwidth": "8.192TB/s",
           "source": "Package ladder rung 4: the signal fraction is the largest the logic die's area check accepts "
                     "(tools/package_ladder.py probe-wide-io).",
           "assumptions": {"core_bandwidth": "SMLA ~4x multi-layer access on the 2.048 TB/s HBM4 core (Lee et al., "
                                             "ACM TACO 12(4) 2015): an extrapolation, not a built part.",
                           "signal_fraction": "The largest value on a 0.005 grid that the die-area check accepts."},
           # Standby of the added pins (vlsr.wide_io lane_standby; docs/results/packaging_gaps.md section 3):
           # the declared 2,048-DQ stack keeps its HBM standby; each added DQ draws a clocked DRAM standby per DQ.
           "lane_standby": {"w_per_added_dq": 1.8 * 1.2e-3 / 16 + 1.05 * 16e-3 / 16 + 0.9 * 0.25e-3 / 16,
                            "source": "Micron LPDDR5 Y31M Rev A Table 9 (x16, 6400 Mb/s, WT; vlsr/presets/memory/"
                                      "dram_published_energy.yaml micron_y31m_lpddr5): IDD2N = 1.8 V x 1.2 mA + 1.05 V x "
                                      "16 mA + 0.9 V x 0.25 mA = 19.2 mW per 16 DQ, clocked precharged standby of the "
                                      "whole die per DQ (an upper bound for an added pin's share)"}}

RUNGS = ("interposer", "hybrid_sram", "stacked_hbm", "wide_io", "four_chips")
KIND = {"interposer": "interposer_25d", "hybrid_sram": "hybrid_bond_3d", "stacked_hbm": "microbump_3d",
        "wide_io": "microbump_3d", "four_chips": "interposer_4chip"}


def wide_io_fractions():
    p = RESULTS / "package_ladder_wide_io_probe.json"
    return json.loads(p.read_text())["largest_accepted"] if p.exists() else {}


def spec(chip: str, rung: str, thermal: str, banks: int = 1, fraction=None) -> dict:
    """The chip spec of one point. ``thermal``: 'fixed25' (every die at 25 C) or 'solved' (HotSpot)."""
    if chip == "nw45":
        s = yaml.safe_load((REPO / "examples/chips/nw45_final.yaml").read_text())
    else:
        # final_45nm: the interposer design with two HBM4 stacks, 64 pipelined dividers, 128 port converters, the
        # 7.25 mm controller route and prefetch on.
        s = {"chip": "final_45nm", "base": "design:interposer_25d", "process": {"node": "nangate45"},
             "compute": {"special_units": {"pipelined_divider": {"count": 64}, "port_converters": {"count": 128}}},
             "memory": {"hbm": {"generation": "hbm4", "stacks": 2}}, "floorplan": {"controller_length_mm": 7.25},
             "choices": {"weight_prefetch": "on"}}
    s["package"] = {**(s.get("package") or {}), "kind": KIND[rung]}
    mem = s.setdefault("memory", {})
    hbm = mem.setdefault("hbm", {})
    if rung == "hybrid_sram":
        mem["placement"] = [{"class": "recurrent_state", "level": "stacked"}]
    if rung in ("stacked_hbm", "wide_io"):
        hbm["bank_mapping"] = "nearest"
        # The 7.25 mm controller route is the 2.5D die's edge route. A stated die controller length overrides the
        # geometric route of a stack bonded on top (fabric._add_delivery), so the stacked rungs leave it derived:
        # the route then comes from the stack geometry and bank_mapping (vlsr.stacked_delivery).
        s.pop("floorplan", None)
    if rung == "wide_io":
        f = fraction if fraction is not None else wide_io_fractions()[chip]
        hbm["wide_io"] = {**copy.deepcopy(WIDE_IO), "signal_fraction": f}
    if banks != 1:
        s.setdefault("compute", {}).setdefault("vector", {})["banks_per_array"] = banks
    if thermal == "fixed25":
        s["thermal"] = {"mode": "fixed", "junction_c": 25}
    s["chip"] = f"{s['chip']}-{rung}"
    return s


def key(chip, rung, batch, thermal, banks=1):
    return f"{chip}_{rung}_b{batch}_{thermal}" + (f"_vb{banks}" if banks != 1 else "")


def points():
    out = {}
    for chip in ("nw45", "f45"):
        for rung in RUNGS:
            for b in (1, 16):
                for th in ("fixed25", "solved"):
                    out[key(chip, rung, b, th)] = (chip, rung, b, th, 1)
    for banks in (2, 4):
        for b in (1, 16):
            for th in ("solved", "fixed25"):
                out[key("nw45", "interposer", b, th, banks)] = ("nw45", "interposer", b, th, banks)
    return out


def _bound(ops):
    b = defaultdict(float)
    for o in ops:
        b[str(o.get("bound_by"))] += o["time_s"]
    return dict(b)


def run_point(k):
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import _ops, design_document
    import vlsr.packaging_compare as pc

    chip, rung, batch, thermal, banks = points()[k]
    s = spec(chip, rung, thermal, banks)
    t0 = time.time()
    compiled = compile_chip(s)
    if chip == "nw45":
        row = compiled.evaluate(str(MODEL), batch, CONTEXT, keep_ops=True)
        ops = row.pop("ops", None) or []
        prov = row.pop("provenance", {}) or {}
        rec = {k_: row.get(k_) for k_ in ("feasible", "tokens_per_s", "energy_j_per_token", "step_time_s", "error",
                                          "energy_j_per_token_by_component", "unverified", "nominal_tokens_per_s",
                                          "thermal")}
        rec["power_w"] = prov.get("power_w")
        rec["warnings"] = prov.get("warnings")
    else:
        design = design_document(compiled, str(MODEL), batch, CONTEXT)
        d = OUT / "designs"
        d.mkdir(parents=True, exist_ok=True)
        # The mapping is written next to the packaging designs' own folder layout: no relative paths remain.
        path = d / f"{k}.yaml"
        path.write_text(yaml.safe_dump(design, sort_keys=False))
        row = pc.evaluate_point(str(path), "decode", "shared", None, batch, keep_ops=True)
        ops = _ops({"ops": row.pop("ops", None) or []})
        rec = {k_: row.get(k_) for k_ in ("feasible", "tokens_per_s", "energy_j_per_token", "step_time_s", "error",
                                          "energy_j_per_token_by_component", "unverified_reasons",
                                          "nominal_tokens_per_s", "thermal", "power_w_per_rank", "active_ranks",
                                          "bottleneck")}
    from vlsr.mappers.base import is_available
    rec.update(engine=os.environ.get("LADDER_ENGINE", "ladder-v1"),
               contraction_mapper="accelforge" if is_available("accelforge") else "analytic")
    rec.update(key=k, chip=chip, rung=rung, batch=batch, context=CONTEXT, thermal_mode=thermal, banks_per_array=banks,
               spec=s, spec_hash=compiled.hash, wall_s=time.time() - t0, bound_s=_bound(ops),
               ops_time_s=sum(o["time_s"] for o in ops))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{k}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({x: rec.get(x) for x in ("key", "feasible", "tokens_per_s", "energy_j_per_token", "wall_s")},
                     default=str), flush=True)


def probe_wide_io():
    """Bisect the largest signal fraction (0.005 grid) whose compiled design passes the die-area check."""
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import inspect

    found, log = {}, {}
    for chip in ("nw45", "f45"):
        def ok(f):
            try:
                inspect(compile_chip(spec(chip, "wide_io", "solved", fraction=f)), str(MODEL))
                return True, None
            except Exception as e:      # the compile refusal names the area check
                return False, f"{type(e).__name__}: {str(e)[:400]}"
        lo, hi, trials = 0.005, 1.0, []
        good, why = ok(lo)
        trials.append((lo, good, why))
        if not good:
            found[chip] = None; log[chip] = trials; continue
        good, why = ok(hi); trials.append((hi, good, why))
        if good:
            found[chip] = hi; log[chip] = trials; continue
        while round((hi - lo) / 0.005) > 1:
            mid = round(round((lo + hi) / 2 / 0.005) * 0.005, 3)
            good, why = ok(mid); trials.append((mid, good, why))
            lo, hi = (mid, hi) if good else (lo, mid)
        found[chip] = lo; log[chip] = trials
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "package_ladder_wide_io_probe.json").write_text(json.dumps(
        {"largest_accepted": found, "grid": 0.005, "trials": log, "wide_io_inputs": WIDE_IO}, indent=1))
    print(json.dumps(found))


def check_final45():
    """The rung-1 final_45nm design mapping against examples/process_packs/final_45nm.yaml (hardware sections)."""
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import design_document
    d = design_document(compile_chip(spec("f45", "interposer", "solved")), str(MODEL), 16, CONTEXT)
    ref = yaml.safe_load((REPO / "examples/process_packs/final_45nm.yaml").read_text())
    a, b = copy.deepcopy(d["hardware"]), copy.deepcopy(ref["hardware"])
    a.pop("clock_domains", None)
    for h in (a, b):
        h.pop("name", None); h.pop("source", None)
        for die in h["dies"]:
            die.pop("source", None)
        for circuit in h["logic"].get("vector_circuits", {}).values():
            circuit.pop("source", None); circuit.pop("layout", None)     # provenance, not model inputs
    diff = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
    print("hardware sections that differ:", diff or "none")
    print("options:", d.get("options"), "| reference:", ref.get("options"))


GROUPS = ("compute", "sram", "hbm_devices", "controllers", "links_buses", "clock", "static", "other")
SRAM_LEVELS = ("local", "sram", "stacked")


def group(component):
    c = component
    if c.startswith("static") :
        return "static"
    if c.startswith("clock:"):
        return "clock"
    if c.startswith("compute"):
        return "compute"
    if c.startswith("memory_controller"):
        return "controllers"
    if c.startswith("memory:"):
        return "sram" if c.split(":")[1] in SRAM_LEVELS else "hbm_devices"
    if c.startswith(("link:", "network", "collective", "clock crossing")):
        return "links_buses"
    return "other"


def table(dirs=None):
    """Rows from each run folder in ``dirs`` (default OUT), labelled with the engine and contraction mapper."""
    rows = []
    for out in [Path(d) for d in (dirs or [OUT])]:
        rows.extend(_rows(out))
    _write_table(rows)


def _rows(out):
    rows = []
    # Ladder points first, then labelled sensitivity runs kept beside them (e.g. *_route725: the stacked rungs
    # with the chips' stated 7.25 mm controller route instead of the stack-geometry route).
    extras = sorted(p.stem for p in out.glob("*.json") if p.stem not in points() and p.stem != "table")
    for k in [*points(), *extras]:
        p = out / f"{k}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        comp = r.get("energy_j_per_token_by_component") or {}
        split = dict.fromkeys(GROUPS, 0.0)
        for c, j in comp.items():
            split[group(c)] += j
        bound = sorted((r.get("bound_s") or {}).items(), key=lambda kv: -kv[1])
        th = r.get("thermal") or {}
        step = r.get("ops_time_s") or 0.0
        rows.append({
            "key": k, "chip": r["chip"], "run_key": r.get("key"),
            "engine": r.get("engine", "ladder-v1"), "contraction_mapper": r.get("contraction_mapper", "accelforge"), "rung": r["rung"], "batch": r["batch"], "thermal_mode": r["thermal_mode"],
            "banks_per_array": r["banks_per_array"], "feasible": r.get("feasible"), "error": r.get("error"),
            "tokens_per_s": r.get("tokens_per_s"), "nominal_tokens_per_s": r.get("nominal_tokens_per_s"),
            "j_per_token": r.get("energy_j_per_token"), "step_time_s": r.get("step_time_s"),
            "peak_tj_c": th.get("peak_tj_c"), "peak_die": th.get("peak_die"), "thermal_status": th.get("status"),
            "bound_top": [[b, t * 1e3, t / step if step else None] for b, t in bound[:4]],
            "energy_split_j_per_token": split if comp else None,
            "energy_j_per_token_by_component": comp or None, "spec_hash": r.get("spec_hash"),
            "source": str(p.resolve().relative_to(REPO)) if p.resolve().is_relative_to(REPO) else str(p)})
    return rows


def _write_table(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "package_ladder.json").write_text(json.dumps({"model": str(MODEL.relative_to(REPO)), "context": CONTEXT,
                                                            "rows": rows}, indent=1, default=str))
    def f(x, d=3):
        return "-" if x is None else f"{x:.{d}g}" if isinstance(x, float) else str(x)
    lines = ["| key | engine / mapper | tok/s | J/token | peak C | bound (top 2, ms) | compute | SRAM | HBM dev | ctrl | links/bus | clock | static | other |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        sp = r["energy_split_j_per_token"] or {}
        tps = r["tokens_per_s"] if r["feasible"] else None
        why = "" if r["feasible"] else f" ({'unverified' if r['feasible'] is None else 'refused'})"
        bt = "; ".join(f"{b} {t:.3g}" for b, t, _ in r["bound_top"][:2])
        lines.append(f"| `{r['key']}`{why} | {r['engine']} / {r['contraction_mapper']} | {f(tps, 4)} | {f(r['j_per_token'], 4)} | {f(r['peak_tj_c'], 3)} | {bt} | "
                     + " | ".join(f(sp.get(g), 3) for g in GROUPS) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        print("\n".join(points()))
    elif cmd == "run":
        for k in sys.argv[2:]:
            run_point(k)
    elif cmd == "probe-wide-io":
        probe_wide_io()
    elif cmd == "table":
        table(sys.argv[2:] or None)
    elif cmd == "check-final45":
        check_final45()
    else:
        raise SystemExit(__doc__)

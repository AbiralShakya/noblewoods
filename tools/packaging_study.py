"""Package ladder and chiplet split on nw45_vlsr and nw7_vlsr (docs/results/packaging_split.md).

  python tools/packaging_study.py list
  python tools/packaging_study.py run KEY [KEY ...]     # one full run each, written to docs/results/packaging_split_runs/
  python tools/packaging_study.py table                 # docs/results/packaging_split.json and the tables

A key is <chip>_<package>_b<batch>_<heat>: heat is fixed25 (every die at 25 C), solved (HotSpot, the engine's
heat-removal budget at its 35 C inlet) or cool (the same with a 25 C inlet).
Packages: one (2.5D interposer), split2/4/8 (vlsr.chiplets), split4l64 (64 lanes a port), split4siif (on-wafer wires),
sram (64 MiB hybrid-bonded SRAM holding the recurrent state), stack (HBM on logic, 50 um microbumps), bond (the same
on 9 um hybrid bonds, hypothetical), wide (as stack, the widest interface that fits), onio (shared SRAM and HBM
interfaces moved to a second die bonded under the compute die), stacks4 (2.5D with four HBM stacks instead of two),
sram512 (as sram, 512 MiB, 7 nm only), sramw and sram512w (the SRAM die at its unshrunk 840 mm2).
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
MODEL = REPO / "examples/chips/qwen4_35b_a3b_config.json"
OUT = REPO / "docs/results/packaging_split_runs"
CHIPS = ("nw45_vlsr", "nw7_vlsr")
PACKAGES = ("one", "split2", "split4", "split8", "split4l64", "split4siif", "sram", "stack", "bond", "wide", "onio",
            "stacks4", "sram512", "sramw", "sram512w")
PROBE = REPO / "docs/results/packaging_split_wide_probe.json"


def wide_io(fraction):
    from tools.package_ladder import WIDE_IO
    w = copy.deepcopy(WIDE_IO)
    w["source"] = "The largest signal fraction the logic die's area check accepts (tools/packaging_study.py probe)."
    return {**w, "signal_fraction": fraction}


def spec(chip, package, heat, fraction=None):
    """(chip spec, chiplets, lanes a port) of one point."""
    s = yaml.safe_load((REPO / f"examples/chips/{chip}.yaml").read_text())
    if heat == "fixed25":
        s["thermal"] = {"mode": "fixed", "junction_c": 25}
    dies, lanes = 1, 256
    hbm = s["memory"]["hbm"]
    if package.startswith("split"):
        dies = int(package[5])
        if package.endswith("l64"):
            lanes = 64
        if package.endswith("siif"):
            s["package"]["technology"] = "wafer_scale"
    elif package.startswith("sram"):
        size = package[4:]
        s["package"]["kind"] = "hybrid_bond_3d"
        s["memory"]["placement"] = [{"class": "recurrent_state", "level": "stacked"}]
        if chip == "nw7_vlsr" or size:                    # the engine shrinks only the compute die: state the other one
            s["base"] = "design:hybrid_bond_3d"
            s["overrides"] = {"hardware.dies.sram_die.area_mm2": 840 if size.endswith("w") else 201.6}
            size = size.rstrip("w")
        if size:
            s["overrides"]["hardware.tiers.stacked.size"] = f"{size}MiB"
    elif package == "onio":
        s["base"], s["package"]["kind"] = "design:compute_on_io", "compute_on_io"
        if chip == "nw7_vlsr":                            # the 45 nm window does not fit the smaller compute die
            s["overrides"] = {"hardware.carrier_link.window_mm2": 50, "hardware.dies.io_die.area_mm2": 202}
    elif package == "stacks4":
        hbm["stacks"] = 4
    elif package in ("stack", "bond", "wide"):
        s["package"]["kind"] = "microbump_3d"
        s["floorplan"].pop("controller_length_mm")        # the route comes from the stack's position on the die
        hbm["bank_mapping"] = "nearest"
        if package == "bond":
            s["base"] = "design:microbump_3d"
            s["overrides"] = {"hardware.attachments.hbm_bump.kind": "hybrid_bond_3d",
                              "hardware.attachments.hbm_bump.pitch_um": 9}
        if package == "wide":
            hbm["wide_io"] = wide_io(fraction or json.loads(PROBE.read_text())[chip]["fraction"])
    s["chip"] = f"{chip}-{package}"
    return s, dies, lanes


def run(key):
    from vlsr.chiplets import evaluate
    from vlsr.chipspec import compile_chip
    chip, package, batch, heat = parse(key)
    s, dies, lanes = spec(chip, package, heat)
    t0 = time.time()
    compiled = compile_chip(s)
    with tempfile.TemporaryDirectory() as folder:
        if heat == "cool":                                # the inlet is a design-file field, not a chip-file one
            source = compiled.base_path.with_name(f"{compiled.design_edits['package_kind']}.yaml")
            design = yaml.safe_load(source.read_text())
            design["hardware"]["thermal"]["ambient_c"] = 25
            path = Path(folder) / source.name
            path.write_text(yaml.safe_dump(design, sort_keys=False))
            compiled = replace(compiled, base_path=path)
        r = evaluate(compiled, str(MODEL), batch, 4096, dies, lanes=lanes)
    power = r.get("provenance", {}).get("power_w")
    keep = ("feasible", "error", "unverified", "nominal_tokens_per_s", "tokens_per_s", "energy_j_per_token", "step_time_s", "energy_j_per_token_by_component",
            "bound_s", "dies", "interposer_outline_mm2", "thermal", "contraction_mapper", "engine_behaviour")
    rec = {"key": key, "chip": chip, "package": package, "batch": batch, "heat": heat, "chiplets": dies, "lanes": lanes,
           **{k: r.get(k) for k in keep}, "power_w": power, "spec": s, "wall_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{key}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    t = rec["thermal"] or {}
    print(key, rec["tokens_per_s"], rec["energy_j_per_token"], t.get("peak_die"), t.get("peak_tj_c"),
          str(rec["error"] or "")[:300], rec["wall_s"], flush=True)


def parse(key):
    head, batch, heat = key.rsplit("_", 2)
    chip, package = head.rsplit("_", 1)
    if chip not in CHIPS or package not in PACKAGES or heat not in ("fixed25", "solved", "cool"):
        raise SystemExit(f"unknown point {key}")
    return chip, package, int(batch[1:]), heat


def points():
    return [f"{c}_{p}_b{b}_{h}" for c in CHIPS for p in PACKAGES for b in (1, 16) for h in ("fixed25", "solved")]


def probe():
    """The largest signal fraction (0.005 grid) whose compiled hardware passes the die-area check."""
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import inspect
    out = {}
    for chip in CHIPS:
        def fits(f):
            try:
                inspect(compile_chip(spec(chip, "wide", "fixed25", f)[0]), str(MODEL))
                return True, None
            except Exception as e:
                return False, f"{type(e).__name__}: {str(e)[:300]}"
        lo, hi = 9, 200                                   # 0.045 is the first step wider than HBM4's own 2,048 pins
        ok, why = fits(lo * 0.005)
        if not ok:
            out[chip] = {"fraction": None, "next_refused": why}
            continue
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok, reason = fits(mid * 0.005)
            lo, hi, why = (mid, hi, why) if ok else (lo, mid, reason)
        out[chip] = {"fraction": round(lo * 0.005, 3), "next_refused": why}
    PROBE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "list":
        print("\n".join(points()))
    elif cmd == "run":
        for k in sys.argv[2:]:
            run(k)
    elif cmd == "probe":
        probe()
    elif cmd == "table":
        from tools.packaging_table import main
        main()
    else:
        raise SystemExit(__doc__)

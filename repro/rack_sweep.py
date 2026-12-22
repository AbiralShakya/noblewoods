"""Regenerate the published rack sweeps: data/rack/sweep_<chip>_<phase>.json, one row per model, plan and chip count.

usage (from the repository root, with AccelForge; chips without a fixed temperature also need HotSpot):

    python repro/rack_sweep.py examples/chips/nw45_final_fast.yaml decode
    python repro/rack_sweep.py examples/chips/nw45_final_fast.yaml prefill --batch 1

Each sweep splits a one-chip step of the full simulator, kept in data/rack/one_chip.json under a key that names the
contents of the chip and model files, the mapper and the engine behaviour. A missing step is simulated, which takes from
a minute to half an hour. The steps are independent: ``--model NAME --baseline-only`` computes one, and several such
processes can fill the same store at once."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlsr import rack, strict_json  # noqa: E402

MODELS = {"Qwen4-35B-A3B": "qwen4_35b_a3b_config.json", "Qwen3-8B": "qwen3_8b_config.json"}
PLANS = [("nv4_a100", "tp", "ring"), ("dgx_h100_nvswitch", "tp", "ring"), ("dgx_h100_nvswitch", "tp", "tree"),
         ("dgx_h100_nvswitch", "tp", "switch"), ("dgx_h100_nvswitch", "tp", "auto"), ("nvl72", "tp", "ring"),
         ("nvl72", "tp", "tree"), ("nvl72", "tp", "switch"), ("nvl72", "tp", "auto"), ("dgx_h100_nvswitch", "ep", "ring"),
         ("nvl72", "ep", "ring"), ("dgx_h100_nvswitch", "pp", "ring"), ("nvl72", "dp", "ring")]
CONTEXT = 4096


def plan_rows(label, shape, one):
    """Every plan and chip count of one model, from its one-chip step."""
    rows = []
    for topology, strategy, algorithm in PLANS:
        for n in rack.SWEEP_GPUS:
            where = rack.topology_for(n, topology)
            try:
                if where is None:
                    raise ValueError("topology does not hold N")
                row = rack.rack(shape, one, n, where, strategy, algorithm)
            except ValueError as error:
                row = {"gpus": n, "topology": topology, "strategy": strategy, "algorithm": algorithm, "skipped": str(error)}
            rows.append({**row, "model_label": label})
    return rows


def write_rows(name, rows):
    path = ROOT / "data" / "rack" / name
    rack.write_atomic(path, strict_json.dumps(rows, indent=1) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("chip", help="chip spec YAML")
    p.add_argument("phase", choices=("decode", "prefill"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--model", choices=MODELS, action="append", help="only this model (default: all)")
    p.add_argument("--baseline-only", action="store_true", help="simulate the one-chip step and stop")
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "rack" / "one_chip.json")
    a = p.parse_args(argv)
    if a.model and not a.baseline_only:
        p.error("--model: a published sweep holds every model; use it with --baseline-only")
    rows = []
    for label in a.model or MODELS:
        model = str(ROOT / "examples" / "chips" / MODELS[label])
        one = rack.chip_baseline(model, a.chip, batch=a.batch, context=CONTEXT, phase=a.phase, cache=a.cache)
        if not one["feasible"]:
            raise SystemExit(f"{label} on {a.chip}: {one['infeasible']}")
        energy = one["energy_j_per_step"]
        print(f"{label}, {Path(a.chip).stem}, {a.phase}, batch {a.batch}: {one['step_s'] * 1e3:.3f} ms, "
              + (f"{energy / one['tokens_per_step']:.4g} J/token" if energy else "no chip energy"), flush=True)
        if not a.baseline_only:
            rows += plan_rows(label, rack.model_shape(model, one.get("activation_format")), one)
    if rows:
        write_rows(f"sweep_{Path(a.chip).stem}_{a.phase}.json", rows)


if __name__ == "__main__":
    main()

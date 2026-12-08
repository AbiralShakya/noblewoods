"""Command-line interface for noblewoods architecture, packaging, and Pareto sweeps."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from arch.tile import ExternalMemoryTier
from workloads.models import from_cuda_graph_json
from workloads.roofline_bridge import solve_pareto_accelerators

_BUILTIN_ARCHS = {"dense_3b", "inkling_2_mini", "qwen4_35b_a3b"}


def _format_pareto_summary(res: Dict[str, Any]) -> str:
    """Format a concise terminal summary of constrained Pareto results."""
    lines: List[str] = [
        f"noblewoods Pareto | model={res['arch']} tier={res['memory_tier']} "
        f"cap={res['max_power_density_w_mm2']:.2f} W/mm2 tpot<={res['max_tpot_ms']:.1f} ms "
        f"die={res['footprint_budget_mm2']} mm2",
        f"Feasible: {res['n_feasible']}/{res['n_total']} "
        f"(thermal_viol={res['n_thermal_violations']}, sla_viol={res['n_sla_violations']}, "
        f"pareto_pts={len(res['pareto_frontier'])})",
    ]
    best = res.get("best_overall_tok_per_j")
    if best:
        lines.append(
            f"Best Tok/J: {best['topology']} ({best['layout_pattern']}) "
            f"phi={best['logic_fraction_phi']:.2f} Vdd_c={best['vdd_core']:.2f}V "
            f"Vdd_l={best['vdd_link']:.2f}V B={best['batch_size']} -> "
            f"{best['tokens_per_joule']:.2f} Tok/J, {best['tokens_per_sec']:.1f} Tok/s, "
            f"TPOT={best['tpot_ms']:.2f} ms, {best['power_density_w_mm2']:.3f} W/mm2"
        )
    else:
        lines.append("Best Tok/J: NONE (no feasible design under thermal & SLA constraints)")

    for topo, stats in res["best_by_topology"].items():
        b_tj = stats.get("best_tok_per_j")
        if b_tj:
            lines.append(
                f"  - {topo:14s}: {stats['n_feasible']:3d}/{stats['n_total']} feasible | "
                f"best={b_tj['tokens_per_joule']:.2f} Tok/J, {b_tj['tokens_per_sec']:.1f} Tok/s, "
                f"{b_tj['power_density_w_mm2']:.3f} W/mm2"
            )
        else:
            lines.append(
                f"  - {topo:14s}: 0/{stats['n_total']} feasible "
                f"(therm_viol={stats['n_thermal_violations']}, sla_viol={stats['n_sla_violations']})"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level noblewoods CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="noblewoods",
        description="45nm BSIM4-to-Dual-Roofline AI hardware & packaging co-design CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_par = sub.add_parser(
        "pareto",
        help="Run thermally- and SLA-constrained 2D/2.5D/3D packaging Pareto sweep",
    )
    p_par.add_argument(
        "--model",
        required=True,
        help="Built-in arch (dense_3b, inkling_2_mini, qwen4_35b_a3b) or path to CUDA-graph JSON",
    )
    p_par.add_argument(
        "--memory-tier",
        default="dram_3d_stacked",
        choices=("none_on_die", "hbm_25d_interposer", "dram_3d_stacked", "off_chip_lpddr_dram"),
        help="External memory spill tier (default: dram_3d_stacked)",
    )
    p_par.add_argument(
        "--thermal-cap",
        type=float,
        default=0.85,
        help="Max steady-state power density in W/mm^2 (default: 0.85 air-cooled)",
    )
    p_par.add_argument(
        "--tpot-ms",
        type=float,
        default=15.0,
        help="Max step/TPOT latency SLA in ms (default: 15.0)",
    )
    p_par.add_argument("--seq-len", type=int, default=4096, help="Sequence length (default: 4096)")
    p_par.add_argument(
        "--footprint-mm2",
        type=float,
        default=100.0,
        help="Iso-die footprint budget in mm^2 (default: 100.0)",
    )
    p_par.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write full Pareto JSON output",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ``noblewoods``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pareto":
        custom_model = None
        arch_name = args.model
        if args.model not in _BUILTIN_ARCHS:
            model_path = Path(args.model)
            if not model_path.exists():
                parser.error(
                    f"--model must be one of {sorted(_BUILTIN_ARCHS)} or an existing JSON file: {args.model}"
                )
            custom_model = from_cuda_graph_json(model_path)
            arch_name = custom_model.name

        tier: ExternalMemoryTier = args.memory_tier
        res = solve_pareto_accelerators(
            arch=arch_name,
            memory_tier=tier,
            max_power_density_w_mm2=args.thermal_cap,
            max_tpot_ms=args.tpot_ms,
            seq_len=args.seq_len,
            footprint_budget_mm2=args.footprint_mm2,
            custom_model=custom_model,
        )
        print(_format_pareto_summary(res))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

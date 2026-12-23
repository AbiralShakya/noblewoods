"""Solve the local steady-state leakage balance on its characterized temperature domain."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import math

from vlsr._resources import resource_path
from vlsr.presets.tile_derivations import SRAM_JUNCTION_C

# HotSpot emits centikelvin. Use two print units for the temperature residual.
TEMPERATURE_TOL_C = 0.02
POWER_REL_TOL = 1e-4
POWER_ACCOUNTING_TOL = 1e-12
MAX_ITERATIONS = 20


def normalized_upper_curve(curves, reference_c):
    """Pointwise upper envelope of the sampled log-linear corner responses."""
    low = max(curve[0][0] for curve in curves)
    high = min(curve[-1][0] for curve in curves)
    temperatures = sorted({reference_c, *(t for curve in curves for t, _ in curve if low <= t <= high)})
    references = [at_temperature(curve, reference_c) for curve in curves]
    return tuple((t, max(at_temperature(curve, t) / baseline for curve, baseline in zip(curves, references)))
                 for t in temperatures)


def sram_curve(reference_c=SRAM_JUNCTION_C):
    from vlsr.techpack import data_file

    return _sram_curve(str(data_file("openram.temperature_leakage")), reference_c)


@lru_cache
def _sram_curve(path_str, reference_c):
    data = json.loads(Path(path_str).read_text())
    macro = data["runs"]["freepdk45_w32_d256_b1_1rw_spice"]
    points = tuple(sorted((float(t), float(w)) for t, w in macro["leakage_w_by_temp_c"].items()))
    samples = macro.get("characterized_curves", {})
    if not samples:
        return points, data["source"]
    curves = [tuple(sorted((float(t), float(w)) for t, w in sample["leakage_w_by_temp_c"].items()))
              for sample in samples.values()]
    # Leakage rises with temperature. Two of the five sampled macros (0.9 V, and the slow corner) draw 10 and 13 mW, 120 to 150 times the typical one, and less as they warm: current
    # through cells or gates that stand halfway, not leakage. They made SRAM leak 1.17 times as much at 25 C as at 50 C, where the other three give 0.76 to 0.81.
    curves = [curve for curve in curves if all(low <= high for (_, low), (_, high) in zip(curve, curve[1:]))]
    # The stage ledger supplies its own absolute SRAM watts at its reference.
    # Transferring the sampled macro envelope supplies only a temperature ratio.
    return normalized_upper_curve(curves, reference_c), data["source"]


def logic_curve():
    from vlsr.techpack import data_file

    return _logic_curve(str(data_file("openroad.logic_temperature_leakage")))


@lru_cache
def _logic_curve(path_str):
    data = json.loads(Path(path_str).read_text())
    states = tuple({float(t): w for t, w in row.items()} for row in data["cells"].values())
    reference = data["reference_c"]
    # The largest normalized response limits the extrapolation across the
    # sampled boundary-cell states. Other cells can fall outside this sample.
    points = tuple((t, max(state[t] / state[reference] for state in states)) for t in sorted(states[0]))
    return points, reference, data["source"]


def at_temperature(points, temperature):
    for (t0, p0), (t1, p1) in zip(points, points[1:]):
        if t0 <= temperature <= t1:
            return p0 * math.exp(math.log(p1 / p0) * ((temperature - t0) / (t1 - t0)))
    raise ValueError(f"temperature {temperature:g} C is outside the characterized leakage range")


def balance(solve, fixed, terms, *, extra_heat=None):
    """Bound all fixed points of the local leakage laws in their sampled domain.

    Terms are independently injected into their own block; static watts are
    replaced at the solver boundary. A passive conduction solve is monotone in
    power, even when a sampled leakage law reverses slope. Include its interior
    knots when bounding power over a temperature bracket. An optional
    monotone loss law sees the placed load after leakage and adds heat once.
    """
    blocks = sorted({block for _, block, *_ in terms})

    def inject(temperatures, side):
        power = dict(fixed)
        leakage = defaultdict(float)
        for component, block, reference_w, reference_c, curve in terms:
            lo, hi = curve[0][0], curve[-1][0]
            left, right = (lo, hi) if temperatures is None else (
                min(hi, max(lo, field[block])) for field in temperatures)
            bounds = [at_temperature(curve, left), at_temperature(curve, right)]
            bounds.extend(watts for t, watts in curve if left < t < right)
            relative = (min(bounds) if side == "cold" else max(bounds)) / at_temperature(curve, reference_c)
            w = reference_w * relative
            power[block] = power.get(block, 0.0) + w
            leakage[component] += w
        extra = extra_heat(power) if extra_heat else {}
        for block, watts in extra.items():
            power[block] += watts
        return power, dict(leakage), extra

    evaluations = 0
    if not terms:
        power, _, extra = inject(None, "warm") if extra_heat else (fixed, {}, {})
        result = solve(power)
        evaluations += 1
        return result, {}, {"status": "fixed leakage inputs", "iterations": int(), "solve_evaluations": evaluations,
                            "bracket_reuses": int(), **({"extra_power_w_by_block": extra} if extra_heat else {})}
    inputs = {side: inject(None, side) for side in ("cold", "warm")}
    solutions = {}
    reuses = 0
    for iteration in range(1, MAX_ITERATIONS + 1):
        for side, (p, _, _) in inputs.items():
            if side not in solutions or p != solutions[side]["power_on_stack_w"]:
                solutions[side] = solve(p)
                evaluations += 1
            else:
                reuses += 1
        cold, warm = (solutions[side]["block_temperature_c"] for side in ("cold", "warm"))
        temperature_residual = max(abs(warm[b] - cold[b]) for b in blocks)
        residual_blocks = inputs["warm"][0] if extra_heat else blocks
        power_residual = max(abs(inputs["warm"][0][b] - inputs["cold"][0][b]) for b in residual_blocks)
        leakage_scale = max(math.fsum((*inputs["warm"][1].values(), *inputs["warm"][2].values())), 1e-12)
        outside = [(part, block) for part, block, _, _, curve in terms
                   if cold[block] > curve[-1][0] or warm[block] < curve[0][0]]
        if outside:
            status = "outside leakage characterization"
            break
        if temperature_residual <= TEMPERATURE_TOL_C and power_residual <= POWER_REL_TOL * leakage_scale:
            inside = all(curve[0][0] <= cold[block] <= warm[block] <= curve[-1][0]
                         for _, block, _, _, curve in terms)
            status = "converged" if inside else "outside leakage characterization"
            break
        if iteration < MAX_ITERATIONS:
            inputs = {side: inject((cold, warm), side) for side in ("cold", "warm")}
    else:
        status = "leakage iteration did not converge"
    return solutions["warm"], inputs["warm"][1], {
        "status": status, "iterations": iteration, "solve_evaluations": evaluations, "bracket_reuses": reuses,
        "temperature_bracket_c": temperature_residual, "block_power_bracket_w": power_residual,
        "temperature_tolerance_c": TEMPERATURE_TOL_C, "relative_power_tolerance": POWER_REL_TOL,
        **({"extra_power_w_by_block": inputs["warm"][2]} if extra_heat else {}),
        "temperature_ranges_c": {part[0] if isinstance(part, tuple) else part: [curve[0][0], curve[-1][0]]
                                 for part, _, _, _, curve in terms},
    }

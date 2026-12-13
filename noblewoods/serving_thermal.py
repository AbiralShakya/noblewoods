"""Thermal qualification of consecutive calls on the same physical replica."""
from collections import defaultdict
import math

from noblewoods.backends import hotspot as hs
from noblewoods.dram_temperature import uses_temperature_profile
from noblewoods.thermal import PackageThermal, assessment_budget
from noblewoods.thermal_leakage import POWER_ACCOUNTING_TOL
from noblewoods.thermal_transient import power_phases


ISOLATED_ENERGY_BASIS = "Sum of isolated call energies at their respective steady operating points."
REQUEST_ENERGY_GAP = "Installed request energy and tokens/J require leakage over the repeated thermal cycle."


def unsupported_growing_decode(hw):
    if (hw.meta.get("serving_adapter_idle_w")
            or any(level.dram_timing and level.location == "off_package" for level in hw.memory)):
        return "Joint qualification needs thermal boundaries for installed adapters and external memory."
    if (hw.thermal.transient is not None or hw.meta.get("thermal_component_characterization")
            or any(uses_temperature_profile(level) or "minimum_c" in (level.dram_timing or {}).get("temperature", {})
                   for level in hw.memory)):
        return "Joint qualification needs fixed thermal materials and temperature-independent call prices."
    if hw.meta.get("fabric", {}).get("power_delivery"):
        return "Joint qualification needs scheduled power delivery and grid heat."
    return None


def unqualified(reason, **evidence):
    return {"status": "unqualified joint schedule", "scope": reason, **evidence}


def _ordered_load(profiles, traces, seconds):
    calls = []
    envelope = defaultdict(float)
    elapsed, peak_call_w, peak_phase_w = 0.0, 0.0, 0.0
    for report, (duration, local, _) in zip(profiles, traces):
        if not math.isfinite(duration) or duration <= 0 or duration != report.step_time_s:
            raise hs.StackError("A call's heat trace must cover its full service interval.")
        if any(not math.isfinite(start) or not math.isfinite(length) or length < 0
               or any(not math.isfinite(j) or j < 0 for j in terms.values())
               for start, length, terms in local):
            raise hs.StackError("A call's heat trace contains an invalid time or energy.")
        # Sweep on the scheduler's local clock. A request offset can change
        # the representation of a visit end and make adjacent calls overlap.
        try:
            for _, _, power in power_phases(duration, local):
                peak_phase_w = max(peak_phase_w, math.fsum(power.values()))
                for name, watts in power.items():
                    envelope[name] = max(envelope[name], watts)
        except hs.StackError as exc:
            raise hs.StackError(f"Context {report.seq_len} heat trace. {exc}") from exc
        dynamic_j = math.fsum(value for _, _, terms in local for value in terms.values())
        end = elapsed + duration
        calls.append({"context": report.seq_len, "start_s": elapsed,
                      "end_s": end, "dynamic_j_per_active_rank": dynamic_j})
        elapsed = end
        peak_call_w = max(peak_call_w, dynamic_j / duration)
    if not math.isclose(elapsed, seconds, rel_tol=POWER_ACCOUNTING_TOL):
        raise hs.StackError("The ordered heat trace and the request service time disagree.")
    return calls, envelope, peak_call_w, peak_phase_w


def qualify_growing_decode(pool, profiles, seconds):
    """Check a periodic request using a spatial upper bound on its scheduled power."""
    hw = pool.hardware
    first = profiles[0]
    if any(report.feasible is not True or report.chips != first.chips
           or report.thermal_policy == "ignore" or report.metric_coverage.get("step_energy")
           or report.power_limit_w != hw.package.power_limit_w
           or report.options.get("link_die_fraction") != first.options.get("link_die_fraction")
           for report in profiles):
        return unqualified("Joint qualification needs qualified calls with common physical boundaries.")
    traces = [report._scheduled_heat() if hasattr(report, "_scheduled_heat") else None for report in profiles]
    if any(trace is None for trace in traces):
        return unqualified("Joint qualification needs a placed heat trace and shared reservations for every call.")
    static = traces[0][2]
    if any(reference != static for _, _, reference in traces):
        return unqualified("Joint qualification needs a common installed standby power map.")

    try:
        calls, envelope, peak_call_w, peak_phase_w = _ordered_load(profiles, traces, seconds)
        # A passive constant-conductivity stack at the componentwise upper
        # load bounds back-to-back requests starting at ambient.
        model = PackageThermal(hw, active_ranks=first.chips,
                               link_die_fraction=first.options.get("link_die_fraction"))
        model.budget = assessment_budget()
        bound = model.assess({**static, **envelope}, bound_leakage=True)
    except (hs.StackError, hs.HotSpotRunError, hs.HotSpotNotInstalled) as exc:
        return unqualified(f"Joint heat could not be evaluated. {exc}")

    refresh = {tier: row for report in profiles
               for tier, row in report.thermal_detail.get("dram_temperature", {}).items()}
    evidence = {
        "calls": calls, "duration_s": calls[-1]["end_s"], "active_ranks": first.chips,
        "dynamic_j_per_request": first.chips * math.fsum(row["dynamic_j_per_active_rank"] for row in calls),
        "peak_dynamic_w_per_active_rank": peak_phase_w,
        "max_call_average_dynamic_w_per_active_rank": peak_call_w,
        "envelope": {key: bound[key] for key in (
            "status", "margin_c", "limiting", "grid", "mesh", "grid_evaluations", "hbm_rail_envelope",
            "active_package_ranks", "package_occupancy", "installed_idle_power_w", "leakage_temperature_domain_c",
            "max_active_static_w", "max_idle_static_w", "coverage") if key in bound},
        **({"dram_temperature": refresh} if refresh else {}),
    }
    if bound["status"] != "within modeled junction limit":
        return unqualified("The scheduled heat bound could not establish the junction limit. "
                           + (bound.get("reason") or bound["status"]), **evidence)
    if first.power_limit_w is not None:
        scope = hw.package.power_limit_scope or "step"
        dynamic_w = peak_phase_w if scope == "kernel" else peak_call_w
        board_w = max(dynamic_w + bound["max_active_static_w"], bound["max_idle_static_w"])
        evidence.update(board_power_upper_w_per_rank=board_w, board_limit_scope=scope,
                        board_limit_w_per_rank=first.power_limit_w)
        if board_w > first.power_limit_w:
            return unqualified("The scheduled power bound could not establish the board limit.", **evidence)
    return {"status": "within modeled junction limit",
            "scope": "Consecutive growing decode calls on one replica. The steady spatial power and characterized "
                     "leakage envelopes bound back-to-back requests starting at ambient. Kernel heat is averaged "
                     "over each scheduled visit.",
            "request_energy_unavailable_reason": REQUEST_ENERGY_GAP,
            **evidence}

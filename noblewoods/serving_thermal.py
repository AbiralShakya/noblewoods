"""Thermal qualification of consecutive calls on the same physical replica."""
from collections import defaultdict
import math

from noblewoods.backends import hotspot as hs
from noblewoods.clock_domains import bridge_clock_factor, bridge_component, clock_side
from noblewoods.dram_temperature import uses_temperature_profile
from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml
from noblewoods.thermal import PackageThermal, assessment_budget, sram_temperature_status
from noblewoods.thermal_leakage import POWER_ACCOUNTING_TOL
from noblewoods.thermal_transient import power_phases


ISOLATED_ENERGY_BASIS = "Sum of isolated call energies at their respective steady operating points."
REQUEST_ENERGY_GAP = "Installed request energy and tokens/J require leakage over the repeated thermal cycle."
CYCLE_ENERGY_BASIS = (
    "Estimate. Isolated call energies plus the change in placed package heat between one steady solve of the "
    "request's time-averaged power map and steady solves of each call's own map on the same installation. "
    "Over a repeated request the conduction equation's time-derivative term "
    "integrates to zero, so the cycle-mean temperature is the steady response to the mean map. Leakage is "
    "evaluated at that mean temperature. Its convexity in temperature makes this slightly low when the "
    "temperature swings within a request. The upper bound replaces the placed heat with the steady solve of the "
    "componentwise scheduled power envelope at bounded leakage."
)


def unsupported_growing_decode(hw):
    if (hw.meta.get("serving_adapter_idle_w")
            or any(level.dram_timing and level.location == "off_package" for level in hw.memory)):
        return "Joint qualification needs thermal boundaries for installed adapters and external memory."
    tables = hw.meta.get("thermal_component_characterization", {})
    if (hw.thermal.transient is not None
            or any(not ({"physical_macro", "stock_liberty"} & table.keys()) for table in tables.values())
            or any(uses_temperature_profile(level) or "minimum_c" in (level.dram_timing or {}).get("temperature", {})
                   for level in hw.memory)):
        return "Joint qualification needs fixed thermal materials and temperature-independent call prices."
    if hw.meta.get("fabric", {}).get("power_delivery"):
        return "Joint qualification needs scheduled power delivery and grid heat."
    return None


def unqualified(reason, **evidence):
    return {"status": "unqualified joint schedule", "scope": reason, **evidence}


ASSUMED_BOUNDARY = load_yaml(HW_DIR.parent / "fabric" / "thermal.yaml")["assumed_boundary"]
ASSUMED_STATUS = ASSUMED_BOUNDARY["status"]
# Status evaluate() records when the caller excluded the package solve (evaluate.py thermal_detail).
UNSOLVED_STATUS = "counterfactual: thermal excluded"


def assumed_boundary(scope, stage_thermals=(), **evidence):
    """State the standard package and ambient boundary that stands in for a joint schedule solve."""
    stage_thermals = tuple(thermal or {} for thermal in stage_thermals)
    margins = [thermal[key] for thermal in stage_thermals for key in ("margin_c", "min_stage_margin_c")
               if isinstance(thermal.get(key), (int, float))]
    margin = {"min_stage_margin_c": min(margins)} if margins else {}
    if qualification := sram_temperature_status((*stage_thermals, evidence)):
        reason = "A stage reached temperatures outside its selected SRAM macro's qualified range."
        return {"model": "hotspot", "status": "unqualified SRAM temperature", "scope": reason,
                "reason": reason, **margin, **evidence, **qualification}
    effect, unsolved, unsolved_package = {}, set(), []
    for thermal in stage_thermals:
        # A stage that is itself an assumed boundary (a layer pipeline) carries its smallest margin and changes.
        solved = [thermal[key] for key in ("margin_c", "min_stage_margin_c") if isinstance(thermal.get(key), (int, float))]
        unsolved_package.extend(thermal.get("unsolved_package_reasons", ()))
        if thermal and not solved and thermal.get("status") != ASSUMED_STATUS:
            # An unchecked, excluded or ignored stage package has no steady junction to stand the boundary on.
            unsolved_package.append(thermal.get("reason") or thermal.get("status") or "stage package heat not solved")
        if not solved and thermal.get("model") == "hotspot":
            unsolved.add(thermal.get("status"))
        for field, row in thermal.get("default_assumptions", {}).items():
            change = row.get("sensitivity") or (row if thermal.get("assumed") else {})
            delta = change.get("margin_change_c")
            entry = effect.setdefault(field, {"value": row["value"], "basis": row["basis"]})
            if delta is not None and delta < entry.get("margin_change_c", math.inf):
                entry.update({key: change[key] for key in ("change_c", "relative_change")
                              if key in change}, margin_change_c=delta)
    return {"model": "hotspot", "status": ASSUMED_STATUS, "assumed": True,
            "scope": f"{scope} Assumed standard package boundary.",
            "conditions": {**ASSUMED_BOUNDARY["conditions"],
                           **({"package": ASSUMED_BOUNDARY["unsolved_package"]} if unsolved_package else {})},
            "references": list(ASSUMED_BOUNDARY["references"]), "effect": ASSUMED_BOUNDARY["effect"],
            **({"unsolved_package_reasons": list(dict.fromkeys(unsolved_package))} if unsolved_package else {}),
            **margin,
            **({"unsolved_stage_status": sorted(unsolved)} if unsolved else {}),
            **({"default_assumptions": effect} if effect else {}), **evidence}


def _ordered_load(profiles, traces, seconds, *, ratio_bound=None, sram_tables=None):
    calls = []
    envelope = defaultdict(float)
    elapsed, peak_call_w, peak_phase_w = 0.0, 0.0, 0.0
    for report, (duration, local, _) in zip(profiles, traces):
        # Bound each call at its own temperature before taking a peak across calls.
        scale = 1.0
        if ratio_bound is not None:
            ratios = report.thermal_detail.get("logic_energy", {}).get("internal_energy_ratio", {})
            scale = max(1.0, ratio_bound / min((1.0, *ratios.values())))
        if sram_tables:
            from noblewoods.thermal_characterization import point_at

            priced = report.thermal_detail.get("component_service_feedback", {}).get("used_temperature_c", {})
            for name, table in sram_tables.items():
                if name not in priced:
                    raise hs.StackError(f"Joint heat needs the charged {name} access temperature.")
                current = point_at(table, priced[name])
                # Each activity term is a nonnegative sum. This ratio bounds
                # each read and write including any fixed distribution energy.
                scale = max(scale, *(row[op] / current[op] for row in table["rows"] for op in ("read_pj", "write_pj")))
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
                peak_phase_w = max(peak_phase_w, math.fsum(power.values()) * scale)
                for name, watts in power.items():
                    envelope[name] = max(envelope[name], watts * scale)
        except hs.StackError as exc:
            raise hs.StackError(f"Context {report.seq_len} heat trace. {exc}") from exc
        dynamic_j = math.fsum(value for _, _, terms in local for value in terms.values())
        end = elapsed + duration
        calls.append({"context": report.seq_len, "start_s": elapsed,
                      "end_s": end, "dynamic_j_per_active_rank": dynamic_j})
        elapsed = end
        peak_call_w = max(peak_call_w, dynamic_j / duration * scale)
    if not math.isclose(elapsed, seconds, rel_tol=POWER_ACCOUNTING_TOL):
        raise hs.StackError("The ordered heat trace and the request service time disagree.")
    return calls, envelope, peak_call_w, peak_phase_w


def _ambient_internal_bound(model, curve):
    from noblewoods.thermal_characterization import internal_ratio

    ambient = model.geometry[0].cooling.ambient_c
    if not curve[0][0] <= ambient <= curve[-1][0]:
        raise hs.StackError("Joint logic heat needs a characterized ambient temperature.")
    return max([(ambient, internal_ratio(curve, ambient)), *(row for row in curve if row[0] >= ambient)],
               key=lambda point: point[1])


def _cold_power_envelope(model, profiles, standby, *, clock_power=None, upper_ratio=None):
    """Bound temperature-priced loads over passive warm-up from ambient."""
    from dataclasses import replace

    from noblewoods.derivations.clock_tree import charged_members
    from noblewoods.thermal_characterization import clock_tree_internal_pj, internal_energy_sweep

    hw = model.hw
    clock_power = clock_power or {}
    fractions = hw.meta.get("compute_powered_idle_internal_fraction", {})
    clock_terms = {}
    for unit, watts in hw.meta.get("compute_powered_idle_w", {}).items():
        key = f"static:clock:{unit}"
        sites = [term for term in standby if term.startswith(f"{key}:site:")]
        fraction = fractions.get(unit, 0)
        declared = clock_power.get(f"compute:{unit}", 0.0)
        if sites:
            aggregate = standby.pop(key, 0.0) / len(sites)
            for site in sites:
                standby[site] = max(standby[site], aggregate)
                clock_terms[site] = (watts / len(sites), fraction, declared / len(sites))
        elif key in standby:
            clock_terms[key] = (watts, fraction, declared)
    ratios = [ratio for report in profiles for ratio in
              report.thermal_detail.get("logic_energy", {}).get("internal_energy_ratio", {}).values()]
    tree_terms = {key.removeprefix("static:clock_tree:") for key in standby if key.startswith("static:clock_tree:")}
    if tree_terms:
        tree_terms.intersection_update(clock_tree_internal_pj(hw))
    bridges = {f"static:{bridge_component(pair)}": bridge for pair, bridge in hw.meta.get("_clock_bridges", {}).items()
               if bridge.internal_fraction_idle and f"static:{bridge_component(pair)}" in standby}
    if not (any(fraction for _, fraction, _ in clock_terms.values()) or ratios or tree_terms or bridges):
        return 1.0

    if upper_ratio is None:
        _, curve = internal_energy_sweep()
        _, upper_ratio = _ambient_internal_bound(model, curve)
    factor = max(report.throttle_factor for report in profiles)
    for key, (watts, fraction, declared) in clock_terms.items():
        standby[key] = max(standby[key], (declared + watts * (1 - fraction + fraction * upper_ratio)) * factor)
    bridge_factors = defaultdict(float)
    resource_factors = defaultdict(float)
    for report in profiles:
        clocks = getattr(report, "clock_domains", {})
        for row in clocks.get("crossings", ()):
            component = row.get("component") or bridge_component(row["endpoints"])
            bridge_factors[component] = max(bridge_factors[component], row.get("enabled_clock_factor", 1.0))
        for domain in clocks.get("domains", {}).values():
            for member, row in domain["members"].items():
                fraction = row["effective_ghz"] / domain["clock_ghz"]
                resource_factors[member] = max(resource_factors[member], fraction)
    for key, bridge in bridges.items():
        idle = bridge.idle_clock_w * (1 + bridge.internal_fraction_idle * (upper_ratio - 1))
        component = key.removeprefix("static:")
        rate = bridge_factors.get(component, bridge_clock_factor(hw, bridge, factor, 1.0))
        standby[key] = max(standby[key], bridge.leakage_w + idle * rate)
    if tree_terms:
        bounded = replace(hw, meta={**hw.meta, "clock_tree_internal_ratio": dict.fromkeys(tree_terms, upper_ratio)})
        for row in charged_members(bounded):
            if row["member"] in tree_terms:
                key = f"static:clock_tree:{row['member']}"
                rate = (factor if clock_side(hw, row["member"], "memory") == "logic"
                        else resource_factors.get(row["member"], 1.0))
                standby[key] = max(standby[key], row["leakage_w"] + row["dynamic_w"] * rate)

    # A nonnegative sum of repriced internal and unchanged switching terms grows by at most
    # the largest ratio between its bound and priced energies.
    return max(1.0, upper_ratio / min(1.0, *ratios)) if ratios else 1.0


def _isolated_heat(report):
    """The placed installed heat of one isolated call and the steady map it was solved with."""
    detail = report.thermal_detail
    balance = detail.get("energy_balance") or {}
    steady = getattr(getattr(report, "_scheduled_heat", None), "steady_power", None)
    if steady is None or "installed_mapped_power_w" not in detail or report.system_energy_j is None:
        return None
    # A bubble outside the placed stage interval would need its own idle temperature.
    if not math.isclose(balance.get("stage_interval_s", math.nan), report.step_time_s, rel_tol=POWER_ACCOUNTING_TOL):
        return None
    return steady(), detail["installed_mapped_power_w"] * report.step_time_s


def cycle_request_energy(model, profiles, seconds, bound):
    """Price leakage at the repeated request's mean temperature instead of each call's isolated temperature."""
    if seconds <= 0 or not math.isclose(math.fsum(report.step_time_s for report in profiles), seconds,
                                        rel_tol=POWER_ACCOUNTING_TOL):
        return None, "Call durations do not cover the request interval."
    isolated = [_isolated_heat(report) for report in profiles]
    if any(row is None for row in isolated):
        return None, "Joint request energy needs each call's placed steady heat map and installed heat ledger."

    def installed_w(power):
        model.budget = assessment_budget()
        result = model.assess(power)
        if "installed_mapped_power_w" not in result or result["status"] not in (
                "within modeled junction limit", "over junction limit"):
            raise hs.StackError(result.get("reason") or result["status"])
        return result["installed_mapped_power_w"], result.get("margin_c")

    mean = defaultdict(float)
    for report, (power, _) in zip(profiles, isolated):
        for component, watts in power.items():
            mean[component] += watts * report.step_time_s / seconds
    try:
        mean_w, margin = installed_w(dict(mean))
        # Solve each call on the same installation so the difference isolates the temperature change.
        resolved_j = math.fsum(installed_w(power)[0] * report.step_time_s
                               for report, (power, _) in zip(profiles, isolated))
    except hs.StackError as exc:
        return None, f"The request's heat maps have no steady solution. {exc}"
    isolated_j = math.fsum(report.system_energy_j for report in profiles)
    placed_j = math.fsum(joules for _, joules in isolated)
    change_j = mean_w * seconds - resolved_j
    upper_j = isolated_j - placed_j + bound["installed_mapped_power_w"] * seconds \
        if "installed_mapped_power_w" in bound else None
    energy_j = isolated_j + change_j
    if upper_j is not None and energy_j > upper_j * (1 + POWER_ACCOUNTING_TOL):
        return None, "The request's mean heat exceeds its scheduled envelope."
    return {
        "energy_j_per_request": energy_j, "basis": CYCLE_ENERGY_BASIS, "classification": "estimate",
        "isolated_energy_j": isolated_j, "isolated_placed_heat_j": placed_j,
        "mean_map_installed_power_w": mean_w, "resolved_isolated_heat_j": resolved_j,
        "leakage_change_j": change_j,
        **({"upper_bound_j": upper_j} if upper_j is not None else {}),
        "mean_temperature_margin_c": margin,
    }, None


def qualify_growing_decode(pool, profiles, seconds):
    """Check a periodic request using a spatial upper bound on its scheduled power."""
    hw = pool.hardware
    first = profiles[0]
    tables = {name: table for name, table in hw.meta.get("thermal_component_characterization", {}).items()
              if {"physical_macro", "stock_liberty"} & table.keys()}
    if any(report.feasible is not True or report.chips != first.chips
           or report.thermal_policy == "ignore" or report.metric_coverage.get("step_energy")
           or report.power_limit_w != hw.package.power_limit_w
           or report.options.get("link_die_fraction") != first.options.get("link_die_fraction")
           for report in profiles):
        return unqualified("Joint qualification needs qualified calls with common physical boundaries.")
    transport = [report.thermal_detail.get("grid_transport_bound", {}).get("w_per_rank", 0.0)
                 for report in profiles]
    traces = [report._scheduled_heat() if hasattr(report, "_scheduled_heat") else None for report in profiles]
    if any(trace is None for trace in traces):
        return unqualified("Joint qualification needs a placed heat trace and shared reservations for every call.")
    standby = defaultdict(float)
    for _, _, reference in traces:
        for component, watts in reference.items():
            if not math.isfinite(watts) or watts < 0:
                return unqualified("A call's heat trace contains invalid standby power.")
            standby[component] = max(standby[component], watts)
    try:
        # A passive constant-conductivity stack at the componentwise upper
        # load bounds back-to-back requests starting at ambient.
        placement = dict(active_ranks=first.chips, link_die_fraction=first.options.get("link_die_fraction"))
        model = PackageThermal(hw, **placement)
        internal = hw.meta.get("compute_powered_idle_internal_fraction", {})
        ratio_bound = None
        if internal or any(report.thermal_detail.get("logic_energy") for report in profiles):
            from noblewoods.thermal_characterization import internal_energy_sweep, logic_at_temperature

            _, curve = internal_energy_sweep()
            bound_temperature, ratio_bound = _ambient_internal_bound(model, curve)
        _cold_power_envelope(model, profiles, standby, clock_power=model.declared_clock_power, upper_ratio=ratio_bound)
        if internal:
            _, _, ranks_per_package = model.geometry
            if first.chips < hw.system.chips or first.chips % ranks_per_package:
                # Install the same active/reference split as the isolated calls.
                # The heat map remains active-rank watts at the bound temperature.
                priced, _ = logic_at_temperature(hw, {f"idle:{unit}": bound_temperature for unit in internal}, curve)
                model = PackageThermal(priced, **placement)
        model.grid_transport_w = max(transport)
        model.budget = assessment_budget()
        calls, envelope, peak_call_w, peak_phase_w = _ordered_load(
            profiles, traces, seconds, ratio_bound=ratio_bound, sram_tables=tables)
        bound = model.assess({**standby, **envelope}, bound_leakage=True)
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
        **sram_temperature_status((bound,)),
    }
    if evidence.get("sram_temperature_failures") or bound["status"] != "within modeled junction limit":
        return unqualified("The scheduled heat bound could not establish the junction limit. "
                           + (bound.get("reason") or bound["status"]), **evidence)
    if first.power_limit_w is not None:
        scope = hw.package.power_limit_scope or "step"
        dynamic_w = peak_phase_w if scope == "kernel" else peak_call_w
        board_w = max(dynamic_w + bound["max_active_static_w"], bound["max_idle_static_w"]) + max(transport)
        evidence.update(board_power_upper_w_per_rank=board_w, board_limit_scope=scope,
                        board_limit_w_per_rank=first.power_limit_w)
        if board_w > first.power_limit_w:
            return unqualified("The scheduled power bound could not establish the board limit.", **evidence)
    if tables:
        return unqualified("The joint heat bound covers SRAM access energy. Service timing uses isolated call "
                           "temperatures because the repeated schedule has no per-call SRAM temperature solution.",
                           **evidence)
    try:
        # A shared reserve contributes grid heat on both sides of the leakage comparison.
        if min(transport) != max(transport):
            raise hs.StackError("The joint heat maps need a common transport power reserve.")
        mean_model = PackageThermal(hw, **placement)
        mean_model.grid_transport_w = transport[0]
        mean_model.budget = assessment_budget()
        request_energy, energy_gap = cycle_request_energy(mean_model, profiles, seconds, bound)
    except (hs.StackError, hs.HotSpotRunError, hs.HotSpotNotInstalled) as exc:
        request_energy, energy_gap = None, f"{REQUEST_ENERGY_GAP} {exc}"
    return {"status": "within modeled junction limit",
            "scope": "Consecutive growing decode calls on one replica. The spatial envelope bounds standby and "
                     "activity over all calls using the upper internal energy above ambient. The steady power and "
                     "characterized leakage envelopes "
                     "bound back-to-back requests starting at ambient. Kernel heat is averaged "
                     "over each scheduled visit.",
            **({"request_energy": request_energy} if request_energy else
               {"request_energy_unavailable_reason": REQUEST_ENERGY_GAP if energy_gap is None
                else f"{REQUEST_ENERGY_GAP} {energy_gap}"}),
            **evidence}

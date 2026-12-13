"""Console rendering of the fixed-plan rate response."""

from noblewoods.marginal_response import NEAR_ZERO, SLOPE_TOLERANCE


_VIEWS = ("fixed_clock", "policy_resolved")


def _display(value):
    return f"{value:.4g}" if isinstance(value, (float, int)) else "—" if value is None else str(value)


def _resource_name(row):
    prefix = f"{row['pool']}/" if row["pool"] else ""
    return f"{row['name']} ({prefix}{row['physical_id']})"


def _binding_summary(outcome, names):
    response = outcome.get("design_response")
    if response and (binding := response["next_binding"]):
        if binding["resources"]:
            listed = _binding_names(binding["resources"], names)
            return f"{listed} at {_landmark_rate(binding)}"
        return f"None {'through' if binding['status'] == 'through' else 'found by'} {_display(binding['through_rate'])}"
    switch = outcome.get("switch")
    if not switch:
        return "—"
    after = switch.get("then_limited_by", ())
    before = (switch.get("limits", {}).get("before") or {}).get("binding_path", outcome.get("binding_path", ()))
    physical = [tag for tag in after if tag.startswith(("compute:", "memory:", "link:", "logic_ingress:", "dq:",
                                                       "serving adapter:", "serving resident copy:"))
                or tag == "interconnect"]
    changed = switch.get("newly_binding") or [tag for tag in physical if tag not in before]
    causes = changed or physical or [tag for tag in after if not tag.startswith("kernel:")]
    return _binding_names(causes, names)


def _binding_names(causes, names):
    visible = causes[:3]
    shown = ", ".join(names.get(tag, tag.replace(":", " ").replace("_", " ")) for tag in visible) or "—"
    hidden = len(causes) - len(visible)
    return f"{shown} (+{hidden})" if hidden else shown


def _short_status(outcome):
    return "unresolved" if outcome.get("first_switch") == "unresolved" else outcome["status"]


def _landmark_rate(landmark):
    if landmark.get("rate") is not None:
        return _display(landmark["rate"])
    if interval := landmark.get("rate_interval"):
        if landmark["status"] == "exact" and interval[0] == interval[1]:
            return _display(interval[0])
        low, high = map(_display, interval)
        return f"{low}–{high} bracket" if low != high else f"{low} bracket"
    if landmark.get("through_rate") is not None:
        return f"through {_display(landmark['through_rate'])}" if landmark["status"] == "through" else (
            f"sampled to {_display(landmark['through_rate'])}")
    return "—"


def _range_cell(landmark, field):
    if not landmark:
        return "—"
    rate = _landmark_rate(landmark)
    if field == "slope_range":
        if landmark.get("certified_through") and landmark["status"] != "through":
            return f"{_display(landmark['from_rate'])}–{_display(landmark['certified_through'])} · exit {rate}"
        edge = landmark.get("rate") or landmark.get("through_rate")
        return f"{_display(landmark['from_rate'])}–{_display(edge)}"
    if field == "takeover":
        if landmark["status"] == "sampled":
            if any(point["unpriced"] for point in landmark["observations"][1:]):
                return f"Incomplete ranking to {_display(landmark['through_rate'])}"
            return f"None found at checked rates to {_display(landmark['through_rate'])}"
        return f"{_resource_name(landmark['alternative'])} at {rate}"
    points = [point for key in ("point", "before", "after")
              if (point := landmark.get(key)) and point["tokens_per_s"] is not None]
    if points:
        values = [point["tokens_per_s"] for point in points]
        lo, hi = _display(min(values)), _display(max(values))
        throughput = lo if lo == hi else f"{lo}–{hi}"
        label = " · includes infeasible counterfactual" if any(not point["feasible"] for point in points) else ""
        return f"{rate} ({throughput} tokens/s{label})"
    return f"No entry {rate}" if landmark["status"] in {"through", "sampled"} else rate


def _reported_cells(outcome, names):
    response = outcome.get("design_response") or {}
    status = outcome["status"]
    if response:
        landmarks = [entry for entry in response.values() if entry]
        status = "bracketed" if any(entry["status"] in {"sampled", "bracketed"} or entry.get("scope")
                                    for entry in landmarks) else "exact"
        if outcome["status"] == "jump" or outcome.get("first_switch") == "unresolved":
            status = _short_status(outcome)
    else:
        status = _short_status(outcome)
    cells = [_range_cell(response.get("slope_range"), "slope_range"),
             _range_cell(response.get("takeover"), "takeover"), _range_cell(response.get("saturation"), "saturation")]
    return (_display(outcome.get("gain_per_unit")), _display(outcome.get("percent_per_plus_one_percent")),
            cells[0], _binding_summary(outcome, names), cells[1], cells[2], status)


def _jump_line(outcome, base, direction, unit):
    switch = outcome.get("switch") or {}
    if outcome.get("status") != "jump" or not (limits := switch.get("limits")):
        return None
    before = limits.get("before", limits.get("decrease" if direction == "increase" else "increase", {}))
    after = limits.get("after", limits.get(direction, {}))
    seconds = [before.get("seconds"), switch.get("attained_seconds"), after.get("seconds")]
    tokens = base["tokens"]
    if tokens is not None and all(seconds) and (
            all(point.get("feasible") for point in (before, after)) and switch.get("attained_feasible")):
        values = [tokens / value for value in seconds]
        scale = "tokens/s"
    else:
        values = seconds
        scale = "s"
    low, at, high = map(_display, values)
    delta = _display(values[2] - values[0]) if values[0] is not None and values[2] is not None else "—"
    why = ", ".join(switch.get("causes", ())) or "operating point or discrete service"
    around = "near" if switch.get("installed_interval") else "at"
    return (f"{direction} jump {around} {_display(switch['installed'])} {unit} ({why}), "
            f"{low} → {at} at point → {high} {scale} (change {delta} {scale})")


def _first_switch_line(outcome, direction, row):
    unit = row["unit"]

    def observation(point):
        rate = f"{point['installed']:.10g} {unit}"
        seconds = point["seconds"]
        timing = f"{seconds:.10g} s" if seconds is not None else "time unavailable"
        feasibility = "feasible" if point["feasible"] else "refused"
        return f"{rate} ({timing}, {feasibility})"

    if switch := outcome.get("switch"):
        span = switch.get("installed_interval")
        at = (f"in [{span[0]!r}, {span[1]!r}]" if span else f"at {switch['installed']:.10g}")
        replays = switch["float_replays"]
        return (f"{direction} first switch {at} {unit} · before {observation(replays['before'])}, "
                f"after {observation(replays['after'])}")
    endpoint = outcome.get("endpoint")
    if endpoint and outcome.get("first_switch") == "none_in_domain":
        return f"{direction} no switch through domain limit · observed {observation(endpoint)}"
    if endpoint and outcome.get("first_switch") == "unresolved":
        frontier = outcome.get("certified_through")
        scope = (f"certified from {row['installed']:.10g} up to {frontier:.10g} {unit}" if frontier is not None
                 else "no certified directional interval")
        return (f"{direction} first switch unresolved · {outcome['reason'].rstrip('.')} · {scope} · "
                f"observed {observation(endpoint)}")
    return None


def _transition_lines(outcome, base, direction, row):
    lines = []
    if outcome.get("leading") and (first := _first_switch_line(outcome, direction, row)):
        lines.append(first)
    if jump := _jump_line(outcome, base, direction, row["unit"]):
        lines.append(jump)
    switch = outcome.get("switch") or {}
    if switch.get("feasibility_changed"):
        limits = switch.get("limits", {})
        opposite = "decrease" if direction == "increase" else "increase"
        before = limits.get("before", limits.get(opposite, {}))
        after = limits.get("after", limits.get(direction, {}))
        feasibility = {True: "feasible", False: "refused", None: "—"}
        interval = switch.get("installed_interval")
        rate = ("–".join(map(_display, interval)) + " bracket" if interval
                else _display(switch["installed"]))
        headroom = row.get("headroom")
        margin = f" (installed headroom {_display(headroom)} {row['unit']})" if headroom is not None else ""
        lines.append(f"{direction} limit change at {rate} {row['unit']}{margin}, "
                     f"{feasibility[before.get('feasible')]} → {feasibility[switch['attained_feasible']]} at point"
                     f" → {feasibility[after.get('feasible')]}")
    return lines


def _objective_rows(rows, objective, names, base):
    visible = []
    jumps = []
    small = set()
    for row in rows:
        arms = [(view, row.get("views", {}).get(view, {}).get("increase", {}).get("objectives", {}).get(objective))
                for view in _VIEWS]
        if all(outcome is None for _, outcome in arms):
            continue
        name = _resource_name(row)
        installed = f"{_display(row['installed'])} {row['unit']}"
        fixed, resolved = (outcome for _, outcome in arms)
        show_fixed = fixed and fixed.get("feasible") is False and fixed.get("gain_per_unit") is not None
        if (fixed and resolved and not show_fixed and _reported_cells(fixed, names) == _reported_cells(resolved, names)
                and fixed.get("feasible") == resolved.get("feasible")
                and _transition_lines(fixed, base, "increase", row)
                == _transition_lines(resolved, base, "increase", row)):
            arms = [("both views", resolved)]
        for view, outcome in arms:
            if outcome is None:
                continue
            percent = outcome.get("percent_per_plus_one_percent")
            label = name if view == "both views" else f"{name} · {view}"
            if view == "fixed_clock" and show_fixed:
                label += " (infeasible counterfactual)"
            if (percent is not None and abs(percent) < NEAR_ZERO and not outcome.get("leading")
                    and not (view == "fixed_clock" and show_fixed)
                    and outcome["status"] != "jump" and not (outcome.get("switch") or {}).get("feasibility_changed")):
                small.add((row["pool"], row["knob"]))
                continue
            cells = _reported_cells(outcome, names)
            if outcome["status"] == "unavailable" and outcome.get("reason"):
                cells = (*cells[:-1], f"unavailable · {outcome['reason']}")
            if (outcome.get("switch") or {}).get("feasibility_changed"):
                cells = (*cells[:-1], "jump" if outcome["status"] == "jump" else "limit change")
            visible.append((percent, label, f"  {label} | {installed} | {' | '.join(cells)}"))
            jumps.extend(f"    {label} · {line}" for line in _transition_lines(outcome, base, "increase", row))
        decreasing = []
        for view in _VIEWS:
            down = row.get("views", {}).get(view, {}).get("decrease", {}).get("objectives", {}).get(objective, {})
            decreasing.append(_transition_lines(down, base, "decrease", row))
        if decreasing[0] and decreasing[0] == decreasing[1]:
            jumps.extend(f"    {name} · {line}" for line in decreasing[0])
        else:
            jumps.extend(f"    {name} · {view} · {line}" for view, lines in zip(_VIEWS, decreasing) for line in lines)
    lines = [line for _, _, line in sorted(visible, key=lambda row: (row[0] is None, -(row[0] or 0), row[1]))]
    if small:
        lines.append(f"  {len(small)} rates below {NEAR_ZERO:g}% gain per +1% · details in JSON")
    return lines + jumps


def _binding_labels(rows):
    labels = {}
    kinds = {"device_service": "memory", "dq_supply": "dq", "matrix_service": "compute",
             "vector_issue": "compute", "operand_intake": "logic_ingress"}
    for row in rows:
        kind = row["kind"]
        if kind == "operating_limit":
            continue
        prefix = kinds.get(kind, "link")
        name = row["physical_id"]
        description = "vector compute" if kind == "vector_issue" else row["name"]
        if kind == "dq_supply":
            description = description.replace("pin rate", "DQ burst timing")
        labels[f"{prefix}:{name}"] = f"{description} ({name})"
    return labels


def _purchase_lines(row):
    yield (f"  {row['kind']} {row['resource']} | installed {_display(row['installed'])} {row['unit']} | "
           f"step {_display(row['increment'])} | {row['status']}")
    yield (f"    First placement or workspace change {_display(row['first_placement_or_workspace_event'])}. "
           f"first timing changes by objective "
           + (", ".join(f"{name} {step}" for name, step in row["first_timing_event_by_objective"].items()) or "—"))
    if row.get("no_time_change_through") is not None:
        yield f"    Throughput time unchanged through {_display(row['no_time_change_through'])} {row['unit']}."
    for probe in row["probes"]:
        if "coupled_changes" not in probe:
            yield f"    Increment {probe['increment_count']} refused ({probe['reason']})"
            continue
        physical = ", ".join(f"{name} {change}" for name, change in probe["coupled_changes"].items() if change)
        timing = ", ".join(f"{key} {_display(value)} s" for key, value in probe["delta_seconds"].items())
        status = "feasible" if probe["feasible"] else f"infeasible ({probe.get('reason')})"
        yield (f"    Increment {probe['increment_count']} {status}, changes {physical or '—'}, "
               f"time changes {timing or '—'}, throughput change {_display(probe['delta_tokens_per_s'])} tokens/s.")


def format_marginal(block):
    lines = ["Marginal value for the fixed plan, increasing one installed rate"]
    rows = block["rows"]
    names = _binding_labels(rows)
    lines.append(f"  Slope range uses ±{SLOPE_TOLERANCE:.0%} of installed gain. "
                 f"Near zero means |gain| ≤ {NEAR_ZERO:g}% per +1%. Rates use the installed unit.")
    unused = [row for row in rows if row.get("unused")]
    available = [row for row in rows if not row.get("unused")]
    titles = {"throughput": "Throughput", "ttft": "Time to first token", "tpot": "Time per output token"}
    same_latency = (
        block["base"].get("ttft") == block["base"].get("tpot")
        and all(
            direction.get("objectives", {}).get("ttft") == direction.get("objectives", {}).get("tpot")
            for row in available for view in row.get("views", {}).values()
            for direction in (view.get("increase", {}), view.get("decrease", {}))))
    for objective, base in block["base"].items():
        if base["seconds"] is None or same_latency and objective == "tpot":
            continue
        outcomes = _objective_rows(available, objective, names, base)
        if not outcomes:
            continue
        title = titles.get(objective, base.get("label", objective.replace(":", " / ")))
        if same_latency and objective == "ttft":
            title = "Time to first token and time per output token"
        unit = "tokens/s" if base["tokens"] is not None else "s saved"
        lines.extend((f"  {title}",
                      f"  Resource | Installed | Gain per unit ({unit}) | % per +1% | Slope range | Next binding | "
                      "Higher gain | Near zero | Status",
                      *outcomes))
        if base["missing"]:
            lines.append(f"    Missing physical ceilings: {', '.join(base['missing'])}.")
    if unused:
        lines.append(f"  No active consumer ({len(unused)}): {', '.join(map(_resource_name, unused))}.")
    for row in available:
        reason = row.get("reason")
        if row["status"] == "unavailable" and reason:
            lines.append(f"  {_resource_name(row)} | {_short_status(row)} · {reason}")
        if row["kind"] == "junction_limit":
            for view, entry in row.get("views", {}).items():
                message = _short_status(entry)
                probes = ", ".join(f"{direction} at {_display(probe['installed'])} {row['unit']}"
                                   for direction, probe in entry["probes"].items())
                lines.append(f"  {_resource_name(row)} · {view} | {message}; {probes}")
    for row in block["steps"]:
        lines.extend(_purchase_lines(row))
    if block["simulation"]:
        lines.append(f"  Simulation | unavailable · {block['simulation']['reason']}")
    work = block.get("pricing_work", {})
    timed = " (about 30 s target exceeded)" if block["elapsed_s"] > 30 and not block["steps"] else ""
    lines.append(f"  marginal evaluation {block['elapsed_s']:.3g} s{timed} · "
                 f"{work.get('trace_replays', 0)} traced prices, {work.get('endpoint_replays', 0)} endpoint replays, "
                 f"{work.get('ranking_replays', 0)} replays to rank competing rates · JSON includes both directions")
    if timed:
        times = block["pricing_seconds"]
        lines.append(f"    Pricing time · trace {_display(times.get('trace_replays', 0))} s for local slopes and ranges, "
                     f"endpoints {_display(times.get('endpoint_replays', 0))} s for switch sides, "
                     f"ranking {_display(times.get('ranking_replays', 0))} s for successor gains")
    return "\n".join(lines)

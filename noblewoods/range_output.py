"""Render the same estimate records exported in JSON."""

from functools import partial


DISPLAY_METRICS = (
    ("ttft_s", "TTFT", "ms", 1e3),
    ("tpot_s", "TPOT", "ms", 1e3),
    ("tokens_per_j", "Efficiency", "tokens/J", None),
    ("slo_tokens_per_s", "Eligible goodput", "tokens/s", None),
    ("simulated_slo_tokens_per_s", "Simulated goodput", "tokens/s", None),
    ("simulated_slo_tokens_per_j", "Simulated SLO efficiency", "tokens/J", None),
)


def _number(value, scale=None, signed=False):
    if value is None:
        return "unavailable"
    return format(value if scale is None else value * scale, "+.4g" if signed else ".4g")


def _term_order(row, label):
    value = (row["cases"][label]["delta_from_optimistic"] or {}).get("elapsed_s")
    return -abs(value) if value is not None else 0


def _print_nominal_projections(estimate, labels, emit):
    emit("  Nominal serving projections at the priced schedule boundaries")
    # As in the range rows, a metric is shown when some projection carries it, so query positions
    # scored without autoregressive output print no TTFT or TPOT.
    shown = [row for row in DISPLAY_METRICS
             if any(estimate[label]["nominal_projection"]["status"] == "projected"
                    and estimate[label]["nominal_projection"]["metrics"].get(row[0]) is not None for label in labels)]
    for label in labels:
        projection = estimate[label]["nominal_projection"]
        name = label.replace("_", " ")
        qualification = ("qualified rate withheld" if projection["qualification_status"] == "withheld"
                         else "range rate emitted")
        if projection["status"] != "projected":
            emit(f"    {name} ({qualification})  unavailable")
            continue
        metrics, evaluation = projection["metrics"], projection["evaluation"]
        kind = "query positions" if projection["token_kind"] == "query" else f"{projection['token_kind']} tokens"
        quantities = [f"{_number(metrics['tokens_per_s'])} tokens/s",
                      f"{_number(projection['tokens'])} {kind} per {projection['basis']}",
                      f"{_number(projection['interval_s'], 1e3)} ms per {projection['basis']}",
                      f"{_number(projection['energy_j'], 1e3)} mJ per {projection['basis']}"]
        quantities.extend(f"{title} {_number(metrics[key], scale)} {unit}"
                          for key, title, unit, scale in shown if key in metrics)
        emit(f"    {name} ({qualification})  " + " | ".join(quantities))
        if equivalent := evaluation.get("equivalent_to"):
            emit(f"      Independent fixed-plan pricing reconciles with {equivalent} at identical inputs and clocks.")


def print_estimate_range(estimate, *, file):
    emit = partial(print, file=file)
    labels = [label for label in ("optimistic", "realistic", "realistic_low", "realistic_high") if label in estimate]
    optimistic, high = (estimate[label]["metrics"] for label in (labels[0], labels[-1]))
    emit(f"  Estimate range  {_number(high['tokens_per_s'])} ({labels[-1].replace('_', ' ')}) to "
         f"{_number(optimistic['tokens_per_s'])} tokens/s (optimistic)")
    for label in labels:
        point = estimate[label]
        name = label.replace("_", " ")
        feasible = {True: "feasible", False: "infeasible", None: "feasibility unavailable"}[point["feasible"]]
        status = ", ".join(dict.fromkeys((point["status"], feasible)))
        metrics = point["metrics"]
        quantities = [f"{_number(metrics['tokens_per_s'])} tokens/s"]
        quantities.extend(f"{title} {_number(metrics.get(key), scale)} {unit}"
                          for key, title, unit, scale in DISPLAY_METRICS
                          if any(estimate[case]["metrics"].get(key) is not None for case in labels))
        delta = point.get("delta_from_optimistic")
        if delta:
            quantities.append(f"joint Δ {_number(delta.get('elapsed_s'), 1e3, True)} ms, "
                              f"{_number(delta.get('energy_j'), 1e3, True)} mJ")
        emit(f"    {name} ({status})  " + " | ".join(quantities))
        throughput = point.get("serving_throughput")
        if throughput:
            emit(f"      Throughput boundary  {throughput['binding']}, "
                 f"{_number(throughput['throughput_interval_s'], 1e3)} ms per request or round")
        if label != "optimistic" and estimate["joint_replays"] and any(point.get("values", {}).values()):
            calls = sum(row["evaluations"] for row in point["operating_points"])
            emit(f"      Joint timing resolves {calls} captured workload {'call' if calls == 1 else 'calls'} "
                 "before combining the result.")
        for reason in dict.fromkeys((*point["infeasibility_reasons"], *point.get("metric_limits", {}).values())):
            emit(f"      {reason}")
        simulation = point.get("simulation") or {}
        if simulation.get("status") == "unavailable":
            emit(f"      Simulation unavailable  {simulation['reason']}")
            for reason in simulation.get("infeasibility_reasons", ()):
                emit(f"        Infeasible  {reason}")
            for reason in simulation.get("unverified_reasons", ()):
                emit(f"        Unqualified  {reason}")
            for corner in dict.fromkeys((row["component"], corner["temperature_c"], corner["reason"])
                                        for row in simulation.get("sram_temperature_failures", ())
                                        for corner in row["failed_corners"]):
                component, temperature, reason = corner
                emit(f"        {component} failed qualification at {temperature:g} °C. {reason}")
        elif simulation and simulation["best"] is None:
            emit(f"      None of {len(simulation['candidates'])} simulated offered loads met the SLO.")
    if "nominal_projection" in estimate["optimistic"]:
        _print_nominal_projections(estimate, labels, emit)
    for name, row in sorted(estimate["terms"].items(), key=lambda item: _term_order(item[1], labels[-1])):
        target = "/".join(row["target"][key] for key in ("pool", "name", "endpoint") if key in row["target"])
        cases = row["cases"]
        title = name.split(".", 1)[0].replace("_", " ")
        emit(f"    {title} ({target})  {row['basis']} | {row['includes']}")
        for label, case in cases.items():
            delta = case["delta_from_optimistic"] or {}
            quoted = f"{_number(case['value'])} {row['unit']} quoted, {_number(case['added_value'])} added"
            events = f"{_number(case['event_count'])} {row['event'].replace('_', ' ')}"
            if "expected_events" in case:
                events += f", {_number(case['expected_events'])} expected"
            emit(f"      {label.replace('_', ' ')} ({case['status']})  {quoted} | {events} | "
                 f"local {_number(case['local_added_s'], 1e3, True)} ms, {_number(case['local_added_j'], 1e3, True)} mJ | "
                 f"standalone Δ {_number(delta.get('elapsed_s'), 1e3, True)} ms, "
                 f"{_number(delta.get('energy_j'), 1e3, True)} mJ")
            for reason in dict.fromkeys((*case["reasons"], *case["metric_limits"].values())):
                emit(f"        {reason}")
        if row["scope"]:
            emit(f"      {row['scope']}")
        if row["limits"]:
            emit(f"      {row['limits']}")
        params = row["parameters"] or {}
        if "uniform_phase_mean_cycles" in params:
            emit(f"      Uniform phase mean  {_number(params['uniform_phase_mean_cycles'])} receiving cycles")
        if "target_refresh_interval_ns" in params:
            emit(f"      Target refresh interval  {_number(params['reference_refresh_interval_ns'])} ns / "
                 f"{_number(params['refresh_rate_multiplier'])} = {_number(params['target_refresh_interval_ns'])} ns")
        for source in row["source"]:
            if source["classification"] == "user-supplied override":
                value = source["value"]
                displayed = value if isinstance(value, str) else format(value, "g")
                emit(f"      User-supplied override | {source['field']} = {displayed}")
            else:
                emit(f"      {source['classification']} | {source['section']}  {source['url']}")

    for row in estimate["excluded_terms"]:
        emit(f"    Excluded {row['id']} | {row['disabled_by']}")

    omissions = {}
    for label in labels:
        point = estimate[label]
        missing = {**point["omitted"], **point.get("nominal_projection", {}).get("missing_bounds", {})}
        for field, reason in missing.items():
            omissions.setdefault((field, reason), []).append(label.replace("_", " "))
    for (field, reason), cases in sorted(omissions.items()):
        emit(f"    {field} ({', '.join(cases)})  {reason}")
    emit("    Standalone changes can interact through overlap at the same operating clocks.")
    emit(f"    Evaluation work  {estimate['joint_replays']} joint fixed-plan replays, "
         f"{estimate['replays'] - estimate['joint_replays']} standalone fixed-plan replays.")

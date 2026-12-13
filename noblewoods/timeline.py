"""Worked timelines from an evaluated design: operations, resource lanes and overlap.

The evaluator already decides every start and duration (``evaluate._schedule`` for
kernels, ``evaluate._kernel_terms`` for each kernel's resource terms and
``pipeline_schedule.schedule_pipeline`` for pipeline visits). This module only reads
the ``noblewoods design --detail --json-out`` payload and lays those numbers out on
lanes. It computes no new time.

Inside one kernel the evaluator prices how long each resource is in service, not when
the visit happens. An overlapped kernel (``kernel time = max(compute, each level, each
link)``) runs all of its service terms concurrently, so each term is drawn from the
kernel start. The causal memory completion the evaluator adds beyond that maximum, the
clock-crossing handoffs it adds afterwards and any floor are drawn after it, in the
order ``_kernel_terms`` applies them. A kernel is drawn on resource lanes only when
these rules rebuild its reported time; otherwise it keeps its kernel bar and is listed
as unresolved. ``scripts/export_timeline.py`` writes the JSON and draws the figure.
"""

from __future__ import annotations

import math
import sys

SCHEMA = "noblewoods.timeline/1"
# Terms _kernel_terms adds to the overlapped core, in the order it adds them.
_ADDED_BEFORE_FLOORS = ("clock crossing ", "link:wafer_stitch")
_ADDED_AFTER_FLOORS = ("kernel_fixed", "hardware_issue")
_COMPUTE = ("compute:", "logic_ingress:")
_FLOORS = ("min_kernel",)
# Rebuilding a time adds the same float terms the evaluator combined, in another order.
# Each addition can round by half an ulp, so a sum of n terms agrees within n ulps.
_ULP = sys.float_info.epsilon


def _close(a, b, terms):
    """Equal within the rounding of a sum of ``terms`` float terms."""
    return a == b or math.isclose(a, b, rel_tol=terms * _ULP)


def _is(name, prefixes):
    return any(name == p or name.startswith(p) for p in prefixes)


def _overlapped(op):
    model = ((op.get("models") or {}).get("overlap") or {}).get("model", "")
    return model.startswith("kernel time = max")


def _composition(op, network_links=frozenset()):
    """Rebuild one kernel's time from its terms with the rules of ``_kernel_terms``.

    Returns the placed segments relative to the kernel start, or None when the terms
    do not rebuild ``time_s`` (serial kernels, repeated rank execution, unknown floors).
    """
    terms, time_s = op.get("terms_s") or {}, op["time_s"]
    if not terms:
        return None
    if not _overlapped(op):
        return _serial_composition(terms, time_s, op.get("pipelined_staging") or {})
    rebuilt = _overlapped_composition(terms, time_s, frozenset())
    if rebuilt is None and network_links & terms.keys():
        # Under clock domains a collective's network time is reported as its
        # physical links' constituent terms, which add up to the one network term.
        rebuilt = _overlapped_composition(terms, time_s, network_links & terms.keys())
    return rebuilt


def _overlapped_composition(terms, time_s, network):
    units = {}
    for name, seconds in terms.items():
        if _is(name, _COMPUTE):
            unit = name.split(":", 1)[1]
            units[unit] = max(units.get(unit, float()), seconds)
    others = {name: seconds for name, seconds in terms.items()
              if not _is(name, _COMPUTE) and name not in ("memory_completion", "vector_dependency")
              and name not in network and not _is(name, _ADDED_BEFORE_FLOORS + _ADDED_AFTER_FLOORS + _FLOORS)}
    network_s = sum(terms[name] for name in network)
    before = [(n, s) for n, s in terms.items() if _is(n, _ADDED_BEFORE_FLOORS)]
    after = [(n, s) for n, s in terms.items() if _is(n, _ADDED_AFTER_FLOORS)]
    completion = terms.get("memory_completion", float())
    for concurrent_units in (True, False):
        comp = (max if concurrent_units else sum)(units.values()) if units else float()
        comp = max(comp, terms.get("vector_dependency", float()))
        core = max([comp, network_s, *others.values()])
        t = core + completion + sum(s for _, s in before)
        floor = max((s for n, s in terms.items() if _is(n, _FLOORS)), default=float())
        floored = max(t, floor)
        total = floored + sum(s for _, s in after)
        if _close(total, time_s, len(terms) + len(terms)):
            break
    else:
        return None
    segments = []
    cursor = float()
    if concurrent_units:
        for unit in units:
            for prefix in _COMPUTE:
                if (key := f"{prefix}{unit}") in terms:
                    segments.append((key, float(), terms[key], "overlapped"))
    else:
        for unit, seconds in units.items():
            for prefix in _COMPUTE:
                if (key := f"{prefix}{unit}") in terms:
                    segments.append((key, cursor, cursor + terms[key], "overlapped"))
            cursor += seconds
    if "vector_dependency" in terms:
        segments.append(("vector_dependency", float(), terms["vector_dependency"], "overlapped"))
    segments.extend((name, float(), seconds, "overlapped") for name, seconds in others.items())
    cursor = float()
    for name in sorted(network):
        segments.append((name, cursor, cursor + terms[name], "overlapped"))
        cursor += terms[name]
    cursor = core
    if completion:
        segments.append(("memory_completion", cursor, cursor + completion, "causal_completion"))
        cursor += completion
    for name, seconds in before:
        segments.append((name, cursor, cursor + seconds, "added"))
        cursor += seconds
    if floor > cursor and not _close(floor, cursor, len(terms)):
        name = next(n for n, s in terms.items() if _is(n, _FLOORS) and s == floor)
        segments.append((name, cursor, floor, "floor"))
        cursor = floor
    for name, seconds in after:
        segments.append((name, cursor, cursor + seconds, "added"))
        cursor += seconds
    return {"core_s": core, "units_concurrent": concurrent_units, "segments": segments}


def _serial_composition(terms, time_s, staged=None):
    """Serial kernels: compute, then each memory stream in turn, then the network.

    ``_kernel_terms`` takes each level's stream as the slower of the level and its
    links, lets a staging copy pipeline with the stream it stages and then raises the
    sum to the causal completion. The links are drawn inside the memory interval; a
    positive difference between the rebuilt sum and the kernel time (a link-limited or
    placed-bank stream) is drawn as ``serial_unattributed``. A kernel whose terms sum
    to more than its time (a pipelined staging copy) or that carries a floor stays
    unresolved.
    """
    if any(_is(n, _FLOORS) for n in terms) or "vector_dependency" in terms:
        return None
    units = {}
    for name, seconds in terms.items():
        if _is(name, _COMPUTE):
            unit = name.split(":", 1)[1]
            units[unit] = max(units.get(unit, float()), seconds)
    staged = {f"memory:{level}": f"memory:{home}" for level, home in (staged or {}).items()}
    memory = [(n, s) for n, s in terms.items() if n.startswith("memory:") and n not in staged]
    # A staging copy pipelines with the home stream it stages: the slower of the two counts.
    stream = {n: max([s, *(terms[m] for m, home in staged.items() if home == n and m in terms)]) for n, s in memory}
    links = [(n, s) for n, s in terms.items() if n.startswith("link:") and not _is(n, _ADDED_BEFORE_FLOORS)]
    network = terms.get("interconnect", float())
    completion = terms.get("memory_completion", float())
    added = [(n, s) for n, s in terms.items() if _is(n, _ADDED_BEFORE_FLOORS + _ADDED_AFTER_FLOORS)]
    known = set(units) | {n for n, _ in memory + links + added} | set(staged) | {"interconnect", "memory_completion"}
    if any(n not in known and not _is(n, _COMPUTE) for n in terms):
        return None
    core = time_s - sum(s for _, s in added)
    for concurrent_units in (False, True):
        comp = (max if concurrent_units else sum)(units.values()) if units else float()
        residual = core - (comp + sum(stream.values()) + completion + network)
        if residual >= 0 or _close(residual + core, core, len(terms)):
            break
    else:
        return None
    residual = max(residual, float())
    segments, cursor = [], float()
    for unit, seconds in units.items():
        for prefix in _COMPUTE:
            if (key := f"{prefix}{unit}") in terms:
                segments.append((key, cursor, cursor + terms[key], "serial"))
        if not concurrent_units:
            cursor += seconds
    cursor = comp
    memory_start = cursor
    for name, seconds in memory:
        segments.append((name, cursor, cursor + seconds, "serial"))
        segments.extend((level, cursor, cursor + terms[level], "serial_link")
                        for level, home in staged.items() if home == name and level in terms)
        cursor += stream[name]
    segments.extend((name, memory_start, memory_start + seconds, "serial_link") for name, seconds in links)
    for name, seconds, role in (("memory_completion", completion, "causal_completion"),
                                ("serial_unattributed", residual, "residual"),
                                ("interconnect", network, "serial")):
        if seconds and not _close(seconds + core, core, len(terms)):
            segments.append((name, cursor, cursor + seconds, role))
            cursor += seconds
    for name, seconds in added:
        segments.append((name, cursor, cursor + seconds, "added"))
        cursor += seconds
    serial_core = comp + sum(stream.values()) + network
    return {"core_s": serial_core, "units_concurrent": concurrent_units, "segments": segments, "serial": True}


def lane_of(term):
    """Resource lane a term occupies (clock crossings keep their component name)."""
    if term.startswith("logic_ingress:"):
        return "compute:" + term.split(":", 1)[1]
    return term


def kernel_timeline(report, *, label=None, network_links=()):
    """Lay one evaluated report's kernels out on resource lanes."""
    ops = report.get("ops")
    if not ops:
        raise ValueError("the report carries no per-kernel records: rerun the design with --detail")
    operations, resolved, unresolved, roles = [], 0, [], {}
    serial_service = hidden = float()
    for index, op in enumerate(ops):
        start, end = op["start_s"], op["start_s"] + op["time_s"]
        record = {"index": index, "name": op["name"], "kind": op["kind"], "layer": op.get("layer"),
                  "units": list(op.get("units") or ()), "start_s": start, "end_s": end, "time_s": op["time_s"],
                  "bound_by": op.get("bound_by"), "overlap": _overlapped(op), "terms_s": dict(op.get("terms_s") or {})}
        composition = _composition(op, frozenset(network_links))
        if composition is None:
            record["composition"] = "unresolved"
            if op["time_s"] > 0:
                unresolved.append(op["name"])
        else:
            resolved += 1
            record["composition"] = "rebuilt_serial" if composition.get("serial") else "rebuilt"
            core_role = "serial_core" if composition.get("serial") else "overlapped_core"
            roles[core_role] = roles.get(core_role, float()) + composition["core_s"]
            for _, a, b, role in composition["segments"]:
                if role in ("causal_completion", "added", "floor", "residual"):
                    roles[role] = roles.get(role, float()) + b - a
            record["core_s"] = composition["core_s"]
            record["units_concurrent"] = composition["units_concurrent"]
            record["segments"] = [{"term": name, "lane": lane_of(name), "start_s": start + a, "end_s": start + b,
                                   "role": role} for name, a, b, role in composition["segments"]]
            overlapped = [b - a for _, a, b, role in composition["segments"] if role == "overlapped"] or [float()]
            serial_service += sum(overlapped)
            hidden += max(float(), sum(overlapped) - composition["core_s"])
            record["hidden_by_overlap_s"] = max(float(), sum(overlapped) - composition["core_s"])
        operations.append(record)
    lanes = {}
    for record in operations:
        for unit in record["units"]:
            lanes.setdefault(f"kernel:{unit}", []).append((record["start_s"], record["end_s"]))
        for segment in record.get("segments", ()):
            lanes.setdefault(segment["lane"], []).append((segment["start_s"], segment["end_s"]))
    step = report.get("step_time_s")
    makespan = max((r["end_s"] for r in operations), default=float())
    lane_summary = {name: {"busy_s": _union(intervals), "intervals": len(intervals),
                           "busy_fraction": _union(intervals) / step if step else None}
                    for name, intervals in sorted(lanes.items())}
    return {
        "label": label, "workload": report.get("workload"), "phase": report.get("phase"),
        "step_time_s": step, "last_kernel_end_s": makespan,
        "schedule_model": ((report.get("model_status") or {}).get("schedule") or {}).get("model"),
        "operations": operations, "lanes": lane_summary,
        "critical_seconds_by_role": roles,
        "overlap": {"overlapped_service_s": serial_service, "hidden_by_overlap_s": hidden,
                    "kernels_overlapping_in_time": _concurrent_kernels(operations)},
        "checks": {"kernels": len(operations), "rebuilt": resolved, "unresolved": len(unresolved),
                   "unresolved_examples": unresolved[:10],
                   "last_kernel_end_within_step": step is None or makespan <= step or _close(makespan, step, len(operations))},
    }


def _union(intervals):
    total, end = float(), -math.inf
    for a, b in sorted(intervals):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


def _concurrent_kernels(operations):
    """Count kernel pairs whose intervals overlap in time (inter-kernel overlap)."""
    ordered = sorted((r["start_s"], r["end_s"]) for r in operations if r["end_s"] > r["start_s"])
    count, latest = 0, -math.inf
    for a, b in ordered:
        if a < latest and not _close(a, latest, len(ordered)):
            count += 1
        latest = max(latest, b)
    return count


def pipeline_timeline(pipeline):
    """Stage and fabric lanes of a layer pipeline's scheduled visits."""
    visits = pipeline.get("timeline")
    if visits is None:
        return None
    lanes = {}
    records = []
    for visit in visits:
        occupied = [f"stage:{s}" for s in visit["occupied_stages"]] + (["fabric"] if visit["fabric"] else [])
        records.append({"stage": visit["stage"], "phase": visit["phase"], "microbatch": visit["microbatch"],
                        "visit": visit["visit"], "start_s": visit["start_s"], "end_s": visit["finish_s"],
                        "lanes": occupied, "receiver": visit.get("receiver")})
        for lane in occupied:
            lanes.setdefault(lane, []).append((visit["start_s"], visit["finish_s"]))
    step = pipeline["step_time_s"]
    end = max((r["end_s"] for r in records), default=float())
    return {
        "schedule": pipeline.get("schedule"), "microbatches": pipeline.get("microbatches"), "step_time_s": step,
        "bubble_factor": pipeline.get("bubble_factor"), "stage_idle_fraction": pipeline.get("stage_idle_fraction"),
        "first_microbatch_s": pipeline.get("first_microbatch_s"),
        "visits": records,
        "lanes": {name: {"busy_s": _union(iv), "busy_fraction": _union(iv) / step if step else None,
                         "intervals": len(iv)} for name, iv in sorted(lanes.items())},
        "checks": {"visits": len(records), "last_visit_end_s": end, "matches_step_time": _close(end, step, len(records)),
                   "stage_busy_matches": [_close(_union(lanes.get(f"stage:{i}", ())), busy, len(records)) or
                                          _union(lanes.get(f"stage:{i}", ())) <= busy
                                          for i, busy in enumerate(pipeline.get("stage_busy_s") or ())]},
    }


def design_timeline(design, *, config=None):
    """All timelines of one ``noblewoods design --detail`` JSON payload."""
    reports = design.get("reports") or ([design["report"]] if isinstance(design.get("report"), dict) else [])
    pipeline = (design.get("results") or {}).get("pipeline")
    if not (isinstance(pipeline, dict) and "timeline" in pipeline):
        pipeline = None
    names = [stage.get("name") for stage in (((design.get("workload") or {}).get("pipeline") or {}).get("stages") or ())]
    hardware = design.get("hardware") if isinstance(design.get("hardware"), dict) else {}
    networks = hardware.get("networks") or {}
    network_links = {f"link:{level['link']}" for level in networks.values() if isinstance(level, dict) and level.get("link")}
    kernels = []
    for index, report in enumerate(reports):
        if not report.get("ops"):
            continue
        label = f"stage {index}" + (f" ({names[index]})" if index < len(names) and names[index] else "") \
            if pipeline else None
        kernels.append(kernel_timeline(report, label=label, network_links=network_links))
    if not kernels:
        raise ValueError("the design JSON has no per-kernel records: run noblewoods design with --detail --json-out")
    logic = hardware.get("logic")
    return {"schema": SCHEMA, "config": config,
            "hardware": logic.get("name") if isinstance(logic, dict) else design.get("hardware"),
            "kernel_timelines": kernels, "pipeline": pipeline_timeline(pipeline) if pipeline else None}

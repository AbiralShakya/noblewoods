"""Request populations and padded cohorts for a causal serving graph."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from math import isclose
from pathlib import Path

from noblewoods.marginal_trace import accurate_total as fsum
from noblewoods.latency import RequestClass, _number, _positive_int
from noblewoods.serving_context import DecodeShape
from noblewoods.thermal import sram_temperature_status


STAGE_DEMAND_FIELDS = ("calls_per_request", "service_seconds_per_request", "energy_j_per_request")
TRANSFER_DEMAND_FIELDS = (
    "calls_per_request",
    "seconds_per_request", "energy_j_per_request", "link_seconds_per_request", "link_energy_j_per_request",
    "source_copy_s_per_request", "target_copy_s_per_request", "source_copy_j_per_request",
    "target_copy_j_per_request", "source_buffer_j_per_request", "target_buffer_j_per_request",
    "source_clock_j_per_request", "target_clock_j_per_request", "source_board_standby_j_per_request",
    "target_board_standby_j_per_request",
    "source_adapter_j_per_request", "target_adapter_j_per_request",
    "wire_hold_s_per_request", "wire_completion_delay_s_per_request",
    "adapter_stream_overlap_s_per_request", "source_wire_block_s_per_request", "target_wire_block_s_per_request",
)


@dataclass(frozen=True)
class Cohort:
    members: tuple[tuple[str, int], ...]
    weight: float

    @property
    def width(self):
        return sum(count for _, count in self.members)


def _entries(raw, label, root):
    from noblewoods.design import _read_mapping

    if isinstance(raw, str):
        try:
            data = _read_mapping(root / raw)
            if set(data) != {label}:
                raise ValueError(f"{raw}: expected a single {label} key")
            raw = data[label]
        except (OSError, ValueError) as exc:
            raise ValueError(f"schedule.requests.{label}: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"schedule.requests.{label} must be a nonempty list or a file containing one")
    return raw


def _row(row, path, required, optional):
    if not isinstance(row, dict) or required - row.keys() or row.keys() - required - optional:
        raise ValueError(f"{path} needs {', '.join(sorted(required))}; "
                         f"optional fields are {', '.join(sorted(optional))}")


def _normalized(items):
    scale = max(weight for _, weight in items)
    total = fsum(weight / scale for _, weight in items)
    return {key: (weight / scale) / total for key, weight in items}


def parse_population(demand, root: Path, route, width):
    """Normalize class weights and derive arrival probabilities from cohort sizes."""
    mix_path = "schedule.requests.mix"
    batch_path = "schedule.requests.batches"
    if "mix" not in demand:
        raise ValueError(f"{batch_path} needs {mix_path} to define its classes; omit class weights to derive them")
    for conflict in ("decode_tokens", "prefill_fraction"):
        if conflict in demand:
            raise ValueError(f"schedule.requests.{conflict} conflicts with {mix_path}")
    request_rows, supplied = {}, {}
    for index, row in enumerate(_entries(demand["mix"], "mix", root)):
        path = f"{mix_path}[{index}]"
        _row(row, path, {"prompt_tokens", "output_tokens"}, {"name", "weight", "route"})
        prompt, output = row["prompt_tokens"], row["output_tokens"]
        _positive_int(prompt, f"{path}.prompt_tokens")
        _positive_int(output, f"{path}.output_tokens")
        name = row.get("name", f"{prompt}/{output}")
        if not isinstance(name, str) or not name or name in request_rows:
            raise ValueError(f"{path}.name must be unique and nonempty")
        if "route" in row and row["route"] != list(route):
            raise ValueError(f"{path}.route must follow the causal stages {list(route)}")
        weight = row.get("weight", 1)
        _number(weight, f"{path}.weight", positive=True)
        if "weight" in row:
            supplied[name] = weight
        request_rows[name] = RequestClass(prompt, output, weight)
    classes = dict(sorted(request_rows.items(), key=lambda item: (
        item[1].prompt_tokens, item[1].output_tokens, item[1].weight, item[0])))
    order = {name: index for index, name in enumerate(classes)}
    if "batches" not in demand:
        cohorts = tuple(Cohort(((name, width),), case.weight) for name, case in classes.items())
    else:
        distinct = {}
        for index, row in enumerate(_entries(demand["batches"], "batches", root)):
            path = f"{batch_path}[{index}]"
            _row(row, path, {"width", "counts"}, {"weight"})
            _positive_int(row["width"], f"{path}.width")
            counts = row["counts"]
            if not isinstance(counts, dict) or not counts or counts.keys() - classes.keys():
                raise ValueError(f"{path}.counts must map known class names to positive counts")
            for name, count in counts.items():
                _positive_int(count, f"{path}.counts.{name}")
            if sum(counts.values()) != row["width"]:
                raise ValueError(f"{path}.width must equal the sum of class counts")
            weight = row.get("weight", 1)
            _number(weight, f"{path}.weight", positive=True)
            members = tuple(sorted(counts.items(), key=lambda item: order[item[0]]))
            if members in distinct:
                raise ValueError(f"{path}.counts repeats a cohort; combine their weights")
            distinct[members] = weight
        cohorts = tuple(Cohort(members, weight) for members, weight in sorted(
            distinct.items(), key=lambda item: tuple((order[name], count) for name, count in item[0])))
    batch_weights = _normalized([(batch.members, batch.weight) for batch in cohorts])
    cohorts = tuple(replace(batch, weight=batch_weights[batch.members]) for batch in cohorts)
    scale = max(batch.width for batch in cohorts)
    request_weights = {
        name: fsum(batch.weight * (count / scale) for batch in cohorts
                   for member, count in batch.members if member == name)
        for name in classes
    }
    if any(weight == 0 for weight in request_weights.values()) or any(batch.weight == 0 for batch in cohorts):
        raise ValueError(f"{mix_path} and {batch_path}: every class and cohort must have representable positive mass")
    fractions = _normalized(list(request_weights.items()))
    if "batches" in demand and supplied:
        explicit = _normalized(list(supplied.items()))
        if explicit.keys() != fractions.keys() or any(
            not isclose(explicit[name], fractions[name], rel_tol=1e-12) for name in fractions
        ):
            raise ValueError(f"{mix_path} weights must agree with the size-weighted population of {batch_path}")
    return {name: replace(case, weight=fractions[name]) for name, case in classes.items()}, cohorts


def _weighted(points, getter):
    values = [(weight, getter(point)) for weight, point in points]
    return None if any(value is None for _, value in values) else fsum(weight * value for weight, value in values)


def _attribute_cohort(point, cohort, classes, chunk, token_intervals, demand, padding):
    """Allocate shared invocation time, and account for inactive rows separately."""
    for row in point["stages"]:
        resource = f"pool {row['pool']}"
        total = row["service_seconds_per_request"]
        for name, count in cohort.members:
            live = total
            if row["phase"] == "decode":
                outputs = classes[name].output_tokens
                if outputs - bool(chunk) < row["calls_per_request"]:
                    step = row.get("first_decode_seconds", row["seconds_per_call"])
                    later = (outputs - 1) * token_intervals.get(outputs, row["seconds_per_call"]) if outputs > 1 else 0
                    live = later + (0 if chunk else step)
            share = cohort.weight * (count / cohort.width)
            demand[resource][name].append(share * live)
            padding[resource].append(share * (total - live))

    for row in point["transfers"]:
        wire = row["link_seconds_per_request"]
        resources = [(f"link {row['link']}", wire)]
        for side in ("source", "target"):
            held = row.get(f"{side}_wire_block_s_per_request", 0 if row["overlap"] else wire)
            resources.append((f"pool {row[f'{side}_pool']}", row[f"{side}_copy_s_per_request"] + held))
        by_length = row.get("live_bytes_per_sequence_by_prompt_length", {})
        for name, count in cohort.members:
            if by_length:
                size = by_length.get(classes[name].prompt_tokens, 0) if classes[name].output_tokens > 1 else 0
                share = count * size / row["bytes_per_call"]
            else:
                share = count / cohort.width
            for resource, seconds in resources:
                demand[resource][name].append(cohort.weight * share * seconds)


def evaluate_population(policy, stages, pools, edges, links, schedule, options, detail, classes, cohorts,
                        *, routed):
    """Evaluate each cohort and combine resource demand before taking any rates."""
    from noblewoods.design import _positive_integer, _workload
    from noblewoods.serving_context import rotary_residence_contexts, validate_context_sum
    from noblewoods.fixed_operation_time import aggregate
    from noblewoods.fixed_plan import product_call_weight
    from noblewoods.serving import (_combine_routing_status, _finish, _merge_capacity, _nonterminal_prompt, _ordinary, _serving_workload,
                                    _shared_stage_plans)
    from noblewoods.serving_routed import routed_serving

    points, latencies, batch_rows, detail_rows = [], [], [], []
    route = tuple(stages)
    contextual = schedule["requests"].get("context_policy", "final")
    chunk = {key: schedule["requests"][key] for key in ("prompt_chunk_tokens",) if key in schedule["requests"]}
    chunk_size = _positive_integer(chunk["prompt_chunk_tokens"], "schedule.requests.prompt_chunk_tokens") if chunk else None
    validation = {key: schedule["requests"][key] for key in ("validate_context_sum",) if key in schedule["requests"]}
    exact = validate_context_sum(validation, contextual)
    demand_by_class = defaultdict(lambda: defaultdict(list))
    padding = defaultdict(list)
    shapes = []
    for cohort in cohorts:
        cases = [classes[name] for name, _ in cohort.members]
        prompt = max(case.prompt_tokens for case in cases)
        output = max(case.output_tokens for case in cases)
        calls = {name: replace(stage, scenario=replace(stage.scenario, batch=cohort.width, seq_len=prompt))
                 for name, stage in stages.items()}
        shape = DecodeShape(tuple((case.prompt_tokens, case.output_tokens) for case in cases), bool(chunk))
        shapes.append((calls, prompt, output, shape))

    profile_options = [{} for _ in cohorts]
    if len(cohorts) > 1:
        if routed and not chunk:
            scenarios = tuple(dict.fromkeys(
                replace(next(iter(calls.values())).scenario, seq_len=length)
                for calls, _, output, shape in shapes
                for length in (shape.peak, *(rotary_residence_contexts(shape, output, options, exact)
                                            if contextual == "growing" else ()))
            ))
            residence = {}
            profile_options = [dict(residence=residence, residence_scenarios=scenarios)] * len(cohorts)
        elif not routed and not any(stage.scenario.parallelism.pp > 1 or stage.layer_pipeline
                                     for stage in stages.values()):
            programs = [
                {name: _serving_workload(stage, prompt if stage.scenario.phase == "prefill" else shape.peak, chunk_size)
                 for name, stage in calls.items() if stage.scenario.phase == "prefill" or shape.peak is not None}
                for calls, prompt, _, shape in shapes
            ]
            representatives = {}
            variants = []
            for (calls, _, output, shape), program in zip(shapes, programs):
                for name, workload in program.items():
                    if name in representatives:
                        variants.append((name, workload))
                    else:
                        representatives[name] = workload
                    if chunk and workload.phase == "prefill" and workload.meta["call"]["cached_prefix"]:
                        variants.append((name, _nonterminal_prompt(calls[name], calls[name].scenario.batch,
                                                                   workload, chunk_size)))
                    if contextual == "growing" and workload.phase == "decode":
                        stage = calls[name]
                        variants.extend((name, _workload(stage.source, replace(stage.scenario, seq_len=length)))
                                        for length in rotary_residence_contexts(shape, output - bool(chunk),
                                                                                 options, exact)
                                        if length != workload.seq_len)
            plans = _shared_stage_plans({name: stages[name] for name in representatives}, pools, representatives,
                                        options, independent_requests=False, include_single=True, variants=variants)
            profile_options = [dict(pool_plans=plans, peak_workloads=program) for program in programs]

    evaluate_cohort = routed_serving if routed else _ordinary
    for cohort, (calls, prompt, output, shape), compiled in zip(cohorts, shapes, profile_options):
        cases = [classes[name] for name, _ in cohort.members]
        tokens = sum(classes[name].output_tokens * count for name, count in cohort.members)
        handoff_lengths = defaultdict(int)
        if chunk:
            if edges and any(count % stage.scenario.parallelism.dp
                             for name, count in cohort.members if classes[name].output_tokens > 1
                             for stage in stages.values()):
                raise ValueError("schedule.requests.batches: chunked KV handoff needs each continuing class "
                                 "evenly distributed across workload.parallelism.dp groups")
            for name, count in cohort.members:
                case = classes[name]
                if case.output_tokens > 1:
                    handoff_lengths[case.prompt_tokens] += count
        with product_call_weight(cohort.weight):
            point = evaluate_cohort(
                policy, calls, pools, edges, links,
                {**schedule, "requests": {"decode_tokens": output, "context_policy": contextual, **chunk, **validation}},
                options, detail, {case.output_tokens for case in cases}, shape, **compiled,
                **({"handoff_lengths": handoff_lengths} if chunk and edges else {}))
        points.append((cohort.weight, point))
        if detail:
            detail_rows.append({"counts": dict(cohort.members), "width": cohort.width, "decode_context": shape.peak,
                                "scope": "Padded batch at peak decode context and terminal prefill chunk, if used.",
                                "stages": point["detail"]})
        decode = next((row for row in point["stages"] if row["phase"] == "decode"), None)
        step = decode.get("first_decode_seconds", decode["seconds_per_call"]) if decode else None
        trajectory = point["schedule"].get("decode_trajectory")
        token_intervals = point["schedule"].get("tpot_by_output_length_s", {})
        prefill = fsum(
            row["service_seconds_per_request"] for row in point["stages"] if row["phase"] == "prefill"
        )
        handoff = fsum(row["seconds_per_request"] for row in point["transfers"])
        first_decode = 0.0 if chunk else decode.get("first_response_seconds", step)
        ttft = prefill if chunk else first_decode + prefill + handoff
        decode_calls = output - bool(chunk)
        active_decode_positions = tokens - cohort.width * bool(chunk)
        batch_rows.append({"counts": dict(cohort.members), "width": cohort.width, "weight_per_batch": cohort.weight,
                           "padded_prompt_tokens": prompt, "decode_calls": decode_calls, "output_tokens": tokens,
                           "active_decode_positions": active_decode_positions,
                           "padded_decode_positions": cohort.width * decode_calls - active_decode_positions,
                           "peak_decode_context": shape.peak,
                           "pool_seconds": point["schedule"]["pool_seconds_per_request"],
                           "link_seconds": point["schedule"]["link_seconds_per_request"],
                           "energy_j": point["results"]["energy_j_per_request"],
                           **({key: point["schedule"][key] for key in ("physical_paths", "physical_paths_basis")}
                              if "physical_paths" in point["schedule"] else {}),
                           **({"decode_trajectory": trajectory} if trajectory else {})})
        _attribute_cohort(point, cohort, classes, chunk, token_intervals, demand_by_class, padding)
        if "precision_status" in point["results"]:
            p = next((row for row in point["stages"] if row["phase"] == "prefill"), {})
            prompt_margin = p.get("slo_service_margin_s") or float()
            decode_margin = (decode or {}).get("slo_service_margin_s") or float()
            prompt_lower = (p["step_time_lower_bound_s"] - p["seconds_per_call"]
                            if p.get("step_time_lower_bound_s") is not None else float())
            decode_lower = (decode["step_time_lower_bound_s"] - decode["seconds_per_call"]
                            if decode and decode.get("step_time_lower_bound_s") is not None else float())
            first_margin = prompt_margin + (0.0 if chunk else decode_margin)
            first_lower = prompt_lower + (0.0 if chunk else decode_lower)
        for name, count in cohort.members:
            case = classes[name]
            later = case.output_tokens - 1
            decode_tpot = token_intervals.get(case.output_tokens, step) if later else None
            handoff_tpot = handoff / later if chunk and later else 0.0
            latencies.append({
                "name": name, "mass": cohort.weight * count,
                "output_tokens": case.output_tokens, "ttft_s": ttft,
                "tpot_s": decode_tpot + handoff_tpot if later else None,
                "decode_step_s": step if not chunk or later else None,
                "ttft_prefill_s": prefill, "ttft_decode_s": first_decode,
                "ttft_handoff_s": 0.0 if chunk else handoff,
                "tpot_decode_s": decode_tpot, "tpot_handoff_s": handoff_tpot if later else None,
            })
            if "precision_status" in point["results"]:
                latencies[-1].update(
                    ttft_slo_service_margin_s=first_margin,
                    tpot_slo_service_margin_s=decode_margin if later else None,
                    ttft_service_lower_bound_s=ttft + first_lower,
                    tpot_service_lower_bound_s=decode_tpot + handoff_tpot + decode_lower if later else None,
                )
    expected_width = fsum(cohort.weight * cohort.width for cohort in cohorts)
    for row in latencies:
        row["fraction"] = row.pop("mass") / expected_width

    stage_rows = []
    for name in stages:
        indexed = [(index, weight, row) for index, (weight, point) in enumerate(points)
                   for row in point["stages"] if row["name"] == name]
        if not indexed:
            continue
        profile, _, representative = max(indexed, key=lambda item: item[2]["seconds_per_call"])
        rows = [(weight, row) for _, weight, row in indexed]
        reasons = list(dict.fromkeys(reason for _, row in rows for reason in row["infeasibility_reasons"]))
        combined = {
            **representative, **{key: _weighted(rows, lambda row: row[key]) for key in STAGE_DEMAND_FIELDS},
            "feasible": (False if any(row["feasible"] is False for _, row in rows) else
                         None if any(row["feasible"] is None for _, row in rows) else True),
            "infeasibility_reasons": reasons,
            "representative_cohort": batch_rows[profile]["counts"],
            "clock_profiles_by_cohort": [{"counts": batch["counts"], **clock}
                                         for index, _, row in indexed
                                         for batch in (batch_rows[index],)
                                         for clock in row.get("clock_profiles", ())],
        }
        combined.update(sram_temperature_status(row for _, row in rows))
        timing = aggregate((weight * row.get("timing_weight", row["calls_per_request"]), row.get("fixed_operation_time"))
                           for weight, row in rows)
        if timing:
            combined.update(fixed_operation_time=timing, timing_weight=int(True))
        _combine_routing_status(combined, [row for _, row in rows if "precision_status" in row])
        stage_rows.append(combined)
    transfer_rows = []
    for edge in edges:
        indexed = [(index, weight, row) for index, (weight, point) in enumerate(points)
                   for row in point["transfers"] if row["from"] == edge["from"] and row["to"] == edge["to"]]
        if not indexed:
            continue
        profile, _, representative = max(indexed, key=lambda item: item[2]["seconds_per_call"])
        rows = [(weight, row) for _, weight, row in indexed]
        failures = list(dict.fromkeys(reason for _, row in rows for reason in row.get("power_infeasibility_reasons", ())))
        costs = {}
        for weight, row in rows:
            for name, numbers in row.get("range_costs", {}).items():
                term = costs.setdefault(name, {})
                for key, value in numbers.items():
                    term[key] = value if key == "installed_w" else term.get(key, float()) + weight * value
        transfer_rows.append({**representative,
                              "representative_cohort": batch_rows[profile]["counts"],
                              **({"power_infeasibility_reasons": failures} if failures else {}),
                              **({"range_costs": costs} if costs else {}),
                              **{key: _weighted(rows, lambda row: row[key]) for key in TRANSFER_DEMAND_FIELDS
                                 if key in representative}})
    capacities = {}
    for _, point in points:
        for pool, tiers in point["schedule"]["shared_pool_capacity"].items():
            _merge_capacity(capacities.setdefault(pool, {}), tiers)
    total_tokens = fsum(batch.weight * row["output_tokens"] for batch, row in zip(cohorts, batch_rows))
    demand_by_resource = {
        resource: {name: fsum(groups.get(name, ())) for name in classes}
        for resource, groups in demand_by_class.items()
    }
    padding_by_resource = {resource: fsum(parts) for resource, parts in padding.items() if any(parts)}
    total_by_resource = {resource: fsum((*groups.values(), padding_by_resource.get(resource, 0)))
                         for resource, groups in demand_by_resource.items()}
    contract = {
        "cohort_source": "exogenous" if "batches" in schedule["requests"] else "homogeneous",
        "pricing": f"padded static cohorts with {contextual} decode context",
        "classes": [{"name": name, **asdict(case), "route": route} for name, case in classes.items()],
        "cohorts": batch_rows, "mean_requests_per_batch": expected_width,
        "mean_output_tokens_per_arrival": total_tokens / expected_width,
        "mean_output_tokens_per_batch": total_tokens,
        "busy_seconds_per_batch_by_class": demand_by_resource,
        "padding_busy_seconds_per_batch": padding_by_resource,
        "busy_fraction_by_class": {
            resource: {name: seconds / total_by_resource[resource] for name, seconds in groups.items()}
            for resource, groups in demand_by_resource.items() if total_by_resource[resource]
        },
        "padding_busy_fraction": {resource: seconds / total_by_resource[resource]
                                  for resource, seconds in padding_by_resource.items()},
        "busy_time_attribution": ("Shared padded prompt time is allocated by cohort slots. Decode time is allocated "
                                  "by slot on each call, with inactive slots reported as padding. KV handoff legs "
                                  "and endpoint holds are allocated by transferred bytes."),
    }
    assumptions = next((point["assumptions"] for _, point in points if point["transfers"]), points[0][1]["assumptions"])
    adapter_idle_in_stages = defaultdict(float)
    for weight, point in points:
        for pool, idle in point.get("placed_adapter_idle", {}).items():
            adapter_idle_in_stages[pool] += weight * idle["in_stage_energy_j_per_request"]
    point = _finish(policy, stage_rows, transfer_rows, total_tokens, pools,
                    {"cohorts": detail_rows} if detail else {}, assumptions + (
                        "Each cohort uses padded prompt length and width. Inactive decode positions consume service.",
                        "The isolated SLO screen weights arrivals and qualifying output tokens separately.",
                    ), {"request_distribution": contract, "shared_pool_capacity": capacities,
                        **({key: batch_rows[0][key] for key in ("physical_paths", "physical_paths_basis")}
                           if len(cohorts) == 1 and "physical_paths" in batch_rows[0] else {}),
                        **({"interleaving": {**chunk, "first_output": "terminal prefill sampling"}}
                           if chunk else {})}, terminal_output=bool(chunk),
                    adapter_idle_in_stages=adapter_idle_in_stages,
                    cohort_results=tuple(cohort["results"] for _, cohort in points))
    return point, latencies


def report_demand_denominators(point, stages, population):
    """Expose batch demand and normalized arrival demand while preserving legacy fields."""
    schedule = point["schedule"]
    distribution = schedule.get("request_distribution")
    if schedule["policy"] == "speculative":
        schedule["legacy_per_request_basis"] = "speculative round"
        return
    if distribution:
        width = distribution["mean_requests_per_batch"]
    elif schedule["policy"] == "mixed":
        width = fsum(row["calls_per_request"] * stages[row["name"]].scenario.batch for row in point["stages"])
    else:
        width = next(iter(stages.values())).scenario.batch
    schedule["mean_requests_per_batch"] = width
    schedule["legacy_per_request_basis"] = "arrival" if distribution else "batch"
    schedule["legacy_expected_request_latency_basis"] = "arrival response" if distribution else "batch completion"

    def report(row, fields):
        for key in fields:
            if key not in row:
                continue
            value = row[key]
            per_arrival = ({name: seconds / width for name, seconds in value.items()} if isinstance(value, dict) else
                           value / width if value is not None else None)
            root = key.removesuffix("_per_request")
            row[f"{root}_per_batch"] = value
            row[f"{root}_per_arrival"] = per_arrival
            if distribution:
                row[key] = per_arrival

    for row in point["stages"]:
        report(row, STAGE_DEMAND_FIELDS)
    for row in point["transfers"]:
        report(row, TRANSFER_DEMAND_FIELDS)
    report(point["results"], ("tokens_per_request", "energy_j_per_request"))
    report(schedule, ("pool_seconds_per_request", "link_seconds_per_request"))
    interval = schedule["throughput_interval_s"]
    schedule.update(throughput_interval_s_per_batch=interval, throughput_interval_basis="batch",
                    throughput_interval_s_per_arrival=interval / width if interval is not None else None)
    if distribution:
        schedule["throughput_interval_s_per_request"] = schedule["throughput_interval_s_per_arrival"]
    batch_response = schedule["expected_request_latency_s"]
    response = batch_response
    if batch_response is not None and population:
        response = fsum(row["fraction"] * (row["ttft_s"] + (row["tpot_s"] or 0) * (row["output_tokens"] - 1))
                        for row in population)
        schedule["expected_request_latency_s"] = response
    elif batch_response is not None and schedule["policy"] == "mixed":
        response = fsum(row["service_seconds_per_batch"] * stages[row["name"]].scenario.batch
                        for row in point["stages"]) / width
    schedule.update(expected_batch_latency_s=batch_response, expected_response_latency_s_per_arrival=response)

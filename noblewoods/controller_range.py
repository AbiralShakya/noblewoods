"""Declared conditional controller endpoints for a timed attachment."""

from dataclasses import replace

from noblewoods.rate_schema import _number, _shape, text

_FIELDS = {
    "gear_ck", "bursts_per_cycle", "outstanding_bursts_per_pseudochannel",
    "request_cycles", "response_cycles", "crossing_cycles", "descriptor_bytes",
}


def validate_scenarios(value, path):
    scenarios = _shape(value, path, ("fast", "slow", "basis"), ())
    text(scenarios["basis"], f"{path}.basis")
    cases = {}
    for name in ("fast", "slow"):
        location = f"{path}.{name}"
        case = _shape(scenarios[name], location, _FIELDS, ())
        for key, field in case.items():
            _number(field, f"{location}.{key}", integer=key != "crossing_cycles",
                    positive=key not in {"request_cycles", "response_cycles", "crossing_cycles"})
            if field < 0:
                raise ValueError(f"{location}.{key}: expected a nonnegative number")
        cases[name] = case
    fast, slow = cases["fast"], cases["slow"]
    for key in _FIELDS:
        improves = key in {"bursts_per_cycle", "outstanding_bursts_per_pseudochannel"}
        if (improves and fast[key] < slow[key]) or (not improves and fast[key] > slow[key]):
            raise ValueError(f"{path}.{key}: fast and slow budgets must be ordered")
    if fast == slow:
        raise ValueError(f"{path}: declare distinct endpoints")


def _set_level(hw, level):
    return replace(hw, memory=[level if row.name == level.name else row for row in hw.memory])


def _price_case(hw, level, case, basis, minimum_period_ns, asserted):
    from noblewoods.dram_timing import controller_burst_bytes, controller_data_port_ns, controller_port_ns
    from noblewoods.evaluate import with_staging
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.memory_completion import memory_paths, path_timing

    clock = level.dram_timing["clock_ns"]
    period = 1 / asserted["clock_ghz"]["value"] if "clock_ghz" in asserted else case["gear_ck"] * clock
    case = {**case, "gear_ck": period / clock if "clock_ghz" in asserted else case["gear_ck"]}
    for field, key in (("request_cycles", "request_cycles"), ("response_cycles", "response_cycles"),
                       ("request_bytes", "descriptor_bytes"), ("clock_crossing.receiving_cycles", "crossing_cycles")):
        if field in asserted:
            case[key] = asserted[field]["value"]
    crossing = asserted.get("clock_crossing.receiving_cycles")
    crossing_basis = f"{crossing['classification']}: {crossing['source']}" if crossing else basis
    if period < minimum_period_ns:
        raise ValueError(f"hardware.memory.{level.name}.controller_scenarios: "
                         f"controller period {period:g} ns is below routed minimum {minimum_period_ns:g} ns")
    pipe = dict(level.controller_pipeline)
    pipe.pop("read_window_ns_per_burst", None)
    pipe.update(clock_ghz=1 / period, request_cycles=case["request_cycles"],
                response_cycles=case["response_cycles"], request_bytes=case["descriptor_bytes"],
                clock_crossing={**pipe["clock_crossing"], "receiving_cycles": case["crossing_cycles"],
                                "source": crossing_basis},
                burst_interval_ns=period / case["bursts_per_cycle"])
    changed = replace(level, controller_pipeline=pipe)
    device = _set_level(hw, changed)
    burst = controller_burst_bytes(changed)
    traffic = with_staging(device, {level.name: {"one burst": LevelTraffic(read_bytes=burst)}})
    path, = memory_paths(device, traffic)
    if path.credit_cut is None:
        raise ValueError(f"hardware.memory.{level.name}.controller_scenarios: requires a controller issue/release cut")
    start, end = path.credit_cut
    transaction = replace(path, stages=path.stages[start:end], credit_cut=None)
    trip_ns = path_timing(transaction)[1] * 1e9
    pipe["read_window_ns_per_burst"] = trip_ns / case["outstanding_bursts_per_pseudochannel"]
    return changed, {
        **case, "controller_period_ns": period, "credit_round_trip_ns": trip_ns,
        "read_window_ns_per_burst": pipe["read_window_ns_per_burst"],
        "write_service_ns_per_burst": controller_data_port_ns(changed),
        "read_service_ns_per_burst": controller_port_ns(changed),
    }


def install_scenarios(hw, tier, scenarios, minimum_period_ns, asserted):
    """Price a finite per-pseudochannel window and a shared burst port at both endpoints."""
    level = next(level for level in hw.memory if level.name == tier)
    receipt = {"basis": scenarios["basis"], "qualification": "unqualified",
               "scope": ("Conditional implementations at the stated pin rate. Read credit service uses the unloaded "
                         "issue-to-release time for one burst divided by the declared per-pseudochannel window. "
                         "The mixed stream applies its read fraction to credit occupancy. Queueing, address conflicts, "
                         "write acknowledgement and native window sizes remain unresolved.")}
    pipelines = {}
    for endpoint in ("fast", "slow"):
        point, receipt[endpoint] = _price_case(
            hw, level, scenarios[endpoint], scenarios["basis"], minimum_period_ns, asserted)
        pipelines[endpoint] = point.controller_pipeline
    changed = _set_level(hw, replace(level, controller_pipeline=pipelines["fast"]))
    return replace(changed, meta={**hw.meta, "declared_controller_scenarios": {
        **hw.meta.get("declared_controller_scenarios", {}), tier: (receipt, pipelines),
    }})


def select_controller_scenario(hw, tier, endpoint):
    """Reprice the captured workload with a declared controller endpoint."""
    from noblewoods.rate_hardware import _describe_memory_route
    from noblewoods.dram_timing import dram_bandwidth

    receipt, cases = hw.meta["declared_controller_scenarios"][tier]
    level = next(level for level in hw.memory if level.name == tier)
    level = replace(level, controller_pipeline=cases[endpoint])
    changed = _set_level(hw, level)
    description = hw.meta["rate_description"]
    row = description["memory"][tier]
    dram = dram_bandwidth(level, include_record_provenance=False)
    interface = row["memory_interface"]
    row = {**row, "memory_interface": {**interface, "controller_ratio": receipt[endpoint]["gear_ck"]}, "controller_pipeline": level.controller_pipeline, "dram_timing": dram,
           "controller_scenarios": {**receipt, "selected_endpoint": endpoint},
           "bandwidth": {**row["bandwidth"], "device_stream_bytes_per_s": dram["effective_bytes_per_s"]}}
    updated = {**description, "memory": {**description["memory"], tier: row}}
    changed = replace(changed, meta={**changed.meta, "rate_description": updated})
    _describe_memory_route(changed, tier)
    return changed

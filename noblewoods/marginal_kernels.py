"""Reprice the captured kernel ledger for memory and operating-limit changes."""

from dataclasses import replace

from noblewoods.mapped_timing import compile_boundaries
from noblewoods.memory_completion import memory_paths
from noblewoods.mappers.base import link_path, vector_cycles


def collective_only(hw, cache, backend):
    return (cache is not None and cache.kind == "collective_link"
            and backend.name in {"alpha_beta", "fabric_hierarchy", "routed_mesh"}
            and all(cache.resource.physical_id not in (*link_path(level), *(level.request_path or ()))
                    for level in hw.memory))


def reusable(plan, hw, cache, mem_backend, collective_backend, vector_backend):
    if any(kernel.attention_phases for kernel in plan.kernels):
        return False
    if not plan.kernels or not cache or not cache.supports_memory(mem_backend):
        return False
    if cache.kind in {"operating_limit", "junction_limit"}:
        return True
    if cache.kind == "wafer_stitch":
        return (hw.system == plan.hardware.system
                and all(cache.resource.physical_id not in (*link_path(level), *(level.request_path or ()))
                        for level in hw.memory))
    return (cache.kind in {"device_service", "attachment", "controller_route", "carrier", "link"}
            and hw.system == plan.hardware.system and not any(k.includes_memory_time for k in plan.kernels)
            and collective_backend.name in {"alpha_beta", "fabric_hierarchy", "routed_mesh"}
            and vector_backend.name == "roofline")


def reuse_kernels(plan, hw, resources, *, collective=False):
    """Reuse fixed kernels and reprice vector calls with no mapped bank service."""
    if collective:
        return {op: cached for kernel in plan.kernels if not kernel.uses_network
                for cached in (replace(kernel),) for op in kernel.ops}
    if not resources or any(resource.kind not in {"matrix_service", "operand_intake", "vector_issue"}
                            for resource in resources):
        return {}
    units = {resource.physical_id for resource in resources if resource.kind != "vector_issue"}
    issues = {}
    for resource in resources:
        if resource.kind == "vector_issue":
            name = resource.physical_id
            issue = resource.knob.removeprefix(f"compute.{name}.")
            issue = ("flop" if issue in {"flops_per_cycle", "flops_per_s"}
                     else issue.split(".", 1)[1])
            issues.setdefault(name, set()).add(issue)
    result = {}
    for kernel in plan.kernels:
        if kernel.attention_phases:
            continue
        if units.intersection(kernel.units):
            continue
        vectors = {name for name, classes in issues.items() if classes.intersection(kernel.vector_classes.get(name, ()))}
        if vectors.intersection(kernel.mapped_vector_units):
            continue
        cycles = kernel.comp_cycles_s.copy() if vectors else kernel.comp_cycles_s
        for name in vectors:
            unit = hw.unit(name)
            elapsed = 0.0
            for call in kernel.vector_calls[name]:
                elapsed += vector_cycles(call, unit)[0] / unit.timing_units_per_s
            cycles[name] = elapsed
        reused = replace(kernel, comp_cycles_s=cycles)
        result.update(dict.fromkeys(kernel.ops, reused))
    return result


def _same_packets(plan, wafer, cache):
    if not wafer.period_s:
        return False

    def payloads():
        sizes, visited = set(), set()
        for kernel in plan.kernels:
            for transfer in kernel.wafer_transfers:
                transfer.record_payloads(sizes, visited)
        return sorted(sizes)

    from noblewoods.wafer import WaferTraffic

    baseline = cache.get(("installed wafer", cache.identity(plan)), lambda: WaferTraffic(plan.hardware))
    sizes = cache.get(("wafer payloads", cache.identity(plan)), payloads)
    # The stitch rate changes the integer serialization durations. With the
    # installed durations, the captured hops and reservations replay exactly.
    return all(wafer.packet_duration(size) == baseline.packet_duration(size) for size in sizes)


def reprice_kernels(plan, hw, cache, mem_backend, *, include_latency, stage_access, wafer):
    if cache.kind in {"operating_limit", "junction_limit"}:
        return [replace(kernel) for kernel in plan.kernels]

    if cache.kind == "wafer_stitch":
        if _same_packets(plan, wafer, cache):
            return [replace(kernel) for kernel in plan.kernels]
        kernels = []
        for kernel in plan.kernels:
            elapsed = float()
            for transfer in kernel.wafer_transfers:
                elapsed += transfer.reprice(wafer).seconds
            kernels.append(replace(kernel, wafer_s=elapsed))
        return kernels

    def with_rates(kernel):
        payloads = {}
        for key, (rate, banks, phases) in kernel.banked_link_payloads.items():
            name = key.removeprefix("link:")
            link = hw.link(name)
            before = plan.hardware.link(name)
            if link is not before:
                route = next(route for route in hw.meta["fabric"]["controller_routes"].values()
                             if route["link"] == name)
                rate = link.bandwidth_bytes_per_s / (route["lane_count"] // route["lanes_per_bank"])
            payloads[key] = rate, banks, phases
        return replace(kernel, banked_link_payloads=payloads,
                       memory_paths=memory_paths(hw, kernel.access, mem_backend) if include_latency else ())

    kernels = []
    for original in plan.kernels:
        kernel = with_rates(original)
        kernel.ordered_memory = tuple(with_rates(phase) for phase in original.ordered_memory)
        if include_latency and original.boundary_input is not None:
            tiles, unit, fmt = original.boundary_input
            kernel.mapped_boundaries = compile_boundaries(hw, hw.unit(unit), tiles, fmt, stage_access, mem_backend)
        kernels.append(kernel)
    return kernels

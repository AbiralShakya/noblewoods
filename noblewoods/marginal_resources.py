"""Physical rate inventory and fixed-plan interventions."""

from dataclasses import dataclass, replace
from typing import Callable

from noblewoods.ethernet import endpoint_rate_basis
from noblewoods.fixed_plan import with_dram_service_rate
from noblewoods.mappers.base import MATRIX_KINDS, level_bandwidth, link_path
from noblewoods.marginal_trace import minimum


_GB = 1e9


@dataclass(frozen=True)
class Resource:
    pool: str | None
    physical_id: str
    kind: str
    value: float
    unit: str
    knob: str
    apply: Callable | None
    consumers: tuple
    coupled: tuple = ()
    held_fixed: str = "Work, homes, tiles, banks, lanes, propagation, scheduler policy and other physical rates."
    reason: str | None = None
    floor_reason: str | None = None
    rate_per_mm2: float | None = None
    technology: str | None = None

    def row(self):
        return {key: getattr(self, key) for key in (
            "pool", "physical_id", "kind", "unit", "knob", "coupled", "held_fixed", "consumers", "rate_per_mm2"
        )} | {"installed": self.value, "name": self.label}

    @property
    def label(self):
        return resource_name(self.kind, self.knob, self.technology)


def resource_name(kind, knob, technology=None):
    labels = {
        "device_service": "memory service rate", "dq_supply": "memory pin rate",
        "matrix_service": "matrix compute", "operand_intake": "matrix operand intake",
        "attachment": "memory attachment", "controller_route": "controller route",
        "carrier": "carrier link", "wafer_stitch": "wafer stitch",
        "collective_link": "collective link", "link": "physical link",
        "serving_link": "serving link", "serving_adapter": "serving adapter",
        "junction_limit": "junction temperature limit",
    }
    issue = knob.rsplit(".", 1)[-1]
    if kind == "vector_issue":
        issue = {"exp": "exponential", "flops_per_cycle": "floating point"}.get(issue, issue)
        return f"vector {issue.replace('_', ' ')}"
    if kind in {"device_service", "dq_supply"} and technology:
        family = technology.split("_", 1)[0]
        family = "HBM" if family.startswith("hbm") else "DRAM" if family == "sedram" else family.upper()
        return f"{family} {'service rate' if kind == 'device_service' else 'pin rate'}"
    return labels.get(kind, issue.replace("_", " "))


def _unit(hw, name, **changes):
    return replace(hw, compute=[replace(u, **changes) if u.name == name else u for u in hw.compute])


def _tier(hw, name, **changes):
    return replace(hw, memory=[replace(tier, **changes) if tier.name == name else tier for tier in hw.memory])


def _scale_meta(hw, key, name, factor):
    return replace(hw, meta={**hw.meta, key: {**hw.meta.get(key, {}), name: factor}})


def _link(hw, name, factor):
    if factor == 1:
        return hw
    installed = hw.links[name]
    link = (replace(installed, endpoint_bytes_per_s=endpoint_rate_basis(installed.ethernet, installed.endpoint_bytes_per_s) * factor)
            if installed.ethernet else replace(installed, lane_rate_gbps=installed.lane_rate_gbps * factor))
    system = hw.system
    ic = system.interconnect
    if ic.link == name and ic.link_bandwidth_bytes_per_s is not None:
        system = replace(system, interconnect=replace(ic, link_bandwidth_bytes_per_s=link.bandwidth_bytes_per_s))
    hierarchy = system.collective_hierarchy
    if hierarchy and hierarchy["within"].get("link") == name:
        within = {**hierarchy["within"], "link_bandwidth_bytes_per_s": link.bandwidth_bytes_per_s}
        system = replace(system, collective_hierarchy={**hierarchy, "within": within})
    changed = replace(hw, links={**hw.links, name: link}, system=system)
    return _scale_meta(changed, "ethernet_delivery_rate_multipliers", name, factor) if installed.ethernet else changed


def _sram(hw, level, factor):
    ceilings = ("read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s")
    rates = {field: getattr(level, field) * factor for field in ceilings if getattr(level, field) is not None}
    return _tier(hw, level.name, bandwidth_bytes_per_s=level.bandwidth_bytes_per_s * factor, **rates)


def _intake(hw, unit, factor):
    by_format = {fmt: rate * factor for fmt, rate in unit.operand_ingress_bytes_per_s_by_format.items()}
    changed = _unit(hw, unit.name, operand_ingress_bytes_per_s=unit.operand_ingress_bytes_per_s * factor,
                    operand_ingress_bytes_per_s_by_format=by_format)
    return _scale_meta(changed, "operand_intake_rate_multipliers", unit.name, factor)


def hardware_resources(pool, hw):
    fabric = hw.meta.get("fabric", {})
    routes = {route["link"] for route in fabric.get("controller_routes", {}).values()}
    attachments = {link_path(tier)[0] for tier in hw.memory if link_path(tier)}
    # A controller may be the first route for a tier on the carrier.
    networks = {link["link"] for link in fabric.get("networks", {}).values()}
    wafer = fabric.get("wafer_stitch", {})
    carrier = fabric.get("carrier_link", {})
    for tier in hw.memory:
        name = tier.name
        path = f"memory.{name}"
        bw = level_bandwidth(hw, tier) / _GB
        if tier.dram_timing:
            from noblewoods.dram_timing import dram_bandwidth

            streaming = dram_bandwidth(tier)["effective_bytes_per_s"] / _GB
            yield Resource(pool, name, "device_service", streaming, "GB/s", f"{path}.service_rate_multiplier",
                           lambda f, n=name: with_dram_service_rate(hw, n, f),
                           ("timed command service", "causal stream drain", "endpoint copies"),
                           held_fixed="Pin clock and supply, DQ bytes and burst timing, attachment, installed read "
                                      "windows, and independent physical ceilings. Installed value is nominal "
                                      "streaming read service; all access patterns scale by a common factor.",
                           floor_reason="Service-only relaxation preserves independent floor ceilings.",
                           technology=tier.technology)
            yield Resource(pool, name, "dq_supply", bw, "GB/s", f"{path}.dram_timing.pin_rate_gbps",
                           None, ("first DQ burst", "command clocks", "attached pin supply", "controller read window"),
                           reason="A physical DQ change requires a consistent component timing record, "
                                  "attachment and read-window installation.", technology=tier.technology)
        else:
            yield Resource(pool, name, "device_service", bw, "GB/s", f"{path}.bandwidth_bytes_per_s",
                           (lambda f, t=tier: _sram(hw, t, f)) if bw > 0 else None,
                           ("tier service", "causal first beat and drain", "endpoint copies", "physical floor"),
                           ("declared directional and shared ceilings",),
                           reason="No installed service rate is stated." if bw <= 0 else None,
                           technology=tier.technology)
    for name, link in hw.links.items():
        rate = (endpoint_rate_basis(link.ethernet, link.endpoint_bytes_per_s) if link.ethernet
                else link.bandwidth_bytes_per_s) / _GB
        kind = ("controller_route" if name in routes else "wafer_stitch" if wafer and name == wafer.get(
            "link", "wafer_stitch") else "carrier" if carrier and name == carrier.get("link", "carrier_bond")
            else "collective_link" if name in networks or name == hw.system.interconnect.link
            else "attachment" if name in attachments else "link")
        field = "endpoint_bytes_per_s" if link.ethernet else "lane_rate_gbps"
        yield Resource(pool, name, kind, rate, "GB/s", f"links.{name}.{field}",
                       (lambda f, n=name: _link(hw, n, f)) if rate > 0 else None,
                       ("physical link occupancy and causal passage", "endpoint copies", "physical floor"),
                       ("linked interconnect rate views",) if kind == "collective_link" else (),
                       reason="No installed lane rate is stated." if rate <= 0 else None)
    ic = hw.system.interconnect
    if not ic.link and ic.link_bandwidth_bytes_per_s:
        def change_interconnect(factor):
            updated = replace(ic, link_bandwidth_bytes_per_s=ic.link_bandwidth_bytes_per_s * factor)
            return replace(hw, system=replace(hw.system, interconnect=updated))

        yield Resource(pool, "interconnect", "collective_link", ic.link_bandwidth_bytes_per_s / _GB, "GB/s",
                       "system.interconnect.link_bandwidth_bytes_per_s", change_interconnect, ("collective rounds",))
    for unit in hw.compute:
        name = unit.name
        path = f"compute.{name}"
        if unit.kind in MATRIX_KINDS and unit.macs_per_s:
            for fmt, nominal in unit.macs_per_s.items():
                def direct_matrix_rate(factor, u=unit, key=fmt, rate=nominal):
                    return _unit(hw, u.name, macs_per_s={**u.macs_per_s, key: rate * factor})

                yield Resource(pool, name, "matrix_service", nominal / _GB, f"GMAC/s ({fmt})",
                               f"{path}.macs_per_s.{fmt}", direct_matrix_rate,
                               ("declared MAC service", "arithmetic floor"))
        elif unit.kind in MATRIX_KINDS and unit.macs_per_pe_per_cycle:
            reference, *other_formats = sorted(unit.macs_per_pe_per_cycle)
            peak = unit.peak_macs_per_s(reference) / _GB
            bank_area = fabric.get("logic", {}).get("compute_area_per_array_mm2")
            yield Resource(pool, name, "matrix_service", peak, f"GMAC/s ({reference})",
                           f"{path}.array_service_rate_multiplier",
                           lambda f, n=name: _scale_meta(hw, "array_service_rate_multipliers", n, f),
                           ("fixed tiles' array cadence", "causal boundaries", "arithmetic floor"),
                           tuple(f"{fmt} array service" for fmt in other_formats),
                           "Continuous relaxation of array cadence at fixed issue geometry, including fill/drain. "
                           "Operand intake, memory, other units and energy per operation remain fixed.",
                           rate_per_mm2=peak / (unit.count * bank_area) if bank_area else None)
        if unit.operand_ingress_bytes_per_s:
            yield Resource(pool, name, "operand_intake", unit.operand_ingress_bytes_per_s / _GB, "GB/s",
                           f"{path}.operand_ingress_bytes_per_s", lambda f, u=unit: _intake(hw, u, f),
                           ("bank waves", "analytical compulsory ingress", "format-specific intake floor"))
        table, flops = ("vector_ops_per_s", "flops_per_s") if unit.direct_rate else ("vector_rates", "flops_per_cycle")
        rates = dict(getattr(unit, table))
        if getattr(unit, flops):
            rates["flop"] = getattr(unit, flops)
        for key, per_cycle in rates.items():
            if per_cycle <= 0:
                continue
            resource = unit.vector_resources.get(key.split(":", 1)[0])
            width = unit.vector_resource_width.get(resource)

            def vector_rate(factor, u=unit, cls=key, nominal=per_cycle, field=table, flop_field=flops, limit=width):
                if cls == "flop":
                    return _unit(hw, u.name, **{flop_field: nominal * factor})
                rate = nominal * factor
                if limit is not None:
                    rate = minimum(rate, limit)
                return _unit(hw, u.name, **{field: {**getattr(u, field), cls: rate}})

            installed = per_cycle / _GB if unit.direct_rate else per_cycle * unit.count * unit.freq_ghz
            yield Resource(pool, name, "vector_issue", installed,
                           "GFLOP/s" if key == "flop" else "G element-op/s",
                           f"{path}.{flops}" if key == "flop" else f"{path}.{table}.{key}",
                           vector_rate, ("typed vector operations", "bank-local vector phases", "arithmetic floor"))
    for owner, field, unit in (("package", "power_limit_w", "W"), ("thermal", "max_w_per_mm2", "W/mm²")):
        component = getattr(hw, owner)
        value = getattr(component, field)
        if value is not None:
            def cap(factor, obj=component, slot=owner, attr=field, nominal=value):
                return replace(hw, **{slot: replace(obj, **{attr: nominal * factor})})

            yield Resource(pool, field, "operating_limit", value, unit, f"{owner}.{field}", cap,
                           ("feasibility", "operating-point policy"),
                           floor_reason="Installed-rate floor is independent of operating limits.")
    for region, value in (hw.thermal.tj_max_c or {}).items():
        # Temperature limits are signed and require an additive intervention.
        def temperature(delta, zone=region, nominal=value):
            limits = {**hw.thermal.tj_max_c, zone: nominal + delta}
            return replace(hw, thermal=replace(hw.thermal, tj_max_c=limits))

        yield Resource(pool, region, "junction_limit", value, "°C", f"thermal.tj_max_c.{region}", temperature,
                       ("junction feasibility", "operating-point policy"),
                       floor_reason="Installed-rate floor is independent of operating limits.")


def serving_resources(paths):
    for name, path in paths.items():
        wire = (endpoint_rate_basis(path["ethernet"], path.get("endpoint_bytes_per_s"))
                if path.get("ethernet") else path["bandwidth_bytes_per_s"])
        field = "endpoint_bytes_per_s" if path.get("ethernet") else "bandwidth_bytes_per_s"
        yield Resource(None, name, "serving_link", wire / _GB, "GB/s", f"links.{name}.{field}",
                       lambda f, n=name, b=wire, key=field: {n: {key: b * f}},
                       ("shared wire occupancy", "serial handoff latency", "transfer floor"))
        for pool, adapter in path["endpoints"].items():
            unit = adapter.bandwidth_bytes_per_s
            def adapter_rate(factor, n=name, p=pool, a=adapter, endpoints=path["endpoints"]):
                return {n: {"endpoints": {**endpoints, p: replace(a, bandwidth_bytes_per_s=a.bandwidth_bytes_per_s * factor)}}}

            yield Resource(pool, name, "serving_adapter", unit / _GB, "GB/s", f"links.{name}.endpoints.{pool}.rate",
                           adapter_rate, ("endpoint pool occupancy", "serial handoff latency", "transfer floor"))

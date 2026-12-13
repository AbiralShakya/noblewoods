"""Resolve named characterizations against the compiled physical resources."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from noblewoods.evaluate import NS
from noblewoods.mappers.base import link_path
from noblewoods.range_credits import resolve_windows
from noblewoods.range_defaults import DEFAULT_TERMS, hardware_terms
from noblewoods.range_inputs import OPTION, Term


@dataclass(frozen=True)
class ResolvedTerm:
    term: object
    pool: str | None
    priced: float
    path: str
    disabled_by: str | None = None

    def added(self, point):
        value = getattr(self.term, point)
        kind = self.term.target["kind"]
        if kind in {"first_refresh", "first_row_conflict"}:
            return value if value != self.priced else 0.0
        return max(0, value - self.priced) if self.term.mode == "replace" else value


def _network_links(hw):
    system = hw.system
    return {value for value in (system.interconnect.link, system.collective_hierarchy.get("within", {}).get("link"))
            if value is not None}


def _priced(hw, target, path):
    def invalid(hint):
        raise ValueError(f"{path}.target: {hint}")

    name, kind = target["name"], target["kind"]
    if kind in {"memory_port", "device_first_beat", "memory_standby", "controller_stage", "memory_idle_read"}:
        level = next((level for level in hw.memory if level.name == name), None)
        if level is None:
            invalid(f"no compiled memory tier {name!r}")
        if kind == "memory_standby":
            if hw.package.static_power_w is not None:
                invalid("standby overlaps package.static_power_w")
            return level.leakage_w
        if kind == "controller_stage":
            if level.controller_pipeline is None:
                invalid("select a tier with a characterized controller clock")
            return 0.0
        if kind == "memory_idle_read":
            if not (level.dram_timing and level.initial_row_state == "precharged" and level.controller_pipeline
                    and level.request_path is not None and link_path(level)):
                invalid("select a timed, precharged DRAM tier with a resolved controller and device route")
            # The priced slice includes the physical first burst, which is
            # resolved per path visit by the completion model.
            return 0.0
        if kind == "device_first_beat":
            if not level.dram_timing:
                invalid("select a timed DRAM component; non-DRAM uses memory_port")
            return 0.0
        if level.dram_timing:
            invalid("timed DRAM array service uses device_first_beat for disjoint device delay")
        value = level.latency_ns if target["direction"] == "read" else level.write_latency_ns
        return value or 0.0
    link = hw.links.get(name)
    if link is None:
        invalid(f"no compiled link {name!r}")
    if kind == "wafer_router":
        from noblewoods.wafer import WaferTraffic

        if not hw.meta.get("fabric", {}).get("wafer_stitch") or link.name != WaferTraffic.name:
            invalid("select the compiled wafer stitch link")
        if not link.router_pipeline:
            invalid("wafer router needs a stated clock; select a timing pipeline")
        return link.router_pipeline["cycles"]
    if kind == "network_startup":
        if name not in _network_links(hw):
            invalid("select a compiled flat, hierarchical or routed collective link")
        return link.latency_ns or 0.0
    direction = target["direction"]
    if not any(name in ((m.request_path or ()) if direction == "request" else link_path(m)) for m in hw.memory):
        invalid(f"no memory route carries {direction} on this link")
    if kind == "link_router":
        if not link.router_pipeline:
            invalid("select a link with a characterized router clock")
        return 0.0
    field = {"request": "request_latency_ns", "read": "latency_ns", "write": "write_latency_ns"}[direction]
    value = getattr(link, field)
    return (link.latency_ns if value is None else value) or 0.0


def resolve_terms(plan, supplied, enabled, excluded, *, defaults=False):
    routes = plan.decisions.get("serving routes", ((), {}))[1]
    entries = []
    occupied = set()
    for index, term in enumerate(supplied):
        path = f"{OPTION}.terms[{index}]"
        target = term.target
        pool = target.get("pool")
        kind, name = target["kind"], target["name"]
        if kind.startswith("serving_"):
            route = routes.get(name)
            if route is None:
                raise ValueError(f"{path}.target.name: no compiled serving link {name!r}")
            if "endpoint" in target and target["endpoint"] not in route["endpoints"]:
                raise ValueError(f"{path}.target.endpoint: select an endpoint pool of {name!r}")
            serving_field = {"serving_hold": "message_service_s", "serving_completion": "completion_delay_s"}.get(kind)
            priced = route.get(serving_field, 0.0) / NS
        else:
            if pool not in plan.hardware:
                raise ValueError(f"{path}.target.pool: give a compiled hardware pool {list(plan.hardware)}")
            priced = _priced(plan.hardware[pool], target, path)
        key = tuple(sorted(target.items()))
        if kind == "memory_idle_read" and any(
                e.pool == pool and e.term.target["name"] == name and e.term.target["kind"] in
                {"device_first_beat", "controller_stage"} for e in entries):
            raise ValueError(f"{path}.target: overlaps the scoped controller-to-return slice")
        if kind in {"device_first_beat", "controller_stage"} and any(
                e.pool == pool and e.term.target["name"] == name and e.term.target["kind"] == "memory_idle_read"
                for e in entries):
            raise ValueError(f"{path}.target: overlaps an earlier controller-to-return slice")
        if key in occupied:
            raise ValueError(f"{path}.target: conflicts with an earlier term at the same physical boundary")
        occupied.add(key)
        entries.append(ResolvedTerm(term, pool, priced, path))

    if defaults:
        for pool, hw in plan.hardware.items():
            for term, priced in hardware_terms(hw):
                if pool is not None:
                    term = replace(term, target={**term.target, "pool": pool})
                if tuple(sorted(term.target.items())) not in occupied:
                    entries.append(ResolvedTerm(term, pool, priced, "catalog"))
    for pool, hw in plan.hardware.items():
        for name, (receipt, _) in hw.meta.get("declared_controller_scenarios", {}).items():
            target = {"kind": "controller_scenarios", "name": name}
            if pool is not None:
                target["pool"] = pool
            term = Term("controller_scenarios", target, 0, 1, "scenario", "replace", receipt["scope"],
                        ({"classification": "derivation", "section": receipt["basis"],
                          "url": "docs/backends/ESTIMATE_RANGES.md"},),
                        basis="declared conditional range", parameters={key: receipt[key] for key in ("fast", "slow")})
            entries.append(ResolvedTerm(term, pool, 0.0, "catalog"))
    active, disabled = [], []
    occurrences = Counter(entry.term.id for entry in entries)
    for entry in entries:
        term = entry.term
        disable = (term.id in excluded or term.boundary.exclude in excluded
                   or (term.boundary.exclude == "latency" and not enabled))
        if entry.path == "catalog" and occurrences[term.id] > 1:
            suffix = ".".join(part for part in (entry.pool, term.target["kind"], term.target["name"]) if part is not None)
            entry = replace(entry, term=replace(term, id=f"{term.id}.{suffix}"))
        if disable or entry.term.id in excluded:
            cause = ("options.exclude_terms" if {term.id, entry.term.id, term.boundary.exclude} & excluded
                     else "options.include_latency: false")
            disabled.append(replace(entry, disabled_by=cause))
        else:
            active.append(entry)
    actual = {entry.term.id for entry in (*active, *disabled)}
    if len(actual) != len(entries):
        raise ValueError(f"{OPTION}.terms: term ID conflicts with an installed catalog entry")
    for name in excluded - actual:
        if any(name.startswith(f"{base}.") for base in DEFAULT_TERMS):
            raise ValueError(f"options.exclude_terms: unknown scoped catalog term {name!r}")
    return active, disabled


def perturb(plan, entries, point):
    grouped = defaultdict(list)
    routes = defaultdict(dict)
    for entry in entries:
        delta = entry.added(point)
        if not delta:
            continue
        term = entry.term
        kind, name = term.target["kind"], term.target["name"]
        if kind.startswith("serving_"):
            routes[name][kind, term.target.get("endpoint")] = (term.id, delta)
        else:
            grouped[entry.pool].append((entry, delta))
    hardware = {}
    for pool, group in grouped.items():
        base = plan.hardware[pool]
        hw = base
        delays, network, standby = {}, {}, {}
        for entry, delta in group:
            term = entry.term
            name, kind = term.target["name"], term.target["kind"]
            if kind == "controller_scenarios":
                from noblewoods.controller_range import select_controller_scenario

                hw = select_controller_scenario(hw, name, "slow")
            elif kind in {"memory_port", "device_first_beat", "link_delay", "link_router", "controller_stage",
                        "crossing_phase", "first_refresh", "first_row_conflict", "memory_idle_read"}:
                side = term.target.get("direction", term.target.get("stage"))
                delays[kind, name, side] = (term.id, delta, term.mode == "replace")
                if kind == "memory_port":
                    level = next(level for level in hw.memory if level.name == name)
                    clears = "latency_ns" if term.target["direction"] == "read" else "write_latency_ns"
                    # A stated first-beat characterization covers the omitted port event.
                    if getattr(level, clears) is None and term.mode == "replace":
                        hw = replace(hw, meta={**hw.meta, "range_resolved_missing": (
                            *hw.meta.get("range_resolved_missing", ()), f"memory.{name}.{clears}")})
            elif kind == "memory_standby":
                standby[name] = (term.id, delta)
                hw = replace(hw, memory=[replace(level, leakage_w=level.leakage_w + delta)
                                         if level.name == name else level for level in hw.memory])
            elif kind == "operation_issue":
                hw = replace(hw, meta={**hw.meta, "range_operation_issue": (term.id, delta)})
            elif kind == "network_startup":
                network[name] = (term.id, delta)
                link = hw.links[name]
                link = replace(link, latency_ns=(link.latency_ns or 0.0) + delta)
                sys = hw.system
                ic, hierarchy = sys.interconnect, sys.collective_hierarchy
                if ic.link == name and ic.latency_us is not None:
                    ic = replace(ic, latency_us=link.latency_ns / 1000)
                if hierarchy.get("within", {}).get("link") == name:
                    hierarchy = {**hierarchy, "within": {**hierarchy["within"], "latency_us": link.latency_ns / 1000}}
                meta = hw.meta
                fabric = meta.get("fabric", {})
                networks = fabric.get("networks", {})
                label = name.removeprefix("fabric_")
                if label in networks and "directed_edges" in networks[label]:
                    route = networks[label]
                    edges = [{**edge, "latency_ns": edge["latency_ns"] + delta} for edge in route["directed_edges"]]
                    placed = {**route, "directed_edges": edges}
                    meta = {**meta, "fabric": {**fabric, "networks": {**networks, label: placed}}}
                    if label in hierarchy.get("placed_networks", {}):
                        hierarchy = {**hierarchy, "placed_networks": {**hierarchy["placed_networks"], label: placed}}
                hw = replace(hw, links={**hw.links, name: link}, meta=meta,
                             system=replace(sys, interconnect=ic, collective_hierarchy=hierarchy))
            else:
                link = hw.links[name]
                router = {**link.router_pipeline, "cycles": link.router_pipeline["cycles"] + delta}
                hw = replace(hw, links={**hw.links, name: replace(link, router_pipeline=router)})
                hw = replace(hw, meta={**hw.meta, "range_wafer_router": (term.id, delta)})
        hw = replace(hw, meta={**hw.meta, "range_memory_delays": delays,
                               "range_network": network, "range_memory_standby": standby})
        if delays:
            reports = [report for observed, _, report, _ in plan.observations if observed is base]
            hw = resolve_windows(base, hw, reports)
        hardware[pool] = hw
    return hardware, {name: {"range_costs": values} for name, values in routes.items()}

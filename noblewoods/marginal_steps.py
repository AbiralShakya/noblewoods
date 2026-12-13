"""Discrete resource purchases through the normal physical compiler and mapper."""

from copy import deepcopy
from dataclasses import dataclass

from noblewoods.fixed_plan import capture_plan, capture_product
from noblewoods.mappers.base import EvaluationError, MATRIX_KINDS, level_capacity
from noblewoods.presets.tile_derivations import SRAM_MACRO_KB
from noblewoods.spec import parse_bytes


@dataclass(frozen=True)
class Purchase:
    pool: str | None
    kind: str
    resource: str
    scope: str
    path: tuple[str, ...]
    installed: int | float
    increment: int | float
    unit: str

    @property
    def field(self):
        from json import dumps

        value = self.path[0]
        for part in self.path[1:]:
            value += f"[{dumps(part)}]" if "." in part else f".{part}"
        return value


def _inventory(pool, hw, declared, *, steps):
    from noblewoods.fabric import catalog

    physical = hw.meta["fabric"]
    wafer = physical.get("wafer_stitch", {})
    if wafer:
        quantity = declared["system"]["wafer_stitch"]
        grid = quantity["rows"] * quantity["columns"]
    else:
        grid = 1
    if steps and any(u.kind in MATRIX_KINDS for u in hw.compute):
        installed = physical["logic"]["array_count"]
        if wafer:
            installed = installed * grid // len(wafer["reticles"])
        yield Purchase(pool, "compute bank", "logic", "hardware", ("logic", "array_count"), installed, grid, "arrays")
    for tier in declared["tiers"]:
        name = tier["name"]
        sku = catalog()["memory"][tier["technology"]]
        level = next(m for m in hw.memory if m.name == name)
        if sku["backend"] == "openram":
            regions = tier.get("regions", sku["regions"])
            size = parse_bytes(tier.get("size") or sku["capacity"])
            yield Purchase(pool, "capacity", name, "hardware", ("tiers", name, "size"), size,
                           regions * SRAM_MACRO_KB * 1024, "B across all declared regions")
            if steps:
                yield Purchase(pool, "active SRAM ports", name, "hardware", ("tiers", name, "active_banks_per_region"),
                               tier.get("active_banks_per_region", sku["active_banks_per_region"]), 1,
                               "active macro ports per region")
        else:
            instances = physical["memory"][name]["instances"]
            yield Purchase(pool, "capacity", name, "hardware", ("tiers", name, "instances"), instances, 1,
                           f"devices ({level_capacity(hw, level) / instances:g} B per device and rank)")
    if steps:
        if wafer:
            lanes = declared["system"]["wafer_stitch"]["lanes_per_direction"]
            yield Purchase(pool, "lanes", "wafer stitch", "hardware",
                           ("system", "wafer_stitch", "lanes_per_direction"), lanes, 1, "lanes per direction")
        for network in ("within", "between"):
            link = declared["system"].get(network)
            if link is None:
                continue
            yield Purchase(pool, "lanes", network, "hardware", ("system", network, "lanes"), link["lanes"], 1,
                           "lanes on every port of this network")
            yield Purchase(pool, "ports", network, "hardware", ("system", network, "links_per_chip"),
                           link["links_per_chip"], 1, "ports per chip")


def _patched(declared, purchase, count):
    data = deepcopy(declared)
    *parts, field = purchase.path
    entry = data
    for name in parts:
        entry = (next(item for item in entry if item["name"] == name)
                 if isinstance(entry, list) else entry[name])
    entry[field] = purchase.installed + count * purchase.increment
    if purchase.field == "logic.array_count":
        data["logic"].pop("compute_area_budget_mm2", None)
    return data


def _fingerprint(plan):
    evaluations = plan.evaluations if hasattr(plan, "evaluations") else [plan]
    homes, workspace = [], []
    for call in evaluations:
        _, records, _ = call.decisions["residency"]
        homes.append(tuple((row.tensor, row.level, row.storage_slot) for row in records))
        reservations = []
        for key, decision in call.decisions.items():
            if not isinstance(key, tuple):
                continue
            if key[0] == "mapping":
                mapping, _ = decision
                tile = mapping.plan
            elif key[0] == "joined mapping":
                mapping, _ = decision
                tile = mapping.plan if mapping else None
            else:
                continue
            if tile is not None:
                reservations.append((key, tile.reserved_bytes))
        workspace.append(tuple(reservations))
    return tuple(homes), tuple(workspace)


def _installed_delta(base, candidate):
    return {
        "arrays": {a.name: b.count - a.count for a, b in zip(base.compute, candidate.compute) if a.count != b.count},
        "memory_capacity_bytes_per_rank": {a.name: level_capacity(candidate, b) - level_capacity(base, a)
                                            for a, b in zip(base.memory, candidate.memory)
                                            if level_capacity(base, a) != level_capacity(candidate, b)},
        "tier_bandwidth_bytes_per_s": {a.name: b.bandwidth_bytes_per_s - a.bandwidth_bytes_per_s
                                        for a, b in zip(base.memory, candidate.memory)
                                        if a.bandwidth_bytes_per_s != b.bandwidth_bytes_per_s},
        "link_lanes": {name: link.lanes - base.links[name].lanes for name, link in candidate.links.items()
                       if name in base.links and link.lanes != base.links[name].lanes},
        "link_bandwidth_bytes_per_s": {
            name: link.bandwidth_bytes_per_s - base.links[name].bandwidth_bytes_per_s
            for name, link in candidate.links.items() if name in base.links
            and link.bandwidth_bytes_per_s != base.links[name].bandwidth_bytes_per_s},
        "network_ports_per_rank": {
            name: network["links_per_chip"] - base.meta["fabric"]["networks"][name]["links_per_chip"]
            for name, network in candidate.meta["fabric"]["networks"].items()
            if network["links_per_chip"] != base.meta["fabric"]["networks"][name]["links_per_chip"]},
        "memory_area_mm2": {a.name: (b.area_mm2 or 0) - (a.area_mm2 or 0)
                            for a, b in zip(base.memory, candidate.memory) if a.area_mm2 != b.area_mm2},
        "memory_leakage_w": {a.name: (b.leakage_w or 0) - (a.leakage_w or 0)
                             for a, b in zip(base.memory, candidate.memory) if a.leakage_w != b.leakage_w},
        "controller_read_windows_bytes": {
            name: tier["read_window"]["reserved_bytes"] -
            base.meta["fabric"]["memory"][name]["read_window"]["reserved_bytes"]
            for name, tier in candidate.meta["fabric"]["memory"].items() if "read_window" in tier
            and tier["read_window"]["reserved_bytes"] !=
            base.meta["fabric"]["memory"][name]["read_window"]["reserved_bytes"]},
        "compute_area_mm2": (candidate.meta["fabric"]["logic"]["logic_area_estimate_mm2"] -
                             base.meta["fabric"]["logic"]["logic_area_estimate_mm2"]),
    }


def _run_purchases(purchases, evaluate, plan, base, settings):
    from noblewoods.marginal import metrics

    rows = []
    before = metrics(base)
    prior_homes, prior_workspace = _fingerprint(plan)
    for buy in purchases:
        domain = range(1, 5) if buy.kind == "capacity" and settings.get("steps") else range(1, 2)
        name = f"{buy.pool}/{buy.resource}" if buy.pool else buy.resource
        row = {"resource": name, "kind": buy.kind, "field": buy.field, "installed": buy.installed,
               "increment": buy.increment, "unit": buy.unit, "status": "discrete",
               "intervention": "Recompile and re-map with the full workload and scheduler policy.",
               "increment_domain": list(domain), "probes": [],
               "first_placement_or_workspace_event": None, "first_timing_event": None,
               "timing_objective": "throughput", "first_timing_event_by_objective": {}}
        checked = []
        for k in domain:
            try:
                result, adopted, physical = evaluate(buy, k)
                after = metrics(result)
                current_homes, current_workspace = _fingerprint(adopted)
                current = after["throughput"]
                old = before["throughput"]
                placement = prior_homes != current_homes
                workspace = prior_workspace != current_workspace
                timing = current.seconds != old.seconds
                probe = {"increment_count": k, "feasible": current.feasible,
                         "placement_changed": placement, "workspace_changed": workspace,
                         "timing_changed": timing, "coupled_changes": physical,
                         "delta_seconds": {key: m.seconds - before[key].seconds for key, m in after.items()
                                           if key in before and m.seconds is not None
                                           and before[key].seconds is not None},
                         "delta_tokens_per_s": (current.tokens / current.seconds - old.tokens / old.seconds
                                                if old.feasible and current.feasible else None)}
                if not current.feasible:
                    probe["reason"] = (result["results"].get("infeasibility_reasons", [])
                                       if isinstance(result, dict) else result.infeasibility_reasons)
                if (placement or workspace) and row["first_placement_or_workspace_event"] is None:
                    row["first_placement_or_workspace_event"] = k
                for key, delta in probe["delta_seconds"].items():
                    if delta:
                        row["first_timing_event_by_objective"].setdefault(key, k)
                row["first_timing_event"] = row["first_timing_event_by_objective"].get("throughput")
                checked.append(k)
            except (ValueError, EvaluationError) as error:
                probe = {"increment_count": k, "feasible": False, "reason": str(error)}
            row["probes"].append(probe)
        if checked and checked == list(domain) and row["first_timing_event"] is None:
            row["no_time_change_through"] = buy.installed + checked[-1] * buy.increment
        if not checked:
            row.update(status="infeasible", reason=row["probes"][0]["reason"])
        rows.append(row)
    return rows


def product_purchases(plan, base, settings):
    from noblewoods.serving import _serving_defaults

    data, root, _ = plan.args
    raw = {name: plan.decisions[("hardware declaration", name)] for name in plan.hardware}
    buys = [buy for pool, hw in plan.hardware.items() if "logic" in raw[pool]
            for buy in _inventory(pool, hw, raw[pool], steps=settings.get("steps"))]
    if settings.get("steps"):
        for name, pool in data.get("pools", {}).items():
            buys.append(Purchase(name, "replicas", name, "pool", ("replicas",),
                                 pool.get("replicas", _serving_defaults()["replicas"]), 1, "replicas"))
        for name, link in data.get("links", {}).items():
            buys.append(Purchase(None, "serving lanes", name, "link", ("lanes",), link["lanes"], 1, "lanes"))

    def price(buy, k):
        altered = deepcopy(data)
        scope = buy.scope
        if scope == "pool":
            altered["pools"][buy.pool]["replicas"] = buy.installed + k
        elif scope == "link":
            altered["links"][buy.resource]["lanes"] = buy.installed + k
        elif buy.pool is None:
            product_fields = {"workload", "placement", "options", "cost", "slo"}
            altered = {key: value for key, value in altered.items() if key in product_fields}
            altered["hardware"] = _patched(raw[None], buy, k)
        else:
            altered["pools"][buy.pool]["hardware"] = _patched(raw[buy.pool], buy, k)
        result, adopted = capture_product(plan.call, altered, root, False)
        if scope == "pool":
            coupled = {"replicas": k, "installed_ranks": k * plan.hardware[buy.pool].system.chips}
        elif scope == "link":
            before = plan.decisions["serving routes"][1][buy.resource]
            after = adopted.decisions["serving routes"][1][buy.resource]
            coupled = {"serving_lanes": k,
                       "wire_bandwidth_bytes_per_s": after["bandwidth_bytes_per_s"] - before["bandwidth_bytes_per_s"],
                       "adapter_lanes": {pool: route.lane_count - before["endpoints"][pool].lane_count
                                         for pool, route in after["endpoints"].items()},
                       "adapter_area_mm2": {pool: route.area_mm2 - before["endpoints"][pool].area_mm2
                                            for pool, route in after["endpoints"].items()}}
        else:
            coupled = _installed_delta(plan.hardware[buy.pool], adopted.hardware[buy.pool])
        return result, adopted, coupled

    return _run_purchases(buys, price, plan, base, settings)


def sweep_purchases(plan, base, settings):
    from noblewoods.fabric import compile_fabric

    hw = plan.hardware
    declaration = hw.meta.get("fabric_declaration")
    if not declaration:
        return []
    buys = list(_inventory(None, hw, declaration, steps=settings.get("steps")))

    def price(buy, k):
        changed = compile_fabric(_patched(declaration, buy, k))
        result, adopted = capture_plan(changed, plan.workload, **plan.options)
        return result, adopted, _installed_delta(hw, changed)

    return _run_purchases(buys, price, plan, base, settings)

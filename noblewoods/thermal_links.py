"""Reprice installed copper channels at the solved package temperature."""
import json
from dataclasses import asdict, replace
from functools import lru_cache

from noblewoods.backends.hotspot import StackError
from noblewoods.floorplan_routes import _parallel_planes, aggregate_branches, parallel_sources
from noblewoods.spec import LinkModel
from noblewoods.thermal_stack import COPPER_TEMPERATURE

# Fixed wire geometry uses the constant-volume coefficient.
_COPPER_TCR_PER_K = COPPER_TEMPERATURE["tcr_per_k"]
_COPPER_REFERENCE_C = COPPER_TEMPERATURE["reference_c"]
_SOURCE = COPPER_TEMPERATURE["source"]
_TEMP_TOL_C = 0.02
_MAX_TRIALS = 8
_BOND_KINDS = {"hybrid_bond_3d", "microbump_3d"}


@lru_cache(maxsize=256)
def _installed(technology, kind, parameters):
    from silicon.links import design_link, link_channel
    from silicon.tech import load_tech

    tech = load_tech(technology)
    params = json.loads(parameters)
    design = design_link(tech, kind, params, compact_sizing=not params.get("esd"))
    channel = link_channel(tech, kind, params)
    return (tech, design, sum(element[1] for element in channel.elems if element[0] == "RC"),
            tuple(element[1] for element in channel.elems if element[0] == "R"))


def _lumped_materials(kind, count, solder):
    """Material of each lumped series resistor in channel order."""
    if kind == "hybrid_bond_3d":
        return ("copper",) * count  # copper landing stub, then the copper-copper bond
    if kind == "microbump_3d":
        return ("copper", "solder")  # copper landing stub, then the solder bump
    return ("solder" if solder else "nominal",) * count  # interposer end microbumps


def _ambient_resistance_bound(receipt, solder):
    coefficients = [(_COPPER_TCR_PER_K, _COPPER_REFERENCE_C)]
    if solder is not None and any(row["material"] == "solder" for row in receipt["lumped_resistance_ohm"]):
        coefficients.append((solder["tcr_per_k"], solder["reference_c"]))
    # The normalized slope is tcr divided by the corner factor. A positive
    # ratio at ambient alone can also result from two negative factors.
    return all(tcr >= 0
               and 0 < 1 + tcr * (receipt["reference_c"] - origin) < float("inf")
               and 0 < 1 + tcr * (receipt["temperature_c"] - origin) < float("inf")
               for tcr, origin in coefficients)


def reprice(link, temperature, *, solder=None, policy="throttle"):
    from silicon.links import design_link

    parameters = dict(link.derived_from or {})
    path = f"thermal.transient.copper_links.{link.name}"
    wire = link.kind in {"wire_2d", "interposer_25d"}
    if ((not wire and link.kind not in _BOND_KINDS) or (wire and parameters.get("length_mm") is None)
            or parameters.get("receiver") != "full_swing" or parameters.get("calibrate") == "spice"
            or "clock_slots_per_span" in parameters or not isinstance(parameters.get("tech"), str)):
        raise StackError(f"{path}: requires an analytically characterized full-swing copper wire, RDL or bond")
    if link.kind == "microbump_3d" and solder is None:
        raise StackError(f"{path}: microbump resistance needs thermal.transient.solder_resistance "
                         "{tcr_per_k, reference_c, source}")
    technology = parameters.pop("tech")
    parameters.pop("kind", None)
    tech, nominal, resistance, lumped = _installed(technology, link.kind, json.dumps(parameters, sort_keys=True))
    reference = tech.corner(parameters["corner"]).temp_c
    coefficients = {"copper": (_COPPER_TCR_PER_K, _COPPER_REFERENCE_C), "nominal": (0.0, reference)}
    if solder is not None:
        coefficients["solder"] = (solder["tcr_per_k"], solder["reference_c"])

    def scale(material):
        tcr, origin = coefficients[material]
        value = (1 + tcr * (temperature - origin)) / (1 + tcr * (reference - origin))
        if value <= 0:
            raise StackError(f"{path}: {material} resistance must remain positive")
        return value

    factor = scale("copper")
    materials = _lumped_materials(link.kind, len(lumped), solder)
    lumped_scale = tuple(scale(material) for material in materials)
    hot = design_link(tech, link.kind, parameters, compact_sizing=not parameters.get("esd"),
                      installed=nominal, copper_r_scale=factor, lumped_r_scale=lumped_scale)
    held = hot.lane_rate_gbps >= link.lane_rate_gbps
    delta_ns = (hot.delay_ps - nominal.delay_ps) * 1e-3
    switching = link.switching_pj_per_toggle + hot.e_toggle_pj - nominal.e_toggle_pj
    priced = replace(link, copper_r_scale=factor, latency_ns=link.latency_ns + delta_ns, switching_pj_per_toggle=switching,
                     energy_pj_per_bit=link.fixed_pj_per_bit + link.activity * switching,
                     lane_rate_gbps=(link.lane_rate_gbps if policy == "ignore"
                                     else min(link.lane_rate_gbps, hot.lane_rate_gbps)),
                     request_latency_ns=None if link.request_latency_ns is None else link.request_latency_ns + delta_ns,
                     write_latency_ns=None if link.write_latency_ns is None else link.write_latency_ns + delta_ns)
    lumped_hot = [value * share for value, share in zip(lumped, lumped_scale)]
    return priced, {"temperature_c": temperature, "reference_c": reference,
                    "reference_ohm": resistance + sum(lumped),
                    "resistance_ohm": resistance * factor + sum(lumped_hot),
                    "lumped_resistance_ohm": [{"material": material, "reference_ohm": value, "resistance_ohm": hot_r}
                                              for material, value, hot_r in zip(materials, lumped, lumped_hot)],
                    "latency_ns": priced.latency_ns, "energy_pj_per_bit": priced.energy_pj_per_bit,
                    "installed_lane_rate_gbps": link.lane_rate_gbps, "sustainable_lane_rate_gbps": hot.lane_rate_gbps,
                    "lane_rate_gbps": priced.lane_rate_gbps, "rate_held": held}


def _routes(hw, links):
    from noblewoods.thermal import PackageThermal

    package = PackageThermal(hw)
    logic, sites = package.link_sites
    routes = []
    for name in links:
        path = f"thermal.transient.copper_links.{name}"
        if name not in hw.links:
            raise StackError(f"{path}: unknown link")
        branches = hw.meta.get("floorplan_branches", {}).get(name)
        if not branches:
            targets = [key for key, share in sites.get(name, [(logic, 1)]) if key and share]
            if any(key is None and share for key, share in sites.get(name, ())):
                raise StackError(f"{path}: all conductive endpoints must be on the modeled package")
            routes.append((name, None, None, None, hw.links[name], targets))
            continue
        for branch, row in enumerate(branches):
            for index, source in enumerate(row.get("sources", (row,))):
                if not source["lane_count"]:
                    continue
                destinations = [package.endpoint(source["host"], source[field]) for field in ("from", "to")]
                if "planes" in source:
                    for plane, row in enumerate(source["planes"]):
                        record = {**row["link_model"], "name": name}
                        routes.append((name, branch, index, plane, LinkModel(**record), destinations))
                else:
                    record = {**source["link_model"], "name": name}
                    routes.append((name, branch, index, None, LinkModel(**record), destinations))
    return package, routes


def _source_rate(original, priced):
    rate = priced["bandwidth_bytes_per_s"]
    return {**original, **priced, "installed_bytes_per_s": rate,
            "effective_bytes_per_s": min(original.get("requested_bytes_per_s", original["effective_bytes_per_s"]), rate)}


def _hardware_at(hw, routes, temperatures, *, solder=None, policy="throttle"):
    branch_tables = hw.meta.get("floorplan_branches", {})
    groups = {name: [list(row.get("sources", (row,))) for row in rows] for name, rows in branch_tables.items()}
    links = dict(hw.links)
    receipts = []
    changed = set()
    plane_updates = {}
    for index, (name, branch, source, plane, model, endpoints) in enumerate(routes):
        updated, detail = reprice(model, temperatures[index], solder=solder, policy=policy)
        receipts.append({"link": name, "branch": branch, "source_port": source, "plane": plane,
                         "destinations": endpoints, **detail})
        if branch is None:
            links[name] = updated
            continue
        changed.add(name)
        row = groups[name][branch][source]
        priced = row if plane is None else row["planes"][plane]
        rate = updated.bandwidth_bytes_per_s
        priced = {**priced, "link_model": asdict(updated), "latency_ns": updated.latency_ns,
                  "energy_pj_per_bit": updated.energy_pj_per_bit, "bandwidth_bytes_per_s": rate}
        if plane is None:
            groups[name][branch][source] = _source_rate(row, priced)
        else:
            planes = plane_updates.setdefault((name, branch, source), list(row["planes"]))
            planes[plane] = priced
    for (name, branch, source), planes in plane_updates.items():
        row = groups[name][branch][source]
        groups[name][branch][source] = _source_rate(row, _parallel_planes(planes))
    for name in changed:
        branch_tables = {**branch_tables, name: [parallel_sources(rows) for rows in groups[name]]}
        aggregate = aggregate_branches(branch_tables[name], hw.links[name].transfer_clock_ghz is not None)
        links[name] = replace(hw.links[name], **aggregate)
    return replace(hw, links=links, meta={**hw.meta, "floorplan_branches": branch_tables}), receipts


def solve(hw, links, evaluate, *, validate=None, solder=None, policy="throttle"):
    """Repeat the electrical schedule and package solve until route temperatures agree.

    A route whose sustainable lane rate falls below its installed rate runs at the lower rate under
    ``throttle``, makes the design infeasible under ``reject`` and keeps the installed rate as a labeled
    counterfactual under ``ignore``."""
    from dataclasses import replace as update

    from noblewoods.range_credits import install_asserted_windows

    package, routes = _routes(hw, links)
    temperatures = [package.geometry[0].cooling.ambient_c] * len(routes)
    residuals = []
    for trial in range(_MAX_TRIALS):
        priced, receipts = _hardware_at(hw, routes, temperatures, solder=solder, policy=policy)
        if "range_read_windows" not in priced.meta:
            priced = install_asserted_windows(priced)
        if trial == 0:
            ambient_priced = priced
            ambient_receipts = receipts
        result = evaluate(priced)
        detail = result.thermal_detail
        if "block_temperature_c" not in detail:
            # With a passive ambient boundary and nondecreasing route resistance,
            # the ambient-priced return path bounds the required window from below.
            if validate is not None and all(_ambient_resistance_bound(row, solder) for row in ambient_receipts):
                validate(ambient_priced)
            return result
        local = detail["active_block_temperature_upper_c"]
        updated = [sum(max(local[block] for blocks in package.targets[target].values()
                           for block in blocks if block in local) for target in endpoints) / len(endpoints)
                   for _, _, _, _, _, endpoints in routes]
        residuals.append(max((abs(a - b) for a, b in zip(temperatures, updated)), default=float()))
        if residuals[-1] <= _TEMP_TOL_C:
            if validate is not None:
                validate(priced)
            short = sorted({row["link"] for row in receipts if not row["rate_held"]})
            status = ("installed lane rates held" if not short else
                      {"throttle": "throttled to the sustainable lane rate", "reject": "infeasible lane rate",
                       "ignore": "counterfactual: installed lane rate above the sustainable rate"}[policy])
            detail["copper_links"] = {"source": _SOURCE, "tcr_per_k": _COPPER_TCR_PER_K,
                                      **({"solder_resistance": solder} if solder is not None else {}),
                                      "residuals_c": residuals, "tolerance_c": _TEMP_TOL_C, "policy": policy,
                                      "status": status, "links_below_installed_rate": short, "routes": receipts}
            if short and policy != "throttle":
                message = (f"copper links {', '.join(short)} cannot hold the installed lane rate "
                           "at the solved conductor temperature")
                result = update(result, warnings=[*result.warnings, message],
                                **({"feasible": False,
                                    "infeasibility_reasons": list(dict.fromkeys(
                                        (*getattr(result, "infeasibility_reasons", ()), message)))}
                                   if policy == "reject" else {}))
            return result
        temperatures = updated
    raise StackError(f"thermal.transient.copper_links: wire temperatures did not converge after {_MAX_TRIALS} solves")

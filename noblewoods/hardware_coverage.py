"""Energy and physical checks for hardware with declared rate coverage."""

from functools import reduce
from operator import add

from noblewoods.mappers.base import link_path
from noblewoods.unpublished import BOARD_LIMIT, LABEL, LINK_DIE_FRACTION, STATIC_POWER, disclosure_lines, unavailable

PACKAGE_STATIC_RESIDUAL_PATH = "meta.thermal_attribution.package_static_residual"


def reserves_scratch(hw):
    return hw.capabilities.reserves_tiled_scratch


def unresolved_static_fraction(hw, watts):
    return bool(watts and hw.package.static_on_die_fraction is None
            and (any(level.location in {"off_package", "package_25d", "stacked_3d"} for level in hw.memory)
                 or hw.system.interconnect.topology
                 or any(die["role"] != "logic" for die in hw.meta.get("fabric", {}).get("dies", ()))))


def has_component_leakage(hw, section, row):
    name = row["name"]
    if row.get("leakage_w") is not None:
        return True
    if section == "compute":
        return f"compute.{name}.leakage_w" in hw.meta.get("routed_compute_evidence", {})
    from noblewoods.unpublished import estimated_dram_fields

    return ("leakage_w" in estimated_dram_fields(hw, name)
            or any(level.name == name and {"array_standby", "estimated_array_standby_w_per_instance"}.intersection(
                level.dram_timing or level.dram_energy_timing or {}) for level in hw.memory))


def installed_network_ports(hw):
    """Count installed ports, including spare ports absent from the routing graph."""
    networks = hw.meta.get("fabric", {}).get("networks", {})
    ic = hw.system.interconnect
    return {row["link"]: row["links_per_chip"] for row in networks.values() if row.get("link")} or (
        {ic.link: ic.links_per_chip} if ic.link else {})


def network_standby_gaps(hw):
    ic = hw.system.interconnect
    if hw.system.chips <= 1 or hw.system.collective_hierarchy.get("levels"):
        return set()
    missing = set()
    for name, ports in installed_network_ports(hw).items():
        link = hw.links[name]
        if link.leakage_w_per_lane is None:
            missing.add(f"links.{name}.leakage_w_per_lane")
        elif link.leakage_w_per_lane and not link.lanes:
            missing.add(f"links.{name}.lanes")
        if link.leakage_w_per_lane != 0 and not ports:
            missing.add("system.interconnect.links_per_chip")
    if ic.topology and not ic.link:
        if ic.idle_w_per_port is None:
            missing.add("system.interconnect.idle_w_per_port")
        if ic.idle_w_per_port != 0 and not ic.links_per_chip:
            missing.add("system.interconnect.links_per_chip")
    return missing


def coverage(hw, dynamic, *, include_idle, link_die_fraction=None, needs_link_attribution=False,
             network_idle_missing=()):
    """Return missing inputs at each reporting boundary."""
    rate_inputs = hw.meta.get("rate_inputs")
    dram_inputs = hw.meta.get("dram_energy_inputs")
    split_missing = include_idle and unresolved_static_fraction(hw, hw.package.static_power_w)
    network_missing = network_standby_gaps(hw) if include_idle and hw.package.static_power_w is None else set()
    declared = unavailable(hw)
    attribution_missing = needs_link_attribution and link_die_fraction is None
    declared_idle = {path for path in declared if path.endswith((".leakage_w", ".leakage_w_per_lane"))
                     or path == STATIC_POWER}
    if (rate_inputs is None and not dram_inputs and not network_idle_missing and not network_missing
            and not (declared.intersection(dynamic) or "package.area_mm2" in declared
                     or (attribution_missing and LINK_DIE_FRACTION in declared)
                     or (include_idle and declared_idle))):
        if not split_missing:
            return {}
        missing = ["package.static_on_die_fraction"]
        return {"die_power": missing, "power_density": missing + ([] if hw.package.area_mm2 else ["package.area_mm2"])}
    authored = rate_inputs if rate_inputs is not None else {"memory": dram_inputs or ()}
    dynamic = set(dynamic)
    from noblewoods.evaluate import ON_DIE_LOCATIONS, ON_STACK_LINK_KINDS

    off_die = {f"memory.{level.name}" for level in hw.memory if level.location not in ON_DIE_LOCATIONS}
    if link_die_fraction == 0:
        off_die.update(f"links.{name}" for name, link in hw.links.items() if link.kind not in ON_STACK_LINK_KINDS)
        off_die.add("system.interconnect")
    # A tier's unknown request granule leaves the request energy of its route open, which lands on its request
    # hops: on the die when one of them is on the die stack, whatever the tier's own location.
    request_granules = {f"memory.{level.name}.access_granularity_bytes" for level in hw.memory
                        if any(name in hw.links and hw.links[name].kind in ON_STACK_LINK_KINDS
                               for name in level.request_path or ())}
    die_dynamic = {key for key in dynamic if key.rpartition(".")[0] not in off_die or key in request_granules}
    idle, die_idle = network_missing.copy(), network_missing.copy()
    if include_idle:
        for name in network_idle_missing:
            key = f"links.{name}.leakage_w_per_lane"
            idle.add(key)
            if any(level.link == name for level in hw.system.collective_hierarchy.get("levels", ())):
                die_idle.add(key)
    if include_idle and hw.package.static_power_w is None:
        idle.update(declared_idle)
        die_idle.update(path for path in declared_idle if path.rpartition(".")[0] not in off_die
                        and (path != STATIC_POWER or hw.package.static_on_die_fraction != 0))
        for section in ("compute", "memory"):
            for row in authored.get(section, ()):
                key = f"{section}.{row['name']}.leakage_w"
                if not has_component_leakage(hw, section, row):
                    idle.add(key)
                    if section == "compute" or any(level.name == row["name"] and
                            level.location in {"on_die", "stacked_3d"} for level in hw.memory):
                        die_idle.add(key)
        dram_names = {row["name"] for row in dram_inputs or ()}
        priced_memory = hw.memory if rate_inputs is not None else (level for level in hw.memory if level.name in dram_names)
        links = {name for level in priced_memory for name in link_path(level)}
        for name in links:
            link = hw.links[name]
            if link.leakage_w_per_lane is None or (link.leakage_w_per_lane and not link.lanes):
                key = f"links.{name}.leakage_w_per_lane" if link.leakage_w_per_lane is None else f"links.{name}.lanes"
                idle.add(key)
                die_idle.add(key)
    if (include_idle and hw.package.static_power_w_per_c and hw.package.die_temp_c is None):
        idle.add("package.die_temp_c")
        if hw.package.static_on_die_fraction != 0:
            die_idle.add("package.die_temp_c")
    if attribution_missing:
        die_dynamic.add(LINK_DIE_FRACTION)
    if split_missing:
        die_idle.add("package.static_on_die_fraction")
    die = die_dynamic | die_idle
    energy = dynamic | idle
    density = die | ({"package.area_mm2"} if not hw.package.area_mm2 else set())
    return {"dynamic_energy": sorted(dynamic), "step_energy": sorted(energy), "board_power": sorted(energy),
            "die_power": sorted(die), "power_density": sorted(density), "idle_power": sorted(idle)}


def unchecked_board_cap(package, missing):
    """Keep the declared budget and its averaging scope when enforcement is unavailable."""
    row = {
        "status": "unchecked",
        "field": BOARD_LIMIT,
        "limit_w_per_rank": package.power_limit_w,
        "scope": package.power_limit_scope or "step",
        "scope_is_default": package.power_limit_scope is None,
        "missing": missing,
    }
    if assumption := package.assumptions.get("power_limit_w"):
        row["assumption"] = assumption
    elif package.source:
        row["source"] = package.source
    return row


def board_cap_basis_line(row):
    if scope := row.get("scope"):
        window = "per-kernel average" if scope == "kernel" else "step average"
        if row["scope_is_default"]:
            window += " [default]"
        basis = f"Board power budget basis  {window}"
        if assumption := row.get("assumption"):
            return f"{basis} | [stated assumption] {assumption}"
        if source := row.get("source"):
            return f"{basis} | {source}"
        return basis
    return None


def active_constraints(result):
    if "unchecked_constraints" in result:
        return result["unchecked_constraints"]
    return {key: result[key] for key in ("board_power_constraint", "thermal_constraint") if key in result}


def installed_power_coverage(results, constraints, declarations):
    """Describe unavailable power inputs with exact installed-product disclosures."""
    metrics = results.get("metric_coverage", {})
    if metrics != constraints.get("metric_coverage", {}):
        return {}
    idle_paths = set(metrics.get("idle_power", ()))
    reported = results.get("unpublished_inputs", {})
    coverage = {}
    for metric, fields in (
        ("idle_power", ("power_w", "tokens_per_j", "j_per_token", "energy_by_component")),
        ("die_power", ("power_on_die_w",)),
        ("power_density", ("power_density_w_mm2",)),
    ):
        if any(field not in results or results[field] is not None for field in fields):
            continue
        if metric == "idle_power" and (
            not idle_paths <= set(metrics.get("step_energy", ())) & set(metrics.get("board_power", ()))
            or any(results.get(field) is not None for field in ("chip_energy_j", "system_energy_j", "system_power_w"))
            or "energy_j_per_rank" not in constraints or constraints["energy_j_per_rank"] is not None
        ):
            continue
        missing = metrics.get(metric, ())
        disclosed = {}
        for path in missing:
            # Die power also depends on dynamic energy, and density on die area.
            # Only accept an exact match to the installed declaration and its scope.
            if declaration := declarations.get(path):
                expected = {**declaration, "classification": LABEL, "status": "unavailable"}
                if reported.get(path) == expected:
                    disclosed[path] = expected
        if disclosed:
            coverage[metric] = {"value": None, "unpublished": disclosed,
                                "missing": [path for path in missing if path not in disclosed]}
    return coverage


def power_coverage_lines(coverage, installed=None):
    installed = installed or {}
    for metric, label in (("idle_power", "Idle power"), ("die_power", "Die power"),
                          ("power_density", "Die power density")):
        scoped = installed.get(metric, {})
        if disclosed := scoped.get("unpublished"):
            yield f"{label} unavailable. Inputs {LABEL}: {', '.join(disclosed)}"
            yield from disclosure_lines(disclosed)
        if missing := scoped.get("missing", coverage.get(metric)):
            yield f"{label} unavailable. Missing: {', '.join(missing)}"


def energy_value(report):
    return None if report.metric_coverage.get("step_energy") else report.system_energy_j


def nullable_sum(*values):
    return None if any(value is None for value in values) else reduce(add, values, 0)


def scale(value, factor):
    if value is None:
        return 0.0 if factor == 0 else None
    return value * factor


def report_metrics(result, missing):
    for row in result.get("ops", []):
        if not row["bytes_by_link"]:
            row.pop("bytes_by_link")
        paths = row.pop("missing_energy", ())
        if paths:
            row["energy_j"] = row["energy_by_component"] = None
            row["missing_energy"] = sorted(paths)
    if not missing:
        return result
    result["metric_coverage"] = missing
    for metric, fields in (
            ("step_energy", ("tokens_per_j", "j_per_token", "chip_energy_j", "system_energy_j",
                             "energy_by_component")),
            ("board_power", ("power_w", "system_power_w")),
            ("die_power", ("power_on_die_w",)), ("power_density", ("power_density_w_mm2",))):
        if missing.get(metric):
            for field in fields:
                if field in result:
                    result[field] = None
    if missing.get("dynamic_energy"):
        for row in result.get("levels", []):
            if f"memory.{row['name']}.energy_pj_per_bit" in missing["dynamic_energy"]:
                row["energy_j"] = None
    return result

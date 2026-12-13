"""Energy and physical checks for hardware with declared rate coverage."""

from functools import reduce
from operator import add

from noblewoods.mappers.base import link_path


def reserves_scratch(hw):
    return hw.capabilities.reserves_tiled_scratch


def coverage(hw, dynamic, *, include_idle, link_die_fraction=None, needs_link_attribution=False):
    """Return missing inputs at each reporting boundary."""
    if not hw.capabilities.checks_metric_coverage:
        return {}
    authored = hw.meta["rate_inputs"]
    dynamic = set(dynamic)
    from noblewoods.evaluate import ON_DIE_LOCATIONS, ON_STACK_LINK_KINDS

    off_die = {f"memory.{level.name}" for level in hw.memory if level.location not in ON_DIE_LOCATIONS}
    if link_die_fraction == 0:
        off_die.update(f"links.{name}" for name, link in hw.links.items() if link.kind not in ON_STACK_LINK_KINDS)
        off_die.add("system.interconnect")
    die_dynamic = {key for key in dynamic if key.rpartition(".")[0] not in off_die}
    idle, die_idle = set(), set()
    if include_idle and hw.package.static_power_w is None:
        for section in ("compute", "memory"):
            for row in authored.get(section, ()):
                key = f"{section}.{row['name']}.leakage_w"
                if row.get("leakage_w") is None:
                    idle.add(key)
                    if section == "compute" or any(level.name == row["name"] and
                            level.location in {"on_die", "stacked_3d"} for level in hw.memory):
                        die_idle.add(key)
        links = {name for level in hw.memory for name in link_path(level)}
        if hw.system.chips > 1 and hw.system.interconnect.topology:
            if hw.system.interconnect.link:
                links.add(hw.system.interconnect.link)
            else:
                idle.add("system.interconnect.link")
                die_idle.add("system.interconnect.link")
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
    if needs_link_attribution:
        die_dynamic.add("meta.thermal_attribution.link_die_fraction")
    if (include_idle and hw.package.static_power_w and hw.package.static_on_die_fraction is None
            and (any(level.location in {"off_package", "package_25d"} for level in hw.memory)
                 or hw.system.interconnect.topology)):
        die_idle.add("package.static_on_die_fraction")
    die = die_dynamic | die_idle
    energy = dynamic | idle
    density = die | ({"package.area_mm2"} if not hw.package.area_mm2 else set())
    return {"dynamic_energy": sorted(dynamic), "step_energy": sorted(energy), "board_power": sorted(energy),
            "die_power": sorted(die), "power_density": sorted(density), "idle_power": sorted(idle)}


def active_constraints(result):
    if "unchecked_constraints" in result:
        return result["unchecked_constraints"]
    return {key: result[key] for key in ("board_power_constraint", "thermal_constraint") if key in result}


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

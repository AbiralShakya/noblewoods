"""Compile device organization, timing minima and conditional command budgets."""

from functools import lru_cache
from math import ceil

from noblewoods.default_assumptions import assertable_quantity, use_default
from noblewoods.dram_timing import resolve_dram_interface
from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml, parse_bytes


@lru_cache
def profiles():
    catalog = load_yaml(HW_DIR.parent / "memory" / "fabric_timing.yaml")
    return {name: resolve_dram_interface(profile) for name, profile in catalog.items()}


def selected_profile(technology, population):
    if population is None:
        return None
    profile = profiles().get(technology)
    if profile is None:
        raise ValueError(f"{technology}.organization has no checked device timing mode")
    height = population["components_per_instance"]
    geometry = profile["organization"].get(height)
    if geometry is None:
        raise ValueError(f"{technology}.organization.components_per_instance has no selected timing profile for {height}")
    density = population["component_density_gib"]
    geometry = {**geometry, **profile.get("organization_by_density_gib", {}).get(density, {}).get(height, {})}
    phy = {**profile, **geometry, "channels_per_instance": population["channels_per_instance"]}
    phy["source"] = f"{profile['source']} {geometry['source']}"
    return phy


def clocked_budgets(profile, key, ck_ns, overridden, groups):
    """Resolve stated budgets in the device command clock."""
    out = {}
    for group, unit in groups:
        record = profile.get(group, {})
        for field, nominal in record.items():
            if field == "source":
                continue
            bounds = profile.get("programmed_limits", {}).get(field)
            if bounds and not bounds[0] <= nominal <= bounds[1]:
                raise ValueError(f"{key}.{group}.{field}: programmed value is outside the selected mode")
            value = nominal if field in overridden else use_default(
                f"{key}.{group}.{field}", nominal, unit, record["source"], relative_sensitivity=True,
                bounds=bounds, conditional=True)
            cycles = ceil(value) if unit == "CK" else ceil(value / ck_ns)
            out[field] = cycles * ck_ns
    return out


def resolve_timing(profile, technology, population, ck_ns, overridden, mode_minima, *, commands=None):
    """Resolve timing in the device command clock before applying user overrides."""
    key = f"memory.fabric_timing.{technology}"
    from noblewoods.dram_timing import _column_command_minima, device_defined_timings

    out = dict(mode_minima)
    groups = [("programmed_cycles", "CK")]
    if not commands:
        groups.append(("command_budget_cycles", "CK"))
    out.update(clocked_budgets(profile, key, ck_ns, overridden, groups))
    out.update(device_defined_timings(technology, ck_ns, overridden))
    array = profile.get("array_budget_ns", {})
    additional = {field: value for field, value in array.items() if field not in out}
    out.update(clocked_budgets({"array_budget_ns": additional}, key, ck_ns, overridden, (("array_budget_ns", "ns"),)))
    out["tRC"] = out["tRAS"] + out["tRP"]
    if not commands:
        out.setdefault("tCCD_write_S", out["tCCD_S"])
        out.setdefault("tCCD_write_L", out["tCCD_L"])
    if "device_command_minima" in profile:
        for field, minimum in _column_command_minima(technology, ck_ns).items():
            out[field] = max(out.get(field, 0), minimum)
    if "retention_budget_ns" in profile:
        budget = profile["retention_budget_ns"]
        retention = use_default(f"{key}.retention_budget_ns.value", budget["value"], "ns", budget["source"],
                                relative_sensitivity=True, conditional=True)
        capacity = parse_bytes(f"{population['component_density_gib']}Gib") * population["components_per_instance"]
        rows_per_bank = capacity / (profile["banks_per_pseudochannel"] * profile["channels_per_instance"]
                                    * profile["pseudochannels_per_channel"] * parse_bytes(profile["page_bytes"]))
        out["tREFI"] = retention / rows_per_bank
    elif "tREFI_ns" in profile:
        out["tREFI"] = assertable_quantity(f"{key}.tREFI_ns", profile["tREFI_ns"], "ns")[0]
    if "refresh_example_ns" in profile:
        height = population["components_per_instance"]
        if refresh := population_refresh_limit(profile, population):
            path, value, source = refresh
            duration = use_default(f"{key}.{path}", value, "ns", source,
                                   relative_sensitivity=True, bounds=(value, float("inf")))
            out["tRFC_all"] = ceil(duration / ck_ns) * ck_ns
        else:
            out["tRFC_all"] = refresh_budget(profile, key, height, ck_ns, overridden)
    out["tRTW"] = float()
    return out


def refresh_budget(profile, key, height, ck_ns, overridden):
    refresh = profile["refresh_example_ns"]
    duration = refresh[height] if "tRFC_all" in overridden else use_default(
        f"{key}.refresh_example_ns.{height}", refresh[height], "ns", refresh["source"],
        relative_sensitivity=True, conditional=True)
    return ceil(duration / ck_ns) * ck_ns


def population_refresh_limit(profile, population):
    table = profile.get("refresh_minimum_ns_by_density_gib", {})
    density = population["component_density_gib"]
    height = population["components_per_instance"]
    value = table.get(density, {}).get(height)
    if value is not None:
        return f"refresh_minimum_ns_by_density_gib.{density}.{height}", value, table["source"]
    return None


def population_refresh_minimum(profile, population, ck_ns):
    if refresh := population_refresh_limit(profile, population):
        return ceil(refresh[1] / ck_ns) * ck_ns
    return None


def resolve_minima(profile, key, ck_ns, *, row_minima=None):
    """Resolve both absolute-time and clock minima from the selected mode."""
    enforced = {"tRCD_read", "tRCD_write", "tRAS", "tRP", "tRP_all"} if row_minima is not None else set()

    def minima(group, unit):
        return {field: assertable_quantity(f"{key}.{group}.{field}", value, unit,
                                          bounds=(value, float("inf")) if field in enforced else None)[0]
                for field, value in profile.get(group, {}).items() if field != "source"}

    absolute = minima("minimum_ns", "ns")
    cycles = minima("minimum_cycles", "CK")
    if row_minima is not None:
        row_minima.update({field: (absolute[field], cycles[field]) for field in sorted(enforced)})
    return {field: max(ceil(absolute.get(field, 0) / ck_ns), cycles.get(field, 0)) * ck_ns
            for field in sorted(absolute.keys() | cycles.keys())}


def standard_minima(profile, key, ck_ns, *, row_minima=None):
    timing = resolve_minima(profile, key, ck_ns, row_minima=row_minima)
    interface = profile["interface"]
    parameters = {field: assertable_quantity(f"{key}.interface.{field}", interface[field], unit)[0]
                  for field, unit in (("tCL", "CK"), ("tCWL", "CK"), ("tREFI_ns", "ns"))}
    timing.update(tCL=parameters["tCL"] * ck_ns, tCWL=parameters["tCWL"] * ck_ns, tREFI=parameters["tREFI_ns"])
    if "tREFI_bank_command_ns" in interface:
        timing["tREFI_bank_command"] = assertable_quantity(
            f"{key}.interface.tREFI_bank_command_ns", interface["tREFI_bank_command_ns"], "ns")[0]
    if "write_precharge_guard_cycles" in interface:
        timing["tWR"] += interface["write_precharge_guard_cycles"] * ck_ns
    return dict(sorted(timing.items()))

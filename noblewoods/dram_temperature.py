"""Select DRAM refresh intervals and row timings at solved device temperatures."""

from collections import defaultdict
from dataclasses import replace
from math import isfinite
from pathlib import Path
import re

from noblewoods.rate_schema import _ABSOLUTE_ZERO_C
from noblewoods.spec import load_yaml


PROFILES = load_yaml(Path(__file__).with_name("presets") / "memory" / "dram_temperature.yaml")
STANDARDS = {protocol: row["source"] for protocol, row in PROFILES.items()}
ALIASES = {"lpddr4x": "lpddr4", "lpddr5x": "lpddr5", "hbm2e": "hbm2", "hbm3e": "hbm3"}
_GIBIT_BYTES = 2**27
_MAX_TRIALS = 8

DEVICE_DEFINED = "device-defined in JEDEC, no standard value"


def protocol_for(technology):
    return ALIASES.get(technology, technology)


def uses_temperature_profile(level):
    protocol = protocol_for(level.technology)
    if not level.dram_timing or protocol not in STANDARDS:
        return False
    temperature = level.dram_timing.get("temperature", {})
    if level.location == "off_package" and not temperature:
        return False
    if protocol in ("hbm2", "hbm3"):
        return bool(temperature.get("bands"))
    return True


def _number(value, path, *, minimum, inclusive=False):
    if (type(value) not in (int, float) or not isfinite(value)
            or value < minimum or (not inclusive and value == minimum)):
        raise ValueError(f"{path}: expected a finite number {'at least' if inclusive else 'greater than'} {minimum}")
    return value


def validate_temperature_config(technology, value, path):
    from noblewoods.rate_schema import _shape, text

    protocol = protocol_for(technology)
    if protocol not in STANDARDS:
        raise ValueError(f"{path}: {technology} has no temperature refresh profile")
    row = _shape(value, path, ("source",), ("bands", "minimum_c", "nominal_refresh_w", "all_bank_nominal_refresh_w"))
    text(row["source"], f"{path}.source")
    profile = PROFILES[protocol]
    default_bands = profile.get("default_bands")
    standard_minimum = profile.get("minimum_c")
    minimum = row.get("minimum_c", standard_minimum)
    if "minimum_c" in row:
        _number(minimum, f"{path}.minimum_c",
                minimum=_ABSOLUTE_ZERO_C if standard_minimum is None else standard_minimum,
                inclusive=standard_minimum is not None)
        if default_bands and minimum > default_bands[-1]["up_to_c"]:
            raise ValueError(f"{path}.minimum_c: exceeds the standard operating grade")
    for field in ("nominal_refresh_w", "all_bank_nominal_refresh_w"):
        if field in row:
            _number(row[field], f"{path}.{field}", minimum=int())
    if "all_bank_nominal_refresh_w" in row and protocol != "lpddr5":
        raise ValueError(f"{path}.all_bank_nominal_refresh_w: only LPDDR5 automatically changes refresh mode")
    if "bands" not in row:
        return row
    if protocol in ("ddr4", "ddr5"):
        raise ValueError(f"{path}.bands: {protocol} refresh bands are specified by JEDEC")
    if not isinstance(row["bands"], list) or not row["bands"]:
        raise ValueError(f"{path}.bands: expected a nonempty list of ascending upper temperature bounds")
    previous = _ABSOLUTE_ZERO_C
    previous_rate, previous_derate = float(), False
    for index, band in enumerate(row["bands"]):
        label = f"{path}.bands[{index}]"
        field = "refresh_rate_multiplier" if protocol == "gddr6" else "code"
        band = _shape(band, label, ("up_to_c", field))
        upper = _number(band["up_to_c"], f"{label}.up_to_c", minimum=previous)
        if index == len(row["bands"]) - 1 and minimum is not None and upper < minimum:
            raise ValueError(f"{label}.up_to_c: must be at least {path}.minimum_c")
        if protocol == "gddr6":
            reference_rate = profile["minimum_refresh_rate_multiplier"]
            rate = _number(band[field], f"{label}.{field}", minimum=reference_rate, inclusive=True)
            derate = False
            if index == 0 and rate != reference_rate:
                raise ValueError(f"{label}.{field}: start with the standard 1x active refresh interval")
        else:
            code = band[field]
            codes = profile["codes"]
            if not isinstance(code, str) or code not in codes:
                raise ValueError(f"{label}.code: choose a quoted operating code from {', '.join(codes)}")
            ratio, derate = codes[code]
            rate = 1 / ratio
            if protocol.startswith("lpddr"):
                nominal = default_bands[0]["up_to_c"]
                maximum = default_bands[-1]["up_to_c"]
                if (upper <= nominal and rate > 1) or (upper > nominal and previous < nominal):
                    raise ValueError(f"{label}.up_to_c: separate the nominal and hot bands at {nominal:g} C")
                if upper > maximum or (previous >= nominal and rate <= 1):
                    raise ValueError(f"{label}: hot bands must request faster refresh and end by {maximum:g} C")
        if rate < previous_rate or derate < previous_derate:
            raise ValueError(f"{label}: refresh frequency and AC derating must be nondecreasing")
        previous, previous_rate, previous_derate = upper, rate, derate
    return row


def temperature_state(technology, temperature_c, config=None):
    """Return the operating band, using closed upper bounds."""
    _number(temperature_c, "DRAM temperature_c", minimum=_ABSOLUTE_ZERO_C)
    protocol = protocol_for(technology)
    config = config or {}
    profile = PROFILES[protocol]
    source = profile["source"]
    junction_bands = protocol in ("hbm2", "hbm3", "gddr6")
    base = {"temperature_c": temperature_c, "standard": source,
            "temperature_basis": ("peak junction temperature" if junction_bands
                                  else "peak die temperature used as a conservative case-temperature proxy")}
    minimum = config.get("minimum_c", profile.get("minimum_c"))
    if minimum is not None:
        base["band_min_c"] = minimum
        base["minimum_temperature_basis"] = (
            "coldest available die junction" if junction_bands else "coldest available die junction proxy")
        if "minimum_c" in config:
            base["minimum_source"] = config["source"]
    if minimum is not None and temperature_c < minimum:
        return {**base, "status": "out of specification",
                "reason": f"Raise DRAM temperature to at least {minimum:g} C for this operating grade."}
    bands = config.get("bands")
    if protocol in ("ddr4", "ddr5"):
        bands = profile["default_bands"]
        basis = "JEDEC temperature bands"
    elif bands:
        basis = f"asserted temperature bands ({DEVICE_DEFINED})"
        base["band_source"] = config["source"]
    elif protocol.startswith("lpddr"):
        bands = profile["default_bands"]
        basis = f"default assumption: {DEVICE_DEFINED}. Use the fastest standardized hot code with AC derating above 85 C."
    else:
        return {**base, "status": "unqualified", "reason": f"Declare temperature.bands for {protocol} ({DEVICE_DEFINED})."}
    base["band_basis"] = basis
    for band in bands:
        if temperature_c <= band["up_to_c"]:
            code = band.get("code")
            ratio, derate = profile["codes"][code] if code is not None else (1 / band["refresh_rate_multiplier"], False)
            offsets = profile["derating_ns"] if derate else {}
            return {**base, "status": "within specification", "band_max_c": band["up_to_c"],
                    **({"code": code, "code_field": "MR4" if protocol.startswith("lpddr") else "TEMP"} if code else {}),
                    "refresh_rate_multiplier": 1 / ratio, "timing_offsets_ns": dict(offsets)}
    return {**base, "status": "out of specification", "band_max_c": bands[-1]["up_to_c"],
            "reason": f"Reduce DRAM temperature to {bands[-1]['up_to_c']:g} C or below."}


def tier_state(level, detail):
    record = level.dram_timing
    owners = {f"memory:{level.name}", f"base:memory:{level.name}"}
    assignments = detail.get("block_assignments", {})
    dies = {block["die"] for block in assignments.values() if owners.intersection(block["inputs"])}
    if not assignments:
        # Explicit stacks can publish a named power key or device region
        # as a junction. A global worst-case label does not identify a tier.
        prefix = re.compile(rf"(?:(?:rank|chip)/\d+/)?{re.escape(level.name)}/\d+(?:/.*)?")
        dies = {name for name in detail.get("tj_c", {})
                if name in {level.name, *owners} or prefix.fullmatch(name)}
    candidates = [(name, temperature) for field in (detail, detail.get("hbm_rail_envelope") or {})
                  for name, temperature in field.get("tj_c", {}).items() if name in dies]
    if candidates:
        candidates.extend((name, temperature) for name, bounds in detail.get("temperature_extrema_c_by_die", {}).items()
                          for temperature in bounds if name in dies)
        candidates.extend((name, temperature) for package in detail.get("transient_packages", ())
                          for row in package["samples"] for name, temperature in row["junction_peak_c"].items()
                          if name in dies)
        if detail.get("transient_packages"):
            candidates.extend((name, detail["ambient_c"]) for name in dies)
    if not candidates:
        return {"status": "unqualified", "standard": STANDARDS[protocol_for(level.technology)],
                "reason": "The thermal model must solve this DRAM tier's die or stack temperature."}
    # A single controller timing profile serves the tier. Use its hottest device,
    # including any hotter value from the HBM rail allocation envelope.
    name, temperature = max(candidates, key=lambda candidate: candidate[1])
    protocol = protocol_for(level.technology)
    config = record.get("temperature", {})
    row = temperature_state(level.technology, temperature, config)
    if "band_min_c" in row and row["status"] != "out of specification":
        cold_die, cold_temperature = min(candidates, key=lambda candidate: candidate[1])
        if cold_temperature < row["band_min_c"]:
            name = cold_die
            row = temperature_state(level.technology, cold_temperature, config)
    row["limiting_die"] = name
    profile = PROFILES[protocol]
    base_limit = profile["base_refresh_limit_ns"]
    timings = record["timings_ns"]
    if row["status"] == "within specification" and base_limit is not None and timings["tREFI"] > base_limit:
        row.update(status="out of specification",
                   reason=f"Set base timings_ns.tREFI to {base_limit:g} ns or less for {protocol}.")
    if (row["status"] == "within specification" and base_limit is not None
            and record["refresh_mode"] == "per_bank"):
        targets = record["organization"]["banks_per_pseudochannel"]
        max_command = profile.get("bank_interval_limit_ns", timings["tREFI"] / targets)
        if timings["tREFI_bank_command"] > max_command:
            row.update(status="out of specification",
                       reason=f"Set base timings_ns.tREFI_bank_command to {max_command:g} ns or less "
                              f"for {protocol} per-bank refresh.")
    if row["status"] == "within specification" and record["refresh_mode"] == "array_rows":
        row.update(status="out of specification", reason=f"Select a JEDEC refresh mode for {protocol}.")
    if protocol in ("hbm2", "hbm3") and row["status"] == "within specification":
        heights = _stack_heights(level.name, assignments)
        if protocol == "hbm3":
            row.update(_hbm3_refresh_requirement(record, heights))
        elif record["refresh_mode"] == "per_bank":
            row.update(_hbm2_refresh_geometry(record, heights))
    if protocol == "gddr6" and row["status"] == "within specification":
        # JESD250D publishes the refresh interval and command operation. A
        # thermally qualified hypothetical device needs its own resolved bin.
        required = timings.keys() - {"tREFI", "tREFI_bank_command"}
        if record["refresh_mode"] == "all_bank":
            required -= {"tRFC_bank", "tRREFD"}
        missing = required - record.get("timings_ns_inputs", {}).keys()
        if missing:
            row.update(status="unqualified",
                       reason="Declare GDDR6 device timing values in timings_ns (" + DEVICE_DEFINED + "): "
                              + ", ".join(sorted(missing)) + ".")
        elif not record.get("timings_ns_source"):
            row.update(status="unqualified",
                       reason="Cite the GDDR6 device timing assertions in dram_timing_overrides.source.")
    return row



def _stack_heights(tier, assignments):
    dram_dice = defaultdict(set)
    for block in assignments.values():
        if f"memory:{tier}" in block["inputs"]:
            instance = next((key for key in block["inputs"] if key.startswith(f"memory:{tier}/")), None)
            if instance is not None:
                dram_dice[(block["rank"], instance)].add(block["die"])
    return {len(stack) for stack in dram_dice.values()}


def _hbm2_refresh_geometry(record, heights):
    """Check the REFSB address count against JESD235C Tables 4 and 68."""
    org = record["organization"]
    capacity = record["instance_capacity_bytes"]
    profile = PROFILES["hbm2"]
    if (capacity and org["channels_per_instance"] == profile["channels_per_stack"]
            and org["pseudochannels_per_channel"] == profile["pseudochannels_per_channel"]):
        channel_gibit = capacity / org["channels_per_instance"] / _GIBIT_BYTES
        counts = profile["bank_counts"]
        expected = {counts.get(height, {}).get(channel_gibit, counts["default"].get(channel_gibit))
                    for height in heights}
        without_height = profile["bank_counts_without_height"]
        if not heights and channel_gibit in without_height:
            expected = {without_height[channel_gibit]}
        if expected == {org["banks_per_pseudochannel"]}:
            return {}
    return {"status": "unqualified",
            "reason": "The HBM2 per-bank command profile needs a JESD235C Table 4 stack organization "
                      "with a matching bank count. Specify the stack or select all_bank refresh."}


def _hbm3_refresh_requirement(record, heights):
    """Check JESD238A Table 93 against the installed device geometry."""
    capacity = record["instance_capacity_bytes"]
    if len(heights) != 1 or not capacity:
        return {"status": "unqualified",
                "reason": "Specify a common HBM3 stack geometry and capacity to check the refresh cycle duration."}
    height, = heights
    per_bank = record["refresh_mode"] == "per_bank"
    banks = record["organization"]["banks_per_pseudochannel"]
    profile = PROFILES["hbm3"]
    if per_bank and height * profile["banks_per_die"] != banks:
        return {"status": "unqualified",
                "reason": "The HBM3 per-bank command profile disagrees with the installed stack height. "
                          "Select matching stack timing or specify a matching all_bank refresh cycle."}
    density = capacity / height / _GIBIT_BYTES
    if per_bank:
        field = "tRFC_bank"
        minimum = profile["refresh_per_bank_ns"].get(density)
    else:
        field = "tRFC_all"
        minimum = profile["refresh_all_bank_ns"].get(density, {}).get(height)
    if minimum is None and field not in record.get("timings_ns_inputs", {}):
        return {"status": "unqualified",
                "reason": f"Declare timings_ns.{field} for this HBM3 density and stack height ({DEVICE_DEFINED})."}
    if minimum is not None and record["timings_ns"][field] < minimum:
        return {"status": "out of specification",
                "reason": f"Set timings_ns.{field} to at least {minimum:g} ns for {height}-high HBM3 "
                          f"with {density:g} Gibit dice."}
    return {}

def apply_state(level, row, *, static_enabled):
    multiplier = row["refresh_rate_multiplier"]
    record = level.dram_timing
    timings = record["timings_ns"]
    adjusted = {**timings, **{name: timings[name] + offset for name, offset in row["timing_offsets_ns"].items()}}
    # A controller refresh setting is a minimum command rate relative to the
    # reference interval. A faster user-programmed rate already meets the requirement.
    reference_rate = record["refresh_rate_multiplier"]
    active_rate = max(multiplier, reference_rate) if "refresh_rate_multiplier" in record.get("controller_inputs", {}) else multiplier
    mode = record["refresh_mode"]
    controller_overrides = record.get("controller_inputs", {})
    command_interval = timings["tREFI" if mode == "all_bank" else "tREFI_bank_command"] / active_rate
    if protocol_for(level.technology) == "lpddr5" and mode == "per_bank":
        # Table 237 distinguishes minimum PB-to-PB command spacing from the
        # shorter wait from PB to ACT in another bank.
        capacity = record["instance_capacity_bytes"]
        channels = record["organization"]["channels_per_instance"]
        profile = PROFILES["lpddr5"]
        spacing_by_capacity = profile["bank_refresh_spacing_ns"]
        density = capacity / channels / _GIBIT_BYTES if capacity else None
        spacing = spacing_by_capacity.get(density, spacing_by_capacity["default"])
        if command_interval < spacing:
            if "refresh_mode" in controller_overrides:
                row.update(status="out of specification",
                           attempted_refresh_rate_multiplier=active_rate, attempted_refresh_mode=mode,
                           attempted_refresh_command_interval_ns=command_interval,
                           reason="LPDDR5 per-bank refresh commands cannot fit. Select all_bank refresh or improve cooling.")
                return level
            mode = "all_bank"
            command_interval = timings["tREFI"] / active_rate
            row["refresh_mode_reason"] = "LPDDR5 per-bank command interval is shorter than tpbR2pbR."
        elif "tRREFD" not in record.get("timings_ns_inputs", {}):
            adjusted["tRREFD"] = profile["bank_refresh_to_act_ns"]
    block = active_rate * timings["tRFC_all" if mode == "all_bank" else "tRFC_bank"] / timings["tREFI"]
    command_block = adjusted.get("tRREFD", float()) / command_interval if mode != "all_bank" else 0
    row.update(applied_refresh_rate_multiplier=active_rate, target_refresh_interval_ns=timings["tREFI"] / active_rate,
               refresh_mode=mode, refresh_command_interval_ns=command_interval, refresh_blocked_fraction=block,
               refresh_command_fraction=command_block)
    if max(block, command_block) >= 1:
        row.update(status="out of specification",
                   reason="Refresh takes the entire service interval. Change the refresh mode, DRAM device, or cooling.")
        return level

    config = record.get("temperature", {})
    power = config.get("nominal_refresh_w")
    all_bank_power = power if mode == record["refresh_mode"] else config.get("all_bank_nominal_refresh_w")
    delta = 0
    if static_enabled:
        if power is not None and all_bank_power is not None:
            applied_power = all_bank_power * active_rate / reference_rate
            delta = applied_power - power
            row.update(refresh_power_w=applied_power, refresh_power_delta_w=delta, energy_source=config["source"])
        elif active_rate != reference_rate or mode != record["refresh_mode"]:
            missing_field = "nominal_refresh_w" if power is None else "all_bank_nominal_refresh_w"
            row["energy_reason"] = f"Declare temperature.{missing_field} ({DEVICE_DEFINED})."
    if active_rate == reference_rate and mode == record["refresh_mode"] and adjusted == timings:
        return level
    return replace(level, dram_timing={**record, "timings_ns": adjusted, "refresh_rate_multiplier": active_rate,
                                       "refresh_mode": mode}, leakage_w=level.leakage_w + delta)


def validate_refresh_power(level):
    record = level.dram_timing or {}
    power = record.get("temperature", {}).get("nominal_refresh_w")
    if power is not None:
        label = f"hardware.memory.{level.name}.dram_timing.temperature.nominal_refresh_w"
        _number(power, label, minimum=int())
        if power > level.leakage_w:
            raise ValueError(f"{label}: must be included in the tier's nominal leakage_w")


def evaluate_at_dram_temperature(evaluate, hw, workload, options):
    """Re-evaluate through the ordinary timing and power paths until the bands agree."""
    levels, reference = [], {}
    for level in hw.memory:
        protocol = protocol_for(level.technology)
        timing = level.dram_timing
        if not timing or protocol not in STANDARDS:
            continue
        validate_refresh_power(level)
        if uses_temperature_profile(level) or "minimum_c" in timing.get("temperature", {}):
            levels.append(level)
        else:
            reason = ("Off-package device temperature and refresh coverage are unresolved."
                      if level.location == "off_package" else "The device's TEMP trip points are unresolved.")
            reference[level.name] = {
                "status": "provisional reference refresh",
                "standard": STANDARDS[protocol],
                "priced_refresh_rate_multiplier": timing["refresh_rate_multiplier"],
                "priced_refresh_mode": timing["refresh_mode"],
                "reason": reason + " Service and energy use the reference refresh timing.",
            }
    report = evaluate(hw, workload, **options)
    detail = report.thermal_detail
    if detail.get("model") != "hotspot" or not detail.get("tj_c"):
        return report
    if not levels:
        if reference:
            detail["dram_temperature"] = reference
        return report

    static_enabled = not any("static_power" in options.get(key, ())
                             for key in ("exclude_terms", "_default_exclude_terms"))
    applied, tested = {}, set()
    priced_signature = ()
    while True:
        detail = report.thermal_detail
        rows = {level.name: tier_state(level, detail) for level in levels}
        changed = {}
        for level in levels:
            row = rows[level.name]
            if row["status"] == "within specification":
                updated = apply_state(level, row, static_enabled=static_enabled)
                if updated is not level:
                    changed[level.name] = updated
        signature = tuple((name, item.dram_timing["refresh_rate_multiplier"],
                           item.dram_timing["refresh_mode"], tuple(item.dram_timing["timings_ns"].items()))
                          for name, item in changed.items())
        if signature == priced_signature:
            break
        if any(row["status"] == "out of specification" for row in rows.values()):
            break
        if signature in tested or len(tested) >= _MAX_TRIALS:
            for row in rows.values():
                if row["status"] == "within specification":
                    row.update(status="unqualified",
                               reason="Refresh and temperature bands did not settle. Adjust cooling or the configured bands.")
            break
        tested.add(signature)
        applied = changed
        priced_signature = signature
        priced = replace(hw, memory=[changed.get(level.name, level) for level in hw.memory],
                         meta={**hw.meta, "_dram_temperature_priced": True,
                               "_dram_reference_tiers": {name: level for level in hw.memory
                                                         if (name := level.name) in changed}})
        report = evaluate(priced, workload, **options)

    for level in levels:
        row = rows[level.name]
        priced = applied.get(level.name, level)
        row["priced_refresh_rate_multiplier"] = priced.dram_timing["refresh_rate_multiplier"]
        row["priced_refresh_mode"] = priced.dram_timing["refresh_mode"]
        if "refresh_power_w" in row and row["status"] == "within specification" and signature == priced_signature:
            row["refresh_energy_j_per_rank"] = row["refresh_power_w"] * report.step_time_s
    detail["dram_temperature"] = {**reference, **rows}
    violations = [f"DRAM {name} {row['status']}. {row['reason']}" for name, row in rows.items()
                  if row["status"] == "out of specification"]
    unresolved = [f"DRAM {name}. {row.get('reason') or row['energy_reason']}" for name, row in rows.items()
                  if row["status"] == "unqualified" or "energy_reason" in row]
    if violations or unresolved:
        if violations or report.feasible is not False:
            report.feasible = False if violations else None
        report.infeasibility_reasons[:] = list(dict.fromkeys((*report.infeasibility_reasons, *violations)))
        report.warnings.extend(unresolved)
        report.tokens_per_s = report.tokens_per_j = report.j_per_token = None
        if unresolved:
            report.thermal_checked = False
            report.terms["thermal"] = False
            report.term_coverage["thermal"] = ("off",)
            for metadata in (report.model_status, report.provenance):
                if "thermal" in metadata:
                    metadata["thermal"]["model"] = "unchecked (DRAM temperature qualification unresolved)"
        if detail.get("status") == "within modeled junction limit":
            detail["status"] = "DRAM out of specification" if violations else "unqualified DRAM temperature"
            detail["reason"] = " ".join(violations or unresolved)
    return report

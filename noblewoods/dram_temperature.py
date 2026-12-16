"""Select DRAM refresh intervals and row timings at solved device temperatures."""

from collections import defaultdict
from dataclasses import replace
from math import ceil, isclose, isfinite
from pathlib import Path
import re

from noblewoods.rate_schema import _ABSOLUTE_ZERO_C
from noblewoods.spec import load_yaml
from noblewoods.thermal_leakage import POWER_REL_TOL, TEMPERATURE_TOL_C


PROFILES = load_yaml(Path(__file__).with_name("presets") / "memory" / "dram_temperature.yaml")
STANDARDS = {protocol: row["source"] for protocol, row in PROFILES.items()}
ALIASES = {"lpddr4x": "lpddr4", "lpddr5x": "lpddr5", "hbm2e": "hbm2", "hbm3e": "hbm3"}
_GIBIT_BYTES = 2**27
_MAX_TRIALS = 8

DEVICE_DEFINED = "device-defined in JEDEC, no standard value"
UNCOVERED_CLOCK = "unqualified DRAM temperature"
CLOCK_BUDGET_EXHAUSTED = "qualification budget exhausted"
_REFERENCE_REFRESH = "provisional reference refresh"
_PRICABLE_STATES = ("within specification", _REFERENCE_REFRESH)


def protocol_for(technology):
    return ALIASES.get(technology, technology)


def operating_timing(level):
    return level.dram_timing or level.dram_energy_timing


def uses_temperature_profile(level):
    protocol = protocol_for(level.technology)
    timing = operating_timing(level)
    if not timing or protocol not in STANDARDS:
        return False
    temperature = timing.get("temperature", {})
    if level.location == "off_package" and not temperature:
        return False
    if protocol in ("hbm2", "hbm3"):
        return bool(temperature.get("bands"))
    return True


def _uses_refresh_temperature(level, timing):
    return protocol_for(level.technology) in STANDARDS and (
        uses_temperature_profile(level) or "minimum_c" in timing.get("temperature", {}))


def _uses_solved_temperature(level, timing):
    return _uses_refresh_temperature(level, timing) or (
        level.location != "off_package" and "array_standby" in timing)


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
    record = operating_timing(level)
    protocol = protocol_for(level.technology)
    refresh_temperature = _uses_refresh_temperature(level, record)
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
        row = {"status": "unqualified",
               "reason": "The thermal model must solve this DRAM tier's die or stack temperature."}
        if protocol in STANDARDS:
            row["standard"] = STANDARDS[protocol]
        return row
    # A single controller timing profile serves the tier. Use its hottest device,
    # including any hotter value from the HBM rail allocation envelope.
    name, temperature = max(candidates, key=lambda candidate: candidate[1])
    if not refresh_temperature:
        return {"status": _REFERENCE_REFRESH, "temperature_c": temperature, "limiting_die": name,
                "refresh_rate_multiplier": record["refresh_rate_multiplier"], "timing_offsets_ns": {},
                "reason": "Service uses the declared refresh timing. Temperature-dependent refresh is unresolved."}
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
    record = operating_timing(level)
    timings = record["timings_ns"]
    offsets = row["timing_offsets_ns"]
    adjusted = {**timings, **{name: timings[name] + offset for name, offset in offsets.items() if name in timings}}
    row_minima = record.get("lpddr_row_minima", {})
    if offsets and row_minima:
        # JESD209-5C Table 406 note 4 adds derating to the absolute minimum before clock quantization.
        overrides = record.get("timings_ns_inputs", {})
        clock = record["clock_ns"]
        for name in offsets.keys() & row_minima.keys():
            minimum_ns, minimum_cycles = row_minima[name]
            base = timings[name] if name in overrides else minimum_ns
            hot_cycles = max(ceil((base + offsets[name]) / clock), minimum_cycles)
            adjusted[name] = hot_cycles * clock
        adjusted["tRC"] = timings["tRC"] + sum(adjusted[name] - timings[name] for name in ("tRAS", "tRP"))
    # A controller refresh setting is a minimum command rate relative to the
    # reference interval. A faster user-programmed rate already meets the requirement.
    reference_rate = record["refresh_rate_multiplier"]
    active_rate = max(multiplier, reference_rate) if "refresh_rate_multiplier" in record.get("controller_inputs", {}) else multiplier
    mode = record["refresh_mode"]
    controller_overrides = record.get("controller_inputs", {})
    bank_interval = timings["tREFI"] / active_rate
    command_interval = bank_interval if mode == "all_bank" else timings["tREFI_bank_command"] / active_rate
    refresh = None
    if mode == "per_bank" and "jesd238a_commands" in record:
        from noblewoods.dram_timing import DRAMTimingError, hbm3_refpb_rotation

        try:
            refresh = hbm3_refpb_rotation(record, adjusted, active_rate)
        except DRAMTimingError:
            row.update(status="out of specification",
                       attempted_refresh_rate_multiplier=active_rate, attempted_refresh_mode=mode,
                       attempted_refresh_command_interval_ns=command_interval,
                       reason="HBM3 per-bank refresh leaves no whole row-command clock. "
                              "Change the refresh mode, DRAM device, or cooling.")
            return level
        command_interval = refresh.command_interval_ns
        bank_interval = refresh.bank_interval_ns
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
    block = adjusted["tRFC_all" if mode == "all_bank" else "tRFC_bank"] / bank_interval
    command_block = 0
    if refresh is not None:
        command_block = refresh.command_fraction
    elif mode != "all_bank":
        command_block = adjusted.get("tRREFD", 0) / command_interval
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
    priced = {**record, "timings_ns": adjusted, "refresh_rate_multiplier": active_rate, "refresh_mode": mode}
    delta = 0
    if static_enabled:
        if energy := record.get("array_refresh_energy"):
            from noblewoods.dram_energy import refresh_power, standby_power

            power = (refresh_power(record, energy) or 0.0) * record["instances"]
            applied_power = refresh_power(priced, energy)
            if applied_power is None:
                row.setdefault("energy_missing", []).append(f"memory.{level.name}.dram_circuit.refresh.{mode}")
                row["energy_reason"] = f"Declare {row['energy_missing'][-1]}."
            else:
                applied_power *= record["instances"]
                delta = applied_power - power
                row.update(refresh_power_w=applied_power, refresh_power_delta_w=delta,
                           energy_source=record.get("published_refresh_source")
                           or f"Asserted memory.{level.name}.dram_circuit rail loads and refresh targets.")
            if record.get("partial_array_refresh"):
                # Evaluation charges refresh from the adjusted timing directly.
                delta = 0
            standby = record.get("array_standby")
            current_w = standby_power(standby, row["temperature_c"]) if standby else None
            if standby and current_w is None:
                path = f"memory.{level.name}.dram_circuit.standby"
                row.setdefault("energy_missing", []).append(path)
                reason = f"Characterize {path} at the solved temperature."
                row["energy_reason"] = (row.get("energy_reason", "") + " " + reason).strip()
            elif standby:
                standby_delta = (current_w - standby_power(standby, standby["reference_c"])) * record["instances"]
                delta += standby_delta
                row.update(standby_power_w=current_w * record["instances"], standby_power_delta_w=standby_delta)
        elif power is not None and all_bank_power is not None:
            if refresh is not None:
                nominal_rotation = hbm3_refpb_rotation(record, timings, reference_rate)
                rate_ratio = nominal_rotation.rotation_clocks / refresh.rotation_clocks
            else:
                rate_ratio = active_rate / reference_rate
            applied_power = all_bank_power * rate_ratio
            delta = applied_power - power
            row.update(refresh_power_w=applied_power, refresh_power_delta_w=delta, energy_source=config["source"])
        elif active_rate != reference_rate or mode != record["refresh_mode"]:
            missing_field = "nominal_refresh_w" if power is None else "all_bank_nominal_refresh_w"
            row["energy_reason"] = f"Declare temperature.{missing_field} ({DEVICE_DEFINED})."
    if not delta and active_rate == reference_rate and mode == record["refresh_mode"] and adjusted == timings:
        return level
    field = "dram_timing" if level.dram_timing else "dram_energy_timing"
    return replace(level, leakage_w=level.leakage_w + delta, **{field: priced})


def validate_refresh_power(level):
    record = operating_timing(level) or {}
    power = record.get("temperature", {}).get("nominal_refresh_w")
    if power is not None:
        label = f"hardware.memory.{level.name}.dram_timing.temperature.nominal_refresh_w"
        _number(power, label, minimum=int())
        if power > level.leakage_w:
            raise ValueError(f"{label}: must be included in the tier's nominal leakage_w")


def uncovered_clock_receipt(trial, missing):
    receipt = {key: trial[key] for key in ("factor", "sram_temperature_failures") if key in trial}
    if rail := trial.get("grid_unresolved_rail"):
        receipt.update(grid_unresolved_rail=rail, grid_limit_failure=rail)
    if trial["status"] == CLOCK_BUDGET_EXHAUSTED:
        receipt["status"] = CLOCK_BUDGET_EXHAUSTED
        if "reason" in trial:
            receipt["reason"] = trial["reason"]
    else:
        receipt["status"] = UNCOVERED_CLOCK
    return {**receipt, "board_limit_exceeded": None, "dram_energy_missing": sorted(missing)}


def withdraw_grid_load_verdict(detail):
    """Remove demand-dependent rail checks when operating power is unresolved."""
    failure = detail.pop("grid_limit_failure", None)
    rail = detail.get("grid_unresolved_rail")
    if rail:
        detail["grid_limit_failure"] = rail
    if delivery := detail.get("power_delivery"):
        delivery.pop("dc_drop_check_v", None)
        if "dc_drop_status" in delivery:
            delivery["dc_drop_status"] = "unchecked"
        delivery.update(status="unqualified", reason=rail or UNCOVERED_CLOCK)
    if detail.get("pdn_grid_loss") or detail.get("pdn_grid_status"):
        detail["pdn_grid_status"] = {"status": "unqualified", "reason": rail or UNCOVERED_CLOCK}
    return failure if failure != rail else None


def _price_tier(level, row, *, static_enabled):
    if row["status"] in _PRICABLE_STATES:
        return apply_state(level, row, static_enabled=static_enabled)
    if row["status"] == "unqualified" and static_enabled and "array_standby" in operating_timing(level):
        row["energy_missing"] = [f"memory.{level.name}.dram_circuit.standby"]
    return level


def clock_energy_gaps(levels, detail):
    """Check the required rail data at this trial's own solved temperature."""
    if detail.get("model") != "hotspot" or not detail.get("tj_c"):
        return []
    missing = set()
    for level in levels:
        timing = operating_timing(level)
        if not timing or not _uses_solved_temperature(level, timing):
            continue
        row = tier_state(level, detail)
        _price_tier(level, row, static_enabled=True)
        missing.update(row.get("energy_missing", ()))
    return sorted(missing)


def evaluate_at_dram_temperature(evaluate, hw, workload, options):
    """Re-evaluate through the ordinary timing and power paths until the bands agree."""
    levels, reference = [], {}
    for level in hw.memory:
        protocol = protocol_for(level.technology)
        timing = operating_timing(level)
        if not timing:
            continue
        validate_refresh_power(level)
        if _uses_solved_temperature(level, timing):
            levels.append(level)
        elif protocol in STANDARDS:
            reason = ("Off-package device temperature and refresh coverage are unresolved."
                      if level.location == "off_package" else "The device's TEMP trip points are unresolved.")
            reference[level.name] = {
                "status": "provisional reference refresh",
                "standard": STANDARDS[protocol],
                "priced_refresh_rate_multiplier": timing["refresh_rate_multiplier"],
                "priced_refresh_mode": timing["refresh_mode"],
                "reason": reason + " Service uses the reference refresh timing. Energy depends on circuit coverage.",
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
    applied, priced_rows, tested = {}, {}, set()
    priced_signature = ()
    settled = False
    while True:
        detail = report.thermal_detail
        rows = {level.name: tier_state(level, detail) for level in levels}
        changed = {}
        for level in levels:
            row = rows[level.name]
            updated = _price_tier(level, row, static_enabled=static_enabled)
            if updated is not level:
                changed[level.name] = updated
        signature = tuple((name, timing["refresh_rate_multiplier"], timing["refresh_mode"],
                           tuple(timing["timings_ns"].items()), item.leakage_w)
                          for name, item in changed.items() if (timing := operating_timing(item)))
        if any(row["status"] == "out of specification" for row in rows.values()):
            break
        settled = signature == priced_signature or (
            len(signature) == len(priced_signature) and all(
                current[:-1] == previous[:-1]
                and abs(rows[current[0]]["temperature_c"] - priced_rows[current[0]]["temperature_c"]) <= TEMPERATURE_TOL_C
                and isclose(current[-1], previous[-1], rel_tol=POWER_REL_TOL)
                for current, previous in zip(signature, priced_signature)
            )
        )
        if settled:
            break
        if signature in tested or len(tested) >= _MAX_TRIALS:
            for row in rows.values():
                if row["status"] in _PRICABLE_STATES:
                    row.update(status="unqualified",
                               reason="Refresh and temperature bands did not settle. Adjust cooling or the configured bands.")
            for level in levels:
                if "array_standby" in operating_timing(level) and static_enabled:
                    rows[level.name].setdefault("energy_missing", []).append(
                        f"memory.{level.name}.dram_circuit.standby operating point")
            break
        tested.add(signature)
        applied = changed
        priced_rows = rows
        priced_signature = signature
        priced = replace(hw, memory=[changed.get(level.name, level) for level in hw.memory],
                         meta={**hw.meta, "_dram_temperature_priced": True,
                               "_dram_reference_tiers": {name: level for level in hw.memory
                                                         if (name := level.name) in changed}})
        report = evaluate(priced, workload, **options)

    for level in levels:
        row = rows[level.name]
        priced = applied.get(level.name, level)
        timing = operating_timing(priced)
        row["priced_refresh_rate_multiplier"] = timing["refresh_rate_multiplier"]
        row["priced_refresh_mode"] = timing["refresh_mode"]
        if row["status"] in _PRICABLE_STATES and settled:
            for field in ("standby_power_w", "standby_power_delta_w"):
                if field in priced_rows.get(level.name, {}) and "energy_missing" not in row:
                    row[field] = priced_rows[level.name][field]
        if "refresh_power_w" in row and row["status"] in _PRICABLE_STATES and settled:
            row["refresh_energy_j_per_rank"] = row["refresh_power_w"] * report.step_time_s
    detail["dram_temperature"] = {**reference, **rows}
    energy_missing = {field for row in rows.values() for field in row.get("energy_missing", ())}
    if energy_missing:
        domain = detail.get("clock_domain", {})
        if not options.get("_fixed_thermal_clock") and (domain.get("binding") or options.get("_clock_trial")):
            nominal = evaluate_at_dram_temperature(
                evaluate, hw, workload, {**options, "_fixed_thermal_clock": True, "_clock_trial": None})
            search = nominal.thermal_detail.get("clock_search")
            factor = domain.get("factor")
            original_trials = detail.get("clock_search", {}).get("trials", ())
            native_timeout = [trial for trial in original_trials if trial["status"] == CLOCK_BUDGET_EXHAUSTED]
            if search and factor is not None and factor not in search["tested_factors"]:
                search["tested_factors"].append(factor)
                attempted = next((trial for trial in original_trials if trial["factor"] == factor),
                                 {"factor": factor, "status": UNCOVERED_CLOCK})
                search["trials"].append(uncovered_clock_receipt(attempted, energy_missing))
                nominal.warnings.append(
                    f"Clock x{factor:.5g} unchecked. Missing DRAM rail data: {', '.join(sorted(energy_missing))}.")
            if search and native_timeout:
                carried = {trial["factor"]: trial for trial in search["trials"]}
                for trial in native_timeout:
                    clock = trial["factor"]
                    missing = set(trial.get("dram_energy_missing", ()))
                    missing.update(carried.get(clock, {}).get("dram_energy_missing", ()))
                    carried[clock] = uncovered_clock_receipt(trial, missing) if missing else trial
                    if (reason := trial.get("reason")) and reason not in nominal.warnings:
                        nominal.warnings.append(reason)
                search.update(tested_factors=list(carried), trials=list(carried.values()))
                nominal.thermal_detail.update(clock_search_stop=CLOCK_BUDGET_EXHAUSTED,
                                              operating_point_qualification="unverified search")
                if CLOCK_BUDGET_EXHAUSTED not in nominal.warnings:
                    nominal.warnings.append(CLOCK_BUDGET_EXHAUSTED)
                if nominal.feasible is True:
                    nominal.feasible = None
            return nominal
        detail["dram_energy_missing"] = sorted(energy_missing)
        grid_failure = withdraw_grid_load_verdict(detail)
        for metric in ("idle_power", "step_energy", "board_power", "die_power", "power_density"):
            report.metric_coverage[metric] = sorted(
                energy_missing.union(report.metric_coverage.get(metric, ())) - {grid_failure})
        report.terms["static_power"] = False
        if hasattr(report, "_scheduled_heat"):
            del report._scheduled_heat
        provisional_exclusion = f"thermal limit ({detail['status']})"
        report.excludes[:] = [f"thermal limit ({UNCOVERED_CLOCK})" if item == provisional_exclusion else item
                              for item in report.excludes]
        search_stop = None
        if detail.get("clock_search_stop") != CLOCK_BUDGET_EXHAUSTED:
            search_stop = detail.pop("clock_search_stop", None)
            detail.pop("operating_point_qualification", None)
        bypass = f"thermal qualification bypassed: {detail.get('reason')}"
        report.warnings[:] = [warning for warning in report.warnings
                              if warning not in (search_stop, bypass)
                              and not warning.startswith("joint thermal and electrical clock selection:")]
        if network := detail.get("package_network_power"):
            network.pop("package_cap_worst_rank_w", None)
        detail["power_scope"] = "Diagnostic power map at the attempted DRAM operating point."
        for key in ("board_power_w_per_rank", "board_static_w_per_rank", "board_cap_required_w_per_rank",
                    "margin_c", "operating_junction_margin_c", "characterized_clock_limits",
                    "package_network_heat_envelope", "tj_max_c", "density_prefilter"):
            detail.pop(key, None)
        for row in detail.get("package_occupancy", ()):
            for key in ("margin_c", "operating_junction_margin_c", "status"):
                row.pop(key, None)
        for row in (*detail.get("mesh_history", ()), *detail.get("mesh", {}).get("history", ())):
            row.pop("margin_c", None)
        for envelope in (detail.get("hbm_rail_envelope"), detail.get("transient"),
                         *detail.get("transient_packages", ())):
            if envelope:
                for row in (envelope, envelope.get("hbm_rail_envelope") or {}):
                    for key in ("margin_c", "junction_margin_c"):
                        row.pop(key, None)
        if "board_limit_exceeded" in detail:
            detail["board_limit_exceeded"] = None
        if search := detail.get("clock_search"):
            search.pop("rejected_trial_pricing", None)
            search["trials"] = [
                uncovered_clock_receipt(trial, energy_missing.union(trial.get("dram_energy_missing", ())))
                for trial in search["trials"]
            ]
            for trial in search["trials"]:
                if trial["status"] == CLOCK_BUDGET_EXHAUSTED and (reason := trial.get("reason")):
                    if reason not in report.warnings:
                        report.warnings.append(reason)
        for row in detail.get("default_assumptions", {}).values():
            row.pop("sensitivity", None)
            row.pop("sensitivity_cases", None)
        if plan := options.get("_fixed_plan"):
            limits = plan.plan.limits
            for key in tuple(limits):
                if key == "package.power_limit_w" or key.startswith("thermal.tj_max_c."):
                    del limits[key]
            limits["thermal_checked"] = False
        failures = {grid_failure, *(detail.pop(key, None) for key in ("board_limit_failure", "junction_limit_failure"))}
        if failures - {None}:
            report.infeasibility_reasons[:] = [reason for reason in report.infeasibility_reasons
                                              if reason not in failures]
            report.warnings[:] = [warning for warning in report.warnings if warning not in failures]
            if not report.infeasibility_reasons:
                report.feasible = None
        if hw.package.power_limit_w is not None and "power_limit" not in options.get("exclude_terms", ()):
            report.terms["power_limit"] = False
            for metadata in (report.model_status, report.provenance):
                if "power_limit" in metadata:
                    metadata["power_limit"]["model"] = "unchecked (DRAM rail coverage unresolved)"
            report.term_coverage["power_limit"] = ("off",)
            report.board_power_constraint = {
                "status": "unchecked", "field": "package.power_limit_w",
                "limit_w_per_rank": hw.package.power_limit_w, "missing": report.metric_coverage["board_power"],
            }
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
            report.thermal_constraint = {
                "status": "unchecked", "model": detail["model"], "field": "thermal.model",
                "policy": report.thermal_policy, "reason": " ".join(unresolved),
                "missing": sorted(energy_missing),
            }
            for metadata in (report.model_status, report.provenance):
                if "thermal" in metadata:
                    metadata["thermal"]["model"] = "unchecked (DRAM temperature qualification unresolved)"
        if energy_missing or detail.get("status") == "within modeled junction limit":
            detail["status"] = "DRAM out of specification" if violations else UNCOVERED_CLOCK
            detail["reason"] = " ".join(violations or unresolved)
    return report

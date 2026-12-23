"""Technology-derived stream and gather DRAM service bounds.

Saturating bank-striped controller model. It distinguishes command resources,
DQ turnaround, and the time needed to recycle an individual bank. The selected
standard mode or stated conditional budgets determine the command timing.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from copy import copy, deepcopy
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple

from vlsr import hbm_accuracy
from vlsr.marginal_trace import exact_key, tracing
from vlsr.memory_pricing import active_pricing, configuration_token, remember, scalar_key
from vlsr.spec import MemoryLevel, parse_bytes, load_yaml


BITS_PER_BYTE = 8
NANOSECONDS_PER_SECOND = 1e9
PICOSECONDS_PER_NANOSECOND = 1000
DEVICE_DEFINED_BASIS = "default assumption: device-defined in JEDEC, no standard value"


class DRAMTimingError(ValueError):
    """Timing constraints leave no service interval for payload traffic."""


def _share_immutable(self, memo):
    """Copies share a record whose fields are all immutable."""
    return self


class DirectionBytes(NamedTuple):
    __deepcopy__ = _share_immutable
    read_bytes: float
    write_bytes: float

    @property
    def bytes(self) -> float:
        return self.read_bytes + self.write_bytes


class AddressedExtent(NamedTuple):
    __deepcopy__ = _share_immutable
    """Contiguous local byte addresses in one pseudochannel."""

    pc: int
    start: int
    read_bytes: float
    write_bytes: float

    @property
    def bytes(self):
        return self.read_bytes + self.write_bytes


def addressed_units(start, size, granule):
    return math.ceil((start + size) / granule) - start // granule if size else 0


@lru_cache
def _catalog() -> dict:
    return load_yaml(Path(__file__).with_name("presets") / "memory" / "dram_timing.yaml")


def resolve_dram_interface(profile: dict) -> dict:
    """Bind a selected pin-interface mode to a device or fabric profile."""
    mode = profile.get("interface_geometry")
    if mode is None:
        return profile
    geometry = _catalog()["interface_geometries"][mode]
    return {**profile, **geometry["fields"]}


@lru_cache
def _device_profiles() -> dict:
    return {name: resolve_dram_interface(profile) for name, profile in _catalog()["devices"].items()}


def dram_timing_catalog() -> dict:
    """Return the catalog with effective device geometry and its mode sources."""
    return {**_catalog(), "devices": _device_profiles()}


def _device_burst_bytes(profile: dict) -> int:
    return profile["prefetch_beats"] * profile["bits_per_pseudochannel"] // BITS_PER_BYTE


def standard_device_burst_bytes(technology: str) -> int:
    """Return the pin burst of the catalog's modeled mode for this technology."""
    return _device_burst_bytes(_device_profiles()[technology])


def _positive(label: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return float(value)


def _fraction(label: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be in [0, 1]")
    return float(value)


def _whole(label: str, value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _organization_budgets(technology: str, sku: dict) -> dict:
    if "organization_budget" not in sku:
        return sku
    from vlsr.default_assumptions import use_default

    budget = sku["organization_budget"]
    counts = {field: use_default(
        f"memory.dram_timing.devices.{technology}.organization.{field}", value, "count", budget["source"],
        sensitivity=(max(1, value // 2), 2 * value), bounds=(1, math.inf), conditional=True,
    ) for field, value in budget.items() if field != "source"}
    if "page_size_bytes" in counts:
        counts["page_bytes"] = counts.pop("page_size_bytes")
    return {**sku, **counts}


def _organization(sku: dict, io_bits: int | None, instance_capacity_bytes: float | None) -> tuple[dict, int]:
    result = {key: sku[key] for key in ("bits_per_pseudochannel", "pseudochannels_per_channel",
                                       "banks_per_pseudochannel", "bank_groups", "pin_transfers_per_clock")}
    dense = ("dense_page_from" in sku and instance_capacity_bytes is not None
             and instance_capacity_bytes >= parse_bytes(sku["dense_page_from"]))
    result["page_bytes"] = parse_bytes(sku["dense_page_bytes"] if dense else sku["page_bytes"])
    if result["banks_per_pseudochannel"] % result["bank_groups"]:
        raise ValueError("DRAM bank count must be a multiple of its bank-group count")
    result["burst_bytes"] = _device_burst_bytes(sku)
    result["shared_row_and_column_bus"] = result["pseudochannels_per_channel"] == 1
    channel_bits = result["bits_per_pseudochannel"] * result["pseudochannels_per_channel"]
    if io_bits is None:
        io_bits = channel_bits * sku["channels_per_instance"]
    else:
        _whole("DRAM instance data pins", io_bits)
        if io_bits % channel_bits:
            raise ValueError(f"{io_bits} data pins cannot populate {channel_bits}-bit DRAM channels")
    result["channels_per_instance"] = io_bits // channel_bits
    result["pseudochannels_per_instance"] = result["channels_per_instance"] * result["pseudochannels_per_channel"]
    if instance_capacity_bytes is not None:
        result["modeled_rows_per_bank_from_capacity"] = instance_capacity_bytes / (
            result["page_bytes"] * result["pseudochannels_per_instance"] * result["banks_per_pseudochannel"])
    return result, io_bits


def _device_timing(technology, sku, org, clock_ns, instance_capacity_bytes, overridden, bank_refresh_ns, mode_minima):
    from vlsr.default_assumptions import assertable_quantity, use_default
    from vlsr.fabric_dram_timing import clocked_budgets, profiles, refresh_budget, resolve_minima

    def budget(group, field, unit, values):
        nominal = values[field]
        if field in overridden:
            return nominal
        minimum = sku.get("budget_minimum_ns", {}).get(field) if unit == "ns" else None
        return use_default(f"memory.dram_timing.{group}.{field}", nominal, unit, values["source"],
                           relative_sensitivity=True, conditional=True,
                           bounds=(minimum, math.inf) if minimum is not None else None)

    key = f"memory.dram_timing.devices.{technology}"
    out = resolve_minima(sku, key, clock_ns)
    # The reference device profile supplies refresh duration and cadence.
    out.update({field: value for field, value in mode_minima.items() if field not in {"tRFC_all", "tREFI"}})
    if mode := sku.get("programmable_clock_mode"):
        profile = profiles()[mode]
        out.update(resolve_minima(profile, f"memory.fabric_timing.{mode}", clock_ns))
        out.update(clocked_budgets(profile, f"memory.fabric_timing.{mode}", clock_ns, overridden,
                                   (("programmed_cycles", "CK"), ("command_budget_cycles", "CK"),
                                    ("array_budget_ns", "ns"))))
        if ("refresh_example_ns" in profile and instance_capacity_bytes is not None
                and instance_capacity_bytes == parse_bytes(sku["dense_page_from"])):
            out["tRFC_all"] = refresh_budget(profile, f"memory.fabric_timing.{mode}", 1, clock_ns, overridden)
    out.update(device_defined_timings(technology, clock_ns, overridden))
    if bank_refresh_ns is not None:
        out["tRFC_bank"] = bank_refresh_ns
    for group, unit in (("command_budget_cycles", "CK"), ("array_budget_ns", "ns")):
        global_budget = _catalog()[group]
        device_budget = sku.get(group, {})
        values = {**global_budget, **device_budget}
        for field in (name for name in values if name != "source" and name not in out):
            value = (budget(f"devices.{technology}.{group}", field, unit, device_budget) if field in device_budget
                     else budget(group, field, unit, global_budget))
            out[field] = math.ceil(value if unit == "CK" else value / clock_ns) * clock_ns
    out = dict(sorted(out.items()))
    out.update(tRC=out["tRAS"] + out["tRP"], tCCD_write_S=out["tCCD_S"],
               tCCD_write_L=out["tCCD_L"], tRTW=float())
    banks = org["banks_per_pseudochannel"]
    if retention := sku.get("retention_budget"):
        capacity = instance_capacity_bytes
        if capacity is None:
            bank_mib = budget("retention_budget", "bank_capacity_mib", "MiB/bank", retention)
            capacity = parse_bytes(f"{bank_mib}MiB") * org["pseudochannels_per_instance"] * banks
        rows = capacity / (org["page_bytes"] * org["pseudochannels_per_instance"] * banks)
        out["tREFI"] = budget("retention_budget", "retention_ns", "ns", retention) / rows
    elif refresh := sku.get("refresh_interval_budget"):
        out["tREFI"] = budget(f"devices.{technology}.refresh_interval_budget", "tREFI", "ns", refresh)
    else:
        out["tREFI"] = assertable_quantity(f"{key}.tREFI_ns", sku["tREFI_ns"], "ns")[0]
    out.setdefault("tREFI_bank_command", out["tREFI"] / banks)
    return out


def device_defined_timings(technology, clock_ns, overridden):
    from vlsr.default_assumptions import use_default

    archive = _device_profiles().get(technology, {}).get("device_defined_array_archive")
    if not archive:
        return {}
    table = _archive_timing(_archive(archive), clock_ns)
    sensitivity = _catalog()["device_defined_sensitivity"]
    out = {}
    for field in ("tRCD_read", "tRCD_write", "tRP", "tRAS", "tFAW"):
        nominal = table[field]
        value = nominal if field in overridden else use_default(
            f"memory.dram_timing.devices.{technology}.device_defined.{field}", nominal, "ns", DEVICE_DEFINED_BASIS,
            sensitivity=(sensitivity["low_multiplier"] * nominal, sensitivity["high_multiplier"] * nominal),
            conditional=True,
        )
        out[field] = math.ceil(value / clock_ns) * clock_ns
    return out


def _column_command_minima(technology, clock_ns):
    sku = _device_profiles().get(technology, {})
    from vlsr.fabric_dram_timing import resolve_minima

    minimum = resolve_minima(sku, f"memory.dram_timing.devices.{technology}", clock_ns)
    for field in ("tCCD_S", "tCCD_L"):
        if field in minimum:
            minimum[field.replace("tCCD", "tCCD_write")] = minimum[field]
    return minimum


def validate_timing_overrides(technology, overrides, path, *, timings=None):
    """Check each authored override at its command or controller field."""
    from vlsr.rate_schema import _shape, mapping

    options = _shape(overrides, path, (), ("timings_ns", "refresh_mode", "refresh_rate_multiplier",
                                         "random_row_hit_fraction", "read_write_run_bursts", "source",
                                         "device_record", "command_minima", "temperature"))
    if "temperature" in options:
        from vlsr.dram_temperature import validate_temperature_config

        options["temperature"] = validate_temperature_config(technology, options["temperature"], f"{path}.temperature")
    if "command_minima" in options and (options["command_minima"] != "standard" or "device_record" not in options):
        raise ValueError(f"{path}.command_minima: use standard with a recorded device table")
    if "device_record" in options and (not isinstance(options["device_record"], str)
                                        or options["device_record"] not in device_records()):
        raise ValueError(f"{path}.device_record: choose a recorded device table ({', '.join(sorted(device_records()))})")
    if "source" in options:
        from vlsr.rate_schema import citation

        options["source"] = citation(options["source"], f"{path}.source")
    for key, value in mapping(options.get("timings_ns", {}), f"{path}.timings_ns").items():
        label = f"{path}.timings_ns.{key}"
        if timings is not None and key not in timings:
            raise ValueError(f"{label}: unknown {technology} timing")
        _positive(label, value)
    if "refresh_rate_multiplier" in options:
        _positive(f"{path}.refresh_rate_multiplier", options["refresh_rate_multiplier"])
    if "random_row_hit_fraction" in options:
        _fraction(f"{path}.random_row_hit_fraction", options["random_row_hit_fraction"])
    if options.get("read_write_run_bursts") is not None:
        _whole(f"{path}.read_write_run_bursts", options["read_write_run_bursts"])
    if "refresh_mode" in options:
        mode = options["refresh_mode"]
        if mode not in ("all_bank", "per_bank", "array_rows"):
            raise ValueError(f"{path}.refresh_mode: choose all_bank, per_bank or array_rows")
        if mode == "array_rows" and technology != "sedram":
            raise ValueError(f"{path}.refresh_mode: array_rows is the single-bank SeDRAM retention model")
        supported = _device_profiles().get(technology, {}).get("supported_refresh_modes")
        if supported and mode not in supported:
            raise ValueError(f"{path}.refresh_mode: {technology} supports {', '.join(supported)} refresh")
        if timings is not None and mode != "all_bank" and "tRFC_bank" not in timings:
            raise ValueError(f"{path}.refresh_mode: {technology} has no per-bank refresh timing")
    return options


def _hbm_read_to_write_minimum(record, dq_offset):
    commands = record["jesd238a_commands"]
    clock = record["clock_ns"]
    device_skew = commands["read_output_max_ns"] - commands["write_input_min_ns"]
    cycles = dq_offset / clock + commands["read_to_write_edge_cycles"] + device_skew / clock
    return max(0, math.ceil(cycles)) * clock


class HBM3RefreshRotation(NamedTuple):
    rotation_clocks: int
    spacing_clocks: int
    banks: int
    clock_ns: float

    @property
    def bank_interval_ns(self):
        return self.rotation_clocks * self.clock_ns

    @property
    def command_interval_ns(self):
        return self.bank_interval_ns / self.banks

    @property
    def command_fraction(self):
        return self.spacing_clocks * self.banks / self.rotation_clocks


def _hbm3_clocks_per_ns(organization, pin_rate_gbps):
    return Fraction(str(pin_rate_gbps)) / organization["pin_transfers_per_clock"]


def hbm3_refpb_rotation(record, timings, multiplier):
    """The integer-clock rotation of all banks and its reserved row slots."""
    organization = record["organization"]
    banks = organization["banks_per_pseudochannel"]
    clock = record["clock_ns"]
    clocks_per_ns = _hbm3_clocks_per_ns(organization, record["pin_rate_gbps"])
    authored = record.get("timings_ns_inputs", {})
    deadline = Fraction(str(timings["tREFI"]))
    command = timings["tREFI_bank_command"]
    # The derived cadence is exactly the coverage interval divided by the bank count.
    if "tREFI_bank_command" in authored or command != timings["tREFI"] / banks:
        deadline = min(deadline, Fraction(str(command)) * banks)
    rotation = math.floor(deadline * clocks_per_ns / Fraction(str(multiplier)))
    minimum = timings["tRREFD"]
    if "tRREFD" not in authored and minimum == record.get("command_minimum_ns", {}).get("tRREFD"):
        # The standard minimum was already expressed in whole clocks before conversion to ns.
        spacing = round(minimum / clock)
    else:
        spacing = math.ceil(Fraction(str(minimum)) * clocks_per_ns)
    if rotation <= banks * spacing:
        raise DRAMTimingError("must exceed the minimum whole-clock rotation at the selected refresh rate "
                              "to satisfy tRREFD and leave a row-command clock")
    return HBM3RefreshRotation(rotation, spacing, banks, clock)


def apply_timing_dependencies(record, baseline, changed, path):
    """Reconcile authored primitives and dependent values on the effective clock."""
    timing = record["timings_ns"]
    guard = record.get("turnaround_guard_ns", record["clock_ns"])
    dq_offset = timing["tCL"] - timing["tCWL"] + record["burst_ns"]
    hbm_commands = record.get("jesd238a_commands")
    if hbm_commands:
        # This schedule issues row and column commands on rising edges.
        # JESD238A Table 93 note 12 rounds write recovery and precharge separately.
        clock = record["clock_ns"]
        for field in changed.keys() & {"tRAS", "tRCD_read", "tRCD_write", "tRC", "tWR", "tRP",
                                        "tWTR_S", "tWTR_L"}:
            cycles = timing[field] / clock
            timing[field] = clock * (round(cycles) if math.isclose(cycles, round(cycles)) else math.ceil(cycles))
    turnaround_minimum = _hbm_read_to_write_minimum(record, dq_offset) if hbm_commands else dq_offset
    if {"tRAS", "tRP", "tRC"} & changed.keys():
        minimum = timing["tRAS"] + timing["tRP"]
        if "tRC" in changed and timing["tRC"] < minimum and not math.isclose(timing["tRC"], minimum):
            raise ValueError(f"{path}.tRC: must cover tRAS + tRP ({minimum:g} ns)")
        if "tRC" not in changed:
            timing["tRC"] = max(minimum, baseline["tRC"] - baseline["tRAS"] - baseline["tRP"] + minimum)
    if "tRTW" in changed:
        if timing["tRTW"] < turnaround_minimum and not math.isclose(timing["tRTW"], turnaround_minimum):
            raise ValueError(f"{path}.tRTW: must prevent read/write data overlap ({turnaround_minimum:g} ns)")
    elif not baseline["tRTW"] or {"tCL", "tCWL"} & changed.keys():
        prior_offset = baseline["tCL"] - baseline["tCWL"] + record["burst_ns"]
        preserved_guard = max(guard, baseline["tRTW"] - prior_offset) if baseline["tRTW"] else guard
        timing["tRTW"] = max(0, dq_offset + preserved_guard, turnaround_minimum)
    if hbm_commands:
        for field in changed.keys() & {"tRTW", "tCCD_S", "tCCD_L", "tCCD_write_S", "tCCD_write_L", "tPPD",
                                        "tRREFD", "tRFC_bank"}:
            cycles = timing[field] / record["clock_ns"]
            if not math.isclose(cycles, round(cycles)):
                raise ValueError(f"{path}.{field}: selected schedule requires a whole command clock")
        refresh_maximum = record["jesd238a_refresh_interval_max_ns"]
        if timing["tREFI"] > refresh_maximum:
            raise ValueError(f"{path}.tREFI: selected mode allows at most {refresh_maximum:g} ns")
        open_row_maximum = hbm_commands["max_open_row_refresh_intervals"] * timing["tREFI"]
        if timing["tRAS"] > open_row_maximum:
            raise ValueError(f"{path}.tRAS: selected mode allows at most {open_row_maximum:g} ns")
    for suffix in ("S", "L"):
        common, write = f"tCCD_{suffix}", f"tCCD_write_{suffix}"
        if common in changed and write not in changed and baseline[common] == baseline[write]:
            timing[write] = timing[common]
    authored = record.get("timings_ns_inputs", {})
    command_field = "tREFI_bank_command"
    if ("tREFI" in changed and command_field in baseline
            and command_field not in changed and command_field not in authored):
        if hbm_commands:
            timing[command_field] = timing["tREFI"] / record["organization"]["banks_per_pseudochannel"]
        else:
            timing[command_field] = timing["tREFI"] * baseline[command_field] / baseline["tREFI"]
    if hbm_commands and command_field in timing:
        banks = record["organization"]["banks_per_pseudochannel"]
        command_maximum = timing["tREFI"] / banks
        interval = timing[command_field]
        # A derived cadence already covers all banks by construction.
        if command_field in authored or command_field in changed or interval != command_maximum:
            if Fraction(str(interval)) * banks > Fraction(str(timing["tREFI"])):
                raise ValueError(f"{path}.{command_field}: {interval} ns across {banks} banks "
                                 f"exceeds the {timing['tREFI']} ns tREFI bank coverage deadline")
        if record["refresh_mode"] == "per_bank" and "tRREFD" in timing:
            try:
                hbm3_refpb_rotation(record, timing, record["refresh_rate_multiplier"])
            except DRAMTimingError as exc:
                raise ValueError(f"{path}.tREFI_bank_command: {exc}") from exc
    if minimum := record.get("refresh_minimum_ns"):
        if timing["tRFC_all"] < minimum and not math.isclose(timing["tRFC_all"], minimum):
            raise ValueError(f"{path}.tRFC_all: selected population requires at least {minimum:g} ns")
    for field, minimum in record.get("command_minimum_ns", {}).items():
        if timing[field] < minimum and not math.isclose(timing[field], minimum):
            raise ValueError(f"{path}.{field}: selected command requires at least {minimum:g} ns")
    for field in changed.keys() & record.get("programmed_limits", {}).keys():
        lo, hi = record["programmed_limits"][field]
        cycles = timing[field] / record["clock_ns"]
        if not math.isclose(cycles, round(cycles)) or not lo <= round(cycles) <= hi:
            raise ValueError(f"{path}.{field}: selected mode requires an integer setting in {lo}–{hi} CK")


def derive_dram_timing(
    technology: str,
    bandwidth_bytes_per_s: float,
    *,
    instances: int = 1,
    io_bits: int | None = None,
    active_io_bits: int | None = None,
    instance_capacity_bytes: float | None = None,
    overrides: Mapping[str, Any] | None = None,
    device_population: Mapping[str, Any] | None = None,
    product_identity: Mapping[str, Any] | None = None,
    override_path: str = "dram_timing_overrides",
) -> dict:
    """Resolve a DRAM instance organization and timing, for a tier of identical devices.

    The bandwidth is aggregate rated DQ across the stated number of instances;
    `io_bits` and `instance_capacity_bytes` describe one instance. A declared
    device population selects timing for that exact organization. Accepted
    overrides are `timings_ns`, `read_write_run_bursts`, `refresh_mode`,
    `refresh_rate_multiplier`, `random_row_hit_fraction`, `source`, `temperature`, and
    `device_record`, which selects the recorded timing table of an identified
    device for the tier's technology instead of the standard modes and budgets.
    """
    from vlsr.fabric_dram_timing import (
        population_refresh_minimum, profiles, resolve_timing, selected_profile, standard_minima,
    )

    if isinstance(overrides, Mapping) and "device_record" in overrides:
        if device_population is not None:
            raise ValueError(f"{override_path}.device_record: a device record replaces the declared device population")
        return _recorded_dram_timing(technology, bandwidth_bytes_per_s, instances, io_bits, active_io_bits,
                                     instance_capacity_bytes, overrides, override_path, product_identity)
    options = validate_timing_overrides(technology, {} if overrides is None else overrides, override_path)
    changed = options.pop("timings_ns", {})
    source = options.pop("source", None)
    selected = selected_profile(technology, device_population)
    sku = selected or _device_profiles().get(technology)
    if sku is None:
        raise ValueError(f"DRAM timing has no device profile for {technology!r}")
    sku = _organization_budgets(technology, sku)
    _positive("rated DRAM bandwidth", bandwidth_bytes_per_s)
    _whole("DRAM instances", instances)
    if instance_capacity_bytes is not None:
        _positive("DRAM instance capacity", instance_capacity_bytes)
    org, io_bits = _organization(sku, io_bits, instance_capacity_bytes)
    pin_rate_gbps, active_bits, physical_bits = _active_pin_rate(bandwidth_bytes_per_s, org, instances, io_bits,
                                                                 active_io_bits)
    clock_ns = org["pin_transfers_per_clock"] / pin_rate_gbps
    commands = (selected or {}).get("jesd238a_commands")
    if commands:
        clock_min, clock_max = commands["clock_range_ns"]
        if not clock_min <= clock_ns <= clock_max:
            commands = None
    if selected is None and (reference := sku.get("reference_profile")):
        expected_rate = reference["pin_rate_gbps"]
        if not math.isclose(pin_rate_gbps, expected_rate):
            raise ValueError(f"{technology} reference timing requires {expected_rate:g} Gb/s per pin")
        capacity = reference["capacity_per_channel"]
        if (instance_capacity_bytes is not None
                and instance_capacity_bytes != parse_bytes(capacity) * org["channels_per_instance"]):
            raise ValueError(f"{technology} reference timing requires {capacity} per x16 channel")
    standard_mode = technology if selected else sku.get("standard_minima")
    standard = selected or profiles().get(standard_mode, {})
    row_minima = {} if "tRP_all" in standard.get("minimum_ns", {}) else None
    mode_minima = {}
    if "interface" in standard:
        mode_minima = standard_minima(standard, f"memory.fabric_timing.{standard_mode}", clock_ns,
                                      row_minima=row_minima)
    command_minima = {field: sku["minimum_cycles"][field] * clock_ns
                      for field in sku.get("enforced_cycle_minima", ())}
    bank_refresh_ns = None
    recovery = standard.get("bank_refresh_recovery")
    component_recovery = (recovery or {}).get("minimum_ns_by_component_gibit")
    if recovery:
        minimum = None
        if component_recovery is not None:
            if commands and device_population:
                minimum = component_recovery.get(device_population["component_density_gib"])
        else:
            capacity = instance_capacity_bytes
            if capacity is None and selected:
                capacity = (parse_bytes(f"{device_population['component_density_gib']}Gib")
                            * device_population["components_per_instance"])
            if capacity is not None:
                density = capacity / (org["channels_per_instance"] * parse_bytes("1Gib"))
                minimum = recovery["minimum_ns_by_channel_gibit"].get(density)
        if minimum is not None:
            bank_refresh_ns = math.ceil(minimum / clock_ns) * clock_ns
            command_minima["tRFC_bank"] = bank_refresh_ns if component_recovery is not None else minimum
    if selected:
        timings = resolve_timing(selected, technology, device_population, clock_ns, changed, mode_minima,
                                 commands=commands)
        if bank_refresh_ns is not None:
            timings["tRFC_bank"] = bank_refresh_ns
            if component_recovery is not None:
                clocks_per_ns = _hbm3_clocks_per_ns(org, pin_rate_gbps)
                spacing_clocks = max(recovery["command_spacing_cycles"],
                                     math.ceil(Fraction(str(recovery["command_spacing_min_ns"])) * clocks_per_ns))
                timings["tRREFD"] = spacing_clocks * clock_ns
                timings["tREFI_bank_command"] = timings["tREFI"] / org["banks_per_pseudochannel"]
                command_minima["tRREFD"] = timings["tRREFD"]
    else:
        timings = _device_timing(technology, sku, org, clock_ns, instance_capacity_bytes, changed, bank_refresh_ns,
                                 mode_minima)
    if row_minima:
        command_minima.update({field: mode_minima[field] for field in row_minima})
    burst = org["burst_bytes"] * BITS_PER_BYTE / (org["bits_per_pseudochannel"] * pin_rate_gbps)
    controller = _catalog()["controller"]
    mode = sku["refresh_mode"]
    timing_record = {
        "technology": technology, "organization": org, "instances": instances,
        "io_bits_per_instance": io_bits, "instance_capacity_bytes": instance_capacity_bytes,
        **({"active_io_bits": active_bits} if active_bits != physical_bits else {}),
        "pin_rate_gbps": pin_rate_gbps, "clock_ns": clock_ns, "burst_ns": burst,
        "timings_ns": timings, "refresh_mode": mode,
        "refresh_rate_multiplier": controller["reference_refresh_rate_multiplier"],
        "random_row_hit_fraction": controller["scattered_row_reuse_fraction"], "read_write_run_bursts": None,
        "activates_per_tFAW": controller["activates_per_tFAW"],
        "source": sku["source"], "assumptions": [
            controller["policy"],
            "Contiguous allocations start on stripe boundaries and cycle through the pseudochannels. "
            "Finite streams use the busiest pseudochannel, with independent allocations conservatively mapped "
            "to the same starting pseudochannel. Each allocation rounds to bursts and opens rows separately. "
            "Finite gathers cycle padded stripes across pseudochannels in extent order. "
            "Each stripe starts a cold page run. Actual address conflicts require a request trace.",
            "Refresh removes its bank occupancy at fixed striping; row-command spacing also uses any stated refresh-to-ACT interval.",
            ("JESD238A Table 93 note 18 sets the READ-to-WRITE floor on the command clock. "
             "Figure 43 starts the WRITE-to-READ interval at the end of the physical write burst. "
             "The design uses whole-clock command spacing and assumes Read DBI. Reads use the cross-SID guard "
             "because the model does not track SID transitions. Programmed RL, WL and read-to-auto-precharge "
             "settings are design selections. Each read row run ends in RDA. Each write row run ends in explicit PRE. "
             "The schedule requires a device that supports the selected RTP and meets the array timing budgets."
             if commands else
             "When a device lacks tRTW, the model requires DQ nonoverlap and a separate controller direction guard."
             if selected else
             "When a device lacks tRTW, the model requires DQ nonoverlap and a one-command-clock direction guard."),
            "HBM pseudochannels have independent data wires and share the physical channel command rate.",
            ("Capacity-derived rows count addressable storage at the selected device page width and bank organization."
             if selected else "Capacity-derived rows count addressable storage at the stated page width and use a "
             "reference bank organization with conditional command timing."),
        ],
    }
    if selected is None or "array_budget_ns" in selected:
        timing_record["device_array_timing_budget"] = True
    programmed = selected or profiles().get(sku.get("programmable_clock_mode"), {})
    if limits := programmed.get("programmed_limits"):
        timing_record["programmed_limits"] = {field: bounds for field, bounds in limits.items() if field != "source"}
    if selected:
        from vlsr.fabric_path_timing import dram_turnaround_cycles

        timing_record["turnaround_guard_ns"] = dram_turnaround_cycles() * clock_ns
        if "device_command_minima" in selected:
            command_minima.update(_column_command_minima(technology, clock_ns))
        if commands:
            timing_record["jesd238a_commands"] = {
                **commands,
                "clock_ns": clock_ns,
                "default_column_schedule_source": selected["command_budget_cycles"]["source"],
                "default_device_array_budget_source": selected["array_budget_ns"]["source"],
                "default_mode_register_source": selected["programmed_cycles"]["source"],
                "refresh_recovery_source": selected["refresh_minimum_ns_by_density_gib"]["source"],
            }
            timing_record["jesd238a_refresh_interval_max_ns"] = selected["tREFI_ns"]
            command_minima["tCCD_S"] += commands["cross_sid_read_extra_cycles"] * clock_ns
            command_minima["tPPD"] = commands["precharge_spacing_cycles"] * clock_ns
            timings.update(tCCD_S=command_minima["tCCD_S"], tPPD=command_minima["tPPD"])
        if minimum := population_refresh_minimum(selected, device_population, clock_ns):
            timing_record["refresh_minimum_ns"] = minimum
    if command_minima:
        timing_record["command_minimum_ns"] = command_minima
    if row_minima:
        timing_record["lpddr_row_minima"] = row_minima
    # An authored recovery can enable per-bank pricing where the standard
    # profile does not supply a recovery value for the selected geometry.
    if technology in {"hbm3", "hbm3e", "lpddr5", "lpddr5x"} and "tRFC_bank" in changed:
        timings.setdefault("tRFC_bank", changed["tRFC_bank"])
        timings.setdefault("tREFI_bank_command", timings["tREFI"] / org["banks_per_pseudochannel"])
    validate_timing_overrides(technology, {"timings_ns": changed, **options}, override_path, timings=timings)
    if source is not None:
        timing_record["source"] = source
        if "temperature" in options:
            timing_record["timings_ns_source"] = source
    if bank_refresh_ns is not None:
        timing_record["source"] = f"{timing_record['source']} {recovery['source']}"
    baseline = dict(timings)
    timings.update(changed)
    timing_record.update(options)
    if changed:
        timing_record["timings_ns_inputs"] = dict.fromkeys(changed, "user-supplied override")
    apply_timing_dependencies(timing_record, baseline, changed, f"{override_path}.timings_ns")
    if options:
        timing_record["controller_inputs"] = dict.fromkeys(options, "user-supplied override")
    if changed or options:
        timing_record["assumptions"].append("User-supplied timing and controller settings override the default profile.")
    return timing_record


def _active_pin_rate(bandwidth_bytes_per_s, org, instances, io_bits, active_io_bits):
    physical_bits = instances * io_bits
    active_bits = physical_bits if active_io_bits is None else active_io_bits
    channel_bits = org["bits_per_pseudochannel"] * org["pseudochannels_per_channel"]
    if type(active_bits) is not int or not 0 < active_bits <= physical_bits or active_bits % channel_bits:
        raise ValueError(f"active DQ width must populate whole {channel_bits}-bit channels within the installed width")
    return bandwidth_bytes_per_s * BITS_PER_BYTE / (active_bits * NANOSECONDS_PER_SECOND), active_bits, physical_bits


@lru_cache
def device_records() -> dict:
    """Recorded timing tables that a declaration may select for an identified device."""
    return load_yaml(Path(__file__).resolve().parent / "presets" / "memory" / "device_timing_records.yaml")


def qualify_device_record(overrides, path, sources=None, product=None):
    """Allow identified-device timing only in the matching product declaration."""
    name = overrides.get("device_record") if isinstance(overrides, Mapping) else None
    if isinstance(name, str) and (record := device_records().get(name)):
        eligible = record["eligible_products"]
        required = eligible.get(product) if isinstance(product, str) else None
        if not required or not isinstance(sources, Mapping) or any(
                sources.get(slot) != citation for slot, citation in required.items()):
            raise ValueError(f"{path}.device_record: this table is reserved for {' or '.join(eligible)} "
                             "with the matching product citation; "
                             "omit device_record to select standard timings and declared defaults")


def _qualify_identified_part(record, path, io_bits, capacity, bandwidth, instances, active_io_bits):
    part = record.get("identified_part")
    if part is None:
        return
    bits = active_io_bits or instances * (io_bits or 0)
    if (instances != part["devices"] or io_bits != part["data_pins"] or
            capacity != parse_bytes(part["capacity"]) or bits != instances * io_bits or
            not math.isclose(bandwidth * BITS_PER_BYTE, bits * NANOSECONDS_PER_SECOND * part["pin_rate_gbps"])):
        raise ValueError(f"{path}.device_record: {part['name']} requires the identified card's "
                         "device count, density, active DQ width and lane rate")


@lru_cache
def _archive(name: str) -> dict:
    from vlsr.backends.ramulator import load_table

    return load_table(name)


def _archive_timing(table: dict, clock_ns: float) -> dict:
    # Archive values here are resolved command-clock ticks. Array timings
    # retain their reference duration; column timing follows command cycles.
    ticks = table["resolved_timing"]
    ref_clock = ticks["tCK_ps"] / PICOSECONDS_PER_NANOSECOND

    def array(field: str, fallback: str | None = None) -> float:
        return ticks[field if field in ticks else fallback] * ref_clock

    def command(field: str, fallback: str | None = None) -> float:
        return ticks[field if field in ticks else fallback] * clock_ns

    out = {
        "tRCD_read": array("nRCDRD", "nRCD"),
        "tRCD_write": array("nRCDWR", "nRCD"),
        "tRAS": array("nRAS"),
        "tRP": array("nRP"),
        "tRC": array("nRC"),
        "tRTP": array("nRTPL", "nRTP"),
        "tWR": array("nWR"),
        "tCL": array("nCL"),
        "tCWL": array("nCWL"),
        "tFAW": array("nFAW"),
        "tRRD_S": array("nRRDS"),
        "tRRD_L": array("nRRDL"),
        "tCCD_S": command("nCCDS"),
        "tCCD_L": command("nCCDL"),
        "tCCD_write_S": command("nCCDS_WR", "nCCDS"),
        "tCCD_write_L": command("nCCDL_WR", "nCCDL"),
        "tWTR_S": array("nWTRS"),
        "tWTR_L": array("nWTRL"),
        "tRFC_all": array("nRFC"),
        "tREFI": array("nREFI"),
    }
    if "nRTW" in ticks:
        out["tRTW"] = array("nRTW")
    else:
        # LPDDR5 and HBM3 expose separate command and I/O cycles. This is
        # completed from read/write data latency and burst length below.
        out["tRTW"] = float()
    if "nRFCpb" in ticks:
        out["tRFC_bank"] = array("nRFCpb")
        out["tREFI_bank_command"] = array("nREFIpb")
        out["tRREFD"] = array("nRREFD", "nPBR2PBR")
    return out


def _archive_organization(sku: dict, table: dict) -> dict:
    org = table["resolved_org"]
    pc = org.get("pseudochannel", 1)
    ranks = org.get("sid", org.get("rank", 1))
    data_bits = org["dq"] if pc > 1 else org["channel_width"]
    cycles = table["resolved_timing"]
    pin_rate = cycles["rate"] / PICOSECONDS_PER_NANOSECOND
    clock_ns = cycles["tCK_ps"] / PICOSECONDS_PER_NANOSECOND
    beats_per_clock = round(pin_rate * clock_ns)
    burst_clocks = cycles["nBL"] if "nBL" in cycles else cycles["nBL_min"]
    burst_bytes = burst_clocks * beats_per_clock * data_bits // BITS_PER_BYTE
    return {
        "channels_per_instance": sku.get("channels_per_instance", table["definition"]["stack_channels"]),
        "pseudochannels_per_channel": pc,
        "bits_per_pseudochannel": data_bits,
        "banks_per_pseudochannel": sku.get("banks_per_pseudochannel", ranks * org["bankgroup"] * org["bank"]),
        "bank_groups": sku.get("bank_groups", org["bankgroup"]),
        "page_bytes": org["column"] * data_bits // BITS_PER_BYTE,
        "burst_bytes": burst_bytes,
        "pin_transfers_per_clock": beats_per_clock,
        "shared_row_and_column_bus": pc == 1,
    }


def _recorded_organization(sku: dict, io_bits: int | None, instance_capacity_bytes: float | None,
                           table: dict | None) -> tuple[dict, int]:
    if table:
        result = _archive_organization(sku, table)
    else:
        result = {key: sku[key] for key in ("bits_per_pseudochannel", "pseudochannels_per_channel",
                                           "banks_per_pseudochannel", "bank_groups", "pin_transfers_per_clock")}
        result["channels_per_instance"] = sku["channels_per_instance"]
        dense = ("dense_page_from" in sku and instance_capacity_bytes is not None
                 and instance_capacity_bytes >= parse_bytes(sku["dense_page_from"]))
        result["page_bytes"] = parse_bytes(sku["dense_page_bytes"] if dense else sku["page_bytes"])
        result["burst_bytes"] = _device_burst_bytes(sku)
        result["shared_row_and_column_bus"] = True
    channel_bits = result["bits_per_pseudochannel"] * result["pseudochannels_per_channel"]
    if io_bits is None:
        io_bits = channel_bits * result["channels_per_instance"]
    else:
        _whole("DRAM instance data pins", io_bits)
        if io_bits % channel_bits:
            raise ValueError(f"{io_bits} data pins cannot populate {channel_bits}-bit DRAM channels")
    result["channels_per_instance"] = io_bits // channel_bits
    result["pseudochannels_per_instance"] = result["channels_per_instance"] * result["pseudochannels_per_channel"]
    if table:
        result["reference_rows_per_bank"] = table["resolved_org"]["row"]
    if instance_capacity_bytes is not None:
        result["modeled_rows_per_bank_from_capacity"] = instance_capacity_bytes / (
            result["page_bytes"] * result["pseudochannels_per_instance"] * result["banks_per_pseudochannel"])
    return result, io_bits


def _recorded_timing(sku: dict, clock_ns: float, table: dict | None) -> dict:
    if table:
        return _archive_timing(table, clock_ns)
    out = dict(sku["timing_ns"])
    for name, cycles in sku["timing_cycles"].items():
        cycles_ns = cycles * clock_ns
        if name.startswith("tWTR"):
            out[name] += cycles_ns
        else:
            out[name] = max(cycles_ns, out.get(name, float()))
    out["tCCD_write_S"] = out["tCCD_S"]
    out["tCCD_write_L"] = out["tCCD_L"]
    out["tREFI_bank_command"] = out["tREFI"] / sku["refresh_mode_per_bank_targets"]
    return out


def _recorded_dram_timing(technology, bandwidth_bytes_per_s, instances, io_bits, active_io_bits,
                          instance_capacity_bytes, overrides, override_path, product_identity):
    """Resolve timing from a recorded table for the identified device the declaration selects."""
    name = overrides["device_record"]
    if name != technology or name not in device_records():
        available = ", ".join(sorted(device_records()))
        raise ValueError(f"{override_path}.device_record: select the recorded table for technology {technology!r} "
                         f"({available})")
    validate_timing_overrides(technology, overrides, override_path)
    sku = device_records()[name]
    product = product_identity or {}
    qualify_device_record(overrides, override_path, product.get("sources"), product.get("name"))
    _qualify_identified_part(sku, override_path, io_bits, instance_capacity_bytes,
                             bandwidth_bytes_per_s, instances, active_io_bits)
    standard_commands = overrides.get("command_minima") == "standard"
    overrides = {key: value for key, value in overrides.items() if key not in ("device_record", "command_minima")}
    _positive("rated DRAM bandwidth", bandwidth_bytes_per_s)
    _whole("DRAM instances", instances)
    if instance_capacity_bytes is not None:
        _positive("DRAM instance capacity", instance_capacity_bytes)
    table = _archive(sku["archive"]) if "archive" in sku else None
    org, io_bits = _recorded_organization(sku, io_bits, instance_capacity_bytes, table)
    pin_rate_gbps, active_bits, physical_bits = _active_pin_rate(bandwidth_bytes_per_s, org, instances, io_bits,
                                                                 active_io_bits)
    clock_ns = org["pin_transfers_per_clock"] / pin_rate_gbps
    timings = _recorded_timing(sku, clock_ns, table)
    burst = org["burst_bytes"] * BITS_PER_BYTE / (org["bits_per_pseudochannel"] * pin_rate_gbps)
    controller = _catalog()["controller"]
    timing_record = {
        "technology": technology, "organization": org, "instances": instances,
        "io_bits_per_instance": io_bits, "instance_capacity_bytes": instance_capacity_bytes,
        **({"active_io_bits": active_bits} if active_bits != physical_bits else {}),
        "pin_rate_gbps": pin_rate_gbps, "clock_ns": clock_ns, "burst_ns": burst,
        "timings_ns": timings, "refresh_mode": sku["refresh_mode"],
        "refresh_rate_multiplier": controller["reference_refresh_rate_multiplier"],
        "random_row_hit_fraction": controller["scattered_row_reuse_fraction"], "read_write_run_bursts": None,
        "activates_per_tFAW": controller["activates_per_tFAW"],
        "source": sku["source"], "assumptions": [
            controller["policy"],
            "Contiguous allocations start on stripe boundaries and cycle through the pseudochannels. "
            "Finite streams use the busiest pseudochannel, with independent allocations conservatively mapped "
            "to the same starting pseudochannel. Each allocation rounds to bursts and opens rows separately. "
            "Finite gathers cycle padded stripes across pseudochannels in extent order. "
            "Each stripe starts a cold page run. Actual address conflicts require a request trace.",
            "Refresh removes its bank occupancy at fixed striping; row-command spacing also uses any stated refresh-to-ACT interval.",
            "When a device lacks tRTW, the model requires DQ nonoverlap and a one-command-clock direction guard.",
            "HBM pseudochannels have independent data wires and share the physical channel command rate.",
            "Capacity-derived rows count addressable storage at the stated page width; the reference bank organization "
            "and density-dependent timing bins remain the cited device or simulator proxy.",
        ],
    }
    if sku.get("caveat"):
        timing_record["assumptions"].append(sku["caveat"])
    timing_record["device_record"] = {"name": name, "classification": sku["classification"], "basis": sku["basis"]}
    if standard_commands:
        floors = _column_command_minima(technology, clock_ns)
        if not floors:
            raise ValueError(f"{override_path}.command_minima: no separately defined standard minima for {technology}")
        timing_record["command_minimum_ns"] = floors
        timings.update({field: max(timings[field], floor) for field, floor in floors.items()})
    options = validate_timing_overrides(technology, overrides, override_path, timings=timings)
    if "source" in options:
        timing_record["source"] = options.pop("source")
        if "temperature" in options:
            timing_record["timings_ns_source"] = timing_record["source"]
    changed = options.pop("timings_ns", {})
    baseline = dict(timings)
    timings.update({field: float(value) for field, value in changed.items()})
    apply_timing_dependencies(timing_record, baseline, changed, f"{override_path}.timings_ns")
    if changed:
        timing_record["timings_ns_inputs"] = dict.fromkeys(changed, "user-supplied override")
    if fields := sku.get("field_classification"):
        timing_record["device_record"]["field_classification"] = {
            **fields, **dict.fromkeys(changed, "user-supplied override")}
    if provenance := sku.get("provenance"):
        timing_record["timing_record_provenance"] = provenance
    if options:
        timing_record["controller_inputs"] = dict.fromkeys(options, "user-supplied override")
    timing_record.update(options)
    if changed or options:
        timing_record["assumptions"].append("User-supplied timing and controller settings override the default profile.")
    return timing_record


def _blend(read_fraction: float, read: float, write: float) -> float:
    return read_fraction * read + (1 - read_fraction) * write


def _gather_stripes(level: Any, row_bytes: float) -> tuple[int, int, int, int]:
    """Whole stripes, bursts per stripe, terminal stripe bursts, and bursts per page."""
    row = _positive("gather row bytes", row_bytes)
    org = level.dram_timing["organization"]
    stripe = level.channel_interleave_bytes or org["page_bytes"]
    full, tail = divmod(row, stripe)
    burst = org["burst_bytes"]
    return int(full), math.ceil(stripe / burst), math.ceil(tail / burst), math.ceil(org["page_bytes"] / burst)


def gather_layout(level: Any, row_bytes: float) -> dict:
    """Physical burst bytes and activation count for one logical gathered row."""
    full, stripe, tail, page = _gather_stripes(level, row_bytes)
    bursts = full * stripe + tail
    activations = full * math.ceil(stripe / page) + math.ceil(tail / page)
    if hbm_accuracy.on(level.dram_timing, "hbm_pages"):
        activations = min(activations, stream_activation_count(level, row_bytes, level.dram_timing["organization"]["page_bytes"]))
    return {
        "payload_bytes": float(row_bytes),
        "wire_bytes": bursts * level.dram_timing["organization"]["burst_bytes"],
        "activations": activations,
        "mean_bursts_per_activation": bursts / activations,
    }


def gather_extent(level: Any, row_bytes: float, payload_bytes: float) -> tuple[float, int]:
    """Round the full rows and remaining useful bytes of one gather allocation."""
    complete, tail = divmod(payload_bytes, row_bytes)
    tolerance = math.ulp(payload_bytes)
    if tail and row_bytes - tail <= tolerance:
        complete, tail = complete + 1, 0
    if complete and tail <= tolerance:
        tail = 0
    layout = gather_layout(level, row_bytes)
    wire = complete * layout["wire_bytes"]
    activations = int(complete) * layout["activations"]
    if tail:
        tail_layout = gather_layout(level, tail)
        wire += tail_layout["wire_bytes"]
        activations += tail_layout["activations"]
    return wire, activations


def _wire_bursts(size: float, burst: int) -> int:
    return max(1, math.ceil(math.nextafter(size / burst, -math.inf)))


def whole_bursts(volume: float, burst: int) -> int:
    """Whole bursts that carry one independently addressed volume; none for no bytes."""
    return _wire_bursts(volume, burst) if volume else 0


class GatherAllocation(NamedTuple):
    row_bytes: float
    payload_bytes: float
    wire_bytes: float
    activations: int


def gather_read_allocations(level: Any, traffic: Any) -> tuple[GatherAllocation, ...]:
    """Physical gather extents, keeping each independently addressed tail."""
    if traffic.gather_reads:
        return tuple(GatherAllocation(row, size, *gather_extent(level, row, size))
                     for row, size in traffic.gather_reads)
    if not traffic.random or not traffic.read_bytes:
        return ()
    burst = level.dram_timing["organization"]["burst_bytes"]
    row = traffic.row_bytes or level.access_granularity_bytes or burst
    full, stripe, tail, page = _gather_stripes(level, row)
    row_bursts = full * stripe + tail
    wire = _wire_bursts(traffic.read_bytes, burst)
    complete, remainder = divmod(wire, row_bursts)
    extra, final_tail = divmod(remainder, stripe)
    activations = ((complete * full + extra) * math.ceil(stripe / page)
                   + complete * math.ceil(tail / page) + math.ceil(final_tail / page))
    if hbm_accuracy.on(level.dram_timing, "hbm_pages"):
        activations = min(activations, complete * gather_layout(level, row)["activations"]
                          + (gather_layout(level, remainder * burst)["activations"] if remainder else 0))
    payload = traffic.read_bytes * row / (row_bursts * burst)
    return (GatherAllocation(row, payload, wire * burst, activations),)


def _remaining_stream_read(traffic: Any, gathers: tuple[GatherAllocation, ...]) -> float:
    if not traffic.gather_reads and traffic.random:
        return 0
    return max(0, traffic.read_bytes - sum(part.wire_bytes for part in gathers))


def _gather_channel_stripes(geometry, wire_bursts: int, channels: int):
    """Count equal-sized extents by channel without iterating over requested rows."""
    full, stripe, tail, _ = geometry
    rows, remainder = divmod(wire_bursts, full * stripe + tail)
    row_stripes = full + bool(tail)
    final_full, final_tail = divmod(remainder, stripe)
    common, extra = divmod(rows * row_stripes + final_full, channels)
    tail_counts = [0] * channels
    if tail:
        period = channels // math.gcd(row_stripes, channels)
        common_tails, extra_tails = divmod(rows, period)
        for index in range(min(rows, period)):
            channel = ((index + 1) * row_stripes - 1) % channels
            tail_counts[channel] = common_tails + (index < extra_tails)
    for channel, tails in enumerate(tail_counts):
        yield (
            (stripe, common + (channel < extra) - tails),
            (tail, tails),
            (final_tail, int(final_tail > 0 and channel == extra)),
        )


def _gather_channel_runs(geometry, allocations, burst, channels):
    """Place independent gather extents using the channel rotor for a row-size group."""
    channel_runs: list[dict[int, int]] = [{} for _ in range(channels)]
    offset = 0
    for size in allocations:
        assigned_stripes = 0
        count = _wire_bursts(size, burst)
        for index, extents in enumerate(_gather_channel_stripes(geometry, count, channels)):
            runs = channel_runs[(index + offset) % channels]
            for length, copies in extents:
                if copies:
                    runs[length] = runs.get(length, 0) + copies
                    assigned_stripes += copies
        offset = (offset + assigned_stripes) % channels
    return channel_runs


def configured_pseudochannels(record):
    """Count enabled pseudochannels across the installed interface."""
    org = record["organization"]
    if "active_io_bits" in record:
        return record["active_io_bits"] // org["bits_per_pseudochannel"]
    return org["pseudochannels_per_instance"] * record["instances"]


def _stream_geometry(level: Any) -> tuple[float, int, int]:
    record = level.dram_timing
    org = record["organization"]
    burst = org["burst_bytes"]
    return level.channel_interleave_bytes or burst, burst, configured_pseudochannels(record)


def _stream_channel_bytes(size: float, stripe: float, channels: int) -> tuple[int, int, float]:
    """Complete stripes common to every channel, extra full stripes, and the tail."""
    full, tail = divmod(size, stripe)
    common, extra = divmod(int(full), channels)
    return common, extra, tail


def stream_activation_count(level: Any, size: float, page_bytes: float) -> int:
    """Count channel-local pages touched by a contiguous, row-aligned allocation."""
    stripe, _, channels = _stream_geometry(level)
    common, extra, tail = _stream_channel_bytes(size, stripe, channels)
    base = common * stripe
    return (extra * _stream_pages(base + stripe, page_bytes)
            + _stream_pages(base + tail, page_bytes)
            + (channels - extra - 1) * _stream_pages(base, page_bytes))


def _stream_pages(size: float, page_bytes: float) -> int:
    return math.ceil(size / page_bytes)


def addressed_extents(traffic):
    """Read/write still selects the direction when a caller projects the ledger."""
    return tuple(AddressedExtent(pc, start, read if traffic.read_bytes else 0.0,
                                write if traffic.write_bytes else 0.0)
                 for pc, start, read, write in traffic.dram_extents)


def addressed_pages(traffic, page_bytes):
    return addressed_counts(addressed_extents(traffic), page_bytes)


def addressed_counts(extents, granule):
    return DirectionBytes(
        sum(addressed_units(part.start, part.read_bytes, granule) for part in extents),
        sum(addressed_units(part.start, part.write_bytes, granule) for part in extents),
    )


def stream_dq_bytes(level: Any, payload: DirectionBytes) -> DirectionBytes:
    """Round each direction assuming burst-aligned channel stripe starts."""
    stripe, burst, _ = _stream_geometry(level)
    return _stream_wire_bytes(payload, stripe, burst)


def _stream_wire_bytes(payload: DirectionBytes, stripe: float, burst: int) -> DirectionBytes:
    def round_direction(size: float) -> float:
        stripes, tail = divmod(size, stripe)
        return burst * (stripes * math.ceil(stripe / burst) + math.ceil(tail / burst))

    return DirectionBytes(round_direction(payload.read_bytes), round_direction(payload.write_bytes))


def logical_access_bytes(level: Any, traffic: Any) -> DirectionBytes:
    """Useful bytes cross the controller, even when a gather moved complete DQ bursts."""
    if not level.dram_timing or not traffic.random:
        return DirectionBytes(traffic.read_bytes, traffic.write_bytes)
    gathers = gather_read_allocations(level, traffic)
    read = _remaining_stream_read(traffic, gathers) + sum(part.payload_bytes for part in gathers)
    return DirectionBytes(read, traffic.write_bytes)



def interleaved_payload(size, stripe, channels, start, stop, offset=int()):
    """Useful bytes on a contiguous group of pseudochannels in cyclic address order."""
    common, extra, tail = _stream_channel_bytes(size, stripe, channels)
    first = (start - offset) % channels
    width = stop - start
    last = first + width
    count = max(0, min(extra, last) - first) + min(extra, max(0, last - channels))
    return (common * width + count) * stripe + (tail if (extra - first) % channels < width else 0.0)


def gather_payload(size, row, stripe, channels, start, stop, offset):
    """An interleaved gather advances the channel rotor across each row's useful extents."""
    rows, tail = divmod(size, row)
    rows = int(rows)
    step = math.ceil(row / stripe)
    period = channels // math.gcd(step, channels)
    cycles, remainder = divmod(rows, period)
    volume = sum((cycles + (i < remainder)) *
                 interleaved_payload(row, stripe, channels, start, stop, (offset + i * step) % channels)
                 for i in range(min(period, rows)))
    return volume + interleaved_payload(tail, stripe, channels, start, stop, (offset + rows * step) % channels)


def interleaved_access(level, traffic):
    """Return useful stream and gather extents at the downstream controller boundary."""
    gathers = gather_read_allocations(level, traffic)
    return (_remaining_stream_read(traffic, gathers), tuple((g.row_bytes, g.payload_bytes) for g in gathers))


def interleaved_group(read, write, gathers, stripe, channels, start, stop):
    size = interleaved_payload(read, stripe, channels, start, stop)
    offset = 0
    for row, volume in gathers:
        size += gather_payload(volume, row, stripe, channels, start, stop, offset)
        rows, tail = divmod(volume, row)
        offset += int(rows) * math.ceil(row / stripe) + math.ceil(tail / stripe)
    return size, interleaved_payload(write, stripe, channels, start, stop)

def memory_access_directions(level: Any, traffic, *, for_energy=False) -> list[tuple[DirectionBytes, DirectionBytes]]:
    """Useful and DQ byte counts per independently addressed access."""
    if for_energy and level.dram_energy_timing and not level.dram_timing:
        level = replace(level, dram_timing=level.dram_energy_timing)
    directions = []
    # A byte staged through a "fill" tier is charged its fill only; the requester reads the fill buffer.
    fill_only = for_energy and getattr(level, "staging_access", "fill_and_read") == "fill"
    for access in traffic:
        if fill_only and getattr(access, "staged", False):
            useful = DirectionBytes(access.read_bytes, access.write_bytes)
            fill = max(access.read_bytes, access.write_bytes)
            directions.append((useful, DirectionBytes(float(), fill)))
            continue
        if not level.dram_timing:
            useful = DirectionBytes(access.read_bytes, access.write_bytes)
            granule = controller_burst_bytes(level)
            if (level.controller_pipeline or {}).get("column_commands"):
                read_unit, write_unit = column_units(level)
                reads, writes = _untimed_column_counts(level, *useful, getattr(access, "independent_lines", ()))
                wire = DirectionBytes(reads * read_unit, writes * write_unit)
            elif granule:
                wire = DirectionBytes(*(_wire_bursts(volume, granule) * granule if volume else float() for volume in useful))
            else:
                wire = useful
            directions.append((useful, wire))
            continue
        gathers = gather_read_allocations(level, access)
        stream = _remaining_stream_read(access, gathers)
        useful = DirectionBytes(stream + sum(part.payload_bytes for part in gathers), access.write_bytes)
        ordinary = _without_independent(access, stream, access.write_bytes)
        if getattr(access, "dram_extents", ()):
            burst = level.dram_timing["organization"]["burst_bytes"]
            extents = addressed_extents(access)
            bursts = addressed_counts(extents, burst)
            wire = DirectionBytes(bursts.read_bytes * burst, bursts.write_bytes * burst)
        else:
            wire = stream_dq_bytes(level, ordinary)
        independent = independent_wire_bytes(level, getattr(access, "independent_lines", ()))
        wire = DirectionBytes(wire.read_bytes + sum(part.wire_bytes for part in gathers) + independent.read_bytes,
                              wire.write_bytes + independent.write_bytes)
        directions.append((useful, wire))
    return directions


def _without_independent(transfer, reads, writes):
    for size, count_read, count_write in getattr(transfer, "independent_lines", ()):
        reads -= size * count_read
        writes -= size * count_write
    return DirectionBytes(max(0, reads), max(0, writes))


def independent_wire_bytes(level, lines):
    """Every blocking line transfer issues separately. No burst combining is assumed."""
    read = write = float()
    for size, count_read, count_write in lines:
        wire = stream_dq_bytes(level, DirectionBytes(size, float())).read_bytes
        read += wire * count_read
        write += wire * count_write
    return DirectionBytes(read, write)

def is_dram_attachment(level: Any, index: int) -> bool:
    """The first device-side link carries the data bus's complete bursts."""
    pipeline = level.controller_pipeline or {}
    return (not index and level.location != "on_die"
            and bool(controller_burst_bytes(level) or pipeline.get("column_commands"))
            and pipeline.get("memory_side_links", 1) > 0)


def host_request_links(level):
    """Host-side visits carry request packets. The device CA bus carries commands."""
    pipeline = level.controller_pipeline or {}
    path = level.request_path or ()
    device_links = pipeline.get("memory_side_links", 0 if controller_packet_only(pipeline) else len(path))
    return path[:len(path) - device_links]


def host_request_bytes(level, burst_bytes):
    """Request packet bytes for a direction-rounded DRAM burst volume."""
    pipeline = level.controller_pipeline or {}
    granule = controller_burst_bytes(level)
    return burst_bytes * pipeline.get("request_bytes", float()) / granule if granule else float()


def request_transfer_links(level):
    """Physical links that carry explicitly sized request transfers."""
    if controller_burst_bytes(level):
        return host_request_links(level)
    path = level.request_path or ()
    if (level.controller_pipeline or {}).get("column_commands"):
        return path[len(host_request_links(level)):]
    return path


def _untimed_burst_count(volume, lines, granule):
    if not volume:
        return 0
    # Untimed gathers already include full granules in the useful volume.
    stream = max(0, volume - sum(size * count for size, count in lines))
    return sum(_wire_bursts(size, granule) * count for size, count in lines) + (
        _wire_bursts(stream, granule) if stream else 0
    )


def column_burst_bytes(level):
    """Data bytes one device column command moves on a column-command tier."""
    controller = level.controller_pipeline or {}
    if not controller.get("column_commands"):
        return None
    return controller.get("column_burst_bytes") or level.access_granularity_bytes


def column_units(level):
    """Reads move whole read units. Writes move whole column bursts."""
    return level.access_granularity_bytes, column_burst_bytes(level)


def column_command_bytes(level):
    """Device command bytes of one column command: the per-access command bytes over its bursts."""
    controller = level.controller_pipeline or {}
    packet, granule, burst = controller.get("request_bytes"), level.access_granularity_bytes, column_burst_bytes(level)
    return packet * burst / granule if packet and granule and burst else 0.0


def _untimed_column_counts(level, read_bytes, write_bytes, independent_lines):
    """Read units and write bursts of a column-command access."""
    read_unit, write_unit = column_units(level)
    reads = [(size, count) for size, count, _ in independent_lines if count]
    writes = [(size, count) for size, _, count in independent_lines if count]
    return (_untimed_burst_count(read_bytes, reads, read_unit),
            _untimed_burst_count(write_bytes, writes, write_unit))


def untimed_request_bytes(level, read_bytes, independent_lines, write_bytes=0):
    """Count host reads or device column commands for the untimed transfer."""
    controller = level.controller_pipeline or {}
    packet = controller.get("request_bytes")
    granule = level.access_granularity_bytes
    if not packet or not granule:
        return 0.0
    if not controller.get("column_commands"):
        reads = [(size, count) for size, count, _ in independent_lines if count]
        return packet * _untimed_burst_count(read_bytes, reads, granule)
    # Each column burst takes one command, including a partial write burst.
    reads, writes = _untimed_column_counts(level, read_bytes, write_bytes, independent_lines)
    read_unit, write_unit = column_units(level)
    return column_command_bytes(level) * (reads * read_unit + writes * write_unit) / column_burst_bytes(level)


def request_transfer_bytes(level, accesses, directions):
    """Charge timed host packets or one declared request per addressed read granule."""
    if controller_burst_bytes(level):
        return host_request_bytes(level, sum(wire.bytes for _, wire in directions))
    return sum(untimed_request_bytes(level, access.read_bytes, access.independent_lines, access.write_bytes)
               for access in accesses if not access.staged)


def packet_count(link, volume, lines=()):
    """Packets that carry one access direction on a framed link.

    The remaining stream and each independent line ((bytes, count) pairs) are separate
    transfers. Each transfer is split into packets of at most the link's largest payload."""
    if not volume:
        return 0
    payload = link.max_packet_payload_bytes
    stream = max(0, volume - sum(span * count for span, count in lines))
    packets = (lambda span: _wire_bursts(span, payload)) if payload else (lambda span: 1)
    return sum(packets(span) * count for span, count in lines) + (packets(stream) if stream else 0)


def packet_header_bytes(link, access):
    """Header bytes of the read response and write packets of one access on a framed link."""
    header = getattr(link, "packet_header_bytes", None)
    if not header:
        return DirectionBytes(float(), float())
    lines = getattr(access, "independent_lines", ())
    return DirectionBytes(
        header * packet_count(link, access.read_bytes, [(span, count) for span, count, _ in lines if count]),
        header * packet_count(link, access.write_bytes, [(span, count) for span, _, count in lines if count]))


def framed_bytes(link, carried, access):
    """Bytes one access puts on a link: its carried payload plus a header per packet in each direction."""
    headers = packet_header_bytes(link, access)
    return DirectionBytes(carried.read_bytes + (headers.read_bytes if carried.read_bytes else 0.0),
                          carried.write_bytes + (headers.write_bytes if carried.write_bytes else 0.0))


def host_request_packet(level, link=None):
    """Bytes of one host read request on a host hop of a column-command tier.

    A stated host_request_bytes gives it. On a framed hop the request is one header-only
    packet, so the link header gives it. Otherwise it is unstated (None)."""
    controller = level.controller_pipeline or {}
    if not controller.get("column_commands"):
        return None
    return controller.get("host_request_bytes") or getattr(link, "packet_header_bytes", None)


def column_host_request_bytes(level, read_bytes, independent_lines=(), link=None):
    """Host request packets that precede device column commands.

    On a framed host hop each read response packet has one header-only request. Otherwise
    one request precedes each addressed read granule."""
    packet = host_request_packet(level, link)
    if not packet or not read_bytes:
        return 0.0
    if getattr(link, "packet_header_bytes", None):
        reads = [(span, count) for span, count, _ in independent_lines if count]
        return packet * packet_count(link, read_bytes, reads)
    # Without the granule the request count is open: request_packet_gaps names it.
    if not level.access_granularity_bytes:
        return 0.0
    return packet * _untimed_column_counts(level, read_bytes, 0, independent_lines)[0]


def request_packet_gaps(level, read_bytes=1.0, write_bytes=0.0, links=None):
    """Unstated request packet sizes on a tier's request route, mapped to the hops they leave unsized.

    Each hop of a non-empty request route carries request packets. Their size is stated by
    controller_pipeline.request_bytes, by host_request_bytes on the host hops of a
    column-command tier, or by the header of a framed host hop. Without one the hop's request
    bytes are unknown, not zero, and every priced path reports the field as missing.
    Untimed requests and column-command host requests precede reads only, one per access
    granule, so an untimed read without access_granularity_bytes leaves its request count
    open. Timed host packets and device column commands precede every burst. ``links`` maps
    link names to their models, so a framed hop states its own request."""
    controller = level.controller_pipeline or {}
    field = f"memory.{level.name}.controller_pipeline"
    gaps = {}
    if not level.request_path:
        return gaps
    column = bool(controller.get("column_commands"))
    if column:
        host = tuple(name for name in host_request_links(level)
                     if not host_request_packet(level, (links or {}).get(name)))
        if read_bytes and host:
            gaps[f"{field}.host_request_bytes"] = host
        # A stated host packet on an unframed hop precedes each read granule; without the granule its count is open.
        counted = tuple(name for name in host_request_links(level)
                        if host_request_packet(level, (links or {}).get(name))
                        and not getattr((links or {}).get(name), "packet_header_bytes", None))
        if read_bytes and counted and not level.access_granularity_bytes:
            gaps[f"memory.{level.name}.access_granularity_bytes"] = counted
    every_burst = column or bool(controller_burst_bytes(level))
    hops = request_transfer_links(level)
    if hops and not controller.get("request_bytes") and (read_bytes or (every_burst and write_bytes)):
        gaps[f"{field}.request_bytes"] = hops
    # An untimed read sends one request per access granule. Without the granule the request count, and so the
    # request bytes, are unknown, not zero.
    if (hops and controller.get("request_bytes") and not every_burst and read_bytes
            and not level.access_granularity_bytes):
        gaps[f"memory.{level.name}.access_granularity_bytes"] = hops
    return gaps


def request_packet_energy_gaps(hw, level, read_bytes=1.0, write_bytes=0.0):
    """The request packet gaps whose hops include a nonzero or unstated bit energy.

    A hop whose stated bit energy is zero adds no request energy for any packet size."""
    return {field: hops for field, hops in request_packet_gaps(level, read_bytes, write_bytes, hw.links).items()
            if any(hw.link(name).energy_pj_per_bit != 0 for name in hops)}


def request_route_links(level, links=None):
    """Every link that carries a sized request transfer, in route order."""
    host = tuple(name for name in host_request_links(level)
                 if host_request_packet(level, (links or {}).get(name)))
    return (*host, *request_transfer_links(level))


def request_link_bytes(level, accesses, directions, links=None):
    """Request bytes on each visited request link: host packets, then device commands.

    ``links`` maps link names to their models, so a framed host hop counts its own packets."""
    accesses = tuple(accesses)
    out = []
    for link in host_request_links(level):
        model = links.get(link) if links else None
        if host := sum(column_host_request_bytes(level, access.read_bytes, access.independent_lines, model)
                       for access in accesses if not access.staged):
            out.append((link, host))
    if command := request_transfer_bytes(level, accesses, tuple(directions)):
        out.extend((link, command) for link in request_transfer_links(level))
    return tuple(out)


def controller_packet_only(controller):
    """Recognize a sourced host header with unavailable controller timing."""
    return isinstance(controller, dict) and set(controller) == {"request_bytes", "source"}


def controller_burst_bytes(level):
    if level.dram_timing:
        return level.dram_timing["organization"]["burst_bytes"]
    return (level.controller_pipeline or {}).get("controller_burst_bytes")


def controller_issue_ns(level):
    """Independent column issue interval for one controller slice."""
    pipe = level.controller_pipeline
    return pipe["column_issue_cycles"] / pipe["clock_ghz"] if pipe and "column_issue_cycles" in pipe else 0.0


def controller_command_ns(level):
    """Issue interval for ACT, PRE and column commands on one shared RTL port."""
    pipe = level.controller_pipeline or {}
    if cycles := pipe.get("command_issue_cycles"):
        return cycles / pipe["clock_ghz"]
    return float()


def controller_data_port_ns(level):
    """Shared controller burst cadence before applying any directional credit limit."""
    pipe = level.controller_pipeline or {}
    if "burst_interval_ns" in pipe:
        return pipe["burst_interval_ns"]
    width = pipe.get("burst_port_bits")
    if width is None:
        return 0.0
    burst_bits = controller_burst_bytes(level) * BITS_PER_BYTE
    return math.ceil(burst_bits / width) / pipe["clock_ghz"]


def controller_port_ns(level, *, read_fraction=None):
    """Effective controller cadence. Default to the all-read condition."""
    port = controller_data_port_ns(level)
    if window := (level.controller_pipeline or {}).get("read_window_ns_per_burst"):
        return max(port, window if read_fraction is None else read_fraction * window)
    return port


def controller_energy_pj(level, traffic, dq):
    """Controller-only active energy for completed physical bursts."""
    activity = (level.controller_pipeline or {}).get("activity_pj_per_burst")
    if activity is None:
        return 0.0
    if traffic.random and level.dram_timing and hbm_accuracy.on(level.dram_timing, "hbm_controller_energy"):
        # The measured gather opens one row a burst: what it costs beyond a streamed burst belongs to the opened row.
        opened = sum(part.activations for part in gather_read_allocations(level, traffic))
        return (activity["read"] * dq.read_bytes + activity["write"] * dq.write_bytes) / controller_burst_bytes(level) \
            + max(0.0, activity["gather"] - activity["read"]) * opened
    read = activity["gather" if traffic.random else "read"]
    granule = controller_burst_bytes(level)
    return (read * dq.read_bytes + activity["write"] * dq.write_bytes) / granule


def _write_to_precharge_ns(record, dq_burst):
    timing = record["timings_ns"]
    # JESD238A Table 33 uses WL + 2 CK + rounded tWR at the device pins.
    device_burst = record["burst_ns"] if "jesd238a_commands" in record else dq_burst
    return timing["tCWL"] + device_burst + timing["tWR"]


def _row_command_ns(record, same_group, activations, precharges, refresh_fraction):
    timing = record["timings_ns"]
    activation_spacing = max(_blend(same_group, timing["tRRD_L"], timing["tRRD_S"]),
                             timing["tFAW"] / record["activates_per_tFAW"])
    if hbm_accuracy.on(record, "hbm_row_limits"):
        return max(activation_spacing * activations, timing.get("tPPD", 0) * precharges,
                   hbm_accuracy.row_bus_ns(record) * activations) / (1 - refresh_fraction)
    return (max(activation_spacing * activations, timing.get("tPPD", 0) * precharges)
            * record["organization"]["pseudochannels_per_channel"] / (1 - refresh_fraction))


def _pattern_constraints(record: Mapping[str, Any], pattern: str, read_fraction: float,
                         row_payload: float, bursts: float, banks_active: int, ratio: float,
                         contiguous: bool = False) -> dict:
    t = record["timings_ns"]
    org = record["organization"]
    clock = record["clock_ns"]
    burst = record["burst_ns"] / ratio
    random = pattern == "random"
    groups = org["bank_groups"]
    same_group = 1 / groups if (random and not contiguous) or groups == 1 else float()
    miss = 1 - record["random_row_hit_fraction"] if random else 1.0
    read_cadence = _blend(same_group, t["tCCD_L"], t["tCCD_S"])
    write_cadence = _blend(same_group, t["tCCD_write_L"], t["tCCD_write_S"])
    if cadence := record.get("column_cadence_ns"):
        read_cadence, write_cadence = cadence["read"], cadence["write"]
    read_issue = max(burst, read_cadence)
    write_issue = max(burst, write_cadence)
    read_end = t["tRCD_read"] + (bursts - 1) * read_issue + t["tRTP"]
    write_end = t["tRCD_write"] + (bursts - 1) * write_issue + _write_to_precharge_ns(record, burst)
    bank_read = max(t["tRC"], t["tRP"] + max(t["tRAS"], read_end))
    bank_write = max(t["tRC"], t["tRP"] + max(t["tRAS"], write_end))
    # Each mixed run drains one page/chunk by default. Each write run produces
    # one read-to-write and one write-to-read transition in the steady stream.
    run = record["read_write_run_bursts"] or bursts
    turn_count = min(read_fraction, 1 - read_fraction) / run
    column = _blend(read_fraction, read_cadence, write_cadence)
    # A column slot already reserves at least one full DQ beat. Charge the
    # remaining turnaround above that slot, so a slower beat cannot reduce
    # the total time of a mixed stream.
    slot = max(burst, column)
    read_to_write = max(0, t["tRTW"] + t["tCWL"] - t["tCL"] - slot)
    write_to_read = _blend(same_group, t["tWTR_L"], t["tWTR_S"]) + t["tCL"]
    if "jesd238a_commands" in record:
        # Figure 43 places the READ after WL + BL/4 + tWTR. Measured
        # between burst starts, WL cancels and the read latency is added.
        write_to_read = max(0, record["burst_ns"] + write_to_read - slot)
    turnaround = turn_count * (read_to_write + write_to_read)

    per_bank = record["refresh_mode"] != "all_bank"
    refresh_duration = t["tRFC_bank" if per_bank else "tRFC_all"]
    multiplier = record["refresh_rate_multiplier"]
    interval = t["tREFI"] / multiplier
    refresh_command_fraction = float()
    if per_bank and "jesd238a_commands" in record:
        refresh = hbm3_refpb_rotation(record, t, multiplier)
        interval = refresh.bank_interval_ns
        refresh_command_fraction = refresh.command_fraction
    elif per_bank:
        cadence = t["tREFI_bank_command"] / multiplier
        spacing = t.get("tRREFD", 0)
        if cadence <= spacing:
            raise DRAMTimingError("per-bank refresh consumes the entire row command interval")
        refresh_command_fraction = spacing / cadence
    refresh_fraction = refresh_duration / interval
    if not 0 <= refresh_fraction < 1:
        raise DRAMTimingError("DRAM refresh occupies its entire service interval; check tRFC, tREFI and refresh rate")

    explicit_precharges = 1 - read_fraction if "jesd238a_commands" in record else 1
    act = _row_command_ns(record, same_group, 1, explicit_precharges, refresh_command_fraction)
    ca = clock * org["pseudochannels_per_channel"]
    if org["shared_row_and_column_bus"]:
        ca *= 1 + (1 + explicit_precharges) * miss / bursts
    return {
        "DQ burst": burst,
        "DQ turnaround": turnaround,
        "column cadence": column,
        "command bus": ca,
        "activation spacing": act * miss / bursts,
        "bank row cycle": _blend(read_fraction, bank_read, bank_write) * miss / (
            banks_active * bursts),
        "bank_row_read_ns": bank_read,
        "bank_row_write_ns": bank_write,
        "refresh_blocked_fraction": refresh_fraction,
        "refresh_command_fraction": refresh_command_fraction,
        "row_payload_bytes": row_payload,
        "bursts_per_row_run": bursts,
        "row_hit_fraction": 1 - miss / bursts,
        "same_bank_group_fraction": same_group,
        "direction_run_bursts": run,
    }


def _finite_stream_constraints(record, terms, busiest, dq_read_fraction):
    """Convert busiest-channel burst, command, and row work into per-burst costs."""
    org = record["organization"]
    timing = record["timings_ns"]
    burst_bytes = org["burst_bytes"]
    page_bytes = org["page_bytes"]
    read_auto_precharge = "jesd238a_commands" in record
    total_bursts = sum(bursts for _, bursts, _ in busiest)
    page_counts = [0, 0]
    bank_work = longest_row = 0.0
    for size, _, read in busiest:
        full, tail = divmod(size, page_bytes)
        page_counts[0 if read else 1] += _stream_pages(size, page_bytes)
        # A contiguous run inside one open page uses the same bank group.
        group = "L" if read_auto_precharge else "S"
        cadence = timing[f"tCCD_{group}" if read else f"tCCD_write_{group}"]
        span = max(terms["DQ burst"], cadence)
        if read:
            recovery = timing["tRCD_read"] + timing["tRTP"]
        else:
            recovery = timing["tRCD_write"] + _write_to_precharge_ns(record, terms["DQ burst"])
        for copies, row in ((full, page_bytes), (bool(tail), tail)):
            if copies:
                occupancy = recovery + (math.ceil(row / burst_bytes) - 1) * span
                cycle = max(timing["tRC"], timing["tRP"] + max(timing["tRAS"], occupancy))
                bank_work += copies * cycle
                longest_row = max(longest_row, cycle)

    pages = sum(page_counts)
    avg_bursts = total_bursts / pages
    channels_per_bus = org["pseudochannels_per_channel"]
    clock = record["clock_ns"]
    precharges = page_counts[1] if read_auto_precharge else pages
    terms["activation spacing"] = _row_command_ns(
        record, terms["same_bank_group_fraction"], pages, precharges, terms["refresh_command_fraction"],
    ) / total_bursts
    terms["command bus"] = channels_per_bus * clock
    if org["shared_row_and_column_bus"]:
        terms["command bus"] *= 1 + (pages + precharges) / total_bursts
    terms["bank row cycle"] = max(longest_row, bank_work / org["banks_per_pseudochannel"]) / total_bursts
    if not record["read_write_run_bursts"] and 0 < dq_read_fraction < 1:
        # Page runs per direction determine how many times the bus can change direction.
        terms["DQ turnaround"] *= (min(page_counts) / total_bursts /
                                   min(dq_read_fraction, 1 - dq_read_fraction) *
                                   terms["direction_run_bursts"])
    terms["bursts_per_row_run"] = avg_bursts
    terms["row_hit_fraction"] = 1 - 1 / avg_bursts


def _finite_gather_constraints(record, terms, geometry, allocations, channels, read_fraction, row_wire_bytes=None):
    """Price the full bursts and cold-row work of the most loaded pseudochannels."""
    org = record["organization"]
    timing = record["timings_ns"]
    page = geometry[-1]
    banks = org["banks_per_pseudochannel"]
    miss = 1 - record["random_row_hit_fraction"]
    # All column commands within one row run target the same bank group.
    read_span = max(terms["DQ burst"], timing["tCCD_L"])
    write_span = max(terms["DQ burst"], timing["tCCD_write_L"])

    @lru_cache
    def row_cycle(bursts):
        read = timing["tRCD_read"] + (bursts - 1) * read_span + timing["tRTP"]
        write = timing["tRCD_write"] + (bursts - 1) * write_span + _write_to_precharge_ns(record, terms["DQ burst"])
        return _blend(read_fraction, max(timing["tRC"], timing["tRP"] + max(timing["tRAS"], read)),
                      max(timing["tRC"], timing["tRP"] + max(timing["tRAS"], write)))

    active_channels = busiest = max_pages = longest_run = 0
    command_work = bank_work = 0.0
    channel_runs = _gather_channel_runs(geometry, allocations, org["burst_bytes"], channels)

    for extents in channel_runs:
        bursts = sum(length * count for length, count in extents.items())
        if not bursts:
            continue
        active_channels += 1
        busiest = max(busiest, bursts)
        if row_wire_bytes and hbm_accuracy.on(record, "hbm_pages"):
            extents = hbm_accuracy.runs(record, extents, sum(math.ceil(size / row_wire_bytes) for size in allocations))
        row_runs: dict[int, int] = {}
        for length, count in extents.items():
            if count:
                full, tail = divmod(length, page)
                if full:
                    row_runs[page] = row_runs.get(page, 0) + full * count
                if tail:
                    row_runs[tail] = row_runs.get(tail, 0) + count
        pages = sum(row_runs.values())
        max_pages = max(max_pages, pages)
        longest_run = max(longest_run, max(row_runs))
        row_commands = (2 - read_fraction if "jesd238a_commands" in record else 2) * miss * pages
        commands = bursts + (row_commands if org["shared_row_and_column_bus"] else 0)
        command_work = max(command_work, commands)
        # Some bank serves a whole number of the longest rows in each group of rows.
        prefix = 0
        total_cycles = 0.0
        for size, copies in sorted(row_runs.items(), reverse=True):
            cycle = row_cycle(size)
            prefix += copies
            total_cycles += copies * cycle
            bank_work = max(bank_work, ((prefix + banks - 1) // banks) * cycle)
        bank_work = max(bank_work, total_cycles / banks)

    terms["activation spacing"] *= terms["bursts_per_row_run"] * max_pages / busiest
    terms["command bus"] = record["clock_ns"] * org["pseudochannels_per_channel"] * command_work / busiest
    row_span = (longest_run - 1) * _blend(read_fraction, read_span, write_span) + terms["DQ burst"]
    terms["column cadence"] = max(terms["column cadence"], row_span / busiest)
    terms["bank row cycle"] = miss * bank_work / busiest
    return active_channels, min(banks, max_pages), busiest * org["burst_bytes"]


def dram_bandwidth(level: Any, pattern: str = "stream", *, read_fraction: float = 1.0,
                   row_bytes: float | None = None, stream_bytes: float | None = None,
                   stream_traffic: DirectionBytes | None = None,
                   random_wire_bytes: float | None = None,
                   refresh_scale: float = 1.0,
                   stream_allocations: tuple[DirectionBytes, ...] | None = None,
                   random_allocations: tuple[float, ...] | None = None,
                   include_record_provenance: bool = True) -> dict:
    """Rated and effective payload rate with a DRAM timing breakdown for one pattern."""
    record = level.dram_timing
    if not record:
        raise ValueError(f"memory tier {level.name!r} has no DRAM timing")
    read_fraction = _fraction("DRAM read byte fraction", read_fraction)
    org = record["organization"]
    row_payload = org["page_bytes"]
    utilization = float(True)
    bursts = math.ceil(row_payload / org["burst_bytes"])
    installed_channels = configured_pseudochannels(record)
    active_channels = installed_channels
    banks_active = org["banks_per_pseudochannel"]
    dq_read_fraction = read_fraction
    stream_wire = None
    busiest = []
    gather_geometry = None
    contiguous = False
    if pattern == "random":
        layout = gather_layout(level, row_bytes)
        contiguous = (hbm_accuracy.on(record, "hbm_objects")
                      and row_bytes >= 2 * org["page_bytes"] * installed_channels)
        row_payload = layout["payload_bytes"] / layout["activations"]
        bursts = layout["mean_bursts_per_activation"]
        utilization = layout["payload_bytes"] / layout["wire_bytes"]
        if random_wire_bytes is not None and random_allocations is None:
            random_allocations = (_positive("physical DRAM gather bytes", random_wire_bytes),)
        if random_allocations:
            burst = org["burst_bytes"]
            random_wire_bytes = sum(_wire_bursts(_positive("physical DRAM gather bytes", size), burst) * burst
                                    for size in random_allocations)
            gather_geometry = _gather_stripes(level, row_bytes)
    elif pattern == "stream" and (stream_bytes is not None or stream_traffic is not None
                                   or stream_allocations is not None):
        if stream_allocations is None:
            if stream_traffic is None:
                size = _positive("contiguous DRAM stream bytes", stream_bytes)
                stream_traffic = DirectionBytes(size * read_fraction, size * (1 - read_fraction))
            stream_allocations = (stream_traffic,)
        size = _positive("contiguous DRAM stream bytes", sum(part.bytes for part in stream_allocations))
        read_fraction = sum(part.read_bytes for part in stream_allocations) / size
        burst_bytes = org["burst_bytes"]
        stripe = level.channel_interleave_bytes or burst_bytes
        wire = [_stream_wire_bytes(part, stripe, burst_bytes) for part in stream_allocations]
        stream_wire = DirectionBytes(sum(part.read_bytes for part in wire), sum(part.write_bytes for part in wire))
        directions = [(count, rd) for part in stream_allocations
                      for count, rd in zip(part, (True, False)) if count]
        active_channels = min(installed_channels, math.ceil(max(count for count, _ in directions) / stripe))
        for count, rd in directions:
            common, extra, tail = _stream_channel_bytes(count, stripe, installed_channels)
            full = common + bool(extra)
            remainder = 0 if extra else tail
            busiest.append((full * stripe + remainder,
                            full * math.ceil(stripe / burst_bytes) + math.ceil(remainder / burst_bytes), rd))
        dq_read_fraction = (sum(count for _, count, rd in busiest if rd) /
                            sum(count for _, count, _ in busiest))
        row_payload = min(max(count for count, _, _ in busiest), row_payload)
        bursts = math.ceil(row_payload / burst_bytes)
        banks_active = min(banks_active, sum(_stream_pages(count, org["page_bytes"]) for count, _, _ in busiest))
        utilization = size / stream_wire.bytes
    elif pattern != "stream":
        raise ValueError(f"unknown DRAM access pattern {pattern!r}")
    rated = level.bandwidth_bytes_per_s
    original_rated = (record["pin_rate_gbps"] * record["io_bits_per_instance"] * record["instances"]
                      * NANOSECONDS_PER_SECOND / BITS_PER_BYTE)
    if active_bits := record.get("active_io_bits"):
        original_rated = record["pin_rate_gbps"] * active_bits * NANOSECONDS_PER_SECOND / BITS_PER_BYTE
    if refresh_scale != 1:
        timings = dict(record["timings_ns"])
        field = "tRFC_all" if record["refresh_mode"] == "all_bank" else "tRFC_bank"
        timings[field] *= _positive("refresh duration scale", refresh_scale)
        if field == "tRFC_all" and (minimum := record.get("refresh_minimum_ns")):
            timings[field] = max(minimum, timings[field])
        elif minimum := record.get("command_minimum_ns", {}).get(field):
            timings[field] = max(minimum, timings[field])
        record = {**record, "timings_ns": timings}
    terms = _pattern_constraints(record, pattern, dq_read_fraction, row_payload, bursts, banks_active,
                                 rated / original_rated, contiguous)
    stripe_scale = installed_channels / active_channels
    if busiest:
        _finite_stream_constraints(record, terms, busiest, dq_read_fraction)
        busiest_bytes = sum(count for _, count, _ in busiest) * org["burst_bytes"]
        stripe_scale = installed_channels * busiest_bytes / stream_wire.bytes
    elif gather_geometry:
        active_channels, banks_active, busiest_bytes = _finite_gather_constraints(
            record, terms, gather_geometry, random_allocations, installed_channels, dq_read_fraction,
            layout["wire_bytes"])
        stripe_scale = installed_channels * busiest_bytes / random_wire_bytes
    dq = terms["DQ burst"]
    column = terms["column cadence"]
    scheduler_limits = {
        "DQ burst": dq, "column cadence": column,
        "command bus": terms["command bus"], "activation spacing": terms["activation spacing"],
        "bank row cycle": terms["bank row cycle"],
    }
    if command := controller_command_ns(level):
        device_bus_ns = record["clock_ns"] * org["pseudochannels_per_channel"]
        shared_command = terms["command bus"] * command / device_bus_ns
        scheduler_limits["controller command issue"] = shared_command
        terms["controller command issue"] = shared_command
    if issue := controller_issue_ns(level):
        scheduler_limits["controller column issue"] = issue
        terms["controller column issue"] = issue
    base_binding = max(scheduler_limits, key=scheduler_limits.get)
    base = scheduler_limits[base_binding]
    active = max(base, max(dq, column) + terms["DQ turnaround"])
    refresh = active * terms["refresh_blocked_fraction"] / (1 - terms["refresh_blocked_fraction"])
    if record.get("simulated"):
        if pattern == "random":
            stripe = level.channel_interleave_bytes or org["page_bytes"]
            pieces = [(max(min(row_bytes, stripe), row_bytes / installed_channels), sum(random_allocations or (math.inf,)) / installed_channels)]
        else:
            pieces = [(count / installed_channels, count / installed_channels) for count, _ in directions] if busiest else None
        share = (hbm_accuracy.simulated_share(record, pieces, dq_read_fraction, terms["refresh_blocked_fraction"])
                 if pieces else hbm_accuracy.endless_share(record, dq_read_fraction))
        if share:
            # The runs hold every device limit and refresh. Only the host's own controller can be slower.
            base_binding, base = "simulated HBM4", max(dq / share, *(terms.get(f"controller {name} issue", 0.0) for name in ("command", "column")))
            active, refresh = base, 0.0
    simulator = None
    simulator_excess = float()
    hbm = record["technology"].startswith("hbm")
    if hbm:
        from vlsr.hbm_scheduling import service_bound

        simulator = service_bound(record, pattern, dq_read_fraction, row_payload)
        if simulator:
            simulator_excess = max(float(), dq / simulator["pin_bandwidth_fraction"] - active - refresh)
    device_service = active + refresh + simulator_excess
    port = controller_port_ns(level, read_fraction=dq_read_fraction)
    port_excess = max(float(), port - device_service)
    total = max(device_service, port) * stripe_scale
    wire_rate = rated * (dq / total)
    effective = wire_rate * utilization
    binding = "DQ bus + turnaround" if active > base else base_binding
    if simulator_excess:
        binding = "simulated HBM scheduler"
    if port_excess:
        binding = "controller burst port"
    if stripe_scale - 1 > 1e-12:
        binding = "finite channel stripe"
    device_record = record.get("device_record") if include_record_provenance else None
    result = {
        "rated_bytes_per_s": rated, "effective_bytes_per_s": effective,
        "rated_per_instance_bytes_per_s": rated / record["instances"],
        "effective_per_instance_bytes_per_s": effective / record["instances"],
        "fraction_of_rated": effective / rated, "binding": binding,
        "wire_effective_bytes_per_s": wire_rate,
        "wire_fraction_of_rated": wire_rate / rated, "payload_fraction": utilization,
        "pattern": pattern, "read_fraction": read_fraction, "dq_read_fraction": dq_read_fraction,
        "row_payload_bytes": row_payload,
        "wire_read_bytes": stream_wire.read_bytes if stream_wire else random_wire_bytes,
        "wire_write_bytes": stream_wire.write_bytes if stream_wire else float(),
        "timings_ns": record["timings_ns"], "organization": org, "instances": record["instances"],
        "installed_pseudochannels": installed_channels, "active_pseudochannels": active_channels,
        "active_banks_per_pseudochannel": banks_active,
        "refresh_mode": record["refresh_mode"], "source": record["source"], "assumptions": record["assumptions"],
        **({"jesd238a_commands": record["jesd238a_commands"]}
           if "jesd238a_commands" in record else {}),
        **({"device_record": device_record} if device_record else {}),
        **({"timing_record_provenance": record["timing_record_provenance"]}
           if include_record_provenance and record.get("timing_record_provenance") else {}),
        **({"refresh_rate_multiplier": record["refresh_rate_multiplier"],
            "target_refresh_interval_ns": record["timings_ns"]["tREFI"] / record["refresh_rate_multiplier"],
            "controller_inputs": record["controller_inputs"]} if record.get("controller_inputs") else {}),
        "ns_per_burst": {**terms, "refresh": refresh, "total": total,
                         **({"controller burst port": port} if port else {}),
                         **({"simulated HBM envelope": dq / simulator["pin_bandwidth_fraction"]} if simulator else {}),
                         **({"simulated HBM scheduler": simulator_excess} if simulator_excess else {})},
        "refresh_blocked_fraction": terms["refresh_blocked_fraction"],
        "loss_ns_per_burst": {
            **({base_binding: (base - dq) * stripe_scale} if base > dq else {}),
            "DQ turnaround": (active - base) * stripe_scale,
            "refresh": refresh * stripe_scale,
            "finite channel stripe": dq * (stripe_scale - 1),
            **({"controller burst port": port_excess * stripe_scale} if port_excess else {}),
            **({"simulated HBM scheduler": simulator_excess * stripe_scale} if simulator_excess else {}),
        },
    }
    if hbm:
        result["simulator_scheduler"] = simulator or {
            "qualification": "unresolved",
            "reason": "No matched HBM scheduling trace for the device geometry, timing and refresh policy.",
        }
    return result


def access_groups(level: Any, traffic):
    """Keep each stream allocation and aggregate gathers of the same row size."""
    traffic = tuple(traffic)
    addressed = any(getattr(transfer, "dram_extents", ()) for transfer in traffic)
    allocations, extents = [], []
    random: dict[float, list[GatherAllocation]] = {}
    independent: dict[DirectionBytes, float] = {}
    for transfer in traffic:
        gathers = gather_read_allocations(level, transfer)
        for part in gathers:
            random.setdefault(part.row_bytes, []).append(part)
        ordinary = _without_independent(transfer, _remaining_stream_read(transfer, gathers), transfer.write_bytes)
        if ordinary.bytes:
            if addressed:
                extents.extend(addressed_extents(transfer) if getattr(transfer, "dram_extents", ()) else
                               default_extents(level, ordinary))
            else:
                allocations.append(ordinary)
        for size, reads, writes in getattr(transfer, "independent_lines", ()):
            for part, count in ((DirectionBytes(size, float()), reads), (DirectionBytes(float(), size), writes)):
                if count:
                    independent[part] = independent.get(part, float()) + count
    if extents:
        reads = sum(part.read_bytes for part in extents)
        yield ("addressed", reads, sum(part.write_bytes for part in extents), None, tuple(extents), reads, 1)
    if allocations:
        reads = sum(part.read_bytes for part in allocations)
        yield ("stream", reads, sum(part.write_bytes for part in allocations), None, tuple(allocations), reads, 1)
    for row, parts in sorted(random.items()):
        extents = tuple(part.wire_bytes for part in parts)
        yield ("random", sum(extents), 0.0, row, extents, sum(part.payload_bytes for part in parts), 1)
    for part, copies in independent.items():
        yield ("stream", part.read_bytes, part.write_bytes, None, (part,), part.read_bytes, copies)


def busiest_direction_bursts(level: Any, traffic, direction: str) -> int:
    """Directional completion wave count under the declared finite channel mapping."""
    return directional_stripes(level, traffic, direction)[0]


def directional_stripes(level: Any, traffic, direction: str) -> tuple[int, int]:
    """Busiest pseudochannel's burst count and number of touched pseudochannels."""
    stripe, burst, channels = _stream_geometry(level)
    allocations, scatters, addressed = [], [], []
    for pattern, _, _, row, parts, _, copies in access_groups(level, traffic):
        if pattern == "stream":
            allocations.extend(((part.read_bytes if direction == "read" else part.write_bytes), copies) for part in parts)
        elif pattern == "addressed":
            addressed.extend(parts)
        elif direction == "read":
            scatters.append((_gather_stripes(level, row), parts))
    streams = [(*_stream_channel_bytes(size, stripe, channels), copies) for size, copies in allocations if size]
    stripe_bursts = math.ceil(stripe / burst)
    if not scatters and not addressed:
        # Independently addressed contiguous allocations use the same channel origin.
        waves = sum(copies * ((common + bool(extra)) * stripe_bursts
                              + math.ceil((0 if extra else tail) / burst))
                    for common, extra, tail, copies in streams)
        touched = max((channels if common else extra + bool(tail)
                       for common, extra, tail, _ in streams), default=int())
        return math.ceil(waves), touched
    loads = [sum(copies * ((common + (channel < extra)) * stripe_bursts
                           + (math.ceil(tail / burst) if channel == extra else 0))
                 for common, extra, tail, copies in streams) for channel in range(channels)]
    for part in addressed:
        loads[part.pc] += addressed_units(part.start, part.read_bytes if direction == "read" else part.write_bytes,
                                         burst)
    for geometry, extents in scatters:
        for channel, assignments in enumerate(_gather_channel_runs(geometry, extents, burst, channels)):
            loads[channel] += sum(bursts * repetitions for bursts, repetitions in assignments.items())
    return math.ceil(max(loads)), sum(count > 0 for count in loads)


def dram_service_seconds(level: Any, traffic, *, effective_rated_bytes_per_s: float | None = None) -> float:
    """Price mixed stream service and scattered reads sharing a DRAM port in one kernel."""
    return dram_traffic_service(level, traffic, effective_rated_bytes_per_s=effective_rated_bytes_per_s)[0]


def _timing_token(memo, level):
    if type(level) is not MemoryLevel:
        return None
    # Private declarations and route snapshots keep nested timing fixed.
    # Caller-owned levels still need their nested timing validated.
    private = memo.snapshot_levels.get(id(level)) or memo.compiled_levels.get(id(level))
    if private is not None:
        return private[1]
    return configuration_token(memo.timing, level, level.dram_timing, level.controller_pipeline,
                               level.access_granularity_bytes, level.channel_interleave_bytes,
                               level.bandwidth_bytes_per_s)


def dram_traffic_service(level: Any, traffic, *, effective_rated_bytes_per_s: float | None = None) -> tuple[float, float]:
    """Return service seconds and bytes carried by the physical DRAM data bus."""
    from vlsr.fixed_plan import fixed_memory_replay
    active = fixed_memory_replay()
    memo = active_pricing.get()
    if (active is None and memo is None) or tracing():
        return _dram_traffic_service(level, traffic, effective_rated_bytes_per_s)
    configuration = id(level) if memo is None else _timing_token(memo, level)
    if configuration is None:
        return _dram_traffic_service(level, traffic, effective_rated_bytes_per_s)
    traffic = tuple(traffic)
    try:
        key = configuration, exact_key((effective_rated_bytes_per_s, tuple(
            (tr.read_bytes, tr.write_bytes, tr.random, tr.row_bytes, tr.gather_reads,
             tr.independent_lines, tr.dram_extents) for tr in traffic)))
    except (AttributeError, TypeError):
        return _dram_traffic_service(level, traffic, effective_rated_bytes_per_s)
    cache = memo.service if memo is not None else active[0].plan.dram_service
    entry = cache.get(key)
    if entry is None:
        entry = level, _dram_traffic_service(level, traffic, effective_rated_bytes_per_s)
        if memo is not None:
            remember(cache, key, entry)
        else:
            cache[key] = entry
    return entry[1]


def _dram_traffic_service(level, traffic, effective_rated_bytes_per_s):
    rated_ratio = (effective_rated_bytes_per_s or level.bandwidth_bytes_per_s) / level.bandwidth_bytes_per_s
    duration = 0.0
    wire_bytes = 0.0
    for pattern, reads, writes, row, allocations, _, copies in access_groups(level, traffic):
        total = reads + writes
        estimate = _group_bandwidth(level, pattern, row, allocations, read_fraction=reads / total)
        rate = estimate["wire_effective_bytes_per_s" if pattern == "random" else "effective_bytes_per_s"]
        duration += copies * total / (rate * rated_ratio)
        wire_bytes += copies * (estimate["wire_read_bytes"] + estimate["wire_write_bytes"])
    return duration, wire_bytes


def default_extents(level, part):
    stripe, _, channels = _stream_geometry(level)
    return tuple(AddressedExtent(i, 0, *(interleaved_payload(size, stripe, channels, i, i + 1) for size in part))
                 for i in range(channels))


def group_bandwidth(level, pattern, row, allocations, *, read_fraction=1.0, refresh_scale=1.0):
    if pattern == "addressed":
        return addressed_bandwidth(level, allocations, refresh_scale=refresh_scale)
    return _finite_bandwidth(level, pattern, row, allocations, read_fraction, refresh_scale)


def _group_bandwidth(level, pattern, row, allocations, *, read_fraction=1.0, refresh_scale=1.0):
    """Look up service for callers that only read the result."""
    if pattern == "addressed":
        return _cached_addressed_bandwidth(level, allocations, refresh_scale=refresh_scale)
    return _bandwidth_readout(level, pattern, row, allocations, read_fraction, refresh_scale)


def _finite_bandwidth(level, pattern, row, allocations, read_fraction, refresh_scale):
    return dram_bandwidth(level, pattern, row_bytes=row, refresh_scale=refresh_scale, read_fraction=read_fraction,
                          stream_allocations=allocations if pattern == "stream" else None,
                          random_allocations=allocations if pattern == "random" else None)


def _bandwidth_readout(level, pattern, row, allocations, read_fraction, refresh_scale=1.0):
    memo = active_pricing.get()
    if memo is None or tracing():
        return _finite_bandwidth(level, pattern, row, allocations, read_fraction, refresh_scale)
    configuration = _timing_token(memo, level)
    if configuration is None:
        return _finite_bandwidth(level, pattern, row, allocations, read_fraction, refresh_scale)
    try:
        key = (configuration, pattern, scalar_key(row), exact_key(allocations),
               scalar_key(read_fraction), scalar_key(refresh_scale))
    except TypeError:
        return _finite_bandwidth(level, pattern, row, allocations, read_fraction, refresh_scale)
    entry = memo.bandwidth.get(key)
    if entry is None:
        # Retain only the immutable service readout for the observed configuration.
        report = _finite_bandwidth(level, pattern, row, allocations, read_fraction, refresh_scale)
        readout = MappingProxyType({
            **{name: report[name] for name in ("effective_bytes_per_s", "wire_effective_bytes_per_s",
                                              "wire_fraction_of_rated", "wire_read_bytes", "wire_write_bytes")},
            "ns_per_burst": MappingProxyType(report["ns_per_burst"]),
            "loss_ns_per_burst": MappingProxyType(report["loss_ns_per_burst"]),
        })
        entry = remember(memo.bandwidth, key, (level, readout))
    return entry[1]


_ADDRESSED_RESULTS: "OrderedDict[tuple, tuple]" = OrderedDict()
_ADDRESSED_RESULT_LIMIT = 4096


def addressed_bandwidth(level, extents, *, refresh_scale=1.0):
    """Return an isolated report of DQ, bank and shared-channel command service."""
    return _copy_addressed_report(_cached_addressed_bandwidth(level, extents, refresh_scale=refresh_scale))


def _copy_addressed_report(report):
    from vlsr.marginal_trace import Number

    copies = {}
    seen = set()

    def detach_numbers(value):
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, Number):
            clone = copies[identity] = copy(value)
            detach_numbers(vars(value))
            clone.__dict__.update(deepcopy(vars(value), copies))
        elif isinstance(value, dict):
            for key, item in value.items():
                detach_numbers(key)
                detach_numbers(item)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                detach_numbers(item)

    detach_numbers(report)
    return deepcopy(report, copies)


def _cached_addressed_bandwidth(level, extents, *, refresh_scale):
    from vlsr.marginal_trace import exact_key, tracing

    extents = tuple(extents)
    if tracing():
        return _addressed_bandwidth(level, extents, refresh_scale=refresh_scale)
    memo = active_pricing.get()
    configuration = id(level) if memo is None else _timing_token(memo, level)
    if configuration is None:
        return _addressed_bandwidth(level, extents, refresh_scale=refresh_scale)
    try:
        # Keep record type and all four fields while avoiding recursive keys
        # for every ordinary byte coordinate. Use the full key for traced
        # numbers, retaining their slopes, labels and installed rates.
        coordinates = []
        for extent in extents:
            if type(extent) is not AddressedExtent:
                extent_key = exact_key(extents)
                break
            pc, start, read, write = extent
            read_type, write_type = type(read), type(write)
            if (type(pc) is not int or type(start) is not int
                    or read_type not in (int, float) or write_type not in (int, float)):
                extent_key = exact_key(extents)
                break
            coordinates.append((pc, start, repr(read) if read_type is float else read,
                                repr(write) if write_type is float else write))
        else:
            extent_key = (AddressedExtent, tuple(coordinates))
        key = configuration, extent_key, exact_key(refresh_scale)
    except TypeError:
        return _addressed_bandwidth(level, extents, refresh_scale=refresh_scale)
    cache = _ADDRESSED_RESULTS if memo is None else memo.addressed
    hit = cache.get(key)
    if hit is not None and hit[0] is level:
        cache.move_to_end(key)
        return hit[1]
    result = _copy_addressed_report(_addressed_bandwidth(level, extents, refresh_scale=refresh_scale))
    # The entry holds the level so its id cannot be reused by another object.
    remember(cache, key, (level, result), limit=_ADDRESSED_RESULT_LIMIT)
    return result


def _addressed_bandwidth(level, extents, *, refresh_scale=1.0):
    from dataclasses import replace

    from vlsr.marginal_trace import exact_key

    record = level.dram_timing
    org = record["organization"]
    _, burst, count = _stream_geometry(level)
    siblings = org["pseudochannels_per_channel"]
    pc_org = {**org, "pseudochannels_per_instance": 1, "pseudochannels_per_channel": 1}
    pc_record = {**record, "organization": pc_org, "instances": 1,
                 "io_bits_per_instance": record["io_bits_per_instance"] / org["pseudochannels_per_instance"]}
    # The candidate represents one fully populated pseudochannel.
    pc_record.pop("active_io_bits", None)
    pc = replace(level, bandwidth_bytes_per_s=level.bandwidth_bytes_per_s / count,
                 channel_interleave_bytes=burst, dram_timing=pc_record)
    by_pc = defaultdict(list)
    for part in extents:
        if part.bytes:
            by_pc[part.pc].append(part)
    services = []
    channels = defaultdict(lambda: [0, 0, 0])
    writes = reads = activations = precharges = 0
    read_auto_precharge = "jesd238a_commands" in record
    info = None
    bank_counts = {}
    page = org["page_bytes"]
    banks = org["banks_per_pseudochannel"]
    timing = record["timings_ns"]
    # Pseudochannels with the same directed bytes share one stream pricing.
    streams = {}
    for i, parts in by_pc.items():
        allocations = tuple(DirectionBytes(part.read_bytes, part.write_bytes) for part in parts)
        try:
            stream_key = exact_key(allocations)
        except TypeError:
            stream_key = None
        candidate = streams.get(stream_key) if stream_key is not None else None
        if candidate is None:
            candidate = dram_bandwidth(pc, "stream", stream_allocations=allocations, refresh_scale=refresh_scale)
            if stream_key is not None:
                streams[stream_key] = candidate
        bursts = addressed_counts(parts, burst)
        read, write = bursts.read_bytes * burst, bursts.write_bytes * burst
        row_counts = [0] * banks
        row_ns = [0.0] * banks
        explicit_precharges = 0
        for part in parts:
            for is_read, size in ((True, part.read_bytes), (False, part.write_bytes)):
                if not size:
                    continue
                end = part.start + size
                first = int(part.start // page)
                stop = math.ceil(end / page)
                if not (is_read and read_auto_precharge):
                    explicit_precharges += stop - first
                # The local address uses column bits first, then turns
                # across banks. Store full-row runs in compressed form.
                dq = candidate["ns_per_burst"]["DQ burst"]
                cadence = max(dq, timing["tCCD_L" if is_read else "tCCD_write_L"])
                recovery = (timing["tRCD_read"] + timing["tRTP"] if is_read else
                            timing["tRCD_write"] + _write_to_precharge_ns(record, dq))
                for row, multiplicity, columns in (
                    (first, 1, addressed_units(part.start, min(end, (first + 1) * page) - part.start, burst)),
                    (first + 1, max(0, stop - first - 2), page // burst),
                    (stop - 1, int(stop > first + 1), addressed_units((stop - 1) * page, end - (stop - 1) * page, burst)),
                ):
                    service = max(timing["tRC"],
                                  timing["tRP"] + max(timing["tRAS"], recovery + (columns - 1) * cadence))
                    full, extra = divmod(multiplicity, banks)
                    if full:
                        for bank in range(banks):
                            visits = full + ((bank - row) % banks < extra)
                            row_counts[bank] += visits
                            row_ns[bank] += visits * service
                    else:
                        for offset in range(extra):
                            bank = (row + offset) % banks
                            row_counts[bank] += 1
                            row_ns[bank] += service
        pages = sum(row_counts)
        bank_counts[i] = row_counts
        reads += read
        writes += write
        activations += pages
        precharges += explicit_precharges
        channels[i // siblings][0] += (read + write) / burst
        channels[i // siblings][1] += pages
        channels[i // siblings][2] += explicit_precharges
        duration = sum(part.bytes for part in parts) / candidate["effective_bytes_per_s"]
        services.append((duration, candidate["binding"]))
        services.append(((read + write) / pc.bandwidth_bytes_per_s, "addressed DQ bursts"))
        services.append((max(row_ns) / (1 - candidate["ns_per_burst"]["refresh_blocked_fraction"])
                         / NANOSECONDS_PER_SECOND, "addressed bank row cycle"))
        if spacing := record["timings_ns"].get("tPPD"):
            refresh_loss = candidate["ns_per_burst"]["refresh_command_fraction"]
            services.append((max(0, explicit_precharges - 1) * spacing / (1 - refresh_loss) / NANOSECONDS_PER_SECOND,
                             "addressed precharge spacing"))
        info = candidate
    ns = record["timings_ns"]
    shared = org["shared_row_and_column_bus"]
    clock = record["clock_ns"]
    refresh_loss = info["ns_per_burst"]["refresh_command_fraction"]
    activation_spacing = max(ns["tRRD_L"], ns["tFAW"] / record["activates_per_tFAW"])
    for columns, pages, explicit_precharges in channels.values():
        row_commands = pages + explicit_precharges
        row_service = max(row_commands * clock, pages * activation_spacing) / (1 - refresh_loss)
        if shared:
            channel_service = max((columns + row_commands) * clock / (1 - refresh_loss), row_service)
        else:
            channel_service = max(columns * clock, row_service)
        services.append((channel_service / NANOSECONDS_PER_SECOND, "shared channel commands"))
    seconds, binding = max(services, key=lambda item: item[0])
    payload = sum(part.bytes for part in extents)
    wire = reads + writes
    rated = level.bandwidth_bytes_per_s
    nominal_s = wire / rated
    per_burst = seconds * NANOSECONDS_PER_SECOND / (wire / burst)
    return {**info, "rated_bytes_per_s": rated, "effective_bytes_per_s": payload / seconds,
            "wire_effective_bytes_per_s": wire / seconds, "binding": binding,
            "wire_read_bytes": reads, "wire_write_bytes": writes, "active_pseudochannels": len(by_pc),
            "installed_pseudochannels": count, "pattern": "addressed", "organization": org,
            "ns_per_burst": {**info["ns_per_burst"], "total": per_burst,
                             "row_hit_fraction": 1 - activations / (wire / burst)},
            "addressed_activations": activations,
            "addressed_precharges": precharges,
            "addressed_row_visits_by_bank": bank_counts,
            "loss_ns_per_burst": {binding: per_burst * (1 - nominal_s / seconds)}}


def summarize_dram_service(hw: Any, kernels, scheduled_terms) -> dict:
    """Aggregate independently priced pattern bounds at the final kernel clocks."""
    from collections import defaultdict

    controller = _catalog()["controller"]
    refresh_step = controller["refresh_sensitivity_fraction"]
    mix_step = controller["read_mix_step"]
    summary = {}
    for level in hw.memory:
        if not level.dram_timing:
            continue
        reads = useful_reads = writes = charged = ideal = float()
        patterns: dict = {}
        loss: dict[str, float] = defaultdict(float)
        bindings: dict[str, float] = defaultdict(float)
        sensitivity: dict[str, float] = defaultdict(float)
        infeasible: dict[str, str] = {}
        addressed_commands = defaultdict(int)
        addressed_banks = {}
        for kernel, terms in zip(kernels, scheduled_terms):
            traffic = kernel.access.get(level.name)
            charged_time = terms.get(f"memory:{level.name}", float())
            if not traffic or not charged_time:
                continue
            groups = access_groups(level, traffic.values())
            evaluated = [
                (pattern, rd, wr, row, allocations, useful, copies, group_bandwidth(
                    level, pattern, row, allocations, read_fraction=rd / (rd + wr)))
                for pattern, rd, wr, row, allocations, useful, copies in groups
            ]
            def rate_key(pattern):
                return "wire_effective_bytes_per_s" if pattern == "random" else "effective_bytes_per_s"

            base_time = sum(copies * (rd + wr) / info[rate_key(pattern)]
                            for pattern, rd, wr, _, _, _, copies, info in evaluated)
            if not base_time:
                continue
            port_name = None
            command_time = charged_time
            if hw.capabilities.checks_metric_coverage:
                from vlsr.mappers.base import level_bandwidth, port_service

                port_time, name = port_service(hw, level, traffic.values())
                uncapped, _ = dram_traffic_service(level, traffic.values(),
                                                    effective_rated_bytes_per_s=level_bandwidth(hw, level))
                if port_time > uncapped:
                    port_name = name
                    command_time = charged_time * uncapped / port_time
                    loss[port_name] += charged_time - command_time
            scale = charged_time / base_time
            command_scale = command_time / base_time
            for pattern, rd, wr, row, allocations, useful, copies, info in evaluated:
                size = rd + wr
                group_time = scale * copies * size / info[rate_key(pattern)]
                reads += copies * rd
                useful_reads += copies * useful
                writes += copies * wr
                charged += group_time
                payload = useful + wr
                ideal += command_scale * copies * payload / info["rated_bytes_per_s"]
                bindings[port_name or info["binding"]] += group_time
                ns_total = info["ns_per_burst"]["total"]
                for name, ns in info["loss_ns_per_burst"].items():
                    loss[name] += (group_time if not port_name else group_time * command_time / charged_time) * ns / ns_total
                padding = info["wire_read_bytes"] + info["wire_write_bytes"] - payload
                if padding > 0:
                    loss["burst padding"] += command_scale * copies * padding / info["rated_bytes_per_s"]
                label = ("random" if pattern == "random" else
                         "mixed_stream" if rd and wr else "stream_read" if rd else "stream_write")
                entry = patterns.setdefault(label, defaultdict(float))
                entry["read_bytes"] += copies * rd
                entry["useful_read_bytes"] += copies * useful
                entry["write_bytes"] += copies * wr
                entry["charged_service_s"] += group_time
                entry["wire_read_bytes"] += copies * info["wire_read_bytes"]
                entry["wire_write_bytes"] += copies * info["wire_write_bytes"]
                entry["wire_bytes"] += copies * (info["wire_read_bytes"] + info["wire_write_bytes"])
                if pattern == "addressed":
                    burst_bytes = level.dram_timing["organization"]["burst_bytes"]
                    addressed_commands["read"] += int(info["wire_read_bytes"] / burst_bytes)
                    addressed_commands["write"] += int(info["wire_write_bytes"] / burst_bytes)
                    addressed_commands["activate"] += info["addressed_activations"]
                    addressed_commands["precharge"] += info["addressed_precharges"]
                    if "jesd238a_commands" in level.dram_timing:
                        addressed_commands["read_auto_precharge"] += (
                            info["addressed_activations"] - info["addressed_precharges"])
                    for pc, visits in info["addressed_row_visits_by_bank"].items():
                        key = str(pc)
                        prior = addressed_banks.setdefault(key, [0] * len(visits))
                        addressed_banks[key] = [a + b for a, b in zip(prior, visits)]
                for name, refresh, mix in (
                    ("shorter_tRFC_service_s", 1 - refresh_step, rd / size),
                    ("longer_tRFC_service_s", 1 + refresh_step, rd / size),
                    ("lower_read_share_service_s", 1, max(0, rd / size - mix_step)),
                    ("higher_read_share_service_s", 1, min(1, rd / size + mix_step)),
                ):
                    if name in infeasible:
                        continue
                    if pattern == "addressed" and mix != rd / size:
                        infeasible[name] = "addressed placement fixes the directional extents"
                        continue
                    perturbed = allocations
                    if pattern == "stream" and mix != rd / size:
                        if mix < rd / size:
                            fraction = (rd - size * mix) / rd
                            perturbed = tuple(DirectionBytes(part.read_bytes * (1 - fraction),
                                                             part.write_bytes + part.read_bytes * fraction)
                                              for part in allocations)
                        else:
                            fraction = (size * mix - rd) / wr
                            perturbed = tuple(DirectionBytes(part.read_bytes + part.write_bytes * fraction,
                                                             part.write_bytes * (1 - fraction))
                                              for part in allocations)
                    try:
                        changed = group_bandwidth(level, pattern, row, perturbed,
                                                  read_fraction=mix if pattern == "stream" else rd / size,
                                                  refresh_scale=refresh)
                    except DRAMTimingError as exc:
                        infeasible[name] = str(exc)
                        continue
                    changed_time = command_scale * copies * size / changed[rate_key(pattern)]
                    sensitivity[name] += max(group_time, changed_time) if port_name else changed_time
        meta = level.dram_timing
        rated = level.bandwidth_bytes_per_s
        for item in patterns.values():
            item["effective_bytes_per_s"] = (item["useful_read_bytes"] + item["write_bytes"]) / item["charged_service_s"]
            item["wire_effective_bytes_per_s"] = item["wire_bytes"] / item["charged_service_s"]
        wire_bytes = sum(item["wire_bytes"] for item in patterns.values())
        wire_reads = sum(item["wire_read_bytes"] for item in patterns.values())
        rate = (useful_reads + writes) / charged if charged else None
        summary[level.name] = {
            "read_bytes": reads, "useful_read_bytes": useful_reads, "write_bytes": writes,
            "wire_bytes": wire_bytes, "wire_read_bytes": wire_reads, "wire_write_bytes": wire_bytes - wire_reads,
            "wire_effective_bytes_per_s": wire_bytes / charged if charged else None,
            "charged_service_s": charged,
            "rated_service_s": ideal, "rated_bytes_per_s": rated, "effective_bytes_per_s": rate,
            "rated_per_instance_bytes_per_s": rated / meta["instances"],
            "effective_per_instance_bytes_per_s": rate / meta["instances"] if rate is not None else None,
            "binding": max(bindings, key=bindings.get) if bindings else "unused",
            "binding_seconds": dict(bindings), "loss_seconds": dict(loss),
            "patterns": {name: dict(item) for name, item in patterns.items()},
            **({"addressed_commands": {"scope": "Cold-row service bound by physical address",
                                       "counts": dict(addressed_commands),
                                       "row_visits_by_bank": addressed_banks}} if addressed_commands else {}),
            "timings_ns": meta["timings_ns"], "organization": meta["organization"], "instances": meta["instances"],
            "source": meta["source"], "assumptions": meta["assumptions"], "refresh_mode": meta["refresh_mode"],
            **({"jesd238a_commands": meta["jesd238a_commands"]} if "jesd238a_commands" in meta else {}),
            "sensitivity": {"tRFC_relative_step": refresh_step, "stream_read_share_step": mix_step,
                            **sensitivity, **{name: None for name in infeasible},
                            "infeasibility_reasons": infeasible},
        }
    return summary

"""Timing envelopes for validation against hardware with published service ceilings."""

from copy import deepcopy
from dataclasses import asdict, replace
from math import isclose, isfinite

from noblewoods.evaluate import BITS_PER_BYTE, HZ_PER_GHZ
from noblewoods.dram_timing import derive_dram_timing, dram_bandwidth
from noblewoods.fabric import _keys
from noblewoods.mappers.base import MATRIX_KINDS, level_bandwidth, level_capacity
from noblewoods.spec import HardwareSpec, hardware_from_dict


FORMAT = "noblewoods.timing/1"
SCOPE = "nominal timing at stated service ceilings"


def _finite_positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def compile_timing_hardware(data):
    """Load the standard evaluator spec and describe the limits of the available evidence."""
    _keys(data, ["format", "name", "tech", "compute", "memory", "package", "system", "meta"],
          ["fusion", "links"])
    _keys(data["meta"], ["timing"], ["residency"])
    timing = data["meta"]["timing"]
    _keys(timing, ["sources", "limitations", "memory_paths"], ["board_power_rating_w"])
    sources, limitations, paths = (timing[k] for k in ("sources", "limitations", "memory_paths"))
    if not isinstance(sources, dict) or not sources or any(
            not isinstance(url, str) or not url.startswith(("https://", "http://")) for url in sources.values()):
        raise ValueError("timing hardware sources must map document names to URLs")
    if not isinstance(limitations, list) or not limitations or any(
            not isinstance(item, str) or not item.strip() for item in limitations):
        raise ValueError("timing hardware limitations must list unpriced path and workload terms")
    power = timing.get("board_power_rating_w")
    if power is not None and not _finite_positive(power):
        raise ValueError("timing hardware board_power_rating_w must be a positive finite number")

    raw = deepcopy(data)
    raw.pop("format")
    hw = hardware_from_dict(raw)
    if not isinstance(paths, dict) or set(paths) != {tier.name for tier in hw.memory}:
        raise ValueError("timing hardware memory_paths must describe each declared memory tier")
    allowed = hw.meta.get("residency", {}).get("allowed_classes", {})
    matrix = [unit for unit in hw.compute if unit.kind in MATRIX_KINDS]
    intake = matrix[0].operand_ingress_bytes_per_s if len(matrix) == 1 else None
    topology = {}
    priced_memory = []
    for tier in hw.memory:
        path = paths[tier.name]
        _keys(path, ["attachment"], ["data_io_bits", "lane_rate_gbps", "device_io_bits", "dram_timing_overrides",
                                    "initial_row_state"])
        if not isinstance(path["attachment"], str) or not path["attachment"].strip():
            raise ValueError(f"timing hardware tier {tier.name!r} needs a named physical attachment")
        rate = level_bandwidth(hw, tier)
        if not _finite_positive(rate):
            raise ValueError(f"timing hardware tier {tier.name!r} needs positive peak bandwidth")
        device = None
        if {"data_io_bits", "lane_rate_gbps"} & path.keys():
            bits, lane_rate = path.get("data_io_bits"), path.get("lane_rate_gbps")
            if type(bits) is not int or bits < 1 or not _finite_positive(lane_rate):
                raise ValueError(f"timing hardware tier {tier.name!r} needs positive data_io_bits and lane_rate_gbps")
            if not isclose(rate, bits * lane_rate * HZ_PER_GHZ / BITS_PER_BYTE):
                raise ValueError(f"timing hardware tier {tier.name!r} peak bandwidth disagrees with width and lane rate")
            device_bits = path.get("device_io_bits")
            if type(device_bits) is not int or device_bits < 1 or bits % device_bits:
                raise ValueError(f"timing hardware tier {tier.name!r} needs a device_io_bits value dividing data_io_bits")
            instances = bits // device_bits
            timing_record = derive_dram_timing(
                tier.technology, rate, instances=instances, io_bits=device_bits,
                instance_capacity_bytes=level_capacity(hw, tier) / instances,
                overrides=path.get("dram_timing_overrides"),
            )
            tier = replace(tier, dram_timing=timing_record, initial_row_state=path.get("initial_row_state"))
            device = dram_bandwidth(tier)
        elif tier.technology != "sram":
            raise ValueError(f"timing hardware tier {tier.name!r} needs DRAM data pins and lane rate")
        elif "initial_row_state" in path:
            raise ValueError(f"timing hardware tier {tier.name!r}: initial_row_state requires DRAM timings")
        elif not _finite_positive(tier.stream_efficiency) or tier.stream_efficiency > 1:
            raise ValueError(f"timing hardware tier {tier.name!r} needs an SRAM stream efficiency in (0, 1]")
        priced_memory.append(tier)
        holds_weights = tier.name not in allowed or "weight" in allowed[tier.name]
        topology[tier.name] = {
            **path, "technology": tier.technology, "source": tier.source,
            "capacity_bytes": level_capacity(hw, tier),
            "bandwidth": {
                "device_peak_bytes_per_s": rate,
                "device_stream_bytes_per_s": (device["effective_bytes_per_s"] if device
                                              else rate * tier.stream_efficiency),
                "attachment_bytes_per_s": rate if "data_io_bits" in path else None,
                "weight_port_bytes_per_s": intake if holds_weights else None,
                "effective_weight_bytes_per_s": None,
                "binding": "end-to-end limit unknown" if holds_weights else "tier does not hold weights",
            },
        }
        if "data_io_bits" in path:
            topology[tier.name]["instances"] = instances
            topology[tier.name]["dram_timing"] = device
            topology[tier.name]["phy"] = {
                "lanes": path["data_io_bits"], "lane_rate_gbps": path["lane_rate_gbps"], "scope": "device interface",
            }
    hw = replace(hw, memory=priced_memory).validate()
    hw.meta["fabric"] = {
        "memory": topology, "logic": {"node": hw.tech}, "packages": hw.system.chips,
        "classification": "timing_validation",
        "sources": sources, "limitations": limitations, "board_power_rating_w": power,
    }
    return hw


def explain_timing_hardware(hw: HardwareSpec):
    return {"fabric": hw.meta["fabric"], "memory": [asdict(level) for level in hw.memory],
            "links": {name: asdict(link) for name, link in hw.links.items()}}


def timing_results(result):
    """Withhold energy and power estimates for timing runs with unpriced rails."""
    for key in ("tokens_per_j", "j_per_token", "power_w", "system_power_w", "power_on_die_w",
                "power_density_w_mm2", "chip_energy_j", "system_energy_j", "energy_by_component"):
        if key in result:
            result[key] = None
    for row in result.get("ops", []):
        row["energy_j"] = None
        row["energy_by_component"] = None
    for row in result.get("levels", []):
        row["energy_j"] = None
    result["metrics_scope"] = SCOPE
    return result

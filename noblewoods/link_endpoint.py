"""Read bounded circuit characterization for a short parallel endpoint."""

from functools import lru_cache
import json
from math import ceil

from noblewoods._resources import resource_path
from noblewoods.default_assumptions import use_default
from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml


LIGHT_MM_PER_NS = 299.792458


@lru_cache
def phy_profiles():
    return load_yaml(HW_DIR.parent / "fabric" / "link_phy.yaml")


def hbm_geometry(sku):
    return phy_profiles()["hbm"][sku["phy_geometry"]] if "phy_geometry" in sku else None


def hbm_placement_minimum_mm(geometry):
    if "columns" not in geometry:
        return geometry["stack_min_width_mm"], geometry["stack_min_length_mm"]
    width = (geometry["columns"] - 1) * geometry["horizontal_pitch_um"] / 2 + geometry["bump_diameter_um"]
    length = (geometry["rows"] - 1) * geometry["vertical_pitch_um"] / 2 + geometry["bump_diameter_um"]
    return width / 1000, length / 1000


def hbm_phy_area(geometry, channels, dq_per_channel, cell_area_um2_per_lane):
    includes_non_dq = "microbumps_per_channel" in geometry
    signals = (channels * geometry["microbumps_per_channel"] + geometry["global_microbumps"]
               if includes_non_dq else channels * dq_per_channel)
    bump_area = signals * geometry["horizontal_pitch_um"] * geometry["vertical_pitch_um"] / 2 / 1e6
    cell_area = signals * cell_area_um2_per_lane / 1e6
    scope = ("Channel and global signal sites at staggered grid density plus one sized cell per site. "
             "The stack reserves its complete bump field." if includes_non_dq else
             "DQ-only lower bound from the staggered pitch and one sized cell per DQ site. "
             "Command, global and power/return sites require the full host bump allocation.")
    return {"signal_microbumps_per_stack": signals, "signal_bump_area_mm2_per_stack": bump_area,
            "cell_area_mm2_per_stack": cell_area, "interface_area_mm2_per_stack": bump_area + cell_area,
            "source": geometry["source"], "includes_non_dq_signals": includes_non_dq, "area_scope": scope}


def _parallel_profile(medium):
    mode = medium.get("parallel_signaling")
    if mode is None:
        return None
    if mode != "advanced_x64":
        raise ValueError(f"{medium['catalog_key']}.parallel_signaling: unknown mode {mode!r}")
    return phy_profiles()["parallel"]


def parallel_signals(medium, payload_lanes):
    """Count the signal sites for one direction, keeping payload lanes distinct."""
    profile = _parallel_profile(medium)
    if profile is None:
        return {"payload_lanes": payload_lanes, "signal_lanes": payload_lanes}
    organization = profile["organization"]
    modules = ceil(payload_lanes / organization["payload_lanes"])
    lanes = {key: modules * count for key, count in organization.items()
             if key.endswith("_lanes") and key != "payload_lanes"}
    return {"modules": modules, "payload_lanes": payload_lanes, **lanes,
            "signal_lanes": payload_lanes + sum(lanes.values()), "source": organization["source"]}


def parallel_payload_capacity(medium, signal_budget):
    profile = _parallel_profile(medium)
    if profile is None:
        return signal_budget
    lanes = profile["organization"]["payload_lanes"]
    signal_lanes = parallel_signals(medium, lanes)["signal_lanes"]
    modules, remaining = divmod(signal_budget, signal_lanes)
    return modules * lanes + max(0, remaining - (signal_lanes - lanes))


def serial_channel(medium):
    mode = medium.get("serial_channel")
    if mode is None:
        return None
    channel = phy_profiles()["serial"].get(mode)
    if channel is None:
        raise ValueError(f"{medium['catalog_key']}.serial_channel: unknown mode {mode!r}")
    return channel


def serial_circuits(medium, lane_rate, nodes):
    channel = serial_channel(medium)
    if channel is None:
        return None
    payload_symbol_rate = lane_rate / channel["bits_per_symbol"]
    symbol_rate = max(payload_symbol_rate, channel["min_symbol_rate_gbaud"])
    if symbol_rate > channel["max_symbol_rate_gbaud"]:
        raise ValueError(f"{medium['catalog_key']}: payload exceeds the channel's maximum uncoded line rate")
    return {"status": "conditional", "reference_channel": medium["serial_channel"],
            "reference_requirements": channel, "payload_lane_gbps": lane_rate,
            "minimum_symbol_rate_from_payload_gbaud": payload_symbol_rate,
            "candidate_minimum_line_gbaud": symbol_rate,
            "max_overhead_fraction_at_max_line_rate": 1 - payload_symbol_rate / channel["max_symbol_rate_gbaud"],
            "process_nodes": list(nodes), "lane_rate_status": "unverified at the declared process nodes",
            "channel_status": "unverified insertion loss, channel operating margin and BER",
            "scope": "Reference limits for the electrical channel. The modeled rate is payload. "
                     "Line rate and error-control overhead require a selected implementation."}


@lru_cache
def routed_lane(technology, kind, length_mm, lane_rate, bump_pitch_um, mux_ratio, activity, *, microbump=None):
    """Size a lane at the physical route and its declared payload clock."""
    from silicon.links import characterize_link_detailed

    geometry = ({"medium": "interposer", "pitch_um": bump_pitch_um, "mux_ratio": mux_ratio}
                if kind == "serdes" else {"bump_pitch_um": bump_pitch_um})
    if microbump is not None:
        from dataclasses import replace

        from silicon.tech import load_tech

        technology = replace(load_tech(technology), microbump=microbump)
        geometry["source"] = f"Conditional microbump budget. {microbump.source}"
    return characterize_link_detailed("fabric_lane", technology, kind, length_mm=length_mm,
                                      clock_ghz=lane_rate / mux_ratio, activity=activity, **geometry)


def parallel_circuits(medium, payload_lanes, activity, *, ports):
    """Price additional circuits once for every occupied payload transfer slot."""
    lanes = parallel_signals(medium, payload_lanes // ports)
    if "modules" not in lanes:
        return None
    profile = phy_profiles()["parallel"]
    published = profile["organization"]
    budget = profile["circuit_budget"]

    def default(field, unit):
        return use_default(f"fabric.link_phy.parallel.{field}", budget[field], unit, budget["source"],
                           relative_sensitivity=True, conditional=True)

    per_payload = 1 / lanes["payload_lanes"]
    clocks = lanes["forwarded_clock_lanes"] * per_payload
    valid = lanes["valid_lanes"] * per_payload
    protection_ff = default("protection_load_ff_per_signal", "fF")
    vdd = characterization()["supply_v"]
    # The data stream has equally many upward and downward transitions. The
    # forwarded clock has one transition per UI, at half the data symbol clock.
    upward_per_bit = (activity * (1 + valid) + clocks) / 2
    energy = {"forwarded_clock": clocks * default("clock_pj_per_lane_ui", "pJ/UI"),
              "data_valid": valid * default("valid_pj_per_lane_ui", "pJ/UI"),
              "repair_mux": default("repair_pj_per_payload_bit", "pJ/payload bit"),
              "receiver_deskew": default("deskew_pj_per_payload_bit", "pJ/payload bit"),
              "esd_protection_load": protection_ff * vdd**2 * upward_per_bit / 1000}
    return {"status": "conditional", "per_port_per_direction": lanes, "ports": ports,
            "energy_increment_pj_per_payload_bit": energy,
            "latency_increment_ns": {"receiver_deskew": default("deskew_latency_ns", "ns")},
            "esd_target_cdm_v": published["esd_target_cdm_v"],
            "receiver_termination_pj_per_payload_bit": float(),
            "termination": "unterminated per UCIe 1.1 section 5.4.2 for advanced packaging",
            "scope": "Custom parallel link using the advanced x64 signal allocation. Repair substitutes a driver. "
                     "Repair spares, Track and sideband occupy sites, with training and standby outside payload energy."}


def propagation_velocity(medium):
    """Vacuum light speed divided by the medium's effective index."""
    transport = medium["propagation"]
    index = use_default(f"{medium['catalog_key']}.propagation.effective_index", transport["effective_index"],
                        "dimensionless", transport["source"], relative_sensitivity=True, bounds=(1, float("inf")))
    return LIGHT_MM_PER_NS / index


@lru_cache
def characterization():
    path = resource_path("data", "openroad", "parallel_lane_characterization.json")
    return json.loads(path.read_text(encoding="utf-8"))


def lumped_endpoint(medium, lane_rate):
    table = characterization()
    period = table["period_ns"]
    if lane_rate > 1 / period:
        raise ValueError(f"{medium['catalog_key']} exceeds the characterized clock")
    budget = medium["lumped_endpoint"]
    tests = table["records"]
    load = use_default(f"{medium['catalog_key']}.lumped_endpoint.load_ff", budget["load_ff"], "fF", budget["source"],
                       sensitivity=(tests[0]["load_ff"], tests[-1]["load_ff"]), conditional=True)
    point = next((point for point in tests if point["load_ff"] == load), None)
    if point is None:
        raise ValueError(f"{medium['catalog_key']}.lumped_endpoint.load_ff must select a characterized point")
    return {
        "latency_ns": period / 2 + point["strobe_to_capture_ns"],
        "energy_pj_per_bit": point["tx_pj_per_transfer"] + point["rx_pj_per_transfer"],
        "transfer_clock_ghz": 1 / period,
        "timing_unknown": ("phy_endpoint", "phy_clock_handoff"),
        "scope": budget["source"],
    }

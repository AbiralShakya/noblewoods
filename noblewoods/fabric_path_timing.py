"""Technology-backed pipeline and endpoint choices for physical fabric paths."""

from functools import lru_cache

from noblewoods.presets import HW_DIR
from noblewoods.presets import tile_derivations as td
from noblewoods.spec import load_yaml


@lru_cache
def timing_profiles():
    return load_yaml(HW_DIR.parent / "fabric" / "path_timing.yaml")


def router_pipeline(corner, clock_ghz):
    record = timing_profiles()["router"]
    return {"clock_ghz": clock_ghz, "cycles": record["cycles"][corner], "source": record["source"]}


def controller_pipeline(corner, attachment, command_clock_ghz, *, host_clock_ghz, device_links, dram):
    """Place the controller at the device attachment on the owning die."""
    if not dram:
        pipeline = {"clock_ghz": td.SRAM_CLOCK_GHZ, "request_cycles": 0, "response_cycles": 0,
                    "request_bytes": td.SRAM_WORD_BITS // 8, "memory_side_links": device_links,
                    "source": "The addressed, single-port OpenRAM SRAM performs command and capture at its macro interface."}
    else:
        record = timing_profiles()["controller"]
        divider = timing_profiles()["phy"].get(attachment, {}).get("controller_clock_divider", 1)
        pipeline = {"clock_ghz": command_clock_ghz / divider, "request_cycles": record["request_cycles"][corner],
                    "response_cycles": record["response_cycles"], "request_bytes": record["command_flit_bits"] // 8,
                    "memory_side_links": device_links, "source": record["source"]}
    crossing = timing_profiles()["clock_crossing"]
    pipeline["clock_crossing"] = {"host_clock_ghz": host_clock_ghz,
                                  "receiving_cycles": crossing["receiving_cycles"][corner],
                                  "source": crossing["source"]}
    return pipeline


def apply_phy_timing(link, attachment, medium, length_mm, *, corner, command_clock_ghz=None, lane_gbps=None):
    """Use the endpoint evidence at its stated boundary plus physical trace propagation."""
    record = timing_profiles()["phy"].get(attachment)
    propagation = length_mm / medium["propagation_mm_per_ns"]
    if record is None and "derive" in medium:
        link["transfer_clock_ghz"] = medium["derive"]["clock_ghz"]
        link["timing_unknown"] = ("phy_clock_handoff",)
        return
    if record is None or (command_clock_ghz is None and (
            "command_cycles" in record or attachment == "hybrid_sedram")):
        link["latency_ns"] = propagation
        link["timing_unknown"] = ("phy_endpoint",)
        link["assumptions"]["latency_ns"] = "Wire propagation. The selected endpoint timing is unavailable."
        return
    if "command_cycles" in record:
        # LPDDR's CA and DQ directions run from CK. HBM's implementation
        # crosses the selected extended-DFI ratio for its registered interface.
        clock = command_clock_ghz
        if attachment == "hbm_interposer":
            clock /= record["controller_clock_divider"]
        link.update(
            request_latency_ns=propagation + record["command_cycles"] / clock,
            latency_ns=propagation + record["read_cycles"] / clock,
            write_latency_ns=propagation + record["write_cycles"] / clock,
        )
    elif attachment == "hybrid_sedram":
        from silicon.links import characterize_link

        bounded = characterize_link("bonded_memory", td.SILICON_TECH, "hybrid_bond_3d",
                                    pitch_um=medium["pitch_um"], clock_ghz=command_clock_ghz,
                                    lanes=link["lanes"], include_boundary_ff=True)
        link["latency_ns"] = propagation + bounded.latency_ns
        link["request_latency_ns"] = propagation + max(bounded.latency_ns, 1 / command_clock_ghz)
    elif attachment == "scaleup_board":
        profile = next((p for p in record["profiles"] if lane_gbps <= p["maximum_payload_gbps"]), None)
        if profile is None:
            link["latency_ns"] = propagation
            link["timing_unknown"] = ("phy_and_protocol_endpoint",)
            link["assumptions"]["latency_ns"] = "Wire propagation. No profile matches the declared lane rate."
            return
        link["latency_ns"] = propagation + profile["endpoint_ns"][corner]
    else:
        link["latency_ns"] = propagation + record["endpoint_ns"]
    link["timing_unknown"] = tuple(record.get("unknown", ()))
    link["assumptions"]["latency_ns"] = record["source"]

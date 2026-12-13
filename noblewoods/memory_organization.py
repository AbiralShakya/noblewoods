"""Derive a memory instance's installed capacity and raw DQ rate."""

from noblewoods.spec import parse_bytes


def population_fields(record, *, bits_per_byte, hz_per_ghz):
    """Resolve population and interface width from the selected organization."""
    density = parse_bytes(f"{record['component_density_gib']}Gib")
    io_bits = record["channels_per_instance"] * record["dq_bits_per_channel"]
    return {
        "capacity": density * record["components_per_instance"],
        "io_bits": io_bits,
        "bandwidth": io_bits * record["pin_rate_gbps"] * hz_per_ghz / bits_per_byte,
    }

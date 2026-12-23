"""Calibrated memory building blocks for the physical design compiler."""

from __future__ import annotations

import math
from typing import Any, Dict

OPENRAM_TECH = "freepdk45"          # the OpenRAM table (data/openram/freepdk45.json)
SILICON_TECH = "45nm"               # the presets' silicon tech card (wires, links)
SRAM_BYTES = 16 * 2**20             # 16 MiB
SRAM_MACRO_KB = 4                   # 512 x 64-bit words, one bank: the best characterized shape
SRAM_WORD_BITS = 64
SRAM_PORT_BITS = 65536              # 1024 macros accessed per cycle
SRAM_CLOCK_GHZ = 0.5                # below the 4 KB macro's characterized maximum (0.514 GHz)
SRAM_CHARGE = "read"                # MemoryLevel.energy_pj_per_bit: the read energy, charged for writes too
DATA_ACTIVITY = 0.5                 # random data on the distribution wires
HBM_CHANNEL_INTERLEAVE_BYTES = 256  # design: the controller interleaves channels every 256 B
# Use structural idle leakage with a declared SRAM junction temperature.
# Temperature scaling comes from the OpenRAM characterization table.
SRAM_LEAKAGE = "table"
SRAM_JUNCTION_C = 50.0


def sram(distribution: bool, *, capacity_bytes: int = SRAM_BYTES,
         port_bits_per_cycle: int = SRAM_PORT_BITS, distribution_regions: int = 1,
         macro_area_scale: float = 1.0, process=None, characterized_macro=None,
         charge_distribution: bool = True) -> Dict[str, Any]:
    """Tile characterized OpenRAM macros into an SRAM pool, with a local H-tree in each region.

    Regions divide capacity and active ports evenly. The default is the original 16 MiB level
    with a single distribution region. A layout density sensitivity can rescale macro area and therefore wire
    length. It keeps the OpenRAM macro's energy, timing, and leakage at the characterized node.
    """
    from vlsr.backends import openram

    if type(distribution_regions) is not int or distribution_regions < 1:
        raise ValueError("distribution_regions must be a positive integer")
    if not math.isfinite(macro_area_scale) or macro_area_scale <= 0:
        raise ValueError("macro_area_scale must be finite and positive")
    dist = {"distribution_pj_per_bit": float(), "distribution_latency_ns": float(), "distribution_area_mm2": float()}
    tech, silicon = OPENRAM_TECH, SILICON_TECH
    from vlsr.techpack import active as active_techpack

    carried_sram = active_techpack().sram_technology
    if process is not None and carried_sram:
        # The process pack carries SRAM macros and their distribution wires from another characterized process.
        tech, silicon = carried_sram["openram"], carried_sram["wiring"]
    elif process is not None:
        tech = process.require("openram_technology", "hardware.tiers.node")
        silicon = process.require("wiring_technology", "hardware.tiers.node")
        if tech != OPENRAM_TECH:
            raise ValueError(f"hardware.tiers.node: {process.name} has no qualified SRAM bank configuration")
    clock = min(SRAM_CLOCK_GHZ, characterized_macro["max_freq_ghz"]) if characterized_macro else SRAM_CLOCK_GHZ
    args = (tech, capacity_bytes, SRAM_MACRO_KB, SRAM_WORD_BITS, port_bits_per_cycle, clock)
    opts = dict(charge=SRAM_CHARGE, leakage=SRAM_LEAKAGE, temp_c=SRAM_JUNCTION_C,
                characterized_macro=characterized_macro)
    bare = openram.sram_level_breakdown(*args, **opts, **dist)
    n_macros, active = bare["n_macros"], bare["active_macros_per_cycle"]
    if n_macros % distribution_regions or active % distribution_regions or active <= 0:
        raise ValueError("every SRAM distribution region must have the same whole number of macros and active ports")
    macro_area = bare["fields"]["area_mm2"] * macro_area_scale
    tree = None
    if distribution:
        tree = openram.htree_distribution(macro_area / distribution_regions, SRAM_WORD_BITS,
                                          capacity_bytes / distribution_regions,
                                          silicon_tech=silicon, clock_ghz=clock,
                                          activity=DATA_ACTIVITY,
                                          vdd=float(openram.load_table(tech)["conditions"]["vdd"]))
        dist = {k: tree[k] for k in dist}
    charged_dist = dist if charge_distribution else {**dist, "distribution_pj_per_bit": 0.0}
    fields = openram.sram_level_breakdown(*args, **opts, **charged_dist)["fields"] if tree else dict(bare["fields"])
    fields["area_mm2"] = macro_area + dist["distribution_area_mm2"] * distribution_regions
    if tree and distribution_regions > 1:
        fields["source"] += (f". Distribution: {distribution_regions} local H-trees, each serving "
                             f"{n_macros // distribution_regions} macros and {active // distribution_regions} "
                             f"active ports across {tree['length_mm']:.4g} mm of wire.")
    if macro_area_scale != 1.0:
        fields["assumptions"]["area_mm2"] = (
            f"Density sensitivity: macro layout area scaled by {macro_area_scale:g}; "
            "local H-tree wire lengths follow the resulting area. Macro energy, timing and leakage retain "
            "their FreePDK45 characterization. Use layout and electrical characterization for the target process.")
    return {"fields": fields, "htree": tree, "n_macros": n_macros,
            "active": active, "macro_bits": SRAM_MACRO_KB * 8192, "macro_pj_per_bit": bare["macro_pj_per_bit"],
            "macro_min_period_ns": bare["macro"]["min_period_ns"], "macro_source": bare["macro"]["source"],
            "clock_ghz": clock, "max_freq_ghz": bare["macro"]["max_freq_ghz"]}

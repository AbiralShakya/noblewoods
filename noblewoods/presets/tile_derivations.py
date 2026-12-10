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
HBM_ROW_BYTES = 2048                # gather row: one embedding row of a 1024-wide bf16 model
HBM_CHANNEL_INTERLEAVE_BYTES = 256  # design: the controller interleaves channels every 256 B
DRAM3D_BYTES = 8 * 2**30            # the 3D tile's bonded DRAM (design)
# Use structural idle leakage with a declared SRAM junction temperature.
# Temperature scaling comes from the OpenRAM characterization table.
SRAM_LEAKAGE = "table"
SRAM_JUNCTION_C = 50.0
HBM_VARIANT = "measured"
DRAM3D_PAPER = "bai_iedm2020"


def sram(distribution: bool, *, capacity_bytes: int = SRAM_BYTES,
         port_bits_per_cycle: int = SRAM_PORT_BITS, distribution_regions: int = 1,
         macro_area_scale: float = 1.0) -> Dict[str, Any]:
    """Tile characterized OpenRAM macros into an SRAM pool, with a local H-tree in each region.

    Regions divide capacity and active ports evenly. The default is the original 16 MiB level
    with a single distribution region. A layout density sensitivity can rescale macro area and therefore wire
    length. It keeps the OpenRAM macro's energy, timing, and leakage at the characterized node.
    """
    from noblewoods.backends import openram

    if type(distribution_regions) is not int or distribution_regions < 1:
        raise ValueError("distribution_regions must be a positive integer")
    if not math.isfinite(macro_area_scale) or macro_area_scale <= 0:
        raise ValueError("macro_area_scale must be finite and positive")
    dist = {"distribution_pj_per_bit": float(), "distribution_latency_ns": float(), "distribution_area_mm2": float()}
    args = (OPENRAM_TECH, capacity_bytes, SRAM_MACRO_KB, SRAM_WORD_BITS, port_bits_per_cycle, SRAM_CLOCK_GHZ)
    opts = dict(charge=SRAM_CHARGE, leakage=SRAM_LEAKAGE, temp_c=SRAM_JUNCTION_C)
    bare = openram.sram_level_breakdown(*args, **opts, **dist)
    n_macros, active = bare["n_macros"], bare["active_macros_per_cycle"]
    if n_macros % distribution_regions or active % distribution_regions or active <= 0:
        raise ValueError("every SRAM distribution region must have the same whole number of macros and active ports")
    macro_area = bare["fields"]["area_mm2"] * macro_area_scale
    tree = None
    if distribution:
        tree = openram.htree_distribution(macro_area / distribution_regions, SRAM_WORD_BITS,
                                          capacity_bytes / distribution_regions,
                                          silicon_tech=SILICON_TECH, clock_ghz=SRAM_CLOCK_GHZ,
                                          activity=DATA_ACTIVITY,
                                          vdd=float(openram.load_table(OPENRAM_TECH)["conditions"]["vdd"]))
        dist = {k: tree[k] for k in dist}
    fields = openram.sram_level(*args, **opts, **dist) if tree else dict(bare["fields"])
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
            "active": active, "macro_pj_per_bit": bare["macro_pj_per_bit"],
            "max_freq_ghz": bare["macro"]["max_freq_ghz"]}


def dram3d() -> Dict[str, Any]:
    """SeDRAM characterization proxy: Ramulator's sedram_level for capacity, bandwidth and idle power; array energy,
    stream and gather fractions from noblewoods.derivations.dram_efficiency (measured SeDRAM burst energy +
    modelled activation; closed-form one-bank channel)."""
    from noblewoods.backends import ramulator
    from noblewoods.derivations import dram_efficiency as de

    f = ramulator.sedram_level(DRAM3D_PAPER, DRAM3D_BYTES, name="dram3d", link="sedram_if", staged_through=[],
                               location="stacked_3d", random_row_bytes=HBM_ROW_BYTES, stream_read_fraction=1.0,
                               channel_interleave_bytes=HBM_CHANNEL_INTERLEAVE_BYTES)
    se, en = de.sedram_efficiency(), de.sedram_energy()
    f["stream_efficiency"] = se["stream"](1.0)
    f["random_access_efficiency"] = se["gather"](min(HBM_ROW_BYTES, HBM_CHANNEL_INTERLEAVE_BYTES))
    f["energy_pj_per_bit"] = en["recommended_split"]["dram3d.energy_pj_per_bit"]
    f["derivation"] = {"sedram_if_pj_per_bit": en["recommended_split"]["sedram_if.energy_pj_per_bit"],
                       "read_total_bracket_pj_per_bit": [en["low"], en["high"]], "stream_totals": en["stream_total_pj_per_bit"]}
    return f

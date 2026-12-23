"""When a broadcast weight load may start, and what the registers cost that let it start early.

Each cell of the array holds the weight in use and a shadow. A swap bit travels with the activation wave, so the cell in row r,
column c changes weight ``hop r + c`` clocks after the tile starts, and its shadow is free only from then until the next
tile's wave arrives, one tile spacing P later.

* ``together``: the loader of ch4_hand_022.json writes n rows in all C columns in one clock. That clock must come after the
  last of those cells has swapped and before the first is needed again: P >= C + hop (n - 1). For the int8 mesh (C = 64, hop 1)
  at 32 rows a clock that is 95 clocks; for bf16 (C = 32, hop 3) it is 125. More rows a clock makes it worse, not better.
* ``skewed``: column c's weight waits c clocks in registers and row i of the group hop x i, so each write rides just ahead of
  the wave and P is the loader's own R / n. The registers are counted here: bits x [n C (C - 1) / 2 + hop C n (n - 1) / 2] for
  each mesh, at the flip-flop's area and the routed blocks' own density, clocked only while weights move.

A single row a clock needs no registers and gives 64 clocks, the same as Gemmini's shift chain.
``vlsr.derivations.weight_load_sim`` finds the same spacings by simulating every register and checking the products.

Energy of a delayed weight: it moves through (C - 1) / 2 + hop (n - 1) / 2 registers on average, each charged the routed
energy of shifting a weight by one cell. That includes a cell's length of wire, so it is on the high side.
Not laid out: where the registers sit, and the wiring to them.
"""
from __future__ import annotations

import math
from typing import Any, Dict


def spacing(columns: int, rows_per_clock: int, hop: int, load: int) -> int:
    """Smallest start-to-start spacing of tiles when a row is written in all columns at once."""
    return max(load, columns + hop * (rows_per_clock - 1))


def load_cycles(unit, rows: int, fmt) -> int:
    """Clocks from one tile's start to the next that loading the stationary operand asks for."""
    n = unit.weight_load_rows_per_cycle or 1
    load = math.ceil(rows / n)
    if getattr(unit, "weight_arrival", None) != "together" or unit.fold_pipelining == "none":
        return load
    return spacing(unit.physical_columns(fmt), n, unit.wave_row_cycles_by_format.get(fmt, 1), load)


def delay_words(columns: int, rows_per_clock: int, hop: int) -> int:
    """Weights held in delay registers when each write is skewed with the wave."""
    n, c = rows_per_clock, columns
    return n * c * (c - 1) // 2 + hop * c * n * (n - 1) // 2


def registers(fmt: str, columns: int, rows_per_clock: int, hop: int) -> Dict[str, float]:
    """Bits, area, leakage and energy per weight of one mesh's delay registers."""
    from vlsr.backends import openroad
    from vlsr.ir import FORMAT_BITS
    block = next(b for b in openroad.block_library()["blocks"] if b["format"] == fmt and b["mac_pipeline_stages"] == hop - 1)
    words = delay_words(columns, rows_per_clock, hop)
    bits = words * FORMAT_BITS[fmt]
    cells = bits * block["assembly"]["edge_register_area_um2"] / 1e6
    real = block["measured"]["real"]
    stages = words / (rows_per_clock * columns)
    return {"bits": bits, "cell_mm2": cells, "area_mm2": cells * block["core_area_um2"] / block["cell_area_um2"],
            "leakage_w": real["leakage_w"] * cells / (block["cell_area_um2"] / 1e6),
            "stages": stages, "pj_per_weight": stages * real["weight_shift_pj_per_write"],
            "internal_pj_per_weight": stages * real["weight_shift_internal_pj_per_write"]}


def edit_profile(p: Dict[str, Any], weight_load: str) -> Dict[str, Any]:
    """Apply ``accuracy.weight_load`` to a compiled logic profile."""
    m = p["compute"][0]
    if m.get("weight_load_mode") != "broadcast":        # a shift chain already moves with the wave
        return p
    meshes, n = p["matrix"]["meshes"], m["weight_load_rows_per_cycle"]
    hops = {f: e["mac_pipeline_stages"] + e["tile_latency"] + 1 for f, e in meshes.items()}
    m["weight_arrival"], m["wave_row_cycles_by_format"] = weight_load, hops
    columns = m["systolic_columns_by_format"]
    if weight_load == "together":
        m["assumptions"]["weight_arrival"] = (
            "Derived: the loader writes a row in all columns at once, so tiles start at least "
            + ", ".join(f"{spacing(columns[f], n, h, math.ceil(m['shape'][0] / n))} clocks apart in {f}" for f, h in hops.items())
            + " (vlsr/weight_arrival.py).")
        return p
    added = {f: registers(f, columns[f], n, h) for f, h in hops.items()}
    area = sum(a["area_mm2"] for a in added.values())
    m["area_mm2"] += m["count"] * area
    p["logic_area_estimate_mm2"] += m["count"] * area
    p["compute_area_per_array_mm2"] += area
    m["leakage_w"] += m["count"] * sum(a["leakage_w"] for a in added.values())
    for field in ("stationary_write_energy_pj", "weight_load_pj_per_pe"):
        old = m[field]
        m[field] = {f: v + added[f]["pj_per_weight"] for f, v in old.items()}
        for f, v in old.items():
            key = f"{field}:{f}"
            if key in m["internal_energy_fraction"]:
                m["internal_energy_fraction"][key] = ((m["internal_energy_fraction"][key] * v + added[f]["internal_pj_per_weight"])
                                                      / m[field][f])
    m["assumptions"]["weight_arrival"] = (
        "Derived: delay registers skew the weight load with the activation wave, "
        + ", ".join(f"{a['bits']:,} bits in {f}" for f, a in added.items())
        + f", {area:.2f} mm2 an array at the routed blocks' density. Not laid out (vlsr/weight_arrival.py).")
    return p

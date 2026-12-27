"""What feeding a weight-stationary array costs beside its cells and its weight loader, from laid-out slices of the array (accuracy.array_feeding).

The engine prices the mesh from a routed block and adds the loader's skew registers. Our slices (physical/openroad/array_slice, docs/results/array_layout.md) also hold what it leaves out:

* the activation skew: the vector for row r waits hop x r + 1 clocks in registers, so an array of R rows holds R + hop R (R - 1) / 2 operands at its edge, whatever its width;
* the registers, multiplexers and gates between the mesh and the sums' SRAM, for each pair of columns;
* the period of the slice with everything in it. It moves the clock by the ratio to the 64-row slice laid out in the same way, not by its own value.

Area and energy a register bit are measured on INT8 slices. BF16 takes the same ones for its wider operands and its three clocks a row: derived, not laid out.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict

from vlsr._resources import resource_path

DATA = ("data", "openroad", "nangate45_array_slice.json")


@lru_cache(maxsize=1)
def slices() -> Dict[str, Any]:
    return json.loads(resource_path(*DATA).read_text())


def activation_words(rows: int, hop: int) -> int:
    return rows + hop * rows * (rows - 1) // 2


def period_ratio(rows: int) -> float:
    """Slow-corner period of the slice of this height over the 64-row one, 1 up to 64 rows. No slice above 128 rows was laid out."""
    r = slices()["fit"]["period_ratio_128_rows"]
    if rows <= 64:
        return 1.0
    if rows > 128:
        raise ValueError(f"accuracy.array_feeding: {rows} rows; slices of 64 and 128 rows were laid out, none taller")
    return r


def edge(fmt: str, rows: int, columns: int, hop: int) -> Dict[str, float]:
    """One mesh's activation skew and sum edge: bits, area and leakage, and the energy a multiply-add of a full row carries."""
    from vlsr.ir import FORMAT_BITS
    fit = slices()["fit"]
    bits = activation_words(rows, hop) * FORMAT_BITS[fmt]
    cells = bits * fit["um2_a_skew_bit"] + columns / 2 * fit["um2_a_column_pair_of_sums"]
    stages = activation_words(rows, hop) / rows
    return {"bits": bits, "cell_mm2": cells / 1e6, "area_mm2": cells / fit["utilization"] / 1e6, "leakage_w": cells * fit["leakage_w_a_um2"],
            "pj_per_mac": stages * FORMAT_BITS[fmt] * fit["pj_a_skew_bit"] / columns}


def edit_profile(p: Dict[str, Any]) -> Dict[str, Any]:
    m = p["compute"][0]
    meshes, columns, rows = p["matrix"]["meshes"], m["systolic_columns_by_format"], m["shape"][0]
    added = {f: edge(f, rows, columns[f], e["mac_pipeline_stages"] + e["tile_latency"] + 1) for f, e in meshes.items()}
    area = sum(a["area_mm2"] for a in added.values())
    m["area_mm2"] += m["count"] * area
    p["logic_area_estimate_mm2"] += m["count"] * area
    p["compute_area_per_array_mm2"] += area
    m["leakage_w"] += m["count"] * sum(a["leakage_w"] for a in added.values())
    m["energy_pj_per_mac"] = {f: v + (added[f]["pj_per_mac"] if f in added else 0.0) for f, v in m["energy_pj_per_mac"].items()}
    m["assumptions"]["array_feeding"] = (f"Measured on laid-out INT8 slices, extended to {columns['int8']} columns and to bf16: {area:.2f} mm2 an array of activation skew "
                                         f"({', '.join(str(a['bits'] // 1024) + ' Kbit ' + f for f, a in added.items())}) and sum registers; period x{period_ratio(rows):.3f} (vlsr/array_feeding.py).")
    return p

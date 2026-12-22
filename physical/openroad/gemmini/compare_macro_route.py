"""Compare composed Gemmini meshes with macro-routed top records (area, timing, power) and list per-stage times.

Each record is a directory named top-FORMAT-ROWS-COLUMNS-BLOCKROWS-BLOCKCOLUMNS-LATENCY-STAGES written by
run_assembly.sh, holding timing.json, top-activity.json and the *times.tsv stage tables.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vlsr.backends import openroad
from vlsr.backends.mesh_assembly import compose


def relative_error(candidate, reference):
    return (candidate - reference) / reference


def stage_times(record):
    times = {}
    for table in sorted(record.glob("*times.tsv")):
        for line in table.read_text().splitlines()[1:]:
            name, wall, status = line.split("\t")
            if status != "0":
                raise ValueError(f"{table}: stage {name} exited {status}")
            times[f"{table.stem}/{name}"] = float(wall)
    return times


def routed_power_w(activity):
    windows = activity["real"]
    if not windows or any(w["mismatches"] or w["outputs_checked"] <= 0 for w in windows):
        raise ValueError("top activity lacks clean captured-operand windows")
    return sum(w["power_w"]["total"]["total_w"] for w in windows) / len(windows), windows[0]["period_ps"]


def block_power_w(block_record, period_ps):
    """Mean routed power of one block over its real-stimulus windows, with switching at period_ps."""
    windows = json.loads((block_record / "activity.json").read_text())["real"]
    if not windows or any(w["mismatches"] or w["outputs_checked"] <= 0 for w in windows):
        raise ValueError(f"{block_record.name}: block activity lacks clean captured-operand windows")
    total = 0.0
    for w in windows:
        p = w["power_w"]["total"]
        total += p["leakage_w"] + (p["internal_w"] + p["switching_w"]) * w["period_ps"] / period_ps
    return total / len(windows)


def clock_insertion_ns(lib):
    """Min and max insertion delay the block's abstract .lib carries on its clock pin."""
    text = lib.read_text()
    found = {}
    for role in ("min", "max"):
        match = re.search(rf"timing_type : {role}_clock_tree_path;\s*cell_rise\(scalar\) {{\s*values\(\"([-0-9.]+)\"\);"
                          rf"\s*}}\s*cell_fall\(scalar\) {{\s*values\(\"([-0-9.]+)\"\);", text)
        if not match:
            raise ValueError(f"{lib}: no {role}_clock_tree_path insertion delay on the clock pin")
        found[role] = (min if role == "min" else max)(map(float, match.groups()))
    return found


def compare(record):
    fmt, rows, cols, block_rows, block_cols, latency, stages = record.name.split("-")[1:]
    rows, cols, block_rows, block_cols, latency, stages = map(int, (rows, cols, block_rows, block_cols, latency, stages))
    blocks = [b for b in openroad.block_library()["blocks"]
              if (b["format"], b["rows"], b["columns"], b["tile_latency"], b["mac_pipeline_stages"])
              == (fmt, block_rows, block_cols, latency, stages)]
    if len(blocks) != 1:
        raise ValueError(f"{record.name}: no single characterized block")
    block = blocks[0]
    timing = json.loads((record / "timing.json").read_text())
    if (min(timing["certified_setup_slack_ns"], timing["certified_hold_slack_ns"]) < 0
            or timing["cells"]["macros"] != rows // block_rows * (cols // block_cols)
            or (record / "5_route_drc.rpt").stat().st_size):
        raise ValueError(f"{record.name}: macro route failed signoff or has the wrong macro count")
    top_w, power_period_ps = routed_power_w(json.loads((record / "top-activity.json").read_text()))
    block_record = record.parent / f"block-{fmt}-{block_rows}-{block_cols}-{latency}-{stages}"
    if (record / "block-macro.sha256").read_bytes() != (block_record / "macro.sha256").read_bytes():
        raise ValueError(f"{record.name}: placed macro differs from {block_record.name}")
    macros = timing["cells"]["macros"]
    macro_w = macros * block_power_w(block_record, power_period_ps)
    power_w = top_w + macro_w
    array = compose(block, rows, cols)
    ghz = 1000 / power_period_ps
    composed = {
        "core_area_mm2": array["area_mm2"],
        "cell_area_mm2": array["area_mm2_cells"],
        "period_ps": 1000 / array["fmax_ghz"],
        "active_power_w": array["leakage_w"] + 1e-3 * ghz * (array["idle_pj_per_cycle"]
                                                              + rows * cols * array["energy_pj_per_mac"]),
    }
    routed = {
        "core_area_mm2": timing["area_um2"]["core"] / 1e6,
        "cell_area_mm2": (timing["area_um2"]["std_cells"] + timing["cells"]["macros"] * block["cell_area_um2"]) / 1e6,
        "period_ps": timing["certified_period_ps"],
        "active_power_w": power_w,
        "top_level_cell_power_w": top_w,
        "macro_power_w": macro_w,
        "setup_slack_ns": timing["certified_setup_slack_ns"],
        "hold_slack_ns": timing["certified_hold_slack_ns"],
    }
    return {
        "format": fmt, "mesh": [rows, cols], "block": [block_rows, block_cols], "tile_latency": latency,
        "mac_pipeline_stages": stages, "power_clock_ghz": ghz,
        "power_scope": ("Whole design at the routed period: the routed top-level cells over the top's captured-operand "
                        "windows, plus each placed macro's routed gate-level power over the block's real-stimulus "
                        "windows, its switching rescaled from the block period to the routed period."),
        "block_clock_insertion_ns": clock_insertion_ns(block_record / "MeshBlock.lib"),
        "composed": composed, "routed": routed,
        "relative_error": {q: relative_error(composed[q], routed[q]) for q in composed},
        "stage_wall_seconds": stage_times(record),
        "sources_sha256": {f"{path.parent.name}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (record / "timing.json", record / "top-activity.json",
                                        block_record / "activity.json", block_record / "MeshBlock.lib")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        rows = [compare(r) for r in args.records]
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"{type(error).__name__}: {error}")
    print(json.dumps(rows, indent=2))

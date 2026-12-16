"""Check which quantities the public ASU 6T122 macro views specify."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from lib2verilog import _attr, _groups, _strip_comments


def _values(block):
    for _, body in _groups(block, "rise_constraint"):
        yield from _table(body)
    for _, body in _groups(block, "fall_constraint"):
        yield from _table(body)


def _table(body):
    values = re.findall(r"values\s*\((.*?)\);", body, re.S)
    return [float(number) for row in values for data in re.findall(r'"([^"]*)"', row) for number in data.split(",")]


def read_views(views, macro):
    paths = {extension: views / folder / f"{macro}.{extension}"
             for extension, folder in {"lef": "LEF", "lib": "LIB", "v": "verilog"}.items()}
    lef, lib, verilog = (paths[ext].read_text() for ext in ("lef", "lib", "v"))
    size = re.search(r"\bSIZE\s+([.\d]+)\s+BY\s+([.\d]+)", lef)
    if not size:
        raise ValueError(f"{macro}: the LEF has no physical macro size")
    width, height = map(float, size.groups())
    lib_name, library = next(_groups(_strip_comments(lib), "library"))
    cell_name, cell = next(_groups(library, "cell"))
    if lib_name != macro or cell_name != macro or f"module {macro}" not in verilog or f"MACRO {macro}" not in lef:
        raise ValueError(f"{macro}: the LEF, Liberty and Verilog do not describe the same macro")
    if _attr(library, "time_unit") != "1ns" or _attr(library, "leakage_power_unit") != "1nW":
        raise ValueError(f"{macro}: expected ns timing and nW leakage Liberty units")
    if abs(float(_attr(cell, "area")) - width * height) > 0.01:
        raise ValueError(f"{macro}: Liberty area differs from the LEF outline")
    clock = dict(_groups(cell, "pin"))["clk"]
    timing = {_attr(body, "timing_type"): list(_values(body)) for _, body in _groups(clock, "timing")}
    read_delays = []
    for bus, body in _groups(cell, "bus"):
        if bus != "dataout":
            continue
        for _, arc in _groups(body, "timing"):
            if _attr(arc, "related_pin") != "clk" or _attr(arc, "timing_type") != "rising_edge":
                continue
            for group in ("cell_rise", "cell_fall"):
                for _, delay in _groups(arc, group):
                    read_delays.extend(_table(delay))
    if not read_delays:
        raise ValueError(f"{macro}: no clock-to-data arc tables")
    words, word_bits = re.search(r"reg\s*\[(\d+):0\]\s*mem\s*\[(\d+):0\]", verilog).groups()[::-1]
    return {"schema": "noblewoods.asap7.sram_views/1", "node": "asap7", "macro": macro,
            "words": int(words) + 1, "word_bits": int(word_bits) + 1, "ports": "1rw",
            "lef_dimensions_um": [width, height], "area_um2": width * height,
            "nominal_v": float(_attr(library, "nom_voltage")), "nominal_c": float(_attr(library, "nom_temperature")),
            "clk_to_data_ns_range_over_table": [min(read_delays), max(read_delays)],
            "min_pulse_width_ns_max_over_table": max(timing["min_pulse_width"]),
            "specified_period_ns": max(timing["minimum_period"]) or None,
            "specified_cell_leakage_w": float(_attr(cell, "cell_leakage_power")) * 1e-9 or None,
            "sha256": {ext: sha256(path.read_bytes()).hexdigest() for ext, path in paths.items()},
            "source": "https://github.com/The-OpenROAD-Project/asap7_sram_0p0",
            "scope": "Public 6T122 macro abstracts from the predictive PDK."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("macro")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(read_views(args.views, args.macro), indent=2) + "\n")


if __name__ == "__main__":
    main()

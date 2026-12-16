"""Cross-check a loaded ASAP7 interconnect's distributed RC delay in Xyce."""

import argparse
import json
from math import log
from pathlib import Path
import re
import subprocess
from physical.openroad.bus.run_bus import parse_spef


def delay(xyce, output, length_um, metal, driver_ohm, load_ff, cap_ff_per_mm, sections,
          label="stripline", stop_ps=800):
    geometry = metal["geometry"]
    entry, exit = geometry["adjacent_via_ohm"]
    wire_ohm = length_um * geometry["r_ohm_per_um"]
    wire_ff = length_um / 1000 * cap_ff_per_mm
    first_moment_ps = ((driver_ohm + entry) * (wire_ff + load_ff)
                       + wire_ohm * (wire_ff / 2 + load_ff) + exit * load_ff) / 1000
    net = ["ASAP7 loaded uniform RC line", "VIN in 0 PULSE(0 0.7 1p 0.01p 0.01p 1n 2n)",
           f"Rsrc in n0 {driver_ohm + entry}", f"Rout n{sections} q {exit}", f"Cout q 0 {load_ff}f"]
    for i in range(sections):
        net += [f"R{i} n{i} n{i+1} {wire_ohm / sections}", f"C{i} n{i} 0 {wire_ff / sections}f"]
    net += [f".tran 0.1p {stop_ps}p 0 0.1p",
            ".measure tran delay TRIG V(in) VAL=0.35 RISE=1 TARG V(q) VAL=0.35 RISE=1", ".end"]
    name = f"{label}-{length_um:g}um-{sections}.cir"
    (output / name).write_text("\n".join(net) + "\n")
    with (output / f"{name}.log").open("w") as log_file:
        subprocess.run([xyce, name], cwd=output, stdout=log_file, stderr=subprocess.STDOUT,
                       check=True, timeout=120)
    values = (output / f"{name}.mt0").read_text()
    measured = float(re.search(r"(?im)^\s*delay\s*=\s*([+\-\d.eE]+)", values)[1]) * 1e12
    return first_moment_ps, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyce")
    parser.add_argument("beol", type=Path)
    parser.add_argument("devices", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--openrcx", type=Path, required=True, help="three-line bare-bus M7 SPEF directory")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    device = json.loads(args.devices.read_text())
    fo1, _, fo4 = device["inverter"]
    # Difference of the x1 driver at different fanout isolates the receiving gate load.
    load_ff = (fo4["cycle_energy_fj"] - fo1["cycle_energy_fj"]) / (3 * device["voltage_v"]**2)
    driver_ohm = (fo4["delay_ps"] - fo1["delay_ps"]) * 1000 / (log(2) * 3 * load_ff)
    metal = next(row["nominal"] for row in json.loads(args.beol.read_text())["points"]
                 if row["passed"] and row["nominal"]["geometry"]["layer"] == "M7"
                 and row["nominal"]["geometry"]["spacing_um"] == row["nominal"]["geometry"]["width_um"])
    # For an opposite-going neighbor, price twice its mutual capacitance.
    cap = metal["c_ground_fF_per_mm"] + 2 * metal["c_neighbors_sum_fF_per_mm"]["adjacent"]
    rows = []
    comparison = []
    for length in (1, 10, 100):
        moment, a = delay(args.xyce, args.output, length, metal, driver_ohm, load_ff, cap, 32)
        _, b = delay(args.xyce, args.output, length, metal, driver_ohm, load_ff, cap, 64)
        rows.append({"length_um": length, "voltage_median_ps": b, "first_moment_ps": moment,
                     "bound_ps": 2 * moment, "mesh_variation": abs(a - b) / b,
                     "passed": 0 < b <= 2 * moment and abs(a - b) / b <= 0.02})
        if length == 1:
            continue
        path = args.openrcx / f"M7-{length}.spef"
        text = path.read_text()
        matrix, _, resistance = parse_spef(text, 3)
        scale = 1000 / length
        ground = matrix[1][1] * scale
        coupled = sum(matrix[1][i] for i in (0, 2)) * scale
        bare = {"geometry": {**metal["geometry"], "r_ohm_per_um": resistance[1] / length}}
        _, observed = delay(args.xyce, args.output, length, bare, driver_ohm, load_ff,
                            ground + 2 * coupled, 64, "openrcx")
        comparison.append({
            "length_um": length, "bare_r_ohm_per_um": resistance[1] / length,
            "bare_ground_ff_per_mm": ground, "bare_mutual_total_ff_per_mm": coupled,
            "bare_median_ps": observed, "stripline_median_ps": b,
            "environment_residual_ps": b - observed,
            "stripline_budget_contains_both": 0 < observed <= 2 * moment,
        })
    result = {"node": "asap7", "layer": "M7", "driver_ohm": driver_ohm,
              "receiver_ff": load_ff, "opposite_switch_ff_per_mm": cap, "points": rows,
              "pitch_um": metal["geometry"]["width_um"] + metal["geometry"]["spacing_um"],
              "adjacent_via_ohm": metal["geometry"]["adjacent_via_ohm"],
              "environment_comparison": {
                  "scope": "Same M7 pitch, length, terminal loads, vias and opposite-switch convention. "
                           "FasterCap uses 32 nm wires with filled adjacent planes. "
                           "OpenRCX uses unshielded 32 nm LEF wires.",
                  "points": comparison,
              }}
    (args.output / "delay.json").write_text(json.dumps(result, indent=2) + "\n")
    if not all(row["passed"] for row in rows) or not all(
        row["stripline_budget_contains_both"] for row in comparison
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

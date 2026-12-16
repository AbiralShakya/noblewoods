"""Check a write through an ASAP7 precharge and column-mux SPICE reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from measure_asap_devices import _measure


def write_deck(openfinram, depth, wire_ff_per_cell, driver_fins):
    cell = openfinram["_cell"]
    cells, states = zip(*(cell(f"MC{i}", 1 - i % 2, "wl" if i == 0 else "0") for i in range(depth)))
    periphery = openfinram["strip_w"](openfinram["SUBCKTS"])
    return f"""ASAP7 single-column write probe with an estimated write driver
.include model.xyce
{periphery}
{chr(10).join(cells)}
{chr(10).join(states)}
VVDD vdd 0 0.7
Vprech prech 0 PULSE(0 0.7 1.00n 10p 10p 0.90n 10n)
Vsel ys 0 PULSE(0 0.7 1.04n 10p 10p 0.78n 10n)
Vselb ysb 0 PULSE(0.7 0 1.04n 10p 10p 0.78n 10n)
Vword wl 0 PULSE(0 0.7 1.22n 10p 10p 0.42n 10n)
Vwr wr 0 PULSE(0 0.7 1.10n 10p 10p 0.66n 10n)
Vwrb wrb 0 PULSE(0.7 0 1.10n 10p 10p 0.66n 10n)
Xcolumn prech ysb ys sense_b sense BLN BL vdd 0 sram_prech_ymux_6t112_v1
Mpull_down sense wr 0 0 nmos_rvt l=20n nfin={driver_fins}
Mpull_up sense_b wrb vdd vdd pmos_rvt l=20n nfin={driver_fins}
Cbl BL 0 {depth * wire_ff_per_cell}f
Cblb BLN 0 {depth * wire_ff_per_cell}f
.ic V(BL)=0.7 V(BLN)=0.7 V(sense)=0.7 V(sense_b)=0.7
.options device temp=25
.tran 1p 4n 0 10p
.measure tran charge INTEG I(VVDD) FROM=0.90n TO=3.90n
.measure tran idle AVG I(VVDD) FROM=0.50n TO=0.85n
.measure tran before FIND V(MC0Q) AT=0.90n
.measure tran after FIND V(MC0Q) AT=3.50n
.measure tran after_b FIND V(MC0QB) AT=3.50n
.measure tran high_neighbor FIND V(MC2Q) AT=3.50n
.measure tran low_neighbor FIND V(MC1Q) AT=3.50n
.end
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyce")
    parser.add_argument("model", type=Path)
    parser.add_argument("openfinram", type=Path)
    parser.add_argument("parasitics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = args.model.read_text()
    if "level = 107" not in model:
        raise ValueError("model must be the ASAP7 BSIM-CMG card adapted to Xyce level 107")
    if args.depth < 3:
        raise ValueError("depth must include the selected cell and both unselected check cells")
    (args.output / "model.xyce").write_text(model)
    openfinram = run_path(str(args.openfinram))
    parasitics = json.loads(args.parasitics.read_text())
    points = []
    low, high = (parasitics[f"bl_wire_ff_per_cell_{side}"] for side in ("low", "high"))
    for c_wire in (low, (low + high) / 2, high):
        for driver in (3, 6):
            name = f"write-{c_wire:g}ff-{driver}fin"
            raw = _measure(args.xyce, args.output, name, write_deck(openfinram, args.depth, c_wire, driver))
            energy_pj = (-raw["charge"] + raw["idle"] * 3e-9) * 0.7 * 1e12
            valid = (min(raw["before"], raw["after_b"], raw["high_neighbor"]) > 0.60
                     and max(raw["after"], raw["low_neighbor"]) < 0.10 and energy_pj > 0)
            points.append({"bitline_ff_per_cell": c_wire, "write_driver_fins": driver,
                           "dynamic_pj_per_accessed_bit": energy_pj,
                           "checked_state_v": {k: v for k, v in raw.items() if k not in ("charge", "idle")},
                           "write_and_neighbor_checks_pass": valid})
    (args.output / "write.json").write_text(json.dumps({
        "status": "default assumption with SPICE sensitivity",
        "scope": "Column-level probe. Estimated write driver and bitline metal. Ideal wordline and controls.",
        "voltage_v": 0.7, "temperature_c": 25, "cycle_ns": 3, "cells": args.depth,
        "model_sha256": sha256(args.model.read_bytes()).hexdigest(),
        "openfinram_sha256": sha256(args.openfinram.read_bytes()).hexdigest(),
        "parasitics_sha256": sha256(args.parasitics.read_bytes()).hexdigest(), "points": points,
    }, indent=2) + "\n")
    if not all(row["write_and_neighbor_checks_pass"] for row in points):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

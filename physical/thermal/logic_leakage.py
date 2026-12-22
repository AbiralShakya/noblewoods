"""Characterize the temperature response of idle FreePDK45 boundary cells."""
from itertools import product
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from silicon.spice_runner import ngspice_version, run_ngspice_cir


CARDS = Path(__file__).resolve().parents[2] / "silicon" / "cards" / "freepdk45"
TEMPERATURE_C = (25, 35, 50, 65, 85)
VDD = 1.1  # NangateOpenCellLibrary_typical.lib nominal supply


def curve(cell, data, clock=None):
    instance = "Xcell data out vdd 0 INV_X1" if clock is None else "Xcell data clock out outb vdd 0 DFF_X1"
    pulses = (f"Vdata data 0 PWL(0 {data * VDD} 1ns {data * VDD})\n"
              f"Vclock clock 0 PWL(0 0 1ns 0 1.1ns {VDD} 2ns {VDD} 2.1ns {bool(clock) * VDD})")
    rows = {}
    for temperature in TEMPERATURE_C:
        deck = (f"{cell} held leakage\n"
                f'.include "{CARDS / "NMOS_VTL_nom.inc"}"\n'
                f'.include "{CARDS / "PMOS_VTL_nom.inc"}"\n'
                f'.include "{CARDS / "nangate45_cells.sp"}"\n'
                f"Vdd vdd 0 {VDD}\n{pulses}\n{instance}\n.temp {temperature}\n"
                ".tran 0.01ns 10ns\n.meas tran idle_a AVG i(Vdd) FROM=8ns TO=10ns\n.end\n")
        log = run_ngspice_cir(deck)
        match = re.search(r"^idle_a\s*=\s*([-+0-9.eE]+)", log, re.M)
        if not match or float(match[1]) >= 0:
            raise ValueError(f"{cell} at {temperature:g} C: simulation did not report positive supply power")
        rows[temperature] = -VDD * float(match[1])
    return rows


def main():
    cells = {f"INV_X1/{d}": curve("INV_X1", d) for d in (0, 1)}
    cells.update({f"DFF_X1/{d}/{c}": curve("DFF_X1", d, c) for d, c in product((0, 1), repeat=2)})
    print(json.dumps({"source": "FreePDK45 NGSPICE simulation of Nangate45 INV_X1 and DFF_X1 held at static "
                               "input states. Nominal VTL models. Power averaged over 8–10 ns after initialization.",
                      "ngspice": ngspice_version(), "vdd": VDD, "reference_c": TEMPERATURE_C[0], "cells": cells}, indent=2))


if __name__ == "__main__":
    main()

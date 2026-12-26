"""TPU v1's measured power against our INT8 cell and SRAM, moved to 28 nm: ``python repro/tpu_v1_power.py``. Page: docs/results/tpu_v1_power.md."""
from __future__ import annotations

import json
from math import sqrt

# Jouppi et al., ISCA 2017, arxiv.org/abs/1704.04760: section 2 and Table 2 (cells, clock, memory, watts of one die), Table 3 (CNN0's TOPS), section 6 (10% load).
CELLS, CLOCK_GHZ, SRAM_MIB = 256 * 256, 0.7, 28
IDLE_W, BUSY_W, TENTH = 28.0, 40.0, 0.88
CNN0_TOPS = 86.0                      # a multiply and an add each count
# TSMC 28 nm: gate pitch 117 nm (VLSI 2009, paper 11A-2, as reported at realworldtech.com/iedm-2010/6), wire pitch 90 nm (compiled at museum.vlsi.kr/process/28-nm). The chip's voltage is
# not published: 0.86 V is what NeuroMeter takes for it (Tang et al., HPCA 2021, Fig. 3), 0.9 V the process's own.
GATE_NM, WIRE_NM, VOLTS = 117, 90, (0.86, 0.90)


DATA = (None, "half_relu", "three_quarters_relu")          # CNN0's zeros are not published: none, half and three quarters of the activations


def cell_pj(cell, data):
    """Our INT8 multiply-add at 45 nm: the routed cell's switching and the glitches the chip adds, each by what zeros do to it."""
    from vlsr import accuracy
    from vlsr.array_corrections import glitch_pj, zeros_factor
    with accuracy.scope({"array_glitches": "spice"}):
        glitches = glitch_pj("int8", 0.0)
    still, moving = zeros_factor(data) if data else (1.0, 1.0)
    return (cell["energy_pj"] - glitches) * still + glitches * moving


def predict(volts: float, data=None):
    from vlsr import bundled
    from vlsr.ideas.circuits import installed
    from vlsr.node_scaling import _cell
    ours = installed(bundled.chip("nw45_vlsr_realistic"))
    cell, sram = ours["mac:int8"], ours["sram"]
    # The rule every other node uses: capacitance as the square root of the two pitches, energy as capacitance times voltage squared.
    move = sqrt(GATE_NM * WIRE_NM / (_cell(45, "cpp_nm") * _cell(45, "m1_pitch_nm"))) * (volts / _cell(45, "vdd_v")) ** 2
    macs = CNN0_TOPS / 2 * 1e12
    # A clock: 256 bytes read and 256 written in the unified buffer, 256 sums of 32 bits read and written in the accumulators.
    bits = CLOCK_GHZ * 1e9 * 8 * (256 + 1024)
    watts = {"clock of the cells": CELLS * CLOCK_GHZ * 1e9 * cell["idle_pj"] * move * 1e-12,
             "leakage, as at 45 nm": CELLS * cell["leakage_w"] + SRAM_MIB * 2 ** 23 * sram["leakage_w"],
             "multiply-adds": macs * cell_pj(cell, data) * move * 1e-12,
             "SRAM reads and writes": bits * (sram["energy_pj"] + sram["write_pj"]) * move * 1e-12}
    idle = watts["clock of the cells"] + watts["leakage, as at 45 nm"]
    work = watts["multiply-adds"] + watts["SRAM reads and writes"]
    return {"volts": volts, "zeros": data or "none", "energy_factor": move, "pj_per_multiply_add": cell_pj(cell, data) * move, "watts": watts, "idle_w": idle, "work_w": work, "total_w": idle + work}


def table():
    rows = [predict(v, d) for d in DATA for v in VOLTS]
    slope = (1 - TENTH) * BUSY_W / 0.9          # watts from no load to full load, by the line from 10% to 100%
    return {"ours": rows, "measured": {"idle_w": IDLE_W, "work_w": BUSY_W - IDLE_W, "work_w_by_slope": slope, "total_w": BUSY_W},
            "off": [{"zeros": r["zeros"], "volts": r["volts"], "idle": r["idle_w"] / IDLE_W, "work": r["work_w"] / (BUSY_W - IDLE_W), "work_by_slope": r["work_w"] / slope, "total": r["total_w"] / BUSY_W} for r in rows]}


if __name__ == "__main__":
    print(json.dumps(table(), indent=1))

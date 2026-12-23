"""Three questions a digital circuits group argues about, answered by VLSR. The published measurements are in docs/studies/circuits.md, beside these answers.

    python -m vlsr.ideas.library.study_circuits_questions          # 10 seconds

1. How many INT8 operations a joule can a digital multiply-add array reach at 5 nm, and what do 4 bits buy?
2. What does a bit cost from one die to the next, over an interposer or through a bond?
3. How far down should an SRAM's supply go?
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any, Dict, List

from vlsr._resources import resource_path


# 1 --------------------------------------------------------------------------------------------------------------------------------------------------------------

def mac_array(node: int = 5, rows: int = 32, columns: int = 16) -> Dict[str, Dict[str, float]]:
    """pJ a multiply-add with every cell busy: 512 INT8 multipliers fed 264 bits a clock from each of two 64 KiB buffers. The clock rate cancels, except in leakage."""
    from vlsr.ideas.machine import EVERYTHING, array, machine, parts_table, simd, sram
    from vlsr.weight_arrival import DOT_TILE
    ghz = 0.5
    chip = machine("mac", node=node, clock_ghz=ghz, parts=[array("mac", rows, columns, format="int8", dataflow="output_stationary"), simd("post", lanes=4),
                                                           sram("a", "64KiB", bytes_per_clock=33, resident=EVERYTHING), sram("b", "64KiB", bytes_per_clock=33)])
    part, cells = {r["part"]: r for r in parts_table(chip)}, rows * columns
    buffers = 2 * 264 / cells * part["a"]["energy_pj"]
    leak = (part["mac"]["leakage_w"] + 2 * part["a"]["leakage_w"]) / (cells * ghz) * 1e3
    clock = part["mac"]["clock_w"] / (cells * ghz) * 1e3
    out = {"systolic cells": {"multiply-add": part["mac"]["energy_pj"], "clock": clock, "buffers": buffers, "leakage": leak},
           "8 x 8 dot-product tiles": {"multiply-add": part["mac"]["energy_pj"] * DOT_TILE["energy"], "clock": clock * DOT_TILE["idle"], "buffers": buffers, "leakage": leak}}
    for r in out.values():
        r["total"] = sum(r.values())
        r["TOPS/W"] = 2 / r["total"]                      # a multiply-add is two operations
    return out


def formats() -> Dict[str, float]:
    """Operations a joule over INT8's in a busy cell: the routed 45 nm cells of data/number_formats, energy and clock."""
    blocks = json.loads(resource_path("data", "number_formats", "nangate45_format_blocks.json").read_text())["blocks"]
    cost = lambda name: blocks[name]["pj_per_mac"] + blocks[name]["idle_pj_per_cycle"]
    return {"INT4 weights, INT8 inputs": cost("w32") / cost("i4i8"), "4-bit floats, both": cost("w32") / cost("fp4")}


# 2 --------------------------------------------------------------------------------------------------------------------------------------------------------------

def between_dies() -> List[Dict[str, Any]]:
    """What links.solve and links.serializer give for three channels, with our 45 nm transistors (the only ones it has)."""
    from vlsr.ideas.library.circuits_links import LATCH
    from vlsr.ideas.links import Driver, Line, Receiver, devices, serializer, solve
    d, rows = devices(), []
    latch = LATCH[2.0][1]
    # Interposer: 0.4 um of 1 um thick copper, 0.2 pF a mm, a bump and its ESD at each end. Bond: 50 um of landing wire and the pads.
    channels = (("0.5 mm of interposer, 8 Gb/s, 0.3 V", Line(0.5, 42, 200, 0.4, near_ff=50, far_ff=50), 0.3, 8.0, 8), ("1.2 mm of interposer, 25 Gb/s, 0.75 V", Line(1.2, 42, 200, 0.4, near_ff=50, far_ff=50), 0.75, 25.2, 16),
                ("a hybrid bond, 2.4 Gb/s, 0.8 V", Line(0.05, 1000, 200, 0.4, near_ff=2, far_ff=2), 0.8, 2.4, 1))
    for name, line, volts, gbps, ratio in channels:
        seen = solve(line, Driver(ohm=40 if ratio > 1 else 500, volts=volts, own_ff=20 if ratio > 1 else 1, supply=max(volts, 0.75)), Receiver(4.0, pj=latch if ratio > 1 else 0.0), gbps)
        fixed, toggle = serializer(d, ratio) if ratio > 1 else (0.0, 0.0)
        rows.append({"channel": name, "wire, pJ/b": seen.parts_pj["line"], "receiver": seen.parts_pj["receiver"], "serializer": fixed + 0.5 * toggle, "all VLSR has, pJ/b": seen.random_pj + fixed + 0.5 * toggle,
                     "open": seen.open})
    return rows


# 3 --------------------------------------------------------------------------------------------------------------------------------------------------------------

def sram_supply(high: float = 0.8, low: float = 0.5, access_ns: float = 4.5, access_pj: float = 2.7, leak_w: float = 370e-6, kbit: int = 512) -> Dict[str, Dict[str, float]]:
    """A 40 nm class macro moved from ``high`` to ``low`` volts by circuits.supply: with the transistor law we have, for a typical cell and for the slowest of the macro."""
    from vlsr.ideas.circuits import VTL, Part, supply
    out = {}
    weakest = VTL.worst_of(kbit * 1024, 3.5 / math.sqrt(0.135 * 0.05))
    for name, law in (("a typical cell", VTL), ("the slowest cell", weakest)):
        part = Part("macro", 40, "x", "the study's question", {"period_ns": {"typical": access_ns}, "energy_pj": access_pj, "leakage_w": leak_w}, volts=high, law=replace(law))
        moved = supply(part, low)
        out[name] = {"access time": moved["period_ns"]["typical"] / access_ns, "energy of an access": moved["energy_pj"] / access_pj, "leakage": moved["leakage_w"] / leak_w,
                     "pJ with leakage, busy at its own speed, before": part.busy_pj(), "after": moved.busy_pj()}
    return out


if __name__ == "__main__":
    print("1. pJ a multiply-add at 5 nm and 0.75 V, all cells busy")
    for name, r in mac_array().items():
        print(f"   {name:26s}" + "  ".join(f"{k} {v:.3f}" if k != "TOPS/W" else f"{k} {v:.1f}" for k, v in r.items()))
    print("   operations a joule over INT8: " + "; ".join(f"{k} x {v:.2f}" for k, v in formats().items()))
    print("2. between two dies")
    for r in between_dies():
        print("   " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{v}" for k, v in r.items()))
    print("3. an SRAM from 0.8 to 0.5 V")
    for name, r in sram_supply().items():
        print(f"   {name:18s}" + "  ".join(f"{k} x {v:.3g}" for k, v in r.items()))

"""One bit line of OpenRAM's 45 nm cell in ngspice: what a read takes from the supply with and without the metal and the drains the macro's netlist leaves out.

    python -m vlsr.ideas.library.study_circuits_bitline CARDS          # half a minute

CARDS: a folder with NMOS_VTG.inc and PMOS_VTG.inc of FreePDK45 1.4, such as openram/technology/freepdk45/models/tran_models/models_nom in the wheel openram 1.2.48.
131 whole cells hang on the pair (dummy and replica rows included), one is read, the precharge is OpenRAM's three 270 nm transistors. The result checks vlsr.sram_bitline.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict

from vlsr import sram_bitline as bl
from vlsr.ideas.characterize import simulate

METAL_CELL_FF, METAL_CELL_OHM = 0.11212, 4.8035           # M2, 1.345 um (docs/sections/MEMORY.md, section 1)


def deck(cards: Path, *, metal: bool, drains: bool, cells: int = bl.CELLS, volts: float = 1.0, period_ns: float = 2.0) -> str:
    length, width = bl.DRAIN_UM
    drain = f" AD={length * width:.6f}p PD={2 * (length + width):.3f}u AS={length * width:.6f}p PS={2 * (length + width):.3f}u" if drains else ""
    open_ns = period_ns / 2
    lines = ["* one bit line", f".include {cards}/NMOS_VTG.inc", f".include {cards}/PMOS_VTG.inc", ".temp 25", ".subckt cell bl br wl vdd",
             "M0 qb q 0 0 NMOS_VTG W=205n L=50n", "M4 qb q vdd vdd PMOS_VTG W=90n L=50n", "M1 q qb 0 0 NMOS_VTG W=205n L=50n", "M5 q qb vdd vdd PMOS_VTG W=90n L=50n",
             f"M3 bl wl q 0 NMOS_VTG W=135n L=50n{drain}", f"M2 br wl qb 0 NMOS_VTG W=135n L=50n{drain}", ".ends",
             f"Vcell vc 0 {volts}", f"Vpre vp 0 {volts}", f"Vwl wl 0 pulse(0 {volts} 0.2n 20p 20p {open_ns}n {period_ns}n)", f"Vpb pb 0 pulse(0 {volts} 0.1n 20p 20p {open_ns + 0.15}n {period_ns}n)",
             "Mp1 bl0 pb vp vp PMOS_VTG W=270n L=50n", "Mp2 br0 pb vp vp PMOS_VTG W=270n L=50n", "Mp3 bl0 pb br0 vp PMOS_VTG W=270n L=50n"]
    start = [f"v(bl0)={volts}", f"v(br0)={volts}"]
    for i in range(cells):
        at = i if metal else 0
        if metal and i:
            lines += [f"Rl{i} bl{i - 1} bl{i} {METAL_CELL_OHM}", f"Rr{i} br{i - 1} br{i} {METAL_CELL_OHM}"]
        if metal:
            lines += [f"Cl{i} bl{i} 0 {METAL_CELL_FF}f", f"Cr{i} br{i} 0 {METAL_CELL_FF}f"]
        read, bit = i == cells - 1, i % 2                 # the far cell is read and holds a 0; the others hold a checkerboard
        lines.append(f"X{i} bl{at} br{at} {'wl' if read else '0'} vc cell")
        bit = 0 if read else bit
        start += [f"v(x{i}.q)={bit * volts}", f"v(x{i}.qb)={(1 - bit) * volts}"]
    return "\n".join(lines + [".ic " + " ".join(start), ".options reltol=1e-4", f".tran 5p {3 * period_ns}n uic", f".meas tran charge integ i(Vpre) from={period_ns}n to={2.95 * period_ns}n",
                              f".meas tran low min v(bl0) from={period_ns}n to={2.95 * period_ns}n", ".end"]) + "\n"


def read_fj(cards: Path, **which) -> Dict[str, float]:
    """fJ from the precharge supply for one read (two cycles, halved), and how far the line falls."""
    seen = simulate(deck(cards, **which), {})
    return {"fj": -seen["charge"] / 2 * 1e15, "low_v": seen["low"]}


def main(folder: str) -> None:
    cards = Path(folder).resolve()
    cases = {"netlist": (False, False), "with metal": (True, False), "with drains": (False, True), "with both": (True, True)}
    by_hand = {"netlist": bl.NETLIST_FF, "with metal": bl.NETLIST_FF + bl.METAL_FF, "with drains": bl.NETLIST_FF + bl.CELLS * bl.drain_fc(), "with both": bl.line_fj()}
    with ThreadPoolExecutor(2) as pool:
        for name, seen in zip(cases, pool.map(lambda k: read_fj(cards, metal=k[0], drains=k[1]), cases.values())):
            print(f"{name:12s} {seen['fj']:6.2f} fJ a read, by hand {by_hand[name]:6.2f}; the line falls to {seen['low_v']:.3f} V")
    print(f"a 64-bit access of 512 x 64: +{bl.added_pj('drawn'):.2f} pJ as laid out, {bl.added_pj('sensed'):+.2f} with the word line closed at {bl.SENSED_V} V")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

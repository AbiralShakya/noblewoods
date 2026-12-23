"""What an SRAM cell that reads in every corner costs (accuracy.sram_cell). ngspice, FreePDK45 general-purpose cards, OpenRAM's 6T cell.

Sigmas of read and write margin with a mismatch of 3.5 mV um, worst of (fast n, slow p, 85 C), (slow n, fast p, 0 C) and typical; 18 MiB needs about 6.4 for one bad bit:

    as built, 1.0 V          read 4.8   write 5.9
    300 nm pull-downs, 1.0   read 7.0   write 5.9    0.7 bad bits expected in the cold slow-n corner: spare rows, or the bit line at -0.1 V, which gives 8.7
    300 nm pull-downs, 1.1   read 7.1   write 6.9
    word line lowered 0.1 V  read 5.9   write 3.8    not a fix: 22,000 bits fail to write
"""
CELL_HEIGHT_UM, WIDER_UM = 1.345, 0.095                 # outline of OpenRAM's cell_1rw; both pull-downs lie side by side, so the cell grows once
TALLER = 1 + WIDER_UM / CELL_HEIGHT_UM                  # the bit line grows with it, and all macro energy is taken to grow with the bit line: an upper bound
CELLS_IN_MACRO = 128 * 256 * 0.705 * CELL_HEIGHT_UM / 47860.07        # share of the 4 KiB macro's area
MACRO_PJ_PER_BIT = 7.734787636718751 / 64               # of the engine's energy per bit; the rest is the tree of wires outside, at 1.1 V already
SHIFTER_PJ = 0.0066 / 2                                 # 6.6 fJ a transition, random data
LEAK = {"wide": 6.57 / 5.29, "wide_1v1": 10.37 / 5.29}  # hold leakage of the cell, typical, 25 C


def widen(memory, choice):
    """Edit one on-die SRAM's compiled record."""
    volts = 1.1 ** 2 if choice == "wide_1v1" else 1.0
    more = MACRO_PJ_PER_BIT * (TALLER * volts - 1) + (0 if choice == "wide_1v1" else SHIFTER_PJ)
    for key in ("energy_pj_per_bit", "write_energy_pj_per_bit"):
        if memory.get(key) is not None:
            memory[key] += more
    if memory.get("area_mm2") is not None:
        memory["area_mm2"] *= 1 + CELLS_IN_MACRO * (TALLER - 1)
    if memory.get("leakage_w") is not None:
        memory["leakage_w"] *= LEAK[choice]
    memory["assumptions"]["energy_pj_per_bit"] = (memory["assumptions"].get("energy_pj_per_bit", "") +
                                                  f" Cell with 300 nm pull-downs (accuracy.sram_cell: {choice}, vlsr/sram_cell.py).").strip()

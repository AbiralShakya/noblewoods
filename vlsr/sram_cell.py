"""What an SRAM cell that reads in every corner costs (accuracy.sram_cell). ngspice, FreePDK45 general-purpose cards, OpenRAM's 6T cell.

Sigmas of read and write margin with a mismatch of 3.5 mV um, worst of (fast n, slow p, 85 C), (slow n, fast p, 0 C) and typical; 18 MiB needs about 6.4 for one bad bit:

    as built, 1.0 V          read 4.8   write 5.9
    300 nm pull-downs, 1.0   read 7.0   write 5.9    0.7 bad bits expected in the cold slow-n corner: spare rows, or the bit line at -0.1 V, which gives 8.7
    300 nm pull-downs, 1.1   read 7.1   write 6.9
    word line lowered 0.1 V  read 5.9   write 3.8    not a fix: 22,000 bits fail to write

The same cell drawn with the kit's high-threshold transistors (accuracy.sram_leakage: high_threshold), same mismatch, same corners:

    as built, 1.0 V          read 8.2   write 3.7    30,000 bits fail to write
    written at -0.1 V        read 8.2   write 6.5    0.013 bad bits, without a wider pull-down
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


HOLD_NW = {"as built": {25: 5.275, 50: 8.125}, "high_threshold": {25: 0.2987, 50: 0.3226}}     # one cell held at 1.0 V, typical, VTG and VTH cards of FreePDK45, ngspice
READ_UA = {"as built": 88.56, "high_threshold": 46.88}                                         # what it pulls from a bit line at 1.0 V, 25 C
CELLS_PER_BIT = 131 * 257 / (128 * 256)                                                        # dummy and replica cells leak too
WRITE_AT_V = -0.1                                                                              # the bit line of a high-threshold write
LOW_POWER_40NM = {"pw_per_bit": 86e6 / 2 ** 18, "ghz": 0.454}                                  # 86 uW for 256 kbit in retention, 454 MHz: Rooseleer and Dehaene, ESSCIRC 2013, doi 10.1109/esscirc.2013.6649107


def write_boost_pj(line_fj):
    """More energy a bit written, for a bit line that takes ``line_fj`` from 1 V to ground and goes on to -0.1 V: that tenth charged again, and the capacitor that pushes it there."""
    below = -WRITE_AT_V
    return line_fj * 1e-3 * (below + below / (1 - below))


def macro_leak_pw():
    """Our 4 KiB macro, pW a bit, cells and periphery, at the temperature the engine holds SRAM at."""
    from vlsr.backends import openram
    from vlsr.presets import tile_derivations as td
    return openram.macro("freepdk45", 512, 64, 1, "1rw", temp_c=td.SRAM_JUNCTION_C, node_scaled=False)["leakage_w"] / 2 ** 15 * 1e12


def hold_less(memory, choice, ghz, bitline=None):
    """Edit one on-die SRAM's compiled record (accuracy.sram_leakage) and return the clock its macros reach.

    ``high_threshold``: only the cells change. The periphery keeps our transistors and is then nine tenths of the leakage. The cell pulls half the current, so the bit line takes twice as
    long; and it is written with the line at -0.1 V, from a capacitor of a ninth of the line. ``low_power_40nm``: a measured macro in another process, its leakage and no more than its clock."""
    from vlsr import sram_bitline
    from vlsr.presets import tile_derivations as td
    was = macro_leak_pw()
    if choice == "low_power_40nm":
        now, ghz = LOW_POWER_40NM["pw_per_bit"], min(ghz, LOW_POWER_40NM["ghz"])
    else:
        now = was - 1e3 * CELLS_PER_BIT * (HOLD_NW["as built"][int(td.SRAM_JUNCTION_C)] - HOLD_NW["high_threshold"][int(td.SRAM_JUNCTION_C)])
        ghz = 1 / (1 / ghz + sram_bitline.pull_ns(READ_UA["high_threshold"], bitline) - sram_bitline.pull_ns(READ_UA["as built"], bitline))
        line = sram_bitline.line_fj() if bitline else sram_bitline.NETLIST_FF * sram_bitline.VOLTS ** 2
        if memory.get("write_energy_pj_per_bit") is not None:
            memory["write_energy_pj_per_bit"] += write_boost_pj(line)
    memory["leakage_w"] *= now / was
    memory["assumptions"]["leakage_w"] = f"{memory['assumptions'].get('leakage_w', '')} {now:,.0f} pW a bit, not {was:,.0f} (accuracy.sram_leakage: {choice}, vlsr/sram_cell.py).".strip()
    return ghz

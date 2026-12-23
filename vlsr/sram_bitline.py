"""The bit lines of our SRAM macros with everything that hangs on them (accuracy.sram_bitline).

The macro is OpenRAM's: 512 words of 64 bits, 128 rows by 256 columns. Its energies come from a netlist with neither wires nor drain areas (docs/backends/OPENRAM.md, "Not
modelled"), and its word line stays open for half a clock, so every column of the row pulls one of its two bit lines all the way to ground. The two mistakes have opposite signs.

    in the netlist  13.8 fF a bit line: gate edges and overlaps of 131 access transistors
    metal           1.345 um of M2 a cell, 14.7 fF a line; word line and control wires with it (docs/sections/MEMORY.md, section 2)
    drains          0.105 x 0.135 um a cell, read from OpenRAM's cell_1rw.gds, shared with no neighbour: 20.7 fC a line from 1 V to 0, more than the metal

``drawn``: the macro as OpenRAM lays it out, all three, whole swing. ``sensed``: the same loads with the word line closed once the bit lines have moved 0.2 V, as macros with a sense
amplifier do. 0.2 V: the slowest of 295,000 sense amplifiers needs 115 mV (5.4 sigma of 21 mV, a 2 um latch), and the slowest cell of 18 MiB pulls about half the current of a typical one.

ngspice, one bit line of 131 cells, whole swing: 13.8 fJ a read as the netlist has it, 28.5 with the metal, 34.4 with the drains, 48.3 with both
(python -m vlsr.ideas.library.study_circuits_bitline).
"""
CELLS, LINES = 131, 257                                   # on a bit line, dummy and replica rows included; bit lines that move in an access: 256 columns and the replica
WORD_BITS, VOLTS, SENSED_V = 64, 1.0, 0.2
NETLIST_FF, METAL_FF, WORD_LINE_FF, CONTROL_FF = 13.79, 14.69, 13.55, 19.0        # one bit line, twice; one word line; one control net, of which three switch
DRAIN_UM = (0.105, 0.135)
CJ, CJSW, MJ, MJSW = 0.5, 0.5, 0.5, 0.33                  # fF/um2, fF/um and grading of the NMOS_VTG card, built-in potential 1 V
SLOWER_NS = 0.50                                          # a cycle of ``drawn``: 0.21 for the cell to pull the line to half the supply, 0.29 to charge it again (ngspice)


def drain_fc(swing=VOLTS, volts=VOLTS):
    """Charge that leaves one cell's drain as its bit line falls by ``swing`` from ``volts``. The edge along the gate is in the netlist already."""
    length, width = DRAIN_UM
    swept = lambda m: ((1 + volts) ** (1 - m) - (1 + volts - swing) ** (1 - m)) / (1 - m)
    return length * width * CJ * swept(MJ) + (2 * length + width) * CJSW * swept(MJSW)


def line_fj(swing=VOLTS, volts=VOLTS):
    return ((NETLIST_FF + METAL_FF) * swing + CELLS * drain_fc(swing, volts)) * volts


def added_pj(choice, write=False):
    """pJ on top of the macro table's for one access of 64 bits. It is negative for a sensed read."""
    was, wires = LINES * NETLIST_FF * VOLTS ** 2, (WORD_LINE_FF + 3 * CONTROL_FF) * VOLTS ** 2
    if choice == "drawn":
        now = LINES * line_fj()
    else:                                                 # the 64 columns written go all the way; the others on the row are only read
        full = WORD_BITS if write else 0
        now = full * line_fj() + (LINES - full) * line_fj(SENSED_V)
    return (now + wires - was) * 1e-3


def pull_ns(cell_ua, choice=None):
    """How long a cell that pulls ``cell_ua`` takes to move its bit line as far as the read needs: half the supply, or 0.2 V where the word line closes there."""
    swing = SENSED_V if choice == "sensed" else VOLTS / 2
    charge_fc = NETLIST_FF * swing if choice is None else (NETLIST_FF + METAL_FF) * swing + CELLS * drain_fc(swing)
    return charge_fc / cell_ua


def macro_ghz(choice, own_ghz):
    return 1 / (1 / own_ghz + SLOWER_NS) if choice == "drawn" else own_ghz


def weigh(memory, choice):
    """Edit one on-die SRAM's compiled record."""
    from vlsr import node_scaling
    scaling = node_scaling.active()
    more = {}
    for key, write in (("energy_pj_per_bit", False), ("write_energy_pj_per_bit", True)):
        if memory.get(key) is not None:
            more[key] = added_pj(choice, write) / WORD_BITS * (scaling.f("sram_energy") if scaling else 1.0)
            memory[key] += more[key]
    memory["assumptions"]["energy_pj_per_bit"] = (memory["assumptions"].get("energy_pj_per_bit", "") + " Bit lines with their metal and drains, " +
                                                  (f"whole swing, {SLOWER_NS:g} ns more a cycle" if choice == "drawn" else f"closed at {SENSED_V:g} V") +
                                                  f": {more['energy_pj_per_bit']:+.3g} pJ/b read (accuracy.sram_bitline: {choice}, vlsr/sram_bitline.py).").strip()

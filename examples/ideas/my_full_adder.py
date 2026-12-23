"""Bring your own cell: a 20-transistor transmission-gate full adder in place of the library's mirror adder in the INT8 multiply-add.

    python examples/ideas/my_full_adder.py [MODEL] [PHASE] [BATCH]        about a minute; needs ngspice

To use it for a circuit of yours: change ``MINE`` and ``TESTBENCH`` (a deck with .meas lines), say how many of them the block holds and how many its longest path goes through, and keep the rest.
"""
import sys

import numpy as np

from vlsr.ideas import Idea
from vlsr.ideas.characterize import Corner, from_spice
from vlsr.ideas.circuits import Part, carried, follow, inside, installed, swap

MIRROR = """.subckt FA a b c s co vdd
.model dummy d
Mn1 x a n1 0 NMOS_VTL W=0.42u L=0.05u
Mn2 n1 b 0 0 NMOS_VTL W=0.42u L=0.05u
Mn3 x c n2 0 NMOS_VTL W=0.42u L=0.05u
Mn4 n2 a 0 0 NMOS_VTL W=0.42u L=0.05u
Mn5 n2 b 0 0 NMOS_VTL W=0.42u L=0.05u
Mp1 x a p1 vdd PMOS_VTL W=0.63u L=0.05u
Mp2 p1 b vdd vdd PMOS_VTL W=0.63u L=0.05u
Mp3 x c p2 vdd PMOS_VTL W=0.63u L=0.05u
Mp4 p2 a vdd vdd PMOS_VTL W=0.63u L=0.05u
Mp5 p2 b vdd vdd PMOS_VTL W=0.63u L=0.05u
Mn6 y x n3 0 NMOS_VTL W=0.42u L=0.05u
Mn7 n3 a 0 0 NMOS_VTL W=0.42u L=0.05u
Mn8 n3 b 0 0 NMOS_VTL W=0.42u L=0.05u
Mn9 n3 c 0 0 NMOS_VTL W=0.42u L=0.05u
Mn10 y a n4 0 NMOS_VTL W=0.42u L=0.05u
Mn11 n4 b n5 0 NMOS_VTL W=0.42u L=0.05u
Mn12 n5 c 0 0 NMOS_VTL W=0.42u L=0.05u
Mp6 y x p3 vdd PMOS_VTL W=0.63u L=0.05u
Mp7 p3 a vdd vdd PMOS_VTL W=0.63u L=0.05u
Mp8 p3 b vdd vdd PMOS_VTL W=0.63u L=0.05u
Mp9 p3 c vdd vdd PMOS_VTL W=0.63u L=0.05u
Mp10 y a p4 vdd PMOS_VTL W=0.63u L=0.05u
Mp11 p4 b p5 vdd PMOS_VTL W=0.63u L=0.05u
Mp12 p5 c vdd vdd PMOS_VTL W=0.63u L=0.05u
Mn13 co x 0 0 NMOS_VTL W=0.42u L=0.05u
Mp13 co x vdd vdd PMOS_VTL W=0.63u L=0.05u
Mn14 s y 0 0 NMOS_VTL W=0.42u L=0.05u
Mp14 s y vdd vdd PMOS_VTL W=0.63u L=0.05u
.ends
""".replace(".model dummy d\n", "")

inverter = lambda k, i, o: f"Mni{k} {o} {i} 0 0 NMOS_VTL W=0.42u L=0.05u\nMpi{k} {o} {i} vdd vdd PMOS_VTL W=0.63u L=0.05u\n"
gate = lambda k, i, o, on, off: f"Mng{k} {i} {on} {o} 0 NMOS_VTL W=0.3u L=0.05u\nMpg{k} {i} {off} {o} vdd PMOS_VTL W=0.3u L=0.05u\n"
MINE = (".subckt FA a b c s co vdd\n" + inverter(1, "a", "an") + inverter(2, "b", "bn") + inverter(3, "p", "pn") + inverter(4, "c", "cn") +
        gate(1, "b", "p", "an", "a") + gate(2, "bn", "p", "a", "an") +                       # p = a xor b
        gate(3, "c", "s", "pn", "p") + gate(4, "cn", "s", "p", "pn") +                       # s = p xor c
        gate(5, "c", "co", "p", "pn") + gate(6, "a", "co", "pn", "p") + ".ends\n")           # carry = c where p, else a


def testbench(cell, vectors=24):
    """Sixteen-odd random input vectors a nanosecond apart, from real drivers into real gates, then the slowest arcs one at a time."""
    rng = np.random.default_rng(2)
    bits = {k: list(rng.integers(0, 2, vectors)) for k in "abc"}
    bits["a"] += [1, 1, 1, 0, 0]
    bits["b"] += [0, 0, 0, 0, 0]
    bits["c"] += [0, 1, 0, 0, 0]                                                          # carry in to carry out and sum, both edges; then a falls
    source = lambda k: f"V{k} {k}i 0 pwl(0 0 " + " ".join(f"{n + 1}n {{volts}}*{int(p)} {n + 1.02}n {{volts}}*{int(q)}" for n, (p, q) in enumerate(zip([0] + bits[k], bits[k]))) + ")"
    waves = "\n".join(source(k) for k in "abc")
    waves = waves.replace("{volts}*0", "0").replace("{volts}*1", "{volts}")
    t = vectors + 2
    return f"""* full adder
.include {{cards}}/NMOS_VTL_{{process}}.inc
.include {{cards}}/PMOS_VTL_{{process}}.inc
.include {{cards}}/nangate45_cells.sp
.temp {{celsius}}
Vdd vdd 0 {{volts}}
Vbuf vb 0 {{volts}}
{waves}
{cell}
Xa ai an0 vb 0 INV_X1
Xa2 an0 a vb 0 INV_X1
Xb bi bn0 vb 0 INV_X1
Xb2 bn0 b vb 0 INV_X1
Xc ci cn0 vb 0 INV_X1
Xc2 cn0 c vb 0 INV_X1
X1 a b c s co vdd FA
Cs s 0 4f
Cc co 0 4f
.tran 2p {t + 4}n
.meas tran up trig v(c) val='{{volts}}/2' td={t - 0.1}n rise=1 targ v(co) val='{{volts}}/2' td={t - 0.1}n rise=1
.meas tran dn trig v(c) val='{{volts}}/2' td={t + 0.9}n fall=1 targ v(co) val='{{volts}}/2' td={t + 0.9}n fall=1
.meas tran su trig v(c) val='{{volts}}/2' td={t + 0.9}n fall=1 targ v(s) val='{{volts}}/2' td={t + 0.9}n rise=1
.meas tran sd trig v(c) val='{{volts}}/2' td={t - 0.1}n rise=1 targ v(s) val='{{volts}}/2' td={t - 0.1}n fall=1
.meas tran q integ i(Vdd) from=1n to={vectors + 1}n
.meas tran qin integ i(Vbuf) from=1n to={vectors + 1}n
.meas tran leak avg i(Vdd) from=0.5n to=0.95n
.end
"""


CORNERS = {"typical": Corner(1.1, 25), "slow": Corner(0.95, 125, "ss")}
READS = {"period_ns": lambda m: 1e9 * max(m["up"], m["dn"], m["su"], m["sd"]), "energy_pj": lambda m: -(m["q"] + m["qin"]) * 1.1 / 24 * 1e12, "leakage_w": lambda m: -m["leak"] * 1.1}
characterize = lambda name, cell, um2: from_spice(name, testbench(cell), reads=READS, corners=CORNERS, node=45, library="freepdk45_vtl", source="examples/ideas/my_full_adder.py", area_um2=um2)

# The library's own full adder: the yardstick between our transistor cards and the library. Delay, leakage and area are read from its Liberty files (from_liberty, 20 ps of slew, 4 fF). A Liberty file
# has the energy of one arc and not of a random vector, so that is the mirror adder's here times what the two libraries of the same flip-flop differ by (8.4 against 7.0 fJ a clock).
FA_LIBRARY = Part("FA_X1", 45, "nangate45", "NanGate45 Liberty", {"period_ns": {"typical": 0.120, "slow": 0.415}, "energy_pj": 0.0170 * 1.2, "leakage_w": 7.58e-8, "area_um2": 4.256}, {"energy_pj": 0.05})


def main(model="qwen3_0p6b", phase="decode", batch="16"):
    theirs, mine = characterize("mirror adder", MIRROR, 4.256), characterize("transmission-gate adder", MINE, 4.256 * 20 / 28)
    for p in (theirs, mine):
        print(f"{p.name:26s}{p['period_ns']['typical'] * 1e3:6.1f} ps, slow {p['period_ns']['slow'] * 1e3:6.1f}; {p['energy_pj'] * 1e3:5.2f} fJ a vector; {p['leakage_w'] * 1e9:5.0f} nW")
    here = carried(mine, here=FA_LIBRARY, there=theirs, spread=0.05)
    # An 8 x 8 signed product and a 20-bit sum: 48 adders in the product's tree, 20 in the sum. The longest path crosses about 4 of the tree and, with a fast final adder, 4 more.
    idea = Idea("transmission-gate full adders", source="this file", chip=lambda chip: swap(chip, "mac:int8", inside(installed(chip)["mac:int8"], FA_LIBRARY, here, count=68, on_path=8)),
                assumes=("no buffers added after the transmission gates", "68 full adders a cell, 8 on the longest path"))
    print(follow(idea, model, "nw45_vlsr_realistic", phase=phase, batch=int(batch)))


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Cells inside our blocks: a flip-flop, one more pipeline register, somebody's measured multiply-add. Each is a few numbers, where they come from, and one or two verbs."""
from __future__ import annotations

from vlsr.ideas import Idea
from vlsr.ideas.characterize import from_points
from vlsr.ideas.circuits import Part, by_pitch, carried, inside, installed, swap

# One flip-flop, 45 nm, 4 fF of load. Cards: ngspice, repro/ideas_circuits/flip_flop.py. Library: NanGate45 typical and OpenROAD's slow, read by from_liberty at 20 ps of slew.
_cards = lambda name, typical, slow, idle, data, leak, area: Part(name, 45, "freepdk45_vtl", "repro/ideas_circuits/flip_flop.py", {
    "period_ns": {"typical": typical, "slow": slow}, "idle_pj": idle, "energy_pj": data, "leakage_w": leak, "area_um2": area}, volts=1.1)
DFF_CARDS = _cards("DFF_X1", 0.0425, 0.0844, 0.00695, 0.00681, 3.85e-7, 4.522)
SHARED_CARDS = _cards("4-bit flip-flop, shared clock pair", 0.0474, 0.0944, 0.00476, 0.00685, 3.45e-7, 4.20)
DFF_LIBRARY = Part("DFF_X1", 45, "nangate45", "NanGate45 Liberty", {
    "period_ns": {"typical": 0.1360, "slow": 0.4745}, "idle_pj": 0.00838, "energy_pj": 0.00332, "leakage_w": 7.91e-8, "area_um2": 4.522}, volts=1.1)
# Clock energy inside the routed cell over that inside one DFF_X1 (7.24 fJ): clock buffers are in the count, so it is an upper bound.
FLOPS = {"mac:bf16": 387, "mac:int8": 92}


def shared_clock_flip_flops(flops=FLOPS) -> Idea:
    """Every flip-flop of both arrays in groups of four that share one pair of clock inverters."""
    new = carried(SHARED_CARDS, here=DFF_LIBRARY, there=DFF_CARDS, spread=0.1)         # one clock of DFF_X1 is 8.4 fJ in the library and 7.0 on the cards: the yardstick itself is 17% off

    def chip(spec):
        have = installed(spec)
        for block, count in flops.items():
            spec = swap(spec, block, inside(have[block], DFF_LIBRARY, new, count=count, on_path=1, count_error=0.15))
        return spec
    return Idea("flip-flops that share their clock inverters", chip=chip, source="multi-bit flip-flop, cell of repro/ideas_circuits/flip_flop.py",
                assumes=("every flip-flop of a cell can be grouped by four; no wire is added by grouping them", "setup time moves with clock-to-output"))


def third_register(die: str = "fit") -> Idea:
    """One more register in the BF16 multiply-add, as routed: the clock then belongs to the vector lane. The cells grow by 13%, 47 mm2 on eight arrays, which no 850 mm2 outline takes: try seven."""
    def chip(spec):
        ours = installed(spec)["mac:bf16"]
        return swap(spec, "mac:bf16", ours.scaled("BF16 cell, 3 registers", source="repro/circuit_corner, routed at two depths", period_ns=2.27 / 2.95, area_um2=26353 / 23306, leakage_w=26353 / 23306,
                                                  idle_pj=4.14 / 2.92, energy_pj=7.35 / 7.02, error={"period_ns": 0.03}).but("BF16 cell, 3 registers", source="as routed", registers=3), die=die)
    return Idea("a third register in the BF16 cell", chip=chip, source="docs/results/one_corner.md, section 1")


# FPMax, arXiv 1606.07852, Table I: SP FMA, 28 nm UTBB FDSOI, 0.9 V, body bias 1.2 V, 910 MHz, 17 mW of which 1.6 leak, 0.0081 mm2, four stages.
FPMAX = from_points("FPMax SP FMA", [dict(volts=0.9, ghz=0.91, watts=0.017, leak_w=0.0016)], node=28, library="ST 28 nm FDSOI", source="arXiv 1606.07852, Table I", area_um2=8100, error={"energy_pj": 0.05})


def measured_multiply_add() -> Idea:
    """The vector lane's multiply-add exchanged for a measured one, brought from 28 to 45 nm by pitch and supply. Its speed does not follow from pitch, so the lane keeps ours."""
    theirs = by_pitch(FPMAX, node=45, library="nangate45", gate_nm=190, metal_nm=140, volts=1.1, from_gate_nm=113.4, from_metal_nm=90)

    def chip(spec):
        lane = installed(spec)["lane"]
        clock = lane["idle_pj"] / 4                                        # theirs has its clock in the number, ours beside it
        return swap(spec, "lane", lane.but("lane with FPMax's multiply-add", source=theirs.source, assumes=theirs.assumes, error=theirs.error,
                                           energy_pj={**lane["energy_pj"], **{op: theirs["energy_pj"] - clock for op in ("fma", "fmsub")}}))
    return Idea("a measured 28 nm multiply-add in the vector lanes", chip=chip, source="arXiv 1606.07852")

"""Bring a row of measured silicon: a published 40 nm SRAM macro in place of ours, at the supply of your choice.

    python examples/ideas/my_measured_macro.py [VOLTS]        about a minute
"""
import sys
from dataclasses import replace

from vlsr.ideas import Idea
from vlsr.ideas.characterize import from_points
from vlsr.ideas.circuits import VTL, as_is, follow, supply, swap

WORD = 64                                        # bits an access: the abstract does not say
SILICON = from_points("256 kb macro, 40 nm", [dict(volts=1.21, ns=0.523, pj=25.03 / WORD)], node=40, library="40 nm CMOS",
                      law=replace(VTL, error=0.2),   # its other point is a cycle time at 0.81 V, not an access time: no law can be fitted through the two, so ours stands in
                      source="TCAS-I 2026, 10.1109/tcsi.2025.3649044", error={"energy_pj": 0.5, "period_ns": 0.1})


def main(volts="1.0"):
    macro = supply(SILICON, float(volts))
    idea = Idea(f"measured 40 nm SRAM macro at {volts} V", source=SILICON.source,
                chip=lambda chip: swap(chip, "sram", as_is(macro, "sram", "40 nm is half a node from ours; its area and leakage are not given, so ours stay")))
    for phase, batch in (("decode", 16), ("train_bwd", 1)):
        print(follow(idea, "qwen3_0p6b", "nw45_vlsr_realistic", phase=phase, batch=batch), "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

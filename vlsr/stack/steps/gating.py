"""Leakage, power gating and voltage: terminal currents of still transistors, a power-gate header asleep and waking, and
delay and energy against supply, all solved in ngspice. Kept in _gating.json; _vlsi_build.py makes it."""
import json
from pathlib import Path

ART = [
    {"label": "Droop improvement, PowerVia test core, Intel 4, 2023", "value": "over 30%", "conditions": "backside power on an Intel 4 test chip; 6% higher frequency, cells filling over 90% of the area",
     "source": "Intel newsroom, PowerVia Test Shows Industry-Leading Performance, 5 June 2023: 'more than 30% platform voltage droop improvement and 6% frequency benefit'. "
               "Paper: M. Shamanna et al., E-Core Implementation in Intel 4 with PowerVia (Backside Power) Technology, VLSI 2023"},
    {"label": "Speed at the same power, Intel 18A against Intel 3, 0.75 V, 2025", "value": "+18%", "conditions": "nanosheet transistors and backside power together",
     "source": "K. Fischer et al. (Intel), Intel 18A Platform Technology Featuring RibbonFET (GAA) and PowerVia for Advanced High-Performance Computing, VLSI 2025, doi 10.23919/VLSITechnologyandCir65189.2025.11075006, abstract"},
    {"label": "Power at the same speed, TSMC A16 against N2P, announced 2024", "value": "−15 to −20%", "conditions": "Super Power Rail with nanosheet transistors; the maker's own announcement, no measured part cited",
     "source": "TSMC press release, 24 April 2024: 'Compared to TSMC's N2P process, A16 will provide 8-10% speed improvement at the same Vdd, 15-20% power reduction at the same speed' (pr.tsmc.com/english/news/3136)"},
    {"label": "Power-gate break-even, IBM estimate, 2004", "value": "about 10 cycles", "conditions": "an execution unit in a leaky high-speed process, from their equation",
     "source": "Z. Hu, A. Buyuktosunoglu, V. Srinivasan, V. Zyuban, H. Jacobson, P. Bose (IBM), Microarchitectural Techniques for Power Gating of Execution Units, ISLPED 2004, section 2: 'N_breakeven = 10' for the assumed parameters; their study uses 9 to 24 cycles"},
    {"label": "Energy saved near threshold, Michigan, 2010", "value": "about 10 ×", "conditions": "at about 10 times the delay, and delay variation about 5 times larger",
     "source": "R. Dreslinski, M. Wieckowski, D. Blaauw, D. Sylvester, T. Mudge, Near-Threshold Computing: Reclaiming Moore's Law Through Energy Efficient Integrated Circuits, Proc. IEEE 98(2), 2010, doi 10.1109/JPROC.2009.2034764"},
]

# Engine runs of 2026-12-22 (vlsr/stack/point.py): Qwen3-8B, decode, 16 users, 4,096 context, 
# examples/chips/nw45_vlsr_realistic.yaml. Only the chip file's power section differs. All give 263.0 tok/s.
MODES = [
    {"mode": "none", "label": "No clock gates, no power gates", "mj": 262.5, "clock_w": 17.1, "static_w": 33.5},
    {"mode": "off", "label": "Clock gates only", "mj": 239.4, "clock_w": 11.1, "static_w": 33.5},
    {"mode": "gate", "label": "Finish early, then switch off (this chip)", "mj": 232.1, "clock_w": 10.5, "static_w": 32.1},
    {"mode": "dvfs", "label": "Slow down at a lower voltage, to 0.70 V", "mj": 194.5, "clock_w": 6.2, "static_w": 30.6},
]


def data():
    d = json.loads((Path(__file__).with_name("_gating.json")).read_text())
    d["period_ns"] = 3.138
    # the 7 nm header study (ASAP7 port, item 5): break-even at a 1 GHz clock. 27 C uses the low-leakage header; 85 C the regular one
    d["gate_7"] = [{"temp": 27, "breakeven_ns": 5895, "wake_j": 2.67e-9, "on_mw": 0.50}, {"temp": 85, "breakeven_ns": 436, "wake_j": 2.63e-9, "on_mw": 6.26}]
    d["engine_breakeven_ns"], d["engine_wake_ns"] = 393, 310        # vlsr/chipspec/data/power_modes.json, with the staggered wake
    d["ir_mv"] = {"worst": 12.7, "budget": 27.5}                    # supply plus ground on the 45 nm die grid at the controller strip, 1.68 M nodes
    d["art"], d["modes"] = ART, MODES
    d["sources"] = ["Leakage: FreePDK45 VTL, VTG, VTH and ASAP7 cards, n-type, ngspice", "Header: 159 um of p-type VTL over a 64 x 64 int8 array, 10.1 nF of rail (2 fF per um2 of cells, estimated)",
                    "Supply law in the engine: physical/power/vdd_fit.json", "Supply drop: 45 nm die grid solve, docs/POWER_DELIVERY.md", *[a["source"] for a in ART]]
    return d

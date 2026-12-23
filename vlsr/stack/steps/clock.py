"""Clocks, latches and timing: a flip-flop, a latch and a clock gate solved in ngspice, and the clock tree built on our placed
45 nm die. The runs are kept in _clock.json; _vlsi_build.py makes it."""
import json
from pathlib import Path

ART = [
    {"label": "Clock share, Eyeriss, 65 nm, 2017", "value": "33 to 45%", "conditions": "clock network alone, post-layout simulation of two AlexNet layers, off-chip memory excluded",
     "source": "Y.-H. Chen, T. Krishna, J. Emer, V. Sze, Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural Networks, IEEE JSSC 52(1), 2017, Fig. 16: clock network 32.9% (CONV1), 45.0% (CONV5)"},
    {"label": "Saved by a resonant mesh, IBM z13, 22 nm, 2015", "value": "8% of chip", "conditions": "4.5 to 5.5 GHz, against a simulated design without inductors; half of the last mesh stage",
     "source": "D. Shan, P. Restle et al. (IBM), Resonant clock mega-mesh for the IBM z13, VLSI Circuits 2015, abstract: 'saving 50% of the final-stage clock mesh power and 8% of the total chip power'"},
    {"label": "Voltage saved by stretching the clock in a droop, AMD, 28 nm, 2014", "value": "3 to 6%", "conditions": "the clock stretches when the supply droops, instead of carrying the margin all the time",
     "source": "A. Grenat, S. Pant, R. Rachala, S. Naffziger (AMD), Adaptive Clocking System for Improved Power Efficiency in a 28nm x86-64 Microprocessor, ISSCC 2014, paper 5.6, doi 10.1109/ISSCC.2014.6757358: "
               "'enables the reduction of voltage at a given frequency by 3% to 6%'"},
    {"label": "Speed from 19 local clocks, NVIDIA, 16 nm, 2019", "value": "+10%", "conditions": "each block makes its own clock and no tree spans the chip; same voltage, against one global clock",
     "source": "M. Fojtik et al. (NVIDIA), A Fine-Grained GALS SoC with Pausible Adaptive Clocking in 16 nm FinFET, ASYNC 2019, abstract: '19 independent clock domains', '10% improvement in performance at the same voltage'"},
]


def data():
    d = json.loads((Path(__file__).with_name("_clock.json")).read_text())
    d["period_ns"] = 3.138
    d["skew_ps"], d["jitter_ps"] = 157, 30          # the bus sign-off's allowances (5 % of the period for a balanced tree; jitter assumed)
    # one clock gate over 98 flops and their local tree, fJ per cycle: running and stopped (the clock-gate study, ngspice, typical)
    d["gate_fj"] = {"45": [1124.7, 132.5], "7": [178.8, 2.88]}
    d["extracted_7"] = {"c2q_ps": 57.4, "setup_ps": 5.0}      # the 7 nm flop with its own wiring, the ASAP7 port, item 1, typical
    d["art"] = ART
    d["sources"] = ["Cells: DFF_X1, DLH_X1 and CLKGATETST_X1 of NanGate45; DFFHQNx1 and ICGx1 of ASAP7, transistor netlists without cell wiring",
                    "Tree: OpenROAD (TritonCTS) on the placed 45 nm die, die/runs/fp/fp_cts.def; its arrivals from OpenSTA, ours from the engine's Liberty tables",
                    "Clock gate energy: ngspice, vlsr/chipspec/data/power_modes.json and the ASAP7 port, item 5", *[a["source"] for a in ART]]
    return d

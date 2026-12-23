"""Low-swing links: a full-swing repeated wire beside an n-type push-pull driver and a clocked StrongARM comparator, both
solved in ngspice at 45 nm (FreePDK45) and 7 nm (ASAP7). The runs are kept in _lowswing.json; _vlsi_build.py makes it."""
import json
from pathlib import Path

# Published links and comparators. Each figure was read in the source named.
ART = [
    {"label": "Twente, 90 nm, 10 mm, 2010, fJ/bit/mm", "value": "28", "fj_per_bit_mm": 28.0, "conditions": "measured, 2 Gb/s per differential pair, capacitive driver, random data",
     "source": "E. Mensink, D. Schinkel, E. Klumperink, E. van Tuijl, B. Nauta, Power Efficient Gigabit Communication Over Capacitively Driven RC-Limited On-Chip Interconnects, IEEE JSSC 45(2), 2010, doi 10.1109/JSSC.2009.2036761. "
               "Abstract: '2 Gb/s over 10 mm long interconnects, while consuming 0.28 pJ/bit corresponding to 28 fJ/bit/mm'"},
    {"label": "MIT, 45 nm, 10 mm, 2013, fJ/bit/mm", "value": "40.4", "fj_per_bit_mm": 40.4, "conditions": "measured, 4.1 Gb/s at 0.8 V, single-ended pulses, no clocked receiver",
     "source": "S. Park, M. Qazi, L.-S. Peh, A. Chandrakasan, 40.4fJ/bit/mm Low-Swing On-Chip Signaling with Self-Resetting Logic Repeaters Embedded within a Mesh NoC in 45nm SOI CMOS, DATE 2013. "
               "Abstract: '40.4fJ/bit/mm energy at 4.1Gb/s data rate at 0.8V'"},
    {"label": "NVIDIA, 16 nm bus, 2016, fJ/bit/mm", "value": "6.5 to 23.3", "fj_per_bit_mm": [6.5, 23.3], "conditions": "charge recycled between two stacked supply halves, 1.7 to 2.6 Gb/s per wire",
     "source": "J. Wilson et al. (NVIDIA), A 6.5-to-23.3fJ/b/mm Balanced Charge-Recycling Bus in 16nm FinFET CMOS at 1.7-to-2.6Gb/s/wire with Clock Forwarding and Low-Crosstalk Contraflow Wiring, ISSCC 2016 "
               "(title and abstract, research.nvidia.com)"},
    {"label": "Comparator offset and energy, Twente, 90 nm, 2007", "value": "8 mV, 92 fJ", "sigma_mv": 8.0, "fj": 92.0, "conditions": "measured, double-tail latch at 1.2 V, one sigma of offset and energy per decision",
     "source": "D. Schinkel, E. Mensink, E. Klumperink, E. van Tuijl, B. Nauta, A Double-Tail Latch-Type Voltage Sense Amplifier with 18ps Setup+Hold Time, ISSCC 2007, doi 10.1109/ISSCC.2007.373420. "
               "Abstract: 'With a 1-sigma offset of 8mV, the circuit consumes 92fJ/decision with a 1.2V supply'"},
    {"label": "Die to die with its clock, NVIDIA, 5 nm, 2023", "value": "0.297 pJ/bit", "conditions": "50.4 Gb/s per wire, both directions at once, 1.2 mm on-chip channel at 0.75 V; a full transceiver with its forwarded clock",
     "source": "Y. Nishi et al. (NVIDIA), A 0.297-pJ/Bit 50.4-Gb/s/Wire Inverter-Based Short-Reach Simultaneous Bi-Directional Transceiver for Die-to-Die Interface in 5-nm CMOS, IEEE JSSC 58(4), 2023 (abstract, research.nvidia.com)"},
]


def data():
    d = json.loads((Path(__file__).with_name("_lowswing.json")).read_text())
    # the flop that ends each full-swing stage: its clock energy per cycle. 45 nm: DFF_X1 in the clock-gate study, 828.6 fJ over
    # 98 flops; 7 nm: extracted DFFHQNx1, 1.194 fJ of supply and 0.230 fJ of clock pin (the ASAP7 port, item 1)
    d["flop_fj"] = {"45": 828.6 / 98, "7": 1.425}
    d["art"] = ART
    d["sources"] = ["45 nm wire: M8 of NanGate45, 187.5 ohm/mm and 157 fF/mm (FasterCap)", "7 nm wire: M9 of ASAP7 drawn 0.16 um wide, 2,250 ohm/mm and 143 fF/mm",
                    "Lanes: 51,232 (vlsr/bus_clock.py); metal 8 tracks across the die: 36,108", *[a["source"] for a in ART]]
    return d

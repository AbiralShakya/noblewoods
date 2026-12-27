"""Transistor and wire: the metal stacks, wire r and c, inverter tables for the browser's solver, and what checks them.

r in ohm/mm, c in fF/mm, dimensions in um. Heights are from the silicon surface to the bottom of the metal.
"""
import json

_LEF = "NanGate45 tech LEF (OpenROAD-flow-scripts), as pinned in data/fastercap/beol_nangate45.json"
_ASAP = "L. T. Clark, V. Vashishtha, D. M. Harris et al., Design flows and collateral for the ASAP7 7nm FinFET predictive process design kit, MSE 2017, Table II"

# name, width, pitch, thickness, height: LEF WIDTH, PITCH, THICKNESS, HEIGHT
_STACK45 = [("M1", .07, .14, .13, .37), ("M2", .07, .19, .14, .62), ("M3", .07, .14, .14, .88), ("M4", .14, .28, .28, 1.14), ("M5", .14, .28, .28, 1.71),
            ("M6", .14, .28, .28, 2.28), ("M7", .4, .8, .8, 2.85), ("M8", .4, .8, .8, 4.47), ("M9", .8, 1.6, 2.0, 6.09), ("M10", .8, 1.6, 2.0, 10.09)]


def _stack7():
    """ASAP7: metal thickness equals pitch (aspect ratio 2:1), via heights from the same table."""
    out, z = [], .09                                         # contacts and local interconnect under M1: assumed height
    for i, (pitch, via) in enumerate([(.036, .0396)] * 3 + [(.048, .0528)] * 2 + [(.064, .0704)] * 2 + [(.08, .088)] * 2, 1):
        out.append((f"M{i}", pitch / 2, pitch, pitch, round(z, 4)))
        z += pitch + via
    return out


def _stack_irds(tight):
    """5 and 3 nm: only two pitches are published. Drawn as three tight layers and two 80 nm layers, aspect ratio 2:1 assumed."""
    out, z = [], .08
    for name, pitch in (("Mx 1", tight), ("Mx 2", tight), ("Mx 3", tight), ("80 nm 1", .08), ("80 nm 2", .08)):
        out.append((name, pitch / 2, pitch, pitch, round(z, 4)))
        z += 2.1 * pitch
    return out


def _routes45():
    from silicon.tech import load_tech
    metal, out = load_tech("45nm_freepdk45_vtl").metal, []
    for name in ("M8", "M7", "M6", "M4", "M3"):
        m = metal[name]
        solved = bool(m.fastercap)
        out.append({"id": name, "label": f"{name}, {m.width_um:g} µm wide", "layer": name, "width": m.width_um, "space": round(m.pitch_um - m.width_um, 3),
                    "r": m.r_ohm_per_um * 1e3, "cg": m.c_gnd_ff_per_um * 1e3, "cc": m.c_coup_each_ff_per_um * 1e3,
                    "source": f"r: {_LEF}. c: " + ("FasterCap, data/fastercap/beol_nangate45.json" if solved else "LEF and OpenROAD setRC, not a field solution")})
    return out


def _routes7():
    """ASAP7 wires as in data/techpacks/asap7.yaml, 'asap7 BEOL (field solver input)': r at 25 C and a 2D field solution of c."""
    rows = [("M9", .16, 2250, 98.2, 22.5), ("M9", .32, 1125, 171.2, 9.6), ("M9", .08, 4500, 55.3, 42.6), ("M9", .04, 9000, 31.5, 75.4),
            ("M8", .04, 9000, 52.7, 68.7), ("M6", .032, 15625, 54.5, 68.3), ("M4", .024, 32083, 53.5, 66.3)]
    return [{"id": f"{n} {w}", "label": f"{n}, {w * 1000:g} nm wide", "layer": n, "width": w, "space": w, "r": r, "cg": g, "cc": c,
             "source": "data/techpacks/asap7.yaml: PDK sheet resistance over width; 2D field solution, within 7% of FasterCap"} for n, w, r, g, c in rows]


def _routes_irds(year, tight, r, c):
    src = f"IEEE IRDS More Moore {year}, in data/process_nodes/node_table.yaml. Roadmap values, not a foundry's"
    # the roadmap gives one capacitance; the split into ground and neighbours is the ASAP7 minimum-pitch wire's
    return [{"id": "MP80", "label": "80 nm pitch wire", "layer": "80 nm 2", "width": .04, "space": .04, "r": 13300, "cg": 198 * .17, "cc": 198 * .415, "source": src},
            {"id": "Mx", "label": f"Tightest wire, {tight * 1000:g} nm pitch", "layer": "Mx 3", "width": tight / 2, "space": tight / 2, "r": r, "cg": c * .17, "cc": c * .415, "source": src}]


PUBLISHED = [
    {"maker": "Intel, 45 nm (2007)", "what": "Gate pitch 160 nm; M1 pitch 160 nm; M8 pitch 810 nm, 720 nm thick",
     "node": "45", "read": "Table I and its slide: 'Contacted Gate 160 | Metal 1 160 144 1.8 | Metal 8 810 720 1.8'",
     "source": "K. Mistry et al., A 45nm Logic Technology with High-k+Metal Gate Transistors, IEDM 2007, doi:10.1109/IEDM.2007.4418914"},
    {"maker": "Intel 4 (2022)", "what": "Gate pitch 50 nm, fin pitch 30 nm, tightest metal 30 nm, 16 metal layers",
     "node": "7", "read": "Abstract: '50nm gate pitch, 30nm fin pitch and 30nm minimum metal pitch ... 16 metal layers with enhanced copper metallurgy'",
     "source": "B. Sell et al., Intel 4 CMOS Technology, VLSI Technology and Circuits 2022, ieeexplore.ieee.org/document/9830194 (abstract)"},
    {"maker": "Intel PowerVia core (2023)", "what": "Power wires under the transistors: over 5% more clock, over 90% of the area used by cells",
     "node": "all", "read": "Abstract: 'standard cell utilization of >90% in large areas of the core while showing >5% Frequency benefit in Silicon'",
     "source": "M. Shamanna et al., E-Core Implementation in Intel 4 with PowerVia, VLSI 2023, ieeexplore.ieee.org/document/10185369 (abstract)"},
    {"maker": "NVIDIA, Dally (2022)", "what": "30 fJ per bit per mm and 400 ps per mm; node not stated",
     "node": "all", "read": "'Moving the two 32-bit words to feed this operation 1mm takes 1.9pJ and 400ps': 1.9 pJ / 64 bits = 29.7 fJ",
     "source": "W. Dally, On the Model of Computation: Point, Communications of the ACM 65(9), 2022, doi:10.1145/3548783"},
    {"maker": "Twente test chip, 90 nm (2010)", "what": "Low swing over 10 mm at 2 Gb/s: 28 fJ per bit per mm, receiver included",
     "node": "all", "read": "Abstract: '2 Gb/s over 10 mm long interconnects, while consuming 0.28 pJ/bit corresponding to 28 fJ/bit/mm'",
     "source": "E. Mensink et al., Power Efficient Gigabit Communication Over Capacitively Driven RC-Limited On-Chip Interconnects, IEEE JSSC 45(2), 2010, doi:10.1109/JSSC.2009.2036761"},
]


def kits():
    """{"node|how it was reached|clock": what the engine multiplies a 45 nm block by}, for the pages that draw one at the chip's node. ``clock``: of the period, the slowest block's."""
    from vlsr import node_scaling as ns
    out = {"45||iso_45": {"energy": 1.0, "idle": 1.0, "area": 1.0, "vdd": 1.1, "sram_area": 1.0, "clock": 1.0}}
    ways = [("7", "", ns.anchored()), ("7", "", ns.anchored("asap7_signoff")), ("5", "asap5", ns.asap5()), ("5", "asap5", ns.asap5(ns.ASAP5_BASIS))]
    ways += [(n, chain, made(int(n))) for n in ("5", "3") for chain, made in (("", ns.scaling), ("from_7nm", ns.chained))]
    for node, chain, s in ways:
        u = s.unit("mxu")
        out[f"{node}|{chain}|{s.clock_basis}"] = {"energy": u.f("logic_energy"), "idle": u.f("logic_idle"), "area": u.f("logic_area"), "vdd": s.factors["vdd_v"], "sram_area": s.f("sram_area"),
                                                  "clock": max(s.period_ratio.values(), default=1.0)}
    return out


def data():
    from vlsr._resources import resource_path
    from vlsr.stack.steps._wire_tables import CASES, COUPLED, INVERTER
    bus = {r["name"]: r for r in json.loads(resource_path("data", "derivations", "bus_clock_options.json").read_text())}
    ratios = {str(k): {"k": bus[n]["k"], "spacing": bus[n]["l_mm"], "stages": bus[n]["stages"], "wire_fj": bus[n]["wire_fj_bit"], "flop_fj": bus[n]["flop_fj_bit"]}
              for k, n in ((1, "core clock SDR (today)"), (2, "2x core / DDR"), (3, "1 GHz, 1 mid flop"))}
    fin = {"kind": "fin", "gate_um": .02, "cpp_um": .054, "cell_um": .27, "fin_um": .0065, "fin_pitch_um": .027, "fin_h_um": .032}
    at7 = {"tt": "7tt", "ss": "7ss", "rhot": 1.225, "overhead_ps": 98.7, "overhead": "clock-to-output 86.7 and setup 12.0 ps of the ASAP7 flip-flop; no skew or jitter",
           "default": {"k": 26, "spacing": .302}, "device": fin}
    roadmap = "Roadmap wires with the 7 nm model's transistors at 0.70 V. A scaling rule, not a design."
    nodes = {
        "45": {"label": "45 nm", "stack": _STACK45, "routes": _routes45(), "tt": "45tt", "ss": "45ss", "rhot": 1.393, "overhead_ps": 282.0,
               "overhead": "clock-to-output 72, setup 23, skew 157 and jitter 30 ps", "default": None, "status": "Layout rules and transistor models of an open 45 nm kit.",
               "device": {"kind": "planar", "gate_um": .05, "cpp_um": .19, "cell_um": 1.4, "wn_um": .415, "wp_um": .63, "poly_h_um": .085},
               "stack_source": f"{_LEF}; NCSU FreePDK45 Metal Layers table"},
        "7": {**at7, "label": "7 nm", "stack": _stack7(), "routes": _routes7(), "status": "ASAP7, a predictive kit. No foundry data.", "stack_source": _ASAP},
        "5": {**at7, "label": "5 nm", "stack": _stack_irds(.034), "routes": _routes_irds(2021, .034, 133e3, 208), "status": roadmap, "default": {"k": 26, "spacing": .1},
              "device": {**fin, "cpp_um": .051}, "stack_source": "IRDS 2021 pitches; thickness and layer count assumed"},
        "3": {**at7, "label": "3 nm", "stack": _stack_irds(.032), "routes": _routes_irds(2022, .032, 300e3, 270), "status": roadmap, "default": {"k": 26, "spacing": .1},
              "device": {**fin, "cpp_um": .045}, "stack_source": "IRDS 2022 pitches; thickness and layer count assumed"},
    }
    return {"kits": kits(), "nodes": nodes, "inverter": INVERTER, "ratios": ratios, "cases": CASES, "coupled": COUPLED, "published": PUBLISHED,
            # clocked comparator of a 300 mV link, per cycle: silicon/presets/45nm_freepdk45_vtl.calibration.yaml strongarm e_clk_pj;
            # data/techpacks/asap7.yaml comparator.strongarm_M28 (28 times the unit size, for its offset)
            "comparator_fj": {"45": 50.4, "7": 12.9, "5": 12.9, "3": 12.9}, "period_ps": 3138}

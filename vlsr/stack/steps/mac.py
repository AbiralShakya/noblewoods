"""Multiply-add cell: our routed cells by number format, the node factors the engine applies, and published energies to compare."""
import json

# NanGate45 LEF SIZE of the cells drawn, um2 (width x 1.4 um row)
CELL_UM2 = {"DFF_X1": 4.522, "FA_X1": 4.256, "HA_X1": 2.66, "AND2_X1": 1.064, "MUX2_X1": 1.862, "XOR2_X1": 1.596}

PUBLISHED = {
    "horowitz": {"node": "45 nm, 0.9 V", "add8": .03, "add32": .1, "mul8": .2, "mul32": 3.1, "fadd16": .4, "fadd32": .9, "fmul16": 1.1, "fmul32": 3.7,
                 "read": "Figure 1.1.9: 'Rough energy costs for various operations in 45nm 0.9V'",
                 "source": "M. Horowitz, Computing's Energy Problem (and what we can do about it), ISSCC 2014, doi:10.1109/ISSCC.2014.6757323"},
    "google7": {"node": "about 7 nm", "add8": .007, "add32": .03, "mul8": .07, "bf16_mul": .21, "bf16_add": .11, "fadd32": .38,
                "read": "Table 2, Energy per Operation: 45 nm vs 7 nm, column 'Circa 7 nm'",
                "source": "N. P. Jouppi et al., Ten Lessons From Three Generations Shaped Google's TPUv4i, ISCA 2021, doi:10.1109/ISCA52012.2021.00010"},
    "area45": {"node": "TSMC 45 nm, synthesized", "add32": 137, "mul8": 282, "fadd32": 4184, "fmul16": 1640,
               "read": "Slide 'Cost of Operations', area in um2: 'synthesized result using Design Compiler under TSMC 45nm tech node'",
               "source": "W. Dally, Hardware for Deep Learning, Hot Chips 2023 keynote, hc2023.hotchips.org"},
}
STATE_OF_ART = [
    {"text": "Google TPU v1 (2017, 28 nm): 65,536 INT8 cells; 16-bit products are summed in 32-bit accumulators outside the cells.",
     "read": "'contains 256x256 MACs that can perform 8-bit multiply-and-adds ... The 16-bit products are collected in the 4 MiB of 32-bit Accumulators'",
     "source": "N. P. Jouppi et al., In-Datacenter Performance Analysis of a Tensor Processing Unit, ISCA 2017, arXiv:1704.04760"},
    {"text": "NVIDIA test chip (2023, 5 nm, 0.46 V): 95.6 TOPS/W with 4-bit operands, 10.5 fJ per operation for the whole accelerator.",
     "read": "Abstract: '95.6 tera-operations per second per Watt (TOPS/W) at 0.46 V on a 4-bit benchmarking layer'; 1 / 95.6e12 = 10.5 fJ",
     "source": "B. Keller et al., A 95.6-TOPS/W Deep Learning Inference Accelerator With Per-Vector Scaled 4-bit Quantization in 5 nm, IEEE JSSC 58(4), 2023, doi:10.1109/JSSC.2023.3234893"},
    {"text": "Qualcomm (2023, gate counts): an FP8 E4M3 cell with a 16-bit sum needs 53% more gates than INT8. Ours, routed, is 3% larger, because both carry long exact sums.",
     "read": "'FP8-E4->16-bit requires 53% more gates, and FP8-E4->32-bit requires 183% more gates'",
     "source": "M. van Baalen et al., FP8 versus INT8 for efficient deep learning inference, 2023, arXiv:2303.17951"},
    {"text": "NVIDIA Blackwell (2024) computes in NVFP4: E2M1 values in blocks of 16 that share an FP8 scale.",
     "read": "'16 values share an FP8 E4M3 block scale'",
     "source": "NVIDIA, NVFP4 4-Bit Quantization, developer.nvidia.com/nvfp4"},
]


def data():
    from vlsr import node_scaling
    from vlsr._resources import resource_path
    read = lambda *p: json.loads(resource_path("data", *p).read_text())
    routed = read("number_formats", "nangate45_format_blocks.json")
    keep = ("what", "area_um2", "sequential_um2", "pj_per_mac", "pj_per_mac_with_glitches", "idle_pj_per_cycle", "setup_slack_ns", "gate_level_vectors")
    blocks = {k: {f: b[f] for f in keep} for k, b in routed["blocks"].items() if "pj_per_mac" in b}
    gemmini = {}
    for b in read("openroad", "nangate45_gemmini_blocks.json")["blocks"]:
        if b["rows"] == 8 and b["columns"] == 8 and b["format"] not in gemmini:
            m, cells = b["measured"]["real"], b["rows"] * b["columns"]
            gemmini[b["format"]] = {"pj_per_mac": m["energy_pj_per_mac"], "in_cells_pj": m["internal_pj_per_mac"], "idle_pj_per_cycle": m["idle_pj_per_cycle"] / cells,
                                    "area_um2": b["cell_area_um2"] / cells}
    asap = json.loads(resource_path("data", "process_nodes", "asap7.json").read_text())["components"]
    routed7 = {}
    for name, block in (("int8", "gemmini_int8_4x4"), ("bf16", "gemmini_bf16_4x4")):
        runs = asap[block]["activity"]
        routed7[name] = {"pj_per_mac": sum(a["incremental_energy_pj_per_mac"] for a in runs) / len(runs), "idle_pj_per_cycle": sum(a["idle_dynamic_pj_per_cycle"] for a in runs) / len(runs) / 16,
                         "area_um2": asap[block]["route"]["standard_cell_um2"] / 16}
    factors = {"45": {"energy": 1.0, "idle": 1.0, "area": 1.0, "vdd": 1.1}}
    for node in (7, 5, 3):
        s = node_scaling.anchored() if node == 7 else node_scaling.scaling(node)
        u = s.unit("mxu")
        factors[str(node)] = {"energy": u.f("logic_energy"), "idle": u.f("logic_idle"), "area": u.f("logic_area"), "vdd": s.factors["vdd_v"], "band": list(s.bands["logic_energy"])}
    return {"blocks": blocks, "gemmini": gemmini, "routed7": routed7, "factors": factors, "cell_um2": CELL_UM2, "published": PUBLISHED, "state_of_art": STATE_OF_ART,
            "period_ns": routed["period_ns"], "flop_data_ff": 18.489}        # charge of one DFF_X1 data toggle: silicon/presets/45nm_freepdk45_vtl.calibration.yaml c_data_ff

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

# python -m vlsr.number_formats on Qwen3-8B, 16 users, 4,096 context, decode, examples/chips/nw45_vlsr.yaml with every accuracy option of
# docs/results/engine_fixes.md on, the 8-row skewed loader and options.mapper: analytic, 2026-12-22. One mapper for all rows: AccelForge maps INT8, FP8
# and BF16 but not the block-scaled formats, which then fall back to the analytic mapper and cannot be compared with it. With AccelForge the first two
# rows are 230.7 tok/s, 287.2 mJ and 246.5 tok/s, 270.2 mJ.
MEASURED = [
    {"choice": "baseline", "label": "INT8, 32-bit sums (this chip)", "tokens_per_s": 167.1, "mj_per_token": 289.0, "mesh_mm2": 11.36, "arrays_mj": 67.0, "hbm_mj": 26.7, "hbm_gb": 17.3},
    {"choice": "int_exact", "label": "INT8, 21-bit sums in the mesh, 27-bit in SRAM", "tokens_per_s": 180.0, "mj_per_token": 270.0, "mesh_mm2": 8.76, "arrays_mj": 61.3, "hbm_mj": 26.7, "hbm_gb": 17.3},
    {"choice": "int4", "label": "INT4 weights widened into INT8 cells", "tokens_per_s": 167.1, "mj_per_token": 282.4, "mesh_mm2": 11.36, "arrays_mj": 67.0, "hbm_mj": 20.9, "hbm_gb": 13.5},
    {"choice": "fp8", "label": "FP8 (E4M3)", "tokens_per_s": 167.1, "mj_per_token": 294.2, "mesh_mm2": 11.91, "arrays_mj": 71.3, "hbm_mj": 26.8, "hbm_gb": 17.3},
    {"choice": "mxfp8", "label": "MXFP8", "tokens_per_s": 166.6, "mj_per_token": 296.4, "mesh_mm2": 12.14, "arrays_mj": 72.4, "hbm_mj": 27.2, "hbm_gb": 17.5},
    {"choice": "mxfp4", "label": "MXFP4", "tokens_per_s": 170.8, "mj_per_token": 264.1, "mesh_mm2": 4.87, "arrays_mj": 53.2, "hbm_mj": 21.2, "hbm_gb": 13.7},
    {"choice": "nvfp4", "label": "NVFP4", "tokens_per_s": 170.5, "mj_per_token": 267.4, "mesh_mm2": 5.35, "arrays_mj": 55.4, "hbm_mj": 21.6, "hbm_gb": 13.9},
    {"choice": "bf16", "label": "BF16", "tokens_per_s": 130.4, "mj_per_token": 455.8, "mesh_mm2": None, "arrays_mj": 162.5, "hbm_mj": 38.5, "hbm_gb": 24.8},
]


def data():
    from vlsr import node_scaling
    from vlsr._resources import resource_path
    read = lambda *p: json.loads(resource_path("data", *p).read_text())
    routed = read("number_formats", "nangate45_format_blocks.json")
    keep = ("what", "area_um2", "sequential_um2", "pj_per_mac", "pj_per_mac_with_glitches", "idle_pj_per_cycle", "setup_slack_ns", "gate_level_vectors")
    blocks = {k: {f: b[f] for f in keep} for k, b in routed["blocks"].items() if "pj_per_mac" in b}
    # the foot of a block-scaled format: one per block of cells, scales the finished sum and adds it to an FP32 sum
    feet = {k[2:]: {**{f: routed["blocks"][k][f] for f in ("what", "area_um2", "pj_per_op", "pj_per_op_with_glitches", "idle_pj_per_cycle", "setup_slack_ns")},
                    "cells": {"f_mxfp4": 32, "f_nvfp4": 16, "f_mxfp8": 32}[k]} for k in ("f_mxfp4", "f_nvfp4", "f_mxfp8")}
    from vlsr.array_corrections import SPICE_SHARE
    gemmini = {}
    for b in read("openroad", "nangate45_gemmini_blocks.json")["blocks"]:
        if b["rows"] == 8 and b["columns"] == 8 and b["format"] not in gemmini:
            m, cells = b["measured"]["real"], b["rows"] * b["columns"]
            gemmini[b["format"]] = {"clocks": b["mac_pipeline_stages"] + 1, "min_period_ns": b["internal_min_period_ps"] / 1000, "pj_per_mac": m["energy_pj_per_mac"], "in_cells_pj": m["internal_pj_per_mac"], "idle_pj_per_cycle": m["idle_pj_per_cycle"] / cells,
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
    return {"blocks": blocks, "feet": feet, "glitch_share": SPICE_SHARE, "gemmini": gemmini, "routed7": routed7, "factors": factors, "cell_um2": CELL_UM2, "published": PUBLISHED, "state_of_art": STATE_OF_ART, "measured": MEASURED,
            "period_ns": routed["period_ns"], "flop_data_ff": 18.489}        # charge of one DFF_X1 data toggle: silicon/presets/45nm_freepdk45_vtl.calibration.yaml c_data_ff

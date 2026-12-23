"""Systolic array: sizes of the models' matrix products, recorded engine results by array design, and outside checks."""
import json

from vlsr._resources import resource_path
from vlsr.stack.steps._array_ops import BATCHES, CONTEXTS, OPS

# SCALE-Sim v3 (pip scalesim 3.0.0, numpy 2.2, Python 3.12) on 2026-12-22: one 64 x 64 array, InterfaceBandwidth CALC, 64 MB
# buffers, GEMM input. COMPUTE_REPORT.csv "Total Cycles" for M x K x N, weight- then output-stationary. No stall cycles.
SCALESIM = [[16, 8192, 256, 105471, 33271], [16, 2048, 64, 6591, 2173], [64, 512, 128, 4063, 1275], [256, 256, 256, 7135, 6111],
            [2, 512, 2048, 49151, 20415], [16, 2048, 1024, 105471, 34783], [1, 512, 512, 12223, 5103], [128, 128, 64, 635, 507]]

PUBLISHED = [
    {"maker": "Google", "part": "TPU v1", "year": 2015, "size": "1 of 256 x 256", "mhz": 700, "node": "28 nm",
     "note": "A second weight tile hides the 256 cycles a tile takes to shift in",
     "quote": "The matrix unit holds one 64 KiB tile of weights plus one for double-buffering (to hide the 256 cycles it takes to "
              "shift a tile in).",
     "source": "N. Jouppi et al. (Google), In-Datacenter Performance Analysis of a Tensor Processing Unit, ISCA 2017, "
               "arXiv:1704.04760, section 2 and Table 2 (deployed 2015)"},
    {"maker": "Google", "part": "TPU v3", "year": 2018, "size": "4 of 128 x 128", "mhz": 940, "node": "16 nm", "note": "Two per core",
     "quote": "MXU Size / Core: 2 128x128; Cores / Chip: 2; Chip Clock Rate 940 MHz",
     "source": "N. Jouppi et al. (Google), Ten Lessons From Three Generations Shaped Google's TPUv4i, ISCA 2021, "
               "doi:10.1109/ISCA52012.2021.00010, Table 1"},
    {"maker": "Google", "part": "TPU v4i", "year": 2020, "size": "4 of 128 x 128", "mhz": 1050, "node": "7 nm", "note": "One core",
     "quote": "MXU Size / Core: 4 128x128; Cores / Chip: 1; Chip Clock Rate 1050 MHz",
     "source": "The same paper, Table 1"},
]
WAVE = ("Jouppi et al., ISCA 2017, section 2: \"The weights are preloaded, and take effect with the advancing wave alongside the "
        "first data of a new block.\"")


def data():
    rows = {}
    for r in json.loads(resource_path("docs", "results", "arch_arrays.json").read_text()):
        if r["phase"] == "decode" and r["context"] == 4096 and r["study"] in ("base", "shape", "dataflow", "buffer"):
            name = "64x64" if r["study"] == "base" else r["design"]
            rows.setdefault(r["model"], {}).setdefault(name, {})[r["batch"]] = None if r.get("error") else round(r["tokens_per_s"], 1)
    return {"ops": OPS, "batches": BATCHES, "contexts": CONTEXTS, "scalesim": SCALESIM, "recorded": rows,
            "published": PUBLISHED, "wave": WAVE,
            "flop_um2": 4.522,          # NanGate45 DFF_X1, data/openroad/nangate45_gemmini_blocks.json assembly.edge_register_area_um2
            "int8_mesh_mm2": 11.355}    # the engine's 64 x 64 int8 mesh at 45 nm (routed blocks, composed)

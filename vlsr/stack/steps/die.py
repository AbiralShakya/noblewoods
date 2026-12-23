"""Die floorplan: what the run does not say about the blocks and the bus, and published dies to compare with."""
import json
from pathlib import Path

PUBLISHED = [
    {"part": "Google TPU v1, 2015", "rows": [["TPU v1, 28 nm, arrays", "30%"], ["TPU v1, buffers", "37%"], ["TPU v1, I/O", "10%"]],
     "source": "N. Jouppi et al. (Google), In-Datacenter Performance Analysis of a Tensor Processing Unit, ISCA 2017, arXiv:1704.04760, "
               "Figure 2: \"The light (blue) data buffers are 37% of the die, the light (yellow) compute is 30%, the medium (green) I/O is "
               "10%, and the dark (red) control is just 2%.\""},
    {"part": "Google TPU v4i, 2020", "rows": [["TPU v4i, 7 nm, die", "< 400 mm²"], ["TPU v4i, common memory", "28%"]],
     "source": "N. Jouppi et al. (Google), Ten Lessons From Three Generations Shaped Google's TPUv4i, ISCA 2021, "
               "doi:10.1109/ISCA52012.2021.00010, Figure 6: \"The die is <400 mm2 (see Table 1). CMEM is 28% of the area.\""},
    {"part": "Meta MTIA, second generation, 2024", "rows": [["MTIA 2024, 5 nm, die", "421 mm²"], ["MTIA 2024, power", "90 W"], ["MTIA 2024, shared SRAM", "256 MB"]],
     "source": "Meta, Our next generation Meta Training and Inference Accelerator, 10 April 2024, ai.meta.com, table: \"Area 25.6mm x 16.4mm, "
               "421mm2 ... TDP 90W ... On-chip memory: 256 MB\""},
    {"part": "NVIDIA A100, 2020", "rows": [["A100, 7 nm, die", "826 mm²"], ["A100, board power", "400 W"]],
     "source": "NVIDIA Hopper Architecture In-Depth, NVIDIA technical blog, 22 March 2022, Table 3: \"GPU Die Size 826 mm2 ... TDP 400 Watts\""},
    {"part": "NVIDIA H100, 2022", "rows": [["H100, 4N, die", "814 mm²"], ["H100, board power", "700 W"], ["H100, L2 cache", "50 MB"]],
     "source": "The same page, Table 3: \"GPU Die Size 814 mm2 ... TDP 700 Watts\" and \"L2 Cache Size 50 MB\""},
]


def data():
    from vlsr import array_design as ad
    from vlsr.fabric_routes import _controller_policy
    from vlsr.process_wires import routing_stack
    arrays = {}
    for shape in ((32, 32), (64, 32), (64, 64), (32, 128), (128, 32), (128, 64), (128, 128)):
        c = ad.array_cost({"shape": list(shape), "dataflow": "weight_stationary", "buffer": "pipelined", "mode": "broadcast",
                           "rows_per_cycle": 32, "accumulator": True})
        arrays["x".join(map(str, shape))] = {"int8_share": c["int8"]["area_mm2"] / c["area_mm2"], "int8_um": c["int8"]["side_um"],
                                             "bf16_um": c["bf16"]["side_um"]}
    policy = _controller_policy()
    layer = routing_stack(policy["technology"]).layer(policy["layer"])
    sfu = json.loads((Path(ad.HAND).parent / "sfu.json").read_text())["simulator_inputs"]
    return {"arrays": arrays, "macro_bytes": 4096, "sfu_mm2": sfu["area_um2"] / 1e6, "bank_mm2": 1.069077928, "bank_flops": 32,      # one FPnew bank: 16 lanes, a multiply and an add each
            "bus": {"layer": policy["layer"], "pitch_um": 0.8, "share": policy["maximum_track_share"], "layer_width_um": layer.width_um},
            "edge_usable": 0.7, "hbm_gbps": 2048 * 8, "published": PUBLISHED}

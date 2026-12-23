"""What one multiplier position costs in each format, from the routed 45 nm blocks. python repro/formats/cells.py

A block format's cells sum one block of 16 or 32; a foot under each column then applies the scales and adds to an fp32 sum. The foot's cost is shared by its block."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[2] / "data/number_formats/nangate45_format_blocks.json").read_text())
b, period = d["blocks"], d["period_ns"]
print("| array | um2 a position | against INT8 | pJ a MAC, no glitches | with | positions in the area of one INT8 | slowest path, ns | what sets it |")
for name, cell, foot, block in (("INT8, 32-bit sums", "w32", None, 1), ("INT8, 21-bit sums (exact)", "w21", None, 1), ("INT4 x INT8, 17-bit sums", "i4i8", None, 1), ("NVFP4", "nvfp4", "f_nvfp4", 16),
                                ("MXFP4", "fp4", "f_mxfp4", 32), ("MXFP8", "fp8", "f_mxfp8", 32)):
    c, f = b[cell], b.get(foot)
    area = c["area_um2"] + (f["area_um2"] / block if f else 0)
    pj, glitch = c["pj_per_mac"] + (f["pj_per_op"] / block if f else 0), c["pj_per_mac_with_glitches"] + (f["pj_per_op_with_glitches"] / block if f else 0)
    paths = {"cell": period - c["setup_slack_ns"], **({"foot": period - f["setup_slack_ns"]} if f else {})}
    slow = max(paths, key=paths.get)
    print(f"| {name} | {area:.0f} | {area / b['w32']['area_um2']:.2f} | {pj:.2f} | {glitch:.2f} | {b['w32']['area_um2'] / area:.2f} | {paths[slow]:.2f} | {slow}" + (f"; the cell alone {paths['cell']:.2f}" if f else "") + " |")

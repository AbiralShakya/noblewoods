"""The H100 and B200 attention points again with the units declared concurrent. python attention_overlap.py OUT.json h100|b200 HEAD_DIM LENGTH

The presets say the tensor cores, the vector units and the exponential units of one processor take turns. ``concurrent_with`` lets them overlap inside a kernel.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_points import attention  # noqa: E402

UNITS = {"h100": ("nvidia_h100_sxm", ("tensor_core", "cuda_cores"), 16384, {}),
         "b200": ("nvidia_b200", ("sm_tensor", "sm_fp32", "sm_sfu"), 32768,
                  {"memory.hbm.stream_efficiency": 0.931, **{f"compute.{u}.launch_overhead_us": 2.77 for u in ("sm_tensor", "sm_fp32", "sm_sfu")}})}

if __name__ == "__main__":
    out, gpu, head, length = sys.argv[1:]
    hw, units, tokens, extra = UNITS[gpu]
    over = {**extra, **{f"compute.{u}.concurrent_with": [x for x in units if x != u] for u in units}}
    rows = attention(hw, tempfile.mkdtemp(prefix="vlsr-mixers-"), (int(length),), tokens, (int(head),), over)
    print(rows[0].get("error", {k: round(v * 1e6) for k, v in rows[0].get("terms", {}).items()}))
    Path(out).write_text(json.dumps(rows, indent=1, default=str) + "\n")

"""VLSR's Muon step on the H100 beside the times published with Gram Newton-Schulz (the authors' 2026 blog post, Table 1: Qwen-600M, 24.75 ms with torch.compile and
cuBLAS, 21.94 with symmetric kernels, 17.61 with fused additions too). python muon_h100.py OUT.json"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr.run import make_scenario, run  # noqa: E402

fmt = dict.fromkeys(("weights", "activations", "compute"), "bf16")
r = run("nvidia_h100_sxm", str(REPO / "data/models/qwen3_0p6b/config.json"), [make_scenario("optimizer", 1, 2048, fmt, optimizer="muon")],
        options={"launch_mode": "graph", "exclude_terms": ["launch"]}, build={"muon_ns_iterations": 5})["results"][0]
if "error" in r:
    out = r["error"][:500]
else:
    ops = r["report"]["ops"]
    products = [o for o in ops if o["flops"] and any(u == "tensor_core" for u in o["units"])]
    t = sum(o["time_s"] for o in products)
    f = sum(o["flops"] for o in products)
    out = {"step_ms": r["report"]["step_time_s"] * 1e3, "product_ms": t * 1e3, "TFLOP": f / 1e12, "TFLOP_per_s": f / t / 1e12, "published_ms": [24.751, 21.939, 17.606]}
print(out)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")

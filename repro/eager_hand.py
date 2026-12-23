"""Hand calculation: the traced kernels, rescaled to a measured point, at bytes / published rate + the fixed time per kernel."""
import collections
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "data/eager_trace"
ORDER = ["casts and copies", "multiply, negate", "add", "powers", "reductions", "SiLU", "log-softmax", "other"]
RATE, FIXED = 1.6012e12, 2.84e-6
W = {"float32": 4, "bfloat16": 2, "int64": 8, "bool": 1}
CLASS = {"_to_copy": "casts and copies", "clone": "casts and copies", "slice_backward": "casts and copies", "cat": "casts and copies", "mul": "multiply, negate",
         "neg": "multiply, negate", "div": "multiply, negate", "add": "add", "pow": "powers", "rsqrt": "powers", "mean": "reductions",
         "sum": "reductions", "silu": "SiLU", "silu_backward": "SiLU", "_log_softmax": "log-softmax", "_log_softmax_backward_data": "log-softmax"}


def rows(name, layers, B, T):
    d1, d2 = (json.loads((HERE / f"{name}_l{i}.json").read_text())["rows"] for i in (1, 2))
    out = collections.defaultdict(lambda: [0, 0.0])
    for sign, d in ((2 - layers, d1), (layers - 1, d2)):
        for r in d:
            op = r["op"]
            if op in ("mm", "flash_fwd", "flash_bwd", "_unsafe_view", "_local_scalar_dense"): continue
            def by(t):      # rescaled from the traced 7 sequences of 11 tokens; an expanded tensor counts the elements it really has
                scale = math.prod({7: B, 11: T, 77: B * T, 12: T + 1}.get(x, x) / x for x in t[1])
                return t[2] * scale * W[t[0]]
            rd, wr = [by(t) for t in r["reads"]], [by(t) for t in r["writes"]]
            k, b = 1, sum(rd) + sum(wr)
            if op == "_log_softmax": b = 3 * rd[0] + wr[0]
            elif op == "_log_softmax_backward_data": b = 2 * rd[0] + rd[1] + wr[0]
            elif op == "nll_loss_backward": k, b = 2, wr[0]
            elif op == "nll_loss_forward": b = B * T * 12
            elif op == "slice_backward": k, b = 2, wr[0] + 2 * rd[0]
            elif op == "embedding_dense_backward": k, b = 2, wr[0] + 2 * rd[0]
            elif op == "embedding": b = 2 * wr[0]
            c = r["phase"], CLASS.get(op, "other")
            out[c][0] += sign * k; out[c][1] += sign * b
    return out
if __name__ == "__main__":
    M = {"qwen3_0p6b": ("Qwen3-0.6B", 28), "smollm2_360m": ("SmolLM2-360M", 32), "smollm2_135m": ("SmolLM2-135M", 30)}
    PTS = {"qwen3_0p6b": "1:1024 1:2048 1:4096 4:2048 1:1536 1:3072 1:6144 8:1024", "smollm2_135m": "1:2048 1:4096 1:8192 4:2048", "smollm2_360m": "1:1024 1:3072 1:6144 6:1536"}
    for m, pts in PTS.items():
        name, L = M[m]
        for pt in pts.split():
            B, T = map(int, pt.split(":"))
            o = rows(m, L, B, T)
            for ph in ("forward", "backward"):
                tot = {c: b / RATE * 1e3 + n * FIXED * 1e3 for (p, c), (n, b) in o.items() if p == ph}
                n, b = (sum(v[i] for (p, _), v in o.items() if p == ph) for i in (0, 1))
                print(f"| {name} {pt} | {ph} | {n} | {b / 1e9:.1f} | {sum(tot.values()):.1f} | " + " | ".join(f"{tot[c]:.1f}" for c in ORDER) + " |")

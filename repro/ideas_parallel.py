"""Context parallelism over many H100s, from schedules: the roofline, the blind predictions, and their score.

    python repro/ideas_parallel.py roofline         # FLOPs a byte of six methods against Figure 8 of learningmachine.ai/blog/cross-node-context-parallelism
    python repro/ideas_parallel.py predict          # docs/predictions/ideas_parallel_blind.json, about half a minute
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlsr.ideas.library.parallel_context import METHODS                              # noqa: E402
from vlsr.ideas.schedule import Attention, Cluster, Rates, Wire                      # noqa: E402

N = 8192                                                                             # tokens a GPU
FA3 = "FlashAttention-3 on an H100 SXM5, bf16, 128-wide heads, arXiv:2407.08608, bar labels of its figures"
FORWARD = Rates((256, 512, 1024, 2048, 4096, 8192), tuple(x * 1e12 for x in (292, 423, 521, 579, 602, 616)), f"{FA3}, causal: L tokens, L/2 mean keys a query")
BACKWARD = Rates((512, 1024, 2048, 4096, 8192, 16384), tuple(x * 1e12 for x in (316, 424, 501, 542, 559, 561)), f"{FA3}, no mask: L keys a query. No causal backward is published")
LINK = {"all-gather": 365e9, "all-to-all": 351e9}                                    # others 367e9. NCCL 2.32.3, H100 NVL8, docs/perf/v2.32.3-1.md
NIC = 49e9                                                                           # 392 Gb/s, perftest on one 400 Gb/s rail: github.com/NVIDIA/nccl/issues/2409
START = 20e-6                                                                        # a guess, see docs/predictions/ideas_parallel.md
ARTICLE_8 = {"point-to-point": (65536, 65536, 65536), "all-gather": (9362, 37449, 149797), "all-to-all": (4681, 18725, 74898), "long": (58982, 181484, 277564),
             "short": (205156, 251658, 270600)}


def machine(method: str, nodes: int, start: float = START, nic: float = NIC) -> Cluster:
    return Cluster(nodes, 8, link=Wire(LINK.get(method, 367e9), start), nic=Wire(nic, start), source="NCCL 2.32.3 published peaks; perftest")


def point(job):
    method, nodes, window, heads = job
    layer, wires = Attention(nodes * 8 * N, heads, 8, 128, window=window), machine(method, nodes)
    try:
        plan = METHODS[method](layer, wires).check()
    except ValueError as refused:
        return {"method": method, "gpus": nodes * 8, "window": window, "heads": heads, "refused": str(refused)}
    row = {"method": method, "gpus": nodes * 8, "window": window, "heads": heads}
    own = {t: layer.size(t, N) for t in ("q", "kv", "out")}
    for reuse in (True, False):
        back = plan.backward(reuse).check()
        cost = back.cost(wires, BACKWARD)
        name = "backward" if reuse else "backward_fetch_again"
        row[f"{name}_tflops"] = cost.flops_per_s / 1e12
        row[f"{name}_memory_gb"] = (2 * own["q"] + 2 * own["kv"] + own["out"] + max(back.memory())) / 1e9
    cost = plan.cost(wires, FORWARD)
    row.update(forward_tflops=cost.flops_per_s / 1e12, forward_ms=cost.seconds * 1e3, wire_ms=cost.wire_s * 1e3, forward_memory_gb=(sum(own.values()) + max(plan.memory(keep=True))) / 1e9,
               fetched_gb=max(plan.received()) / 1e9, unread_gb=max(plan.unread()) / 1e9)
    return row


def predict():
    grid = [(m, nodes, w, h) for m in METHODS for nodes in (4, 8, 16) for w in (8192, 16384, 32768) for h in (16, 32, 64)]
    grid += [(m, 4, w, h) for m in ("point-to-point", "short", "long") for w in (2048, 4096, 65536) for h in (16, 32, 64)]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(point, grid, chunksize=4))
    out = ROOT / "docs" / "predictions" / "ideas_parallel_blind.json"
    out.write_text(json.dumps({"inputs": {"forward": [FORWARD.keys, FORWARD.flops_per_s, FORWARD.source], "backward": [BACKWARD.keys, BACKWARD.flops_per_s, BACKWARD.source],
                                          "link_bytes_per_s": {**LINK, "others": 367e9}, "nic_bytes_per_s": NIC, "start_s": START}, "rows": rows}, indent=1) + "\n")
    show(rows)


def show(rows):
    print(f"{'method':16s}{'GPUs':>5}{'window':>8}{'heads':>6}{'forward':>9}{'backward':>9}{'fetch again':>12}{'mem fwd':>9}{'mem bwd':>9}  (TFLOP/s a GPU; GB a layer)")
    for r in rows:
        head = f"{r['method']:16s}{r['gpus']:5d}{r['window']:8d}{r['heads']:6d}"
        print(head + (f"  {r['refused']}" if "refused" in r else f"{r['forward_tflops']:9.0f}{r['backward_tflops']:9.0f}{r['backward_fetch_again_tflops']:12.0f}{r['forward_memory_gb']:9.3f}{r['backward_memory_gb']:9.3f}"))


def roofline():
    peak = Cluster(8, 8, link=Wire(450e9), nic=Wire(50e9))
    print(f"{'FLOPs a byte, 64 GPUs':24s}" + "".join(f"{w:>30s}" for w in ("window 8k", "32k", "128k")) + "   (schedule, article, difference)")
    for name, theirs in ARTICLE_8.items():
        ours = [METHODS[name](Attention(64 * N, 64, 8, 128, window=w), peak).check().intensity(peak) for w in (8192, 32768, 131072)]
        print(f"{name:24s}" + "".join(f"{a:12,.0f}{b:10,.0f}{a / b - 1:+8.1%}" for a, b in zip(ours, theirs)))


if __name__ == "__main__":
    {"roofline": roofline, "predict": predict}[sys.argv[1]]()

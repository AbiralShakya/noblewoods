"""Context parallelism over many H100s, from schedules: the roofline, the blind predictions, and their score.

    python repro/ideas_parallel.py roofline         # FLOPs a byte of six methods against Figure 8 of learningmachine.ai/blog/cross-node-context-parallelism
    python repro/ideas_parallel.py predict          # docs/predictions/ideas_parallel_blind.json, about a minute
    python repro/ideas_parallel.py score [--all]    # those predictions against the article's Figures 9, 11 and 13
    python repro/ideas_parallel.py inputs           # how much the two guessed inputs matter
    python repro/ideas_parallel.py where            # which method is fastest as window, tokens a GPU, heads, cards and GPUs change
"""
import json
import statistics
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


def stands_for(program: str, window: int):
    """(schedule, whether the backward pass keeps what the forward pass fetched), as written down before the results were read."""
    if program in ("Ours", "Hybrid"):
        return ("short" if window <= N else "long"), True
    return {"Method 1": ("point-to-point", True), "LM-engine (ring attention)": ("ring", False), "TorchTitan (all-gather)": ("all-gather", True), "Transformer Engine (all-gather)": ("all-gather", False),
            "MagiAttention": (("point-to-point" if window <= N else "long"), True)}.get(program, ("all-to-all", True))


def score(every=False):
    rows = {(r["method"], r["gpus"], r["window"], r["heads"]): r for r in json.loads((ROOT / "docs/predictions/ideas_parallel_blind.json").read_text())["rows"]}
    found = []
    for m in json.loads((ROOT / "data/validation/sliding_window_context_h100.json").read_text())["rows"]:
        method, reuse = stands_for(m["program"], m["window"])
        p, way = rows[method, m["gpus"], m["window"], m["heads"]], "backward" if reuse else "backward_fetch_again"
        if m["figure"] == 11:                                     # above the inputs, which are the queries, keys and values a rank owns
            ours = (p[f"{way}_memory_gb"] * 1e9 - N * 128 * 2 * (m["heads"] + 16)) / 2**30
        else:                                                     # one call forward and backward: 1 + 2.5 units of work over the two times
            ours = 3.5 / (1 / p["forward_tflops"] + 2.5 / p[f"{way}_tflops"])
        found.append({**m, "schedule": method, "predicted": ours, "error": ours / m["value"] - 1})
    for figure in (13, 9, 11):
        print(f"\nFigure {figure}: predicted over measured, less 1" + ("" if every else "   (median, least, most)"))
        some = [r for r in found if r["figure"] == figure]
        for program in dict.fromkeys(r["program"] for r in some):
            mine = [r for r in some if r["program"] == program]
            e = [r["error"] for r in mine]
            print(f"  {program:34s}{len(e):4d} points {statistics.median(e):+7.0%} {min(e):+7.0%} {max(e):+7.0%}")
            for r in mine if every else ():
                print(f"      {r['gpus']:4d} GPUs {r['heads']:3d} heads {r['window'] // 1024:3d}k  {r['schedule']:15s} measured {r['value']:7.2f}  predicted {r['predicted']:7.2f}  {r['error']:+6.0%}")
    order(found)
    return found


def order(found):
    """Of every two programs at one point of Figure 13, how often the faster one was predicted faster, by how far apart they were measured."""
    points = {}
    for r in found:
        if r["figure"] == 13 and r["program"] != "MagiAttention":          # its overlap is not modelled, and it stands for the same schedule as Ours
            points.setdefault((r["gpus"], r["heads"], r["window"]), []).append(r)
    print("\nFigure 13: pairs of programs whose order was predicted right")
    for who, keep in (("all", lambda r: True), ("without the ring", lambda r: "LM-engine" not in r["program"])):
        for label, low, high in (("measured within 10%", 0, 1.1), ("10 to 30% apart", 1.1, 1.3), ("more", 1.3, 1e9)):
            pairs = [(a, b) for rows in points.values() for i, a in enumerate(rows) for b in rows[:i] if keep(a) and keep(b) and a["schedule"] != b["schedule"]
                     and low <= max(a["value"], b["value"]) / min(a["value"], b["value"]) < high]
            right = sum((a["value"] > b["value"]) == (a["predicted"] > b["predicted"]) for a, b in pairs)
            print(f"  {who:18s}{label:22s}{right:4d} of {len(pairs)}")


def inputs():
    """What the two inputs without a good source do to the score: the card's achieved rate and the start of a phase."""
    rows = [m for m in json.loads((ROOT / "data/validation/sliding_window_context_h100.json").read_text())["rows"] if m["figure"] == 13]
    names = ("Ours", "TorchTitan (all-gather)", "DeepSpeed (Ulysses)")
    print(f"median error in Figure 13 {'':14s}" + "".join(f"{n:>26s}" for n in names))
    for nic, start in ((49e9, 20e-6), (49e9, 0.0), (49e9, 50e-6), (49e9, 100e-6), (45e9, 20e-6), (40e9, 20e-6)):
        out = []
        for name in names:
            errors = []
            for m in (m for m in rows if m["program"] == name):
                method, _ = stands_for(name, m["window"])
                layer, wires = Attention(m["gpus"] * N, m["heads"], 8, 128, window=m["window"]), machine(method, m["gpus"] // 8, start=start, nic=nic)
                plan = METHODS[method](layer, wires)
                f, b = plan.cost(wires, FORWARD), plan.backward().cost(wires, BACKWARD)
                errors.append((f.flops + b.flops) / (f.seconds + b.seconds) / 1e12 / m["value"] - 1)
            out.append(statistics.median(errors))
        print(f"  card {nic / 1e9:.0f} GB/s, start {start * 1e6:.0f} us{'':8s}" + "".join(f"{e:>+26.0%}" for e in out))


def whole_call(method, nodes, tokens, heads, window, nic=NIC, kv_heads=8):
    """TFLOP/s a GPU of one call, forward and backward with what was fetched kept, or None where the method cannot run. The ring runs without overlap."""
    layer, wires = Attention(nodes * 8 * tokens, heads, kv_heads, 128, window=window), machine(method, nodes, nic=nic)
    try:
        plan = METHODS[method](layer, wires)
    except ValueError:
        return None
    back = plan.backward(method != "ring")
    plan, back = (plan.apart(), back.apart()) if method == "ring" else (plan, back)
    f, b = plan.cost(wires, FORWARD), back.cost(wires, BACKWARD)
    return (f.flops + b.flops) / (f.seconds + b.seconds) / 1e12


def _where(job):
    title, point = job
    return title, {m: whole_call(m, **point) for m in METHODS}


def where():
    base = dict(nodes=8, tokens=8192, heads=16, window=16384)
    jobs = [(f"window {w // 1024}k", {**base, "window": w}) for w in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)]
    jobs += [(f"64 heads, window {w // 1024}k", {**base, "heads": 64, "window": w}) for w in (8192, 32768, 65536, 131072, 262144, 524288)]
    jobs += [(f"{t // 1024}k tokens a GPU, window 16k", {**base, "tokens": t}) for t in (2048, 4096, 16384, 32768)]
    jobs += [(f"card {c:g} GB/s, window 16k", {**base, "nic": c * 1e9}) for c in (12.25, 24.5, 98, 196)]
    jobs += [("16 key-value heads, window 16k", {**base, "kv_heads": 16}), ("one node, window 16k", {**base, "nodes": 1}), ("one node, whole sequence", {**base, "nodes": 1, "window": 65536})]
    print("TFLOP/s a GPU, forward and backward together. 64 GPUs, 8k tokens a GPU, 16 query and 8 key-value heads, window 16k, cards of 49 GB/s, unless the row says otherwise")
    print(f"{'':34s}" + "".join(f"{m:>16s}" for m in METHODS) + "   fastest, and its lead")
    with ProcessPoolExecutor(4) as pool:
        for title, row in pool.map(_where, jobs):
            order = sorted((m for m in row if row[m]), key=lambda m: -row[m])
            print(f"{title:34s}" + "".join(f"{'-' if row[m] is None else format(row[m], '.0f'):>16s}" for m in METHODS) + f"   {order[0]} {row[order[0]] / row[order[1]] - 1:.1%} over {order[1]}")


def roofline():
    peak = Cluster(8, 8, link=Wire(450e9), nic=Wire(50e9))
    print(f"{'FLOPs a byte, 64 GPUs':24s}" + "".join(f"{w:>30s}" for w in ("window 8k", "32k", "128k")) + "   (schedule, article, difference)")
    for name, theirs in ARTICLE_8.items():
        ours = [METHODS[name](Attention(64 * N, 64, 8, 128, window=w), peak).check().intensity(peak) for w in (8192, 32768, 131072)]
        print(f"{name:24s}" + "".join(f"{a:12,.0f}{b:10,.0f}{a / b - 1:+8.1%}" for a, b in zip(ours, theirs)))


if __name__ == "__main__":
    {"roofline": roofline, "predict": predict, "score": lambda: score("--all" in sys.argv), "where": where, "inputs": inputs}[sys.argv[1]]()

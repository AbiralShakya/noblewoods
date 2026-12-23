"""Eight accelerators, one public benchmark: our tokens a second, written before the results were read.

usage: python repro/architecture_review/blind_ranking.py predict      a few minutes, writes blind_predictions.json
       python repro/architecture_review/blind_ranking.py score RESULTS.json [RESULTS.json]      the summary files of MLPerf Inference v5.1 and v6.0

Benchmark: MLPerf Inference, datacenter, closed, llama3.1-8b, Offline. 778 prompt tokens on average, 128 generated, only the generated ones counted.
A request costs its share of one prefill and of 128 decode steps: 128 / (t_prefill / n_prefill + 128 t_step / n)."""
import json
import math
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IN, OUT, PREFILL = 778, 128, 8
KV = 32 * 2 * 8 * 128 * (IN + OUT)                         # bytes a request at 8 bits
SYS = "examples/systems/nvidia_{}_vllm_graph.yaml"
RTX = lambda count, ghz, gb, tb: [f"compute.sm_tensor.count={count}", f"compute.sm_fp32.count={count}", f"compute.sm_sfu.count={count}",
                                  *(f"compute.{u}.freq_ghz={ghz}" for u in ("sm_tensor", "sm_fp32", "sm_sfu")),
                                  "compute.sm_tensor.macs_per_pe_per_cycle.nvfp4=16", "compute.sm_tensor.macs_per_pe_per_cycle.fp8_e4m3=8",
                                  "compute.sm_tensor.macs_per_pe_per_cycle.bf16=4", f"memory.hbm.capacity={gb}GB", f"memory.hbm.bandwidth={tb}TB/s"]
# name in the results: (memory, base file, changes from datasheets, weights GB in the format served, memory GB, format)
MACHINES = {
    "NVIDIA H100-SXM-80GB": ("HBM3, 3.35 TB/s", SYS.format("h100_sxm"), [], 80, "fp8-kv8"),
    "NVIDIA H200-SXM-141GB": ("HBM3E, 4.8 TB/s", SYS.format("h100_sxm"), ["memory.hbm.capacity=141GB", "memory.hbm.bandwidth=4.8TB/s"], 141, "fp8-kv8"),
    # 3,341 TFLOPS of sparse FP8: 1.545 GHz
    "NVIDIA H200-NVL-141GB": ("HBM3E, 4.8 TB/s", SYS.format("h100_sxm"), ["memory.hbm.capacity=141GB", "memory.hbm.bandwidth=4.8TB/s", "compute.tensor_core.freq_ghz=1.545",
                                                                       "compute.cuda_cores.freq_ghz=1.785"], 141, "fp8-kv8"),
    "NVIDIA B200-SXM-180GB": ("HBM3E, 7.7 TB/s", SYS.format("b200_sxm"), [], 180, "nvfp4-kv8"),
    "NVIDIA B300-SXM-270GB": ("HBM3E, 8 TB/s", SYS.format("b300_sxm6"), [], 270, "nvfp4-kv8"),
    # A graphics Blackwell SM multiplies at an eighth of the server one's rate: 4 PFLOPS of FP4, counted as sparse, over 188 SMs at 2.49 GHz (120 TFLOPS of FP32)
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": ("GDDR7, 1.6 TB/s", SYS.format("b200_sxm"), RTX(188, 2.49, 96, 1.597), 96, "nvfp4-kv8"),
    "NVIDIA RTX PRO 4500 Blackwell": ("GDDR7, 0.8 TB/s", SYS.format("b200_sxm"), RTX(82, 2.38, 32, 0.8), 32, "nvfp4-kv8"),
    # 733 TFLOPS of dense FP8 over 142 SMs at 2.52 GHz: 1,024 multiply-adds an SM a clock
    "NVIDIA L40S": ("GDDR6, 0.86 TB/s", SYS.format("h100_sxm"), ["compute.tensor_core.count=142", "compute.cuda_cores.count=142", "compute.tensor_core.freq_ghz=2.52",
                                                                "compute.cuda_cores.freq_ghz=2.52", "compute.tensor_core.macs_per_pe_per_cycle.fp8_e4m3=16",
                                                                "compute.tensor_core.macs_per_pe_per_cycle.bf16=8", "memory.hbm.capacity=48GB", "memory.hbm.bandwidth=0.864TB/s"], 48, "fp8-kv8"),
}


def batch(gb, fmt):
    weights = 8.6e9 if fmt.startswith("fp8") else 5.5e9
    return max(1, min(2048, int((0.9 * gb * 1e9 - weights) / KV) // 16 * 16))


def run(job):
    name, phase = job
    memory, base, sets, gb, fmt = MACHINES[name]
    n = batch(gb, fmt) if phase == "decode" else PREFILL
    if sets:                                               # a part we have no preset for: the preset's notes on what its own vendor sheet leaves out do not apply
        import yaml
        path, notes = ROOT / base, {}
        while path:
            d = yaml.safe_load(path.read_text())
            notes = {**dict.fromkeys(d.get("unpublished") or {}), **notes}
            up = d.get("extends")
            path = None if not up else next((q for q in (path.parent / up, ROOT / f"vlsr/presets/hw/{up}.yaml", ROOT / f"vlsr/presets/hw/real/{up}.yaml") if q.is_file()), None)
        own = Path(tempfile.gettempdir()) / f"blind_{name.replace(' ', '_')}_{phase}.yaml"
        own.write_text(yaml.safe_dump({"extends": str(ROOT / base), "unpublished": {k: None for k in notes if k.startswith("memory.hbm.") and "energy" not in k}}))
        base = str(own)
    cmd = [sys.executable, "-m", "vlsr", "run", "--hw", base, "--model", "llama3_1_8b", "--phase", phase, "--batch", str(n), "--seq", str(IN + OUT // 2 if phase == "decode" else IN),
           "--format", fmt, "--mapper", "analytic", "--build", "sampling_implementation=gumbel_max", "--exclude-terms", "launch", "--thermal-policy", "ignore", "--json"]
    for s in sets:
        cmd += ["--set", s]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    doc = json.loads(out.stdout)
    row = json.dumps(doc)
    step = find(doc, "step_time_s")
    if step is None:
        raise SystemExit(f"{name} {phase}: {row[:600]}")
    return name, phase, n, step


def find(d, key):
    if isinstance(d, dict):
        if isinstance(d.get(key), (int, float)):
            return d[key]
        d = list(d.values())
    if isinstance(d, list):
        for v in d:
            if (x := find(v, key)) is not None:
                return x
    return None


def predict():
    got = {}
    with ThreadPoolExecutor(3) as pool:
        for name, phase, n, step in pool.map(run, [(m, p) for m in MACHINES for p in ("prefill", "decode")]):
            got[name, phase] = (n, step)
    out = {}
    for name, (memory, *_, fmt) in MACHINES.items():
        (n, t), (p, tp) = got[name, "decode"], got[name, "prefill"]
        each = tp / p + OUT * t / n
        out[name] = {"memory": memory, "format": fmt, "batch": n, "step_ms": t * 1e3, "prefill_ms_a_request": tp / p * 1e3, "prefill_share": tp / p / each, "tokens_per_s": OUT / each}
        print(f"{name:46s} {memory:16s} batch {n:5d}  step {t * 1e3:7.2f} ms  prefill {tp / p * 1e3:6.2f} ms a request ({100 * tp / p / each:3.0f}%)  {OUT / each:9,.0f} tok/s")
    (HERE / "blind_predictions.json").write_text(json.dumps(out, indent=1) + "\n")


# Two rulers a reader could use instead: dense PFLOP/s in the format served, and memory TB/s, both from the datasheets.
SHEET = {"NVIDIA H100-SXM-80GB": (1.979, 3.35), "NVIDIA H200-SXM-141GB": (1.979, 4.8), "NVIDIA H200-NVL-141GB": (1.671, 4.8), "NVIDIA B200-SXM-180GB": (9.0, 7.7),
         "NVIDIA B300-SXM-270GB": (10.0, 8.0), "NVIDIA RTX PRO 6000 Blackwell Server Edition": (1.92, 1.597), "NVIDIA RTX PRO 4500 Blackwell": (0.8, 0.8), "NVIDIA L40S": (0.733, 0.864)}


def judge(rows, guess):
    """Pairs in the right order, pairs, and the root-mean-square factor by which a ratio of two machines is off."""
    pairs = [(i, j) for i in range(len(rows)) for j in range(i)]
    true = [math.log(r[2][0]) for r in rows]
    mine = [math.log(guess(r)) for r in rows]
    right = sum((true[i] - true[j]) * (mine[i] - mine[j]) > 0 for i, j in pairs)
    return right, len(pairs), math.exp(math.sqrt(sum((mine[i] - mine[j] - true[i] + true[j]) ** 2 for i, j in pairs) / len(pairs)))


def score(files):
    ours = json.loads((HERE / "blind_predictions.json").read_text())
    seen = {}
    for f in files:
        for r in json.loads(Path(f).read_text()):
            if (r["Model"], r["Scenario"], r["Suite"], r["Category"]) == ("llama3.1-8b", "Offline", "datacenter", "closed") and r["Accelerator"] in ours and r["Performance_Units"] == "Tokens/s":
                nodes = int(r.get("Nodes") or 1)
                seen.setdefault(r["Accelerator"], []).append((float(r["Performance_Result"]) / int(r["a#"]) / nodes, r["Submitter"], r["version"], r["Software"].split(",")[0]))
    rows = []
    for name, p in ours.items():
        best = max(seen[name])
        rows.append((name, p, best, statistics.median(x[0] for x in seen[name]), len(seen[name])))
    rows.sort(key=lambda r: -r[2][0])
    errors = [math.log(p["tokens_per_s"] / best[0]) for _, p, best, *_ in rows]
    print(f"{'':46s}{'memory':18s}{'best result':>12}{'median':>9}{'n':>3}{'ours':>9}{'ours/best':>10}   by, software")
    for (name, p, best, mid, n), e in zip(rows, errors):
        print(f"{name:46s}{p['memory']:18s}{best[0]:12,.0f}{mid:9,.0f}{n:3d}{p['tokens_per_s']:9,.0f}{math.exp(e):10.2f}   {best[1]} {best[2]}, {best[3]}")
    pairs = [(i, j) for i in range(len(rows)) for j in range(i)]
    print(f"\none machine off by x{math.exp(math.sqrt(sum(e * e for e in errors) / len(errors))):.2f} root mean square, x{math.exp(sum(errors) / len(errors)):.2f} on average")
    same = [r for r in rows if r[2][3].startswith("TensorRT")]
    table = {}
    for label, group in (("all eight", rows), ("the six run with TensorRT-LLM", same)):
        for who, guess in (("engine", lambda r: r[1]["tokens_per_s"]), ("peak FLOP/s alone", lambda r: SHEET[r[0]][0]), ("memory bandwidth alone", lambda r: SHEET[r[0]][1]),
                           ("both, geometric mean", lambda r: math.sqrt(SHEET[r[0]][0] * SHEET[r[0]][1]))):
            right, n, rms = judge(group, guess)
            table[f"{label}: {who}"] = [right, n, rms]
            print(f"  {label:30s} {who:24s} order right in {right:2d} of {n}; a ratio off by x{rms:.2f}, so a gap must exceed {100 * (rms ** 1.645 - 1):3.0f}% for 95% confidence")
    for i, j in pairs:
        if (rows[i][2][0] - rows[j][2][0]) * (rows[i][1]["tokens_per_s"] - rows[j][1]["tokens_per_s"]) <= 0:
            print(f"  wrong: {rows[j][0]} is {rows[j][2][0] / rows[i][2][0]:.2f} times {rows[i][0]}; ours {rows[j][1]['tokens_per_s'] / rows[i][1]['tokens_per_s']:.2f}")
    (HERE / "blind_score.json").write_text(json.dumps({"scores": table, "machines": [{"name": n, "best": b[0], "submitter": b[1], "round": b[2], "software": b[3], "median": m, "results": k, "ours": p["tokens_per_s"]}
                                                       for n, p, b, m, k in rows]}, indent=1) + "\n")


if __name__ == "__main__":
    predict() if sys.argv[1:2] == ["predict"] else score(sys.argv[2:])

"""Tables from runs/*.json: python report.py > tables.md."""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {}
for path in sorted((HERE / "runs").glob("*.json")):
    r = json.loads(path.read_text())
    RUNS[r["chip"], r["model"], r["phase"], r["batch"], r["context"]] = r
MIX = {"gqa": "GQA", "mla": "MLA", "dsa": "DSA", "gdn": "Gated DeltaNet", "kda": "KDA", "mamba2": "Mamba-2"}
CHIPS = ("nw45_vlsr", "nw7_vlsr", "a100")
CONTEXTS = (4096, 32768, 131072)
CIRCUIT = {"compute:mxu": "matrix arrays", "compute:vpu": "vector lanes", "compute:sm_tensor": "tensor cores", "memory:local": "local SRAM",
           "memory:sram": "global SRAM", "memory:hbm": "HBM", "gemm_stream": "HBM", "link:logic_controller_to_bank": "memory bus",
           "link:hbm_attachment": "HBM link", "memory_completion": "memory tail", "kernel_fixed": "kernel start",
           "attention_blocks": "tensor cores", "memory:l2": "L2", "logic_ingress:mxu": "array input", "logic_ingress:vpu": "vector input", "compute:sm_vector": "vector units"}


def get(*key):
    return RUNS.get(key)


def rate(r):
    if r is None:
        return "."
    if not r["tokens_per_s"]:
        e = r["error"] or ""
        return "not priced" if "index_scores" in e else "no fit" if "fits in no" in e else "error"
    return f"{r['tokens_per_s']:,.0f}"


def circuit(name):
    for k, v in CIRCUIT.items():
        if name.startswith(k):
            return v
    return "vector units" if name.startswith("compute:sm_") else name


def shares(part, n=2):
    out = defaultdict(float)
    for k, v in part["time_s_by_circuit"].items():
        out[circuit(k)] += v
    total = sum(out.values()) or 1
    return ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(out.items(), key=lambda kv: -kv[1])[:n])


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")
    print()


def main():
    print("# Mixer study: every table\n\nWritten by `report.py` from `runs/*.json`. Modelled, 25 C. \"no fit\": the caches, weights and activations exceed the "
          "HBM.\n\"not priced\": the engine holds the DSA index's whole score matrix, which a blocked kernel would not; no number is given.\n")
    for phase, batches in (("decode", (1, 16, 64)), ("prefill", (1, 16))):
        for chip in CHIPS:
            for b in batches:
                if not any(get(chip, m, phase, b, s) for m in MIX for s in CONTEXTS):
                    continue
                print(f"## {phase}, {chip}, batch {b}\n")
                rows = []
                for m, label in MIX.items():
                    names = [(chip, label)] + ([(chip + "+folds", label + ", key blocks overlapped")] if m == "gqa" else [])
                    for c, text in names:
                        if not any(get(c, m, phase, b, s) for s in CONTEXTS):
                            continue
                        cells = [text]
                        for s in CONTEXTS:
                            r = get(c, m, phase, b, s)
                            cells.append(rate(r) if not (r and r["tokens_per_s"]) else
                                         f"{rate(r)}; {r['energy_j_per_token'] or 0:.3g} J; {shares(r['mixer'], 1)}")
                        rows.append(cells)
                table(["mixer in every layer", *(f"{s // 1024}k: tok/s; J/token; what binds the mixer" for s in CONTEXTS)], rows)
    print("## Mixer alone, one decode step at batch 16\n")
    rows = []
    for chip in CHIPS:
        for m, label in MIX.items():
            for s in (4096, 32768):
                r = get(chip, m, "decode", 16, s)
                if r and r["tokens_per_s"]:
                    x = r["mixer"]
                    e = x["switching_energy_j"]
                    top = sorted(e.items(), key=lambda kv: -kv[1])[:2]
                    rows.append([chip, label, f"{s // 1024}k", f"{x['time_s'] * 1e3:.2f}", f"{x['time_s'] / r['step']['time_s']:.0%}", f"{x['hbm_bytes'] / 1e9:.2f}",
                                 shares(x, 3), ", ".join(f"{k} {v / (sum(e.values()) or 1):.0%}" for k, v in top)])
    table(["chip", "mixer", "context", "ms", "of the step", "HBM GB", "time bound by", "switching energy, largest"], rows)
    print("## One block swapped in Qwen3.5-2B, decode at 4k, tok/s\n")
    names = {"qwen3_5_2b": "as released", "moe": "8 of 128 experts, same active parameters", "hc4": "4 hyper-connection streams", "mhc4": "4 mHC streams",
             "loop2": "12 layers stored, run twice"}
    table(["change", *(f"{c}, batch {b}" for c in CHIPS for b in (1, 16, 64))],
          [[label, *(rate(get(c, m, "decode", b, 4096)) for c in CHIPS for b in (1, 16, 64))] for m, label in names.items()])
    print("## Released models as they are, decode, batch 16\n")
    real = {"qwen3_8b": "Qwen3-8B: dense, GQA", "muse_glimmer_30b": "Muse-Glimmer-30B: dense, 16:1 GQA, sliding windows", "qwen3_5_2b": "Qwen3.5-2B: dense, GDN + GQA",
            "qwen4_35b_a3b": "Qwen4-35B-A3B: MoE, GDN + sparse attention, 4 streams", "inkling_2_mini": "Inkling-2-Mini: MoE, 24 layers looped 3 times",
            "nemotron_cascade3_30b_a3b": "Nemotron-Cascade-3: MoE, Mamba-2 + GQA", "glm5_3_flash": "GLM-5.3-Flash: MoE, KDA + DSA, mHC",
            "deepseek_v4_1_flash": "DeepSeek-V4.1-Flash: MoE, compressed attention, mHC", "kimi_k3_1_pro": "Kimi-K3.1-Pro: MoE, KDA + DSA"}
    rows = []
    for m, label in real.items():
        for chip in ("nw45_vlsr", "a100"):
            a, z = get(chip, m, "decode", 16, 4096), get(chip, m, "decode", 16, 32768)
            if a is None and z is None:
                continue
            star = " *" if (a or z)["enlarged_memory"] else ""
            ok = a if a and a["tokens_per_s"] else None
            per = (lambda r: f"{r['step']['time_s'] / 16 * 1e3:.3g}" if r and r["tokens_per_s"] else rate(r))
            rows.append([label + star, chip, per(a), per(z), (f"{ok['energy_j_per_token']:.3g}" if ok['energy_j_per_token'] else "not given") if ok else "", f"{ok['step']['hbm_bytes'] / 16 / 1e9:.2f}" if ok else "",
                         f"{ok['mixer']['time_s'] / ok['step']['time_s']:.0%}" if ok else "", shares(ok["step"], 3) if ok else ""])
    table(["model", "chip", "ms per token, 4k", "32k", "J per token, 4k", "HBM GB per token", "mixers' share", "time bound by, 4k"], rows)
    print("`*` larger than one chip's memory: priced with the HBM enlarged at the same bandwidth, so a cost of the architecture and not a machine.\n")
    print("## Qwen4-35B-A3B, one setting changed\n")
    q4 = {"qwen4_35b_a3b": "as released", "q4_hc1": "4 residual streams to 1", "q4_all_attn": "all sparse attention", "q4_all_gdn": "all Gated DeltaNet",
          "q4_moe_coarse": "128 experts of 1,024, 4 used", "q4_moe_fine": "512 experts of 256, 16 used", "q4_vocab152k": "vocabulary 248k to 152k"}
    for chip in ("nw45_final", "nw45_vlsr"):
        rows = []
        for m, label in q4.items():
            cells = [label]
            for s in (4096, 32768):
                for b in (1, 16):
                    r, base = get(chip, m, "decode", b, s), get(chip, "qwen4_35b_a3b", "decode", b, s)
                    cells.append(rate(r) if not (r and base and r["tokens_per_s"]) else f"{rate(r)} ({r['tokens_per_s'] / base['tokens_per_s'] - 1:+.1%}); "
                                 f"{r['energy_j_per_token']:.4f} J ({r['energy_j_per_token'] / base['energy_j_per_token'] - 1:+.1%}); {shares(r['step'], 1)}")
            rows.append(cells)
        print(f"### {chip}\n")
        table(["change", *(f"{s // 1024}k, batch {b}" for s in (4096, 32768) for b in (1, 16))], rows)


if __name__ == "__main__":
    main()

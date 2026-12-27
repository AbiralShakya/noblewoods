"""Are more ports for partial sums worth anything in training? docs/results/training_ports.md

    python repro/training_ports/run.py run       # resumes; JOBS workers, 2 unless told
    python repro/training_ports/run.py           # the tables, here and in the page

The pair of docs/results/fair_baseline.md: eleven 64x64 arrays with 32 and with 64 ports, nothing else different. One sequence of 4,096 tokens, BF16, the first four layers. Each product is planned with its
activation function (``fused``, as published) and in the faster of the two forms (``faster``); its sums stay beside the arrays or may also live in the shared SRAM. Simulations; no chip exists."""
import importlib.util
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("headline", ROOT / "repro/headline_everywhere/run.py")
pair = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pair)
MODELS = {"qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer 30B", "qwen4_35b_a3b": "Qwen4-35B-A3B"}
WAYS = [("fused", "any"), ("faster", "any"), ("faster", "beside")]
PHASE = {"forward": "train_fwd", "backward": "train_bwd"}


def one(job):
    import yaml
    from vlsr import export
    from vlsr.study import _files, _installed
    model, work, epilogue, home, ports = job
    study = dict(zip((32, 64), pair.pair(model, users=1, context=4096, work=work, layers=4)))[ports]
    row = dict(model=model, work=work, epilogue=epilogue, sums=home, ports=ports)
    try:
        with tempfile.TemporaryDirectory() as tmp, _installed(study):
            chip, model_file = _files(study, Path(tmp))
            spec = yaml.safe_load(Path(chip).read_text())
            spec.setdefault("choices", {})["epilogue"] = epilogue
            if home == "beside":
                spec["compute"]["arrays"]["sums_in"] = "beside"
            path = Path(tmp) / "chip_stated.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            report, found = export.capture(model_file, str(path), phase=PHASE[work], batch=1, context=4096)
    except Exception as error:                 # what does not fit is an answer
        return {**row, "refused": re.sub(r"'[^']*/", "'", f"{type(error).__name__}: {error}")[:200]}
    waits = {}
    for op in found["report"]["ops"]:
        kind = ":".join(op["bound_by"].split(":")[:2])
        waits[kind] = waits.get(kind, 0.0) + op["time_s"]
    return {**row, "step_s": report["summary"]["step_time_s"], "step_j": report["summary"]["step_energy_j"], "waits_s": waits,
            "hbm_bytes": sum(b.get("bytes_per_step") or 0 for b in report["boundaries"] if b["name"] == "hbm")}


def run():
    held = HERE / "points.json"
    rows = json.loads(held.read_text()) if held.exists() else []
    name = lambda r: tuple(r[k] for k in ("model", "work", "epilogue", "sums", "ports"))
    done = {name(r) for r in rows}
    jobs = [(m, w, e, s, p) for m in MODELS for w in PHASE for e, s in WAYS for p in (32, 64) if (m, w, e, s, p) not in done]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 2))) as pool:
        for f in as_completed([pool.submit(one, j) for j in jobs]):
            rows.append(f.result())
            print({k: v for k, v in rows[-1].items() if k != "waits_s"}, flush=True)
            held.write_text(json.dumps(sorted(rows, key=lambda r: tuple(map(str, name(r)))), indent=1) + "\n")


def table(rows):
    get = {(r["model"], r["work"], r["epilogue"], r["sums"], r["ports"]): r.get("step_s") for r in rows}
    out = ["| | Pass, four layers | Fused, as published: s with 32 and 64 ports | Times as fast | Each product in its faster form | Times as fast | The same, sums beside the arrays only | Times as fast | 32 ports, faster form over fused |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, said in MODELS.items():
        for w in PHASE:
            cells = []
            for e, s in WAYS:
                a, b = get.get((m, w, e, s, 32)), get.get((m, w, e, s, 64))
                cells += [f"{a:.2f}, {b:.2f}", f"**{a / b:.2f}**"] if a and b else ["does not fit", ""]
            old, new = get.get((m, w, "fused", "any", 32)), get.get((m, w, "faster", "any", 32))
            out.append(f"| {said if w == 'forward' else ''} | {w} | " + " | ".join(cells) + f" | {old / new:.2f} |" if old and new else f"| {said if w == 'forward' else ''} | {w} | " + " | ".join(cells) + " | |")
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    rows = json.loads((HERE / "points.json").read_text())
    page = ROOT / "docs/results/training_ports.md"
    if page.exists():
        page.write_text(re.sub(r"(<!-- table:passes -->\n\n).*?(\n\n<!-- end -->)", lambda m: m[1] + table(rows) + m[2], page.read_text(), flags=re.S))
    print(table(rows))

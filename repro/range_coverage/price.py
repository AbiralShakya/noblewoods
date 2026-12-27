"""Price the held-out setups with today's engine and keep what their ranges need: each step's seconds by boundary, its joules by
component, and how each part is built. Reads no measurement. Writes steps.json.   python repro/range_coverage/price.py [jobs]"""
import hashlib
import json
import re
import shlex
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EAGER = "examples/systems/calibrated/a100_train_eager.yaml"


def table(report, kinds):
    """As vlsr.compare.price: distinct rows of seconds by boundary, the part no boundary explains last, and how often each comes."""
    columns = sorted({k for o in report["ops"] for k in o["terms_s"] if k in kinds})
    rows, late = np.zeros((len(report["ops"]), len(columns))), np.zeros(len(report["ops"]))
    for i, o in enumerate(report["ops"]):
        for k, v in o["terms_s"].items():
            if k in kinds:
                rows[i, columns.index(k)] = v
        late[i] = max(0.0, o["time_s"] - rows[i].max(initial=0.0))
    found, count = np.unique(np.column_stack([rows, late]).round(12), axis=0, return_counts=True)
    return columns, found.tolist(), count.tolist()


def keep(name, hw, report):
    from vlsr import compare as c
    kinds = c._kinds(hw)
    columns, rows, count = table(report, kinds)
    short = lambda text: hashlib.sha256(text.encode()).hexdigest()[:10]
    return name, {"step_s": report["step_time_s"], "columns": columns, "kinds": {k: [kinds[k][0], short(kinds[k][1])] for k in columns}, "table": rows, "count": count,
                  "tokens": report.get("tokens_per_step"), "energy_j": report.get("chip_energy_j"),
                  "energy": {k: [float(v), c._energy_kind(k, kinds), short(c._energy_built(k, kinds))] for k, v in (report.get("energy_by_component") or {}).items()}}


def command(job):
    """One stored `vlsr run` command, run in this process so that every operation can be read."""
    name, text = job
    import importlib
    cli, r = importlib.import_module("vlsr.cli"), importlib.import_module("vlsr.run")
    caught = {}
    if name.startswith("c28"):                       # rule E of a100_published/RULES.md: a width that divides by 4; the stored config is the one of the other cases
        wide = Path(tempfile.mkdtemp()) / "mpt7.json"
        wide.write_text(json.dumps({**json.loads((ROOT / "repro/a100_published/cfg/mpt7.json").read_text()), "intermediate_size": 10924}))
        text = text.replace("repro/a100_published/cfg/mpt7.json", str(wide))
    real, compiled = r.run, r._compile_hardware

    def hardware(*a, **k):
        caught["hw"] = compiled(*a, **k)
        return caught["hw"]

    def run(*a, **k):
        out = real(*a, **k)
        caught["out"] = out["results"][0]
        return out
    r.run, r._compile_hardware = run, hardware
    try:
        cli._cmd_run(cli.build_parser().parse_args(shlex.split(text)[1:]), cli._Reply())
        if "report" not in caught["out"]:
            return name, {"refused": str(caught["out"].get("error"))[:200]}
        return keep(name, caught["hw"], caught["out"]["report"])
    except (Exception, SystemExit) as e:
        return name, {"refused": f"{type(e).__name__}: {e}"[:200]}
    finally:
        r.run, r._compile_hardware = real, compiled


def jobs():
    out = {}
    for tag, folder in (("", "a100_published"), ("", "a100_published_2")):
        out.update({tag + k: v for k, v in json.loads((ROOT / "repro" / folder / "commands.json").read_text()).items()})
    serve = "vlsr run --json --hw examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml --model {m} --phase decode --batch {b} --seq {s} --mapper analytic --exclude-terms launch"
    for p in json.loads((ROOT / "data/validation/a100_vllm_graph.json").read_text())["sets"]:
        for x in p["points"]:
            out[f"vllm {x['batch']}x{x['context']}"] = serve.format(m="qwen3_5_2b", b=x["batch"], s=x["context"])
    train = "vlsr run --json --hw " + EAGER + " --model {m} --phase {p} --batch {b} --seq {s} --mapper analytic --exclude-terms launch --build execution_style=eager --set memory.hbm.capacity=1000GB"
    for x in json.loads((ROOT / "data/validation/a100_training_steps.json").read_text())["points"]:
        for phase, what in (("train_fwd", "forward"), ("train_bwd", "backward"), ("optimizer --optimizer adamw", "adamw"), ("optimizer --optimizer muon", "muon")):
            out[f"train {x['model']} {x['batch']}x{x['context']} {what}"] = train.format(m=x["model"], p=phase, b=x["batch"], s=x["context"])
    return out


def timed(job):
    began = time.time()
    name, found = command(job)
    return name, found, time.time() - began


if __name__ == "__main__":
    path = HERE / "steps.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    size = lambda text: int(re.search(r"--batch (\d+)", text)[1]) * int(re.search(r"--seq (\d+)", text)[1])
    todo = sorted(((k, v) for k, v in jobs().items() if k not in done), key=lambda j: ("--phase decode" not in j[1], size(j[1])))       # a long prompt takes minutes: last
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for f in as_completed([pool.submit(timed, j) for j in todo]):
            name, found, took = f.result()
            done[name] = found
            path.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(done[k])}" for k in sorted(done)) + "\n}\n")
            print(f"{name:44s}{took:6.1f} s  {found.get('refused', '')}", flush=True)

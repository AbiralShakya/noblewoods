"""Every setting of the workbench moved alone, by the engine and by the estimate: docs/results/workbench_settings.md. About four minutes on 16 cores.

    python repro/workbench/settings_alone.py [FILE.json]"""
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vlsr import workbench as W  # noqa: E402

ROOM = {"shared.size": 4}                       # so that there is room for more of something
_runs, _turns, _here = {}, {}, threading.Lock()


def engine(q):
    """One engine run in a process of its own, once for each question."""
    key = json.dumps(q, sort_keys=True)
    with _turns.setdefault(key, threading.Lock()):
        if key not in _runs:
            done = subprocess.run([sys.executable, "-m", "vlsr.workbench"], input=key, capture_output=True, text=True, cwd=ROOT)
            _runs[key] = json.loads(done.stdout.strip().splitlines()[-1])
        return _runs[key]


def jobs():
    now = W.values(W.base_file(W.DEFAULT["chip"]))
    for k in W.KNOBS:
        id = k["id"]
        if k["kind"] == "gain":
            continue
        base = ROOM if id != "shared.size" else {}
        up = W._step_up(k, {**now, **base}[id])
        down = [] if k["kind"] == "factor" or isinstance(now[id], str) else W._smaller(id, now[id])[:1]
        for value in (up if up is not None else k["choices"][-2], *down):
            yield id, value, {"set": {**base, id: value}, "compare": {"set": base}}
    for phase, model, context in (("prefill", "qwen4_35b_a3b", 4096), ("forward", "qwen3_0p6b", 2048), ("backward", "qwen3_0p6b", 2048), ("training", "qwen3_0p6b", 2048), ("forward", "qwen4_35b_a3b", 2048)):
        yield f"{phase} {model}", 512, {"phase": phase, "model": model, "users": 1, "context": context, "set": {"local.ports": 512}}


def moved(table):
    return {r["id"]: round(r["ratio"], 4) for r in table["rows"] if abs(r["ratio"] - 1) > 5e-4}


def one(job):
    id, value, state = job
    with _here:                                 # compiling a chip swaps functions of the engine: one at a time in a process
        estimate = W.estimate(state)
        s, (of, base), spec, refused = W.prepared(state)
    if refused:
        return {"setting": id, "to": value, "refused": refused[0]}
    a, b = (engine(W.request(x, y)) for x, y in ((of, base), (s, spec)))
    if not (a["ok"] and b["ok"]):
        return {"setting": id, "to": value, "refused": a.get("reason") or b.get("reason")}
    with _here:
        table = W.table(s, W.named(W.request(of, base), a), W.named(W.request(s, spec), b), base, spec, "simulation", of)
    return {"setting": id, "to": value, "engine": moved(table), "estimate": moved(estimate) if estimate["ok"] else estimate["reason"]}


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(one, jobs()))
    for row in found:
        print(json.dumps(row))
    if sys.argv[1:]:
        Path(sys.argv[1]).write_text(json.dumps(found, indent=1) + "\n")

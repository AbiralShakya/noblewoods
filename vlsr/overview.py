"""The rows of the app's Overview: one evaluated design at one batch, and the finished rows that ship so that the table does not wait for the engine.

    python -m vlsr.overview build        every listed chip on every bundled model, generating text, 4,096 tokens of context, batches 1, 4, 16 and 64

As in ``vlsr.stack.answers``: ``files.json`` names every file read while the rows were made with its hash, and a row is used only while all of them are as they were.
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from vlsr.known_errors import known_error
from vlsr.stack import answers as kept

FOLDER = Path(__file__).resolve().parent / "overview_answers"
PHASE, CONTEXT, BATCHES, TP = "decode", 4096, [1, 4, 16, 64], 4
# The server and this file hand the rows on. What a row says comes from the engine, ui_engine and point_of below, whose text is hashed on its own.
CARRIERS = ("vlsr/ui_server.py", "vlsr/stack/__init__.py", "vlsr/overview.py", "vlsr/stack/answers.py")
_read: Dict[str, Any] = {}


def point_of(res: Dict[str, Any], cid: str, cname: str, cshort: str, b: int, cyaml: str) -> Dict[str, Any]:
    """One evaluated design as the table and the chart take it."""
    h = res.get("headline") or {}
    raw = res.get("raw_summary") or {}
    snap = raw.get("snapshot") or {}
    eb = res.get("energy_breakdown") or []
    def share(*kinds):
        return sum(r["share_pct"] for r in eb if r["kind"] in kinds)

    mem_pct, comp_pct, static_pct = share("memory"), share("compute"), share("static", "idle")
    tps = h.get("tokens_per_s")
    power = h.get("power_w")
    system_power = h.get("system_power_w")
    area = h.get("die_area_mm2")
    # One scope, set by the summary: the chips that run the model. The box they sit in is reported beside the row (installed_*).
    active = h.get("chips") or snap.get("chips") or h.get("installed_chips")
    energy = h.get("energy_j_per_token")
    system_area = area * active if area and active else None
    chain = res.get("binding_chain") or []
    top_leg = chain[0]["label"] if chain else None
    return {
        "chip_id": cid,
        "chip_name": cname,
        "chip_short": cshort,
        "batch": b,
        "feasible": bool(res.get("feasible", False)),
        "refusal_reason": res.get("refusal_reason"),
        "infeasible_reason": res.get("infeasible_reason"),
        "infeasible_category": res.get("infeasible_category"),
        "formats": res["precision"]["text"] if res.get("feasible") else None,
        "memory_note": raw.get("memory_note"),
        "sampler_note": raw.get("sampler_note"),
        "caution": list(known_error(cid) or ()) or None,
        "throughput_tps": tps,
        "interactivity_tps": (tps / b) if (tps is not None and b > 0) else None,
        "step_time_ms": h.get("step_time_ms"),
        "tok_s_per_w": (tps / system_power) if (tps is not None and system_power and system_power > 0) else None,
        "tok_s_per_mm2": (tps / system_area) if (tps is not None and system_area) else None,
        "system_area_mm2": system_area,
        "energy_j_per_token": energy,
        "installed_power_w": h.get("installed_power_w") or system_power,
        "installed_energy_j_per_token": h.get("installed_j_per_token") or energy,
        "cost_per_m_tok": h.get("cost_per_million_tokens_usd"),
        "energy_mem_pct": round(mem_pct, 1) if eb else None,
        "energy_compute_pct": round(comp_pct, 1) if eb else None,
        "energy_static_pct": round(static_pct, 1) if eb else None,
        "power_w": power,
        # The chips that run the model, the scope of energy_j_per_token: energy × throughput = system_power_w.
        "system_power_w": system_power,
        "installed_chips": h.get("installed_chips"),
        "power_on_die_w": snap.get("power_on_die_w"),
        "power_density_w_mm2": snap.get("power_density_w_mm2"),
        "max_w_per_mm2": snap.get("max_w_per_mm2"),
        "cooling_limit_c": snap.get("cooling_limit_c"),
        "thermal_status": h.get("thermal_status"),
        "thermal_label": h.get("thermal_label"),
        "throttle_factor": snap.get("throttle_factor"),
        "freq_ghz": snap.get("freq_ghz"),
        "chips": snap.get("chips"),
        "memory_bw_gb_s": snap.get("memory_bw_gb_s"),
        "memory_cap_gb": snap.get("memory_cap_gb"),
        "memory_tech": snap.get("memory_tech"),
        "area_breakdown": snap.get("area_breakdown"),
        "die_area_mm2": area,
        "binding_label": top_leg,
        "config_yaml": cyaml,
    }


def _own_text() -> str:
    import hashlib
    import inspect
    return hashlib.sha256(inspect.getsource(point_of).encode()).hexdigest()


def current() -> bool:
    try:
        made = json.loads((FOLDER / "files.json").read_text())
    except (OSError, ValueError):
        return False
    return made["mapper"] == kept._mapper() and made["point_of"] == _own_text() and kept.unchanged(made["files"])


def find(chip: str, model: str, phase: str, context: int, batches: List[int], tp: int) -> Optional[List[Dict[str, Any]]]:
    """The finished rows of a design, or None: then the engine runs."""
    path = FOLDER / f"{model}.json.gz"
    if phase != PHASE or context != CONTEXT or tp != TP or not set(batches) <= set(BATCHES) or "/" in model or not path.is_file() or kept.other_settings() or not current():
        return None
    try:
        stamp = path.stat().st_mtime_ns
        if _read.get(model, (None,))[0] != stamp:
            _read[model] = stamp, json.loads(gzip.decompress(path.read_bytes()))
        rows = {p["batch"]: p for p in _read[model][1].get(chip, [])}
    except (OSError, ValueError):
        return None
    return [dict(rows[b]) for b in batches] if all(b in rows for b in batches) else None


def _traced(chip: str, model: str) -> Dict[str, Any]:
    """The rows of one design as the server makes them, evaluated in this process so that every file it reads is seen."""
    seen = kept.watch()
    from starlette.testclient import TestClient

    from vlsr import ui_engine, ui_server
    # The server sends the batches from threads, and an evaluation swaps functions of the engine for the chip's own corrections while it runs. Two at once in one process would
    # correct a design several times; the server's workers are processes with one task each.
    alone = threading.Lock()

    class Here(ui_engine.Engine):
        def _dispatch(self, task):
            try:
                with alone:
                    result = task.fn(*task.args, **task.kwargs)
            except Exception as error:
                self._resolve(task, error=error)
            else:
                self._resolve(task, result=result)

    with TestClient(ui_server.create_app(hosted=False, engine=Here(workers=1)), base_url="http://localhost") as client:
        said = client.post("/api/frontier", json={"model": model, "phase": PHASE, "context": CONTEXT, "batches": BATCHES, "chips": [chip], "tp": TP}).json()
    return {"points": said["series"][0]["points"], "files": {k: v for k, v in kept.files(seen).items() if k not in CARRIERS and not k.startswith("vlsr/ui_static/")}}


def build(models: List[str] = (), workers: int = 4) -> int:
    from concurrent.futures import ThreadPoolExecutor

    from vlsr import ui_engine

    every = sorted(m["id"] for m in ui_engine.MODELS)
    old = json.loads((FOLDER / "files.json").read_text())["files"] if models and current() else None          # some models only: the others stay
    chips = [p["id"] for p in ui_engine.all_presets() if p["status"] != "template" and p["llm_ready"]]
    jobs = [(c, m) for m in every if not models or m in models for c in chips]
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("VLSR_")}, "HF_HUB_OFFLINE": "1", "VLSR_TILE_WORKERS": "1"}

    def one(job):
        run = subprocess.run([sys.executable, "-m", "vlsr.overview", "trace", *job], capture_output=True, text=True, env=env)
        try:
            found = json.loads(run.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            found = None
            print(*job, (run.stderr.strip().splitlines() or ["no answer"])[-1][:300], flush=True)
        print(*job, "kept" if found else "failed", flush=True)
        return job, found

    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "files.json").unlink(missing_ok=True)         # nothing is used while they are made
    with ThreadPoolExecutor(workers) as pool:
        found = [(job, f) for job, f in pool.map(one, jobs) if f]
    files: Dict[str, str] = dict(old or {})
    by_model: Dict[str, Dict[str, Any]] = {}
    for (chip, model), f in found:
        by_model.setdefault(model, {})[chip] = f["points"]
        for name, was in f["files"].items():
            if files.setdefault(name, was) != was:
                raise SystemExit(f"{name} changed while the rows were made: build them again")
    if old is None:
        for path in FOLDER.glob("*.json.gz"):
            path.unlink()
    for model, rows in by_model.items():
        (FOLDER / f"{model}.json.gz").write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
    (FOLDER / "files.json").write_text(json.dumps({"mapper": kept._mapper(), "point_of": _own_text(), "files": dict(sorted(files.items()))}, indent=1) + "\n")
    print(sum(map(len, by_model.values())), "designs on", len(by_model), "models,", len(files), "files")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["trace"]:
        from vlsr.overview import _traced as traced       # the module the server imports, not this copy
        print(json.dumps(traced(*sys.argv[2:4])))
    elif sys.argv[1:2] == ["build"]:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("models", nargs="*")
        options = parser.parse_args(sys.argv[2:])
        raise SystemExit(build(options.models, options.workers))
    else:
        print(__doc__)

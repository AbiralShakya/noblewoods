"""One engine run for the Circuits tab. Reads a request as JSON on stdin and prints the answer as one JSON line.

    {"spec": <chip YAML>, "model": <bundled id or config.json path>, "phase": "decode", "batch": 16, "context": 4096}

``phase`` is decode, prefill, train_fwd or train_bwd (with ``architecture``, also train: forward, backward and optimizer). With ``chips`` above 1 the answer also has ``rack`` (vlsr.rack on this
chip's step). Dies are held at 25 C, as the page says, so no thermal solver is needed.

More keys are optional, and without them the answer is as it always was (``vlsr.split_step``, docs/design/architecture_view.md):

    "architecture": true     adds ``architecture``: every distinct layer kind, operation by operation, forward and backward. A model too large for the
                             chip is then priced as if the chip had enough memory, and ``architecture.memory`` says so
    "formats": "released"    number formats of the checkpoint, tensor by tensor, in place of the chip file's
    "chip": "nvidia_b200"    a hardware preset by name, in place of ``spec``
    "optimizer": "muon"      for the training phases: adamw (default), muon, sgdm or lion
    "recompute": "layers"    with phase train: keep only what crosses from layer to layer, and run each layer's forward operations again before its backward pass
    "lookup": "host"         n-gram lookup tables in host memory (or "nvme"), as servers keep them: their reads start with the step and hide behind the layers before
    "host_link": {"bytes_per_s": 31.5e9}   for a chip whose host link no preset states; without it such a chip is refused, and the reason says what it would need

With ``chips`` above 1 and ``architecture``, ``formats``, or a ``strategy`` of ep_tp or pp_ep_tp (with ``group`` and ``stages``), ``split`` holds each chip's own
simulated share of the model.
"""
from __future__ import annotations

import collections
import contextlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import yaml

PHASES = ("decode", "prefill", "train_fwd", "train_bwd")


def _geometry(result: Dict[str, Any], hw_rows: Dict[str, Any]) -> Dict[str, Any]:
    hw = result.get("hardware") or {}
    fields = (hw.get("input_evidence") or {}).get("fields") or {}

    def area(key):
        return (fields.get(key) or {}).get("value")

    dies = []
    for d in hw.get("dies") or []:
        b = d.get("placement_budget") or {}
        dies.append({"name": d["name"], "role": d.get("role"), "area_mm2": d.get("area_mm2"), "count": d.get("count", 1),
                     "sram_mm2": b.get("on_die_mm2"), "controller_mm2": b.get("controller_core_mm2"), "used_mm2": b.get("die_used_mm2"),
                     "tiers": b.get("on_die_tiers"), "bond_windows": len(b.get("bond_windows") or []),
                     "sides": {s: [p.get("outside_outline_mm") for p in ports] for s, ports in (b.get("sides") or {}).items()}})
    links = {k: {f: v.get(f) for f in ("kind", "pitch_um", "gbps_per_mm", "reach_mm", "reference_route_mm")} for k, v in (hw.get("attachments") or {}).items()}
    return {"dies": dies, "mxu_mm2": area("compute.mxu.area_mm2"), "vpu_mm2": area("compute.vpu.area_mm2"), "links": links}


def _operations(result: Dict[str, Any]) -> Dict[str, Any]:
    """The step's operations, one row per kind of layer operation, and the layers in order."""
    rows, layers = collections.OrderedDict(), collections.OrderedDict()
    for op in (result.get("report") or {}).get("ops") or []:
        name = op["name"]
        short = re.sub(r"\d+", "#", re.sub(r"^L\d+\.", "", name))
        hbm = (op.get("bytes_by_level") or {}).get("hbm") or 0.0
        t, e = op.get("time_s") or 0.0, op.get("energy_j") or 0.0
        r = rows.setdefault(short, {"name": short, "kind": op.get("kind"), "count": 0, "time_s": 0.0, "energy_j": 0.0, "hbm_bytes": 0.0,
                                    "flops": 0.0, "terms_s": {}, "bound": collections.Counter()})
        r["count"] += 1
        r["time_s"] += t
        r["energy_j"] += e
        r["hbm_bytes"] += hbm
        r["flops"] += op.get("flops") or 0.0
        for term, seconds in (op.get("terms_s") or {}).items():
            r["terms_s"][term] = r["terms_s"].get(term, 0.0) + (seconds or 0.0)
        r["bound"][str(op.get("bound_by"))] += t
        found = re.match(r"^L(\d+)\.", name)
        key = int(found.group(1)) if found else (-1 if not layers else 10_000)
        lay = layers.setdefault(key, {"layer": key, "time_s": 0.0, "energy_j": 0.0, "hbm_bytes": 0.0, "ops": []})
        lay["time_s"] += t
        lay["energy_j"] += e
        lay["hbm_bytes"] += hbm
        if len(lay["ops"]) < 80:
            lay["ops"].append([re.sub(r"^L\d+\.", "", name), round(t * 1e6, 4), str(op.get("bound_by"))])
    for r in rows.values():
        r["bound_by"] = r.pop("bound").most_common(1)[0][0]
    return {"by_name": sorted(rows.values(), key=lambda r: -r["time_s"]), "layers": list(layers.values())}


def _own_step(q: Dict[str, Any], model: str, chip: str, training: bool) -> Dict[str, Any]:
    """The one-chip step through ``vlsr.split_step``: (report, result, edit, rack split or None)."""
    from vlsr import split_step
    from workloads.hf import load_config
    build = {"optimizer": q["optimizer"], **({"muon_ns_iterations": 5} if q["optimizer"] == "muon" else {})} if training and q.get("optimizer") else None
    if q.get("chip") and q["phase"] == "decode":        # what a server runs on a GPU; the builder's default suits a dataflow chip (docs/GPU_SAMPLER.md)
        build = {**(build or {}), "sampling_implementation": "gumbel_max"}
    point = dict(phase=q["phase"], batch=q["batch"], context=q["context"], build=build, options=None, precision=None)
    edit = split_step.StepEdit(formats=q.get("formats"), recompute=q.get("recompute"), train_format=q.get("train_format"), train_table=q.get("train_table"), lookup=q.get("lookup"), host_link=q.get("host_link"))
    report, result = split_step._simulate(model, chip, edit, point)
    split = None
    if q.get("chips", 1) > 1:
        split = split_step.split_rack(model, chip, chips=q["chips"], split=q.get("strategy", "ep_tp"), group=q.get("group", 8), stages=q.get("stages", 1),
                                      topology=q.get("topology", "nvl72"), algorithm=q.get("algorithm", "ring"), formats=q.get("formats"),
                                      **{k: point[k] for k in ("phase", "batch", "context", "build")})
    return {"report": report, "result": result, "edit": edit, "split": split, "config": load_config(model)}


def answer(q: Dict[str, Any]) -> Dict[str, Any]:
    import vlsr.accuracy
    import vlsr.asserted
    from vlsr import roofline, ui_engine
    vlsr.asserted.sensitivities = lambda *a, **k: {}          # one-at-a-time reruns this page does not show

    own = bool(q.get("architecture") or q.get("formats") or q.get("recompute") or q.get("train_format") or q.get("train_table") or q.get("lookup") or q.get("strategy") in ("ep_tp", "pp_ep_tp"))
    spec = yaml.safe_load(q["spec"]) if not q.get("chip") else {}
    if not isinstance(spec, dict):
        raise ValueError("The chip file must be a YAML mapping.")
    if q["phase"] not in PHASES + (("train",) if own else ()):
        raise ValueError(f"phase is one of {', '.join(PHASES)}")
    if not own or str(spec.get("base", "")).startswith("design:"):         # a preset's thermal model is its own
        spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    listed = next((m["path"] for m in getattr(ui_engine, "MODELS", []) if isinstance(m, dict) and m.get("id") == q["model"]), None)
    model = str(ui_engine.repo_root() / listed) if listed else model_path(q["model"])           # listed from the repository's root, wherever the app was started
    seen, inner = [], roofline._evaluate_one

    def watch(*a, **k):
        out = inner(*a, **k)
        seen.append(out[1])
        return out

    roofline._evaluate_one = watch
    from vlsr.ideas.circuits import _without_ranges          # the page shows no range, and the replays for one take as long as the step
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr), _without_ranges():
        path = Path(tmp) / "chip.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        if own:
            config = Path(model) / "config.json"
            step = _own_step(q, str(config if config.is_file() else model), q.get("chip") or str(path), q["phase"].startswith("train"))
            one, rack = step["report"], None
            seen.append(step["result"])
        else:
            one = roofline.roofline_report(model, str(path), phase=q["phase"], batch=q["batch"], context=q["context"])
        rack = None
        if not own and q.get("chips", 1) > 1:
            config = Path(model) / "config.json"             # vlsr.rack reads the file, not its folder
            with vlsr.accuracy.network(spec):
                rack = roofline.rack_report(one, str(config if config.is_file() else model), chips=q["chips"], topology=q["topology"], strategy=q["strategy"], algorithm=q["algorithm"])
    result = seen[-1] if seen else {}
    keep = ("name", "level", "present", "bytes_per_step", "bandwidth_bytes_per_s", "energy_per_bit_j", "time_floor_s", "actual_time_s", "actual_energy_j",
            "evidence", "note")
    rows = [{k: b.get(k) for k in keep} for b in one["boundaries"]]
    units = [{k: c.get(k) for k in ("unit", "flops_per_step", "peak_flops_per_s", "energy_per_op_j", "time_floor_s", "actual_time_s", "actual_energy_j", "evidence")}
             for c in one["compute"]]
    levels = [{k: v.get(k) for k in ("name", "capacity_bytes", "reserved_bytes", "used_bytes")} for v in (result.get("report") or {}).get("levels") or []]
    out = {"ok": True, "request": {k: q[k] for k in ("model", "phase", "batch", "context")}, "phase": q["phase"], "tokens_per_step": one["tokens_per_step"], "summary": one["summary"], "boundaries": rows, "compute": units,
           "levels": levels, "background": one["background"], "geometry": _geometry(result, {}), "operations": _operations(result),
           "process": (one.get("hooks") or {}).get("process")}
    from vlsr.design import missing_mapper_note
    if (note := missing_mapper_note()):
        out["warning"] = note
    if rack:
        out["rack"] = {"summary": rack["summary"], "rack": rack["rack"],
                       "network": [{k: b.get(k) for k in keep} for b in rack["boundaries"] if b["level"] in ("chip_to_chip", "scale_up", "scale_out")]}
    if own:
        out["formats"], out["memory"] = one["hooks"]["precision"], one["hooks"]["split_step"]
        if step["split"]:
            out["split"] = step["split"]
        if q.get("architecture"):
            from vlsr.stack.architecture import architecture
            from vlsr.memory_advice import advise
            out["architecture"] = architecture(step["config"], step["edit"], step["result"], one)
            memory = one["hooks"]["split_step"]
            config = Path(model) / "config.json"
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "chip.yaml"
                path.write_text(yaml.safe_dump(spec, sort_keys=False))
                found = advise(str(config if config.is_file() else model), q.get("chip") or str(path), phase=q["phase"], batch=q["batch"], context=q["context"],
                               build={"optimizer": q["optimizer"]} if q.get("optimizer") else None, capacity_bytes=memory["capacity_bytes"],
                               reserved_bytes=memory["reserved_bytes"], formats=q.get("formats"), lookup=q.get("lookup"),
                               **{k: q.get(k) for k in ("train_format", "train_table", "recompute")})
            out["architecture"]["memory"].update(by_component=found["by_component"], options=found["options"], advice=None if found["fits"] else found["text"])
    return out


def model_path(name: str) -> str:
    """A bundled model by its folder name, or one the workbench imported: ``org/repo@commit`` from its cache, or the full path of a config.json."""
    from vlsr._resources import resource_path
    if "/" in name or "\\" in name:
        from vlsr.model_import import cached_directory, hub_reference
        path = Path(name)
        if path.is_absolute():
            folder = path if path.suffix == ".json" and path.is_file() else None
        else:
            folder = cached_directory(ref) if (ref := hub_reference(name)) else None
        if folder is None:
            raise ValueError(f"{name} is not on this computer. Import it again from the model menu.")
        return str(folder)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
        raise ValueError("Choose one of the bundled models.")
    folder = resource_path("data", "models", name)
    if not (folder / "config.json").is_file():
        raise ValueError(f"{name} is not a bundled model.")
    return str(folder)


def main() -> int:
    from vlsr.stack import finite
    try:
        out = answer(json.loads(sys.stdin.read()))
    except Exception as error:           # a chip the engine refuses: its message is the answer
        out = {"ok": False, "reason": re.sub(r"\s+", " ", str(error)).strip()[:1500] or type(error).__name__}
    print(json.dumps(finite(out), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

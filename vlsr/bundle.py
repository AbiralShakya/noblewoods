"""One experiment as a folder that says what was run, on what, with what, and how to run it again: ``vlsr bundle NAME`` or ``vlsr bundle MODEL CHIP``.

The tables are ``vlsr roofline --data``'s (vlsr/export.py) and ``report.json`` is the roofline report (docs/roofline_schema.md). Added to them:

bundle.json     the experiment, hashes of the chip file, the model configuration and the engine's source, the mappers used, the headline quantities each with its kind,
                energy busy and at the same traffic, area and timing, what is not modelled, and the command that makes it again
sources.csv     every physical input of the chip: value, what it rests on, source
chip.yaml, model.json     the inputs themselves, which ``--check`` runs
README.md       the same on one page

A quantity is one of KINDS. Nothing in a bundle depends on the clock or on the folder VLSR is in, so two runs of one engine give the same files.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml

from vlsr._resources import resource_path

SCHEMA = "vlsr.bundle/1"
KINDS = {"floor": "no schedule of this work on this chip can beat it, given the inputs",
         "estimate": "a formula of ours, from the inputs in sources.csv",
         "simulation": "a circuit or memory simulator",
         "layout": "a placed and routed block",
         "measurement": "hardware that exists"}
TABLES = ("operations.csv", "resources.csv", "background.csv", "mapping.csv")          # what a bundle keeps of the export; the rest is one command away
SAME = 1e-9                                    # relative; what --check calls the same number
# Files that carry an answer to its reader. A change in one of them moves no number.
CARRIERS = ("vlsr/bundle.py", "vlsr/cli.py", "vlsr/cli_input.py", "vlsr/doctor.py", "vlsr/mcp_server.py", "vlsr/overview.py", "vlsr/ui_engine.py", "vlsr/ui_server.py")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


# What is run -------------------------------------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def experiments() -> Dict[str, Dict[str, Any]]:
    """Name -> {model, chip, phase, batch, context, reference}."""
    stated = yaml.safe_load((Path(__file__).parent / "presets" / "experiments.yaml").read_text(encoding="utf-8"))
    return {f"{chip}.{model}.b{users}": {"model": model, "chip": chip, "phase": group["phase"], "batch": users, "context": group["context"], "reference": group["reference"]}
            for group in stated.values() for model in group["models"] for users in group["users"] for chip in group["chips"]}


def engine() -> Dict[str, Any]:
    """The engine that answers: its behaviour number, a hash of its source, and the commit if this is a checkout."""
    from vlsr import engine_behaviour
    from vlsr.evaluate import git_info
    root = Path(__file__).resolve().parents[1]
    skip = tuple(str(root / name) for name in ("vlsr/ui_static", "vlsr/overview_answers", "vlsr/stack/answers"))
    files = sorted(p for top in ("vlsr", "workloads", "silicon") for p in (root / top).rglob("*") if p.suffix in (".py", ".yaml", ".json")
                   and "__pycache__" not in p.parts and not str(p).startswith(skip) and p.relative_to(root).as_posix() not in CARRIERS and p.name != "experiments.yaml")
    whole = hashlib.sha256()
    for path in files:
        whole.update(f"{path.relative_to(root).as_posix()} {sha256(path.read_bytes())}\n".encode())
    git = git_info(root) if (root / ".git").exists() else {}
    return {"behaviour": engine_behaviour.ENGINE_BEHAVIOUR, "lowering": engine_behaviour.effective_choices(), "source_sha256": whole.hexdigest(), "source_files": len(files),
            "commit": git.get("commit")}


def _plain(value: Any) -> Any:
    """JSON values only, and no path of this computer."""
    text = json.dumps(value, default=str)
    for root in (str(resource_path()), str(Path(__file__).resolve().parents[1]), str(Path.home())):
        text = text.replace(json.dumps(root + "/")[1:-1], "")
    return json.loads(text)


# What is said about it ----------------------------------------------------------------------------------------------------------------------------------------

def mappers(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Which mapper planned how much of the step, and why the default one did not plan the rest."""
    from vlsr.design import missing_mapper_note
    from vlsr.export import planning
    ops = {op["name"]: op for op in result["report"]["ops"]}
    step = sum(op["time_s"] for op in ops.values())
    groups: Dict[Any, Dict[str, Any]] = {}
    for name, (used, why, _) in planning(result).items():
        kind = "vector" if ops[name]["kind"] not in ("matmul", "fused") else "arrays"
        row = groups.setdefault((used, kind, why), {"mapper": used or "none", "work": kind, "why_not_default": why or None, "operations": 0, "time_s": 0.0, "examples": []})
        row["operations"] += 1
        row["time_s"] += ops[name]["time_s"]
        short = re.sub(r"^L\d+\.", "", name)
        if short not in row["examples"] and len(row["examples"]) < 6:
            row["examples"].append(short)
    default = result.get("contraction_mapper")
    version = ((result.get("constraints") or {}).get("mapping") or {}).get("accelforge")
    note = missing_mapper_note()
    return {"default_for_arrays": default, "accelforge": version if default == "accelforge" else None, "accelforge_installed": note is None, "warning": note,
            "used": [{**row, "share_of_time": row["time_s"] / step if step else None} for row in sorted(groups.values(), key=lambda r: -r["time_s"])]}


CHOSEN = re.compile(r"\.(count|instances|shape\.\d|systolic_\w+|wave_row_cycles\w*|macs_per_pe_per_cycle|vector_resource_width|vector_instructions|flops_per_cycle)\b")


def _rests_on(row: Mapping[str, Any]) -> str:
    """The kind of a physical input. The engine files our own routed and simulated blocks under several words; the source text says which it was."""
    text, name = f"{row.get('source') or ''} {row.get('reason') or ''}".lower(), row["input"]
    if row["kind"] in ("asserted", "default_assumption"):
        return "assumed"
    if row["kind"] == "derived" or name.startswith("links.") and "silicon.links" in text:           # wires come from a delay and capacitance formula
        return "estimate"
    if CHOSEN.search(name):
        return "chosen" if row["kind"] != "published" or re.search(r"design|rout", text) else "published"
    if re.search(r"\broute|routed|openroad|assembled from", text):
        return "layout"
    if re.search(r"ngspice|spice|openram|ramulator|elmore", text):
        return "simulation"
    if row["kind"] == "published":
        return "published"
    return "estimate"


def sources(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    fields = (((result.get("hardware") or {}).get("input_evidence") or {}).get("fields")) or {}
    return [{"input": name, "value": row.get("value"), "rests_on": _rests_on({**row, "input": name}), "source": row.get("source") or row.get("reason")} for name, row in sorted(fields.items())]


def area(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What is put on each die and whether it fits. Sums of block areas; nothing here was placed as a whole chip."""
    out = []
    fields = (((result.get("hardware") or {}).get("input_evidence") or {}).get("fields")) or {}
    for die in (result.get("hardware") or {}).get("dies") or []:
        used = die.get("placement_budget") or {}
        if used.get("die_used_mm2") is None:
            continue
        parts = {"arrays": (fields.get("compute.mxu.area_mm2") or {}).get("value"), "vector lanes": (fields.get("compute.vpu.area_mm2") or {}).get("value"),
                 "SRAM": used.get("on_die_mm2"), "HBM controllers": used.get("controller_core_mm2"), "bus repeaters and registers": used.get("controller_route_mm2"),
                 "HBM interface landing": (used.get("phy_landing_mm2") or 0.0) + (used.get("additional_phy_mm2") or 0.0)}
        parts["other"] = used["die_used_mm2"] - sum(v for v in parts.values() if v)
        out.append({"die": die["name"], "area_mm2": die["area_mm2"], "used_mm2": used["die_used_mm2"], "fits": used["die_used_mm2"] <= die["area_mm2"], "parts_mm2": parts, "kind": "estimate",
                    "note": "a sum of routed blocks and SRAM macros; the chip as a whole was not placed or routed"})
    return out


def timing(chip: str) -> Optional[Dict[str, Any]]:
    """The longest period of every block that shares the clock, for our own designs."""
    from vlsr.ideas.circuits import NOT_TIMED, PartError, clock
    try:
        found = clock(chip)
    except PartError:
        return None
    return {"corner": found.corner, "clock_ns": found.period_ns, "set_by": found.set_by, "periods_ns": dict(found.periods_ns), "met": True, "kind": "estimate",
            "note": f"periods of routed blocks at the typical corner times one factor for the slow one; {NOT_TIMED}; the chip as a whole was not timed"}


def not_modelled(chip: str, report: Mapping[str, Any], result: Mapping[str, Any]) -> List[str]:
    from vlsr import accuracy, api
    out = [re.sub(r" \(excluded by the caller: \w+\)$", ", which the chip file leaves out", line) for line in result["results"].get("excludes") or []]
    out += [f"{b['name']}: {b['note']}" for b in report["boundaries"] if b["provenance"] == "not_modelled" and b["present"] and b["note"]]
    out += list(result["results"].get("warnings") or [])
    out += [line for line in report["assumptions"] if not line.startswith("actual_time_s of a row")]
    spec, _ = api._read(chip)
    if spec and api._is_chip_spec(spec) and str(spec.get("base", "")).startswith("design:"):
        out += [f"priced as ideal: {what} ({name})" for name, what in accuracy.ideal(spec).items()]
        out += ["The chip has not been built. No whole array has been laid out, of either height: an array is a routed 8 x 8 block many times over, with the wires between blocks by formula. "
                "Nor have the chip-level bus, the weight loader or the skew registers."]
    held = ((result["results"].get("thermal_detail") or {}).get("fixed_junction_c"))
    if held is not None:
        out.append(f"Heat: every die is held at {held:g} C.")
    if (result.get("workload") or {}).get("expert_routing_layers"):
        out.append("Every token picks its experts at random and alone; real routing is uneven and follows the text.")
    out.append("One step of a full batch over and over: no arrivals, no waiting requests, no batch that changes size.")
    return list(dict.fromkeys(out))


def _quantities(report: Mapping[str, Any], energy: Mapping[str, Any], dies: Sequence[Mapping[str, Any]], clock: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    s = report["summary"]
    rows = [("tokens_per_s", s["tokens_per_s"], "tokens/s", "estimate", "tokens of a step over its time"),
            ("step_time_s", s["step_time_s"], "s", "estimate", "sum over operations of the slowest boundary each waits for (operations.csv)"),
            ("time_floor_s", s["time_floor_s"], "s", "floor", f"bytes over bandwidth or operations over peak, at {s['floor_limited_by']}"),
            ("j_per_token", s["j_per_token"], "J", "estimate", "the chip never idle: step energy over its tokens"),
            ("j_per_token_same_traffic", energy.get("same_traffic_j_per_token"), "J", "estimate", "one batch every `same_traffic_period_s`; the chip waits with leakage and memory standby on"),
            ("energy_floor_j", s["energy_floor_j"], "J", "floor", "bytes and operations at their energies, and standing power for the step as timed"),
            ("power_w", s["power_w"], "W", "estimate", "step energy over step time"),
            ("idle_w", energy.get("idle_w"), "W", "estimate", "leakage, memory standby and refresh, clocks stopped")]
    rows += [(f"used_mm2.{d['die']}", d["used_mm2"], "mm2", d["kind"], d["note"]) for d in dies]
    if clock:
        rows.append(("clock_ns", clock["clock_ns"], "ns", clock["kind"], clock["note"]))
    return [{"quantity": q, "value": v, "unit": u, "kind": k, "basis": b} for q, v, u, k, b in rows if v is not None]


COLUMNS = {"flops": ("estimate", "counted from the shapes of the model"), "bytes_*": ("estimate", "counted from the shapes and the plan"), "hbm_bytes": ("estimate", "as bytes_hbm"),
           "t_*_s": ("estimate", "the time that boundary alone would need"), "time_s": ("estimate", "the slowest of them, and what the engine adds in series"), "energy_j": ("estimate", "dynamic energy; standing power is in background.csv")}


# Making it ----------------------------------------------------------------------------------------------------------------------------------------------------

def _evaluate(point: Mapping[str, Any], chip: Any, model: str):
    from vlsr import cli_input, export
    return export.capture(cli_input.check_model(model), chip, phase=point["phase"], batch=point["batch"], context=point["context"])


@lru_cache(maxsize=4)
def _pace(chip: str, model: str, phase: str, batch: int, context: int) -> Dict[str, Any]:
    """The reference's step: its time, joules and idle watts."""
    from vlsr import cli_input
    from vlsr.roofline import roofline_report
    from vlsr.same_traffic import idle_w
    report = roofline_report(cli_input.check_model(model), chip, phase=phase, batch=batch, context=context)
    return {"step_s": report["summary"]["step_time_s"], "step_j": report["summary"]["step_energy_j"], "idle_w": idle_w(report["background"].get("by_component_w")), "tokens": report["tokens_per_step"]}


def make(point: Mapping[str, Any], *, name: Optional[str] = None, chip_file: Optional[str] = None, model_file: Optional[str] = None,
         reference_pace: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """File name -> text. ``point``: {model, chip, phase, batch, context, reference}."""
    from vlsr import api, bundled, export
    from vlsr.compare import errors
    from vlsr.evaluate import tool_versions
    from vlsr.same_traffic import idle_w
    chip, model = chip_file or bundled.chip(point["chip"]), model_file or bundled.model(point["model"])
    report, result = _evaluate(point, chip, model)
    tokens, step, joules = report["tokens_per_step"], report["summary"]["step_time_s"], report["summary"]["step_energy_j"]
    idle, reference = idle_w(report["background"].get("by_component_w")), point.get("reference")
    if reference and reference_pace is None and reference != point["chip"]:
        reference_pace = _pace(bundled.chip(reference), model, point["phase"], point["batch"], point["context"])
    own = {"step_s": step, "step_j": joules, "idle_w": idle, "tokens": tokens}
    pace = (reference_pace or own) if reference else None
    energy: Dict[str, Any] = {"busy_j_per_token": report["summary"]["j_per_token"], "idle_w": idle}
    if pace and idle is not None and joules is not None:
        period = max(step, pace["step_s"])
        waits = lambda one: None if one["idle_w"] is None or one["step_j"] is None else (one["step_j"] + one["idle_w"] * (period - one["step_s"])) / one["tokens"]
        energy.update(reference=reference, reference_pace=dict(pace), same_traffic_period_s=period, same_traffic_j_per_token=waits(own), reference_same_traffic_j_per_token=waits(pace))
    spec_text = Path(chip).read_text(encoding="utf-8") if Path(str(chip)).is_file() else None
    model_path = Path(model) / "config.json" if Path(model).is_dir() else Path(model)
    model_text = model_path.read_text(encoding="utf-8") if model_path.is_file() else None
    dies, clock = area(result), timing(chip) if spec_text and api._is_chip_spec(api._read(chip)[0]) else None
    report = {**report, "model": point["model"]}
    if name:
        again = f"vlsr bundle {name}"
    else:
        again = f"vlsr bundle {point['model']} {point['chip']} --phase {point['phase']} --batch {point['batch']} --context {point['context']}" + (f" --against {reference}" if reference else "")
    inputs = sources(result)
    kinds: Dict[str, int] = {}
    for row in inputs:
        kinds[row["rests_on"]] = kinds.get(row["rests_on"], 0) + 1
    manifest = {"schema": SCHEMA, "name": name, "experiment": dict(point), "again": again, "check": "vlsr bundle --check FOLDER",
                "chip": {"name": report["chip"], "file": "chip.yaml" if spec_text else None, "sha256": sha256(spec_text.encode()) if spec_text else None, "preset": None if spec_text else str(point["chip"])},
                "model": {"name": point["model"], "file": "model.json" if model_text else None, "sha256": sha256(model_text.encode()) if model_text else None,
                          "formats": (result.get("workload") or {}).get("precision")},
                "engine": engine(), "tools": {k: v for k, v in tool_versions().items() if v}, "mapper": mappers(result),
                "quantities": _quantities(report, energy, dies, clock), "kinds": KINDS, "columns": {k: {"kind": a, "basis": b} for k, (a, b) in COLUMNS.items()},
                "energy": energy, "area": dies, "timing": clock, "inputs_by_kind": dict(sorted(kinds.items())), "not_modelled": not_modelled(chip, report, result),
                "how_wrong": {"what": "one standard error of a boundary's time, as a factor", "source": "vlsr/presets/accuracy/boundary_errors.yaml",
                              "time": {kind: [{k: row.get(k) for k in ("needs", "factor", "kind", "source")} for row in rows] for kind, rows in errors()["time"].items() if kind not in ("network", "machine")}}}
    tables = export.files(_plain(report), result)
    out = {name_: tables[name_] for name_ in TABLES}
    out["report.json"] = tables["report.json"]
    out["sources.csv"] = _csv(_plain(inputs))
    if spec_text:
        out["chip.yaml"] = spec_text
    if model_text:
        out["model.json"] = model_text
    manifest = _plain(manifest)
    out["README.md"] = _page(manifest, report)
    manifest["files"] = {file: sha256(text.encode()) for file, text in sorted(out.items())}
    out["bundle.json"] = json.dumps(manifest, indent=1) + "\n"
    return out


def _csv(rows: Sequence[Mapping[str, Any]]) -> str:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]) if rows else ["input", "value", "rests_on", "source"])
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def _page(m: Mapping[str, Any], report: Mapping[str, Any]) -> str:
    e, p = m["energy"], m["experiment"]
    show = lambda v: f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}"
    lines = [f"# {m['chip']['name']}, {p['model']}, {p['batch']} user{'s' * (p['batch'] != 1)}", "",
             f"{p['phase']}, {p['context']:,} tokens of context. Everything is computed; no such chip exists." if m["timing"] else f"{p['phase']}, {p['context']:,} tokens of context.", "",
             "| Quantity | Value | Unit | What it is | How |", "|---|---:|---|---|---|"]
    lines += [f"| {q['quantity']} | {show(q['value'])} | {q['unit']} | {q['kind']} | {q['basis']} |" for q in m["quantities"]]
    if e.get("reference"):
        lines += ["", f"Same traffic: a batch every {e['same_traffic_period_s'] * 1e3:.2f} ms, the slower of this chip and {e['reference']}. {e['reference']} then takes "
                      f"{e['reference_same_traffic_j_per_token'] * 1e3:.1f} mJ a token."]
    if m["mapper"]["warning"]:
        lines += ["", f"**Made by the analytic mapper.** {m['mapper']['warning']}"]
    lines += ["", "## Who planned the step", "", "| Mapper | Work | Operations | Share of the time | Why not the default mapper | Such as |", "|---|---|---:|---:|---|---|"]
    lines += [f"| {r['mapper']} | {r['work']} | {r['operations']} | {r['share_of_time']:.1%} | {r['why_not_default'] or ''} | {', '.join(r['examples'][:3])} |" for r in m["mapper"]["used"]]
    if m["area"]:
        lines += ["", "## Area and timing", ""]
        lines += [f"- {d['die']}: {d['used_mm2']:.1f} of {d['area_mm2']:.0f} mm2, {'fits' if d['fits'] else 'does not fit'}. " + ", ".join(f"{k} {v:.1f}" for k, v in d["parts_mm2"].items() if v and v > 0.05) + f". {d['note'][0].upper()}{d['note'][1:]}." for d in m["area"]]
    if m["timing"]:
        lines += [f"- Clock {m['timing']['clock_ns']:.3f} ns, set by {m['timing']['set_by']}: " + ", ".join(f"{k} {v:.3f}" for k, v in m["timing"]["periods_ns"].items()) + f". {m['timing']['note'][0].upper()}{m['timing']['note'][1:]}."]
    lines += ["", "## Physical inputs", "", "What they rest on: " + ", ".join(f"{n} {k}" for k, n in m["inputs_by_kind"].items()) + ". Each with its source in `sources.csv`."]
    lines += ["", "## Not modelled", ""] + [f"- {line}" for line in m["not_modelled"]]
    lines += ["", "## Again", "", "```bash", m["again"], m["check"].replace("FOLDER", m["name"] or "FOLDER"), "```", "",
              f"Engine behaviour {m['engine']['behaviour']}, source {m['engine']['source_sha256'][:12]}. Chip file {(m['chip']['sha256'] or 'preset')[:12]}, model {(m['model']['sha256'] or '')[:12]}."]
    return "\n".join(lines) + "\n"


def write(folder: Any, files: Mapping[str, str]) -> List[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        with (folder / name).open("w", newline="", encoding="utf-8") as handle:
            handle.write(text)
    return [folder / name for name in files]


# Checking it --------------------------------------------------------------------------------------------------------------------------------------------------

def _numbers(value: Any, at: str = "") -> Iterable[Any]:
    if isinstance(value, Mapping):
        for key, inner in value.items():
            yield from _numbers(inner, f"{at}.{key}" if at else str(key))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            label = inner.get("name") or inner.get("unit") if isinstance(inner, Mapping) else None
            yield from _numbers(inner, f"{at}[{label or i}]")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield at, float(value)


def _apart(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def check(folder: Any) -> Dict[str, Any]:
    """Run the bundle's own chip and model again and compare: files against their hashes, the engine, the mapper, every number of the report and every operation."""
    folder = Path(folder)
    if not (folder / "bundle.json").is_file():
        raise ValueError(f"{folder}: no bundle.json here")
    held = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    if held.get("schema") != SCHEMA:
        raise ValueError(f"{folder}: {held.get('schema')!r} is not a bundle this version reads ({SCHEMA})")
    edited = [name for name, was in held["files"].items() if not (folder / name).is_file() or sha256((folder / name).read_bytes()) != was]
    point = held["experiment"]
    with tempfile.TemporaryDirectory(prefix="vlsr-bundle-") as scratch:
        model = None
        if held["model"]["file"]:                         # under the name a model folder has
            model = Path(scratch) / "config.json"
            model.write_bytes((folder / held["model"]["file"]).read_bytes())
        chip = str((folder / held["chip"]["file"]).resolve()) if held["chip"]["file"] else None
        fresh = make(point, name=held["name"], chip_file=chip, model_file=str(model) if model else None, reference_pace=held["energy"].get("reference_pace"))
    now = json.loads(fresh["bundle.json"])
    differ = []
    said = lambda m: {**{q["quantity"]: q["value"] for q in m["quantities"]}, **{k: m[k] for k in ("energy", "area", "timing")}}
    pairs = [("bundle.json", dict(_numbers(said(held))), dict(_numbers(said(now)))),               # the headline first
             ("report.json", dict(_numbers(json.loads((folder / "report.json").read_text(encoding="utf-8")))), dict(_numbers(json.loads(fresh["report.json"]))))]
    for file, was, found in pairs:
        differ += [{"where": f"{file}: {key}", "held": was.get(key), "now": found.get(key)} for key in dict.fromkeys([*was, *found])
                   if key not in was or key not in found or _apart(was[key], found[key]) > SAME]
    old = {row["operation"]: row for row in csv.DictReader((folder / "operations.csv").open(encoding="utf-8", newline=""))}
    new = {row["operation"]: row for row in csv.DictReader(io.StringIO(fresh["operations.csv"]))}
    changed = [name for name in dict.fromkeys([*old, *new]) if name not in old or name not in new or not _same_row(old[name], new[name])]
    from vlsr import bundled
    shipped = bundled.chip(point["chip"])
    today = sha256(Path(shipped).read_bytes()) if Path(str(shipped)).is_file() else None
    return {"folder": str(folder), "name": held["name"], "same": not (differ or changed or edited), "edited_files": edited, "numbers_that_differ": differ, "operations_that_differ": changed,
            "engine_same": held["engine"]["source_sha256"] == now["engine"]["source_sha256"], "engine": {"held": held["engine"], "now": now["engine"]},
            "mapper": {"held": held["mapper"]["default_for_arrays"], "now": now["mapper"]["default_for_arrays"]}, "tools": {"held": held["tools"], "now": now["tools"]},
            "chip_file_moved_on": bool(today and today != held["chip"]["sha256"]), "warning": now["mapper"]["warning"]}


def _same_row(a: Mapping[str, str], b: Mapping[str, str]) -> bool:
    for key in {*a, *b}:
        x, y = a.get(key), b.get(key)
        if x == y:
            continue
        try:
            if _apart(float(x), float(y)) > SAME:
                return False
        except (TypeError, ValueError):
            return False
    return True


def check_text(found: Mapping[str, Any]) -> str:
    lines = [f"{found['name'] or found['folder']}: " + ("the same, every number and operation" if found["same"] else "NOT the same")]
    if found["edited_files"]:
        lines.append("  changed after they were made: " + ", ".join(found["edited_files"]))
    for row in found["numbers_that_differ"][:12]:
        a, b = row["held"], row["now"]
        lines.append(f"  {row['where']}: {a} was, {b} now" + (f" ({b / a - 1:+.3%})" if a and b else ""))
    if len(found["numbers_that_differ"]) > 12:
        lines.append(f"  and {len(found['numbers_that_differ']) - 12} more numbers")
    if found["operations_that_differ"]:
        ops = found["operations_that_differ"]
        lines.append(f"  {len(ops)} operations differ: {', '.join(ops[:5])}" + (" ..." if len(ops) > 5 else ""))
    if found["mapper"]["held"] != found["mapper"]["now"]:
        lines.append(f"  the mapper is {found['mapper']['now']} here and was {found['mapper']['held']}")
    if not found["engine_same"]:
        a, b = found["engine"]["held"], found["engine"]["now"]
        lines.append(f"  the engine's source has changed since (behaviour {a['behaviour']} then, {b['behaviour']} now)")
    if found["chip_file_moved_on"]:
        lines.append("  the chip file that ships today is not the one in this bundle")
    if found["warning"]:
        lines.append(f"  {found['warning']}")
    return "\n".join(lines)

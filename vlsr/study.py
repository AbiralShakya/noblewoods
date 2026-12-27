"""One experiment on a chip and a model, changed by name and compared at every level.

    import vlsr
    base = vlsr.study("nw45_vlsr_realistic", "qwen4_35b_a3b", users=16, context=4096, work="generate")
    new = base.change(chip={"local_sram.ports": 512})
    print(new.against(base))        # circuit, tile, kinds of layer, chip, 8 and 64 chips: before, after, what limits each, what would limit it next
    print(new.why(base))            # operations that moved and that did not, tensors that changed the memory they live in, limits that gave way

A study is a value: ``change`` and ``replace`` return a new one and leave the old one as it was. It holds the chip file, the model's config and the work, and nothing that was
computed. ``run`` gives it to the engine that ``vlsr run`` uses; there is no second one. The knobs are in ``vlsr/knobs.py``. A result is kept on disk until a file of the engine changes.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr import knobs, study_machine, study_parts

WORK = {"generate": "decode", "prompt": "prefill", "forward": "train_fwd", "backward": "train_bwd", "train": "train"}
SCALES = (8, 64)
SPLITS = {"tp": "every matrix cut (tp)", "ep": "experts dealt out (ep)", "pp": "layers in stages (pp)", "dp": "a copy on each (dp)"}
TOPOLOGY = "nvl72"
SAME = 0.01                                     # an operation that takes this much longer or shorter has moved
VERSION = 3                                     # of what ``_simulate`` keeps
# Kinds of operation, the first that matches (as in docs/results/fixed_area.md). "rest" is what is left: norms, sums and activations on the lanes.
LAYERS = (("experts", r"^experts\.(gate_up|down)", "products with the experts' weights"), ("attention", r"^attention|indexer_scores|^(qk|pv|softmax|kv_select|attn_operand_convert)(\.|$)", "attention"), ("mixing", r"_hc\.(mix_down|mix_up|inject_w)", "mixing of the residual streams"),
          ("recurrent", r"^state|conv1d|scan|ssm_(?!in_proj|out_proj)", "recurrent state"), ("dense", r"proj|lm_head|mlp\.|router|shared|down|gate_up", "dense products"), ("rest", r"", "everything else, on the lanes"))
LIMITS = {"memory:local": "local SRAM ports", "memory:sram": "shared SRAM ports", "compute:mxu": "multipliers", "compute:vpu": "vector lanes", "logic_ingress:mxu": "weight loader", "link:logic_controller_to_bank": "bus across the die",
          "memory:hbm": "HBM", "memory:dram": "memory outside the die", "stated": "a time that was given", "link:hbm_attachment": "HBM", "vector_dependency": "vector lanes", "interconnect": "network"}


class StudyError(ValueError):
    """A study that cannot be made or run. ``fixes``: studies close to it that can; ``fixes[0]`` is the closest."""

    def __init__(self, message: str, fixes: Sequence["Study"] = ()):
        self.fixes = list(fixes)
        super().__init__(message + ("" if not self.fixes else "\nWhat would work: " + "; or ".join(f.words() for f in self.fixes)))


# ---- one study ----------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Study:
    chip: Any                                   # a chip file's contents, or the name of a published chip
    model: Any                                  # the model's config, or a Hugging Face id
    users: int
    context: int
    work: str
    scale: Mapping[str, Any] = field(default_factory=dict)
    changes: Mapping[str, Any] = field(default_factory=dict)              # since ``study()``, in the words they were given in
    parts: Mapping[str, Any] = field(default_factory=dict)                # somebody's own numbers in place of the engine's
    names: Tuple[str, str] = ("", "")
    start: Mapping[str, Any] = field(default_factory=dict)                # the knobs as ``study()`` found them

    # What it is
    def _state(self) -> Dict[str, Any]:
        return {"chip": self.chip, "model": self.model, "users": self.users, "context": self.context, "work": self.work, "scale": dict(self.scale), "parts": self.parts}

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(self._state(), sort_keys=True, default=str).encode()).hexdigest()[:24]

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Study) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def words(self) -> str:
        """The changes in one line."""
        said = [f"{k} {knobs.find(k).show(knobs.find(k).check(v))}" for level in ("chip", "model", "scale") for k, v in (self.changes.get(level) or {}).items()]
        said += [f"{k} {v:,}" for k, v in self.changes.items() if k in ("users", "context")] + [f"work {v}" for k, v in self.changes.items() if k == "work"]
        return ", ".join(said + [f"{k}: {p['name']}" for k, p in self.parts.items()]) or "as it ships"

    def __repr__(self) -> str:
        return f"<study: {self.names[1]} on {self.names[0]}, {self.users} users, {self.context:,} tokens, {self.work}; {self.words()}>"

    def values(self) -> Dict[str, Any]:
        """Every knob this study has, with its value."""
        return {**knobs.values(self.chip, self.model if isinstance(self.model, Mapping) else None), "users": self.users, "context": self.context, **self.scale}

    @property
    def sources(self) -> List[Dict[str, Any]]:
        """The numbers that are not ours, each with its source; and what of ours still stands beside them."""
        return [row for part in self.parts.values() for row in part["rows"]]

    # Changing it
    def change(self, *, chip: Optional[Mapping[str, Any]] = None, model: Optional[Mapping[str, Any]] = None, scale: Optional[Mapping[str, Any]] = None,
               users: Optional[int] = None, context: Optional[int] = None, work: Optional[str] = None) -> "Study":
        """A new study with these knobs set. The names are in ``vlsr.knobs.KNOBS``; ``values()`` says what this one has."""
        new = {f: copy.deepcopy(v) for f, v in self._state().items()}
        told = copy.deepcopy(dict(self.changes))
        try:
            for level, given in (("chip", chip), ("model", model)):
                if given:
                    if level == "model" and not isinstance(self.model, Mapping):
                        raise knobs.KnobError(f"{self.model}: only the name of this model is here. Give its config.json to change it")
                    new[level] = knobs.edit(level, new[level], given)
                    told[level] = {**(told.get(level) or {}), **given}
            for name, value in (("users", users), ("context", context)):
                if value is not None:
                    new[name] = told[name] = knobs.find(name).check(value)
            for name, value in (scale or {}).items():
                new["scale"][name] = knobs.find(name, "scale").check(value)
                told["scale"] = {**(told.get("scale") or {}), name: value}
        except knobs.KnobError as error:
            raise StudyError(str(error)) from None
        if work is not None:
            new["work"] = told["work"] = _work(work)
        return Study(**new, changes=told, names=self.names, start=self.start)

    def replace(self, component: str, mine: Any, *, at: Optional[str] = None) -> "Study":
        """Your numbers in place of ours: ``study_parts.COMPONENTS`` says what each component is asked for. What you leave out is asked for by name; what of ours stays is in ``sources``."""
        try:
            chip, part = study_parts.make(component, mine, self.chip, at)
        except study_parts.PartError as error:
            raise StudyError(str(error)) from None
        return Study(**{**copy.deepcopy(self._state()), "chip": chip, "parts": {**self.parts, part["component"]: part}}, changes=copy.deepcopy(dict(self.changes)), names=self.names, start=self.start)

    # Running it
    def run(self) -> "Result":
        """The engine's answer. Seconds to a minute the first time. With ``scale={"chips": 64}`` it is that of all 64: one chip simulated, the rest estimated from it."""
        one = run_all([self])[0]
        return _all_chips(one) if self.scale.get("chips", 1) > 1 else one

    def against(self, base: "Study") -> "Rows":
        """Every level side by side, ``base`` before and this study after. A ratio above 1 is better."""
        before, after = run_all([base, self])
        kept = settled(before, after)
        said = "the same number on both sides" if kept is None else "the order of the two speeds is kept in " + ", ".join(f"{n} of 100 at x{size:.2f}" for size, n in kept.items()) + " (assumed error of each side; 95 is clear)"
        said = "one chip: " * (max(s.scale.get("chips", 1) for s in (base, self)) > 1) + said
        return Rows(_levels(before, after), f"{self!r}\n  against {base!r}\n  {said}", kept, [*_no_split(before, after), *([f"Many chips: the step of one chip split ideally, on the network {' and '.join(dict.fromkeys(map(_network, (base, self))))}, whatever the chip is sold with. Another: scale={{\"network\": \"dgx_h100_nvswitch\"}}."] if isinstance(self.model, Mapping) else [])])

    def why(self, base: "Study") -> "Why":
        """What moved, what did not, which tensors live elsewhere now, and which limits gave way to which."""
        before, after = run_all([base, self])
        return _why(before, after)


    def turns_at(self, knob: str, base: "Study", *, between: Tuple[Any, Any], margin: float = 0.03) -> "Turn":
        """Where the answer "this study is faster than ``base``" changes as ``knob`` goes from one end to the other: ``users``, ``context``, a scale or model knob, or a chip knob set on both sides.
        Looked for on the whole-step estimate, then bracketed by the engine. Less than ``margin`` apart counts as the same."""
        from vlsr.study_turns import turn
        return turn(self, base, knob, between, margin)

    def best(self, budget: str, *, over: Union[Sequence[str], Mapping[str, Sequence[Any]]], among: Optional[Sequence[Mapping[str, Any]]] = None, most: Optional[float] = None, confirm: int = 36) -> Any:
        """The best designs within a budget, ``"area"`` (the die, or ``most`` mm2) or ``"watts"`` (``most``): a frontier. ``over``: knobs, or {knob: values}. ``among``: the pieces of work to serve, each
        as ``change`` takes it, such as [{"users": 1}, {"users": 64}]. Searched on the estimate; at most ``confirm`` of them are run by the engine, and only those are given back."""
        from vlsr.study_best import best
        return best(self, budget, over, among, most, confirm)

    # Keeping it
    def save(self, folder: Any) -> Path:
        """A folder anyone can run again: the chip file, the model's config, the study, the engine's answer, every operation, tensor and source."""
        from vlsr import bundle
        r, state = run_all([self])[0], {**self._state(), "changes": self.changes, "names": list(self.names), "start": self.start}
        import yaml
        files = {"study.json": json.dumps({k: v for k, v in state.items() if k not in ("chip", "model")}, indent=1) + "\n", "model.json": json.dumps(self.model, indent=1) + "\n",
                 "chip.yaml": yaml.safe_dump(json.loads(json.dumps(self.chip if isinstance(self.chip, Mapping) else {"hardware": {"extends": self.chip}})), sort_keys=False),
                 "result.json": json.dumps({k: v for k, v in r.raw.items() if k not in ("operations", "tensors", "sources", "priced")}, indent=1) + "\n",
                 "operations.csv": bundle._csv([{**{k: v for k, v in o.items() if not isinstance(v, Mapping)}, "terms_s": json.dumps(o["terms_s"]), "bytes": json.dumps(o["bytes"])} for o in r.operations]),
                 "tensors.csv": bundle._csv(r.tensors), "sources.csv": bundle._csv([{k: row.get(k) for k in ("input", "value", "unit", "rests_on", "source")} for row in r.sources])}
        files["README.md"] = _page(self, r)
        files = {name: text.replace(str(Path.home()) + "/", "") for name, text in files.items()}
        files["bundle.json"] = json.dumps({"schema": SCHEMA, "published_chip": self.chip if isinstance(self.chip, str) else None, "key": self.key, "engine": bundle.engine(), "mapper": r.raw["mappers"] or "accelforge",
                                           "files": {name: bundle.sha256(text.encode()) for name, text in sorted(files.items())}}, indent=1) + "\n"
        bundle.write(folder, files)
        return Path(folder)


SCHEMA = "vlsr.study/1"


def _page(s: Study, r: "Result") -> str:
    parts = ", ".join(f"{k} {v:,.1f}" for k, v in ((r.raw["die"] or {}).get("parts") or {}).items() if v and v > 0.05)
    theirs = [f"| {row['input']} | {row['value']} | {row.get('unit', '')} | {row['rests_on']} | {row['source']} |" for row in s.sources]
    return "\n".join([f"# {s.names[1]} on {s.names[0]}", "", f"{s.work}, {s.users:,} users, {s.context:,} tokens of context. Changed: {s.words()}.", "",
                      f"**{r.tokens_per_s:,.4g} tokens/s, {1e3 * r.step_s:,.4g} ms a step" + (f", {1e3 * r.j_per_token:,.4g} mJ a token never idle" if r.j_per_token else "") + "** (simulation).",
                      *([f"Area {r.used_mm2:,.1f} mm2 (estimate: a sum of blocks, nothing was placed as a whole): {parts}."] if r.used_mm2 else []), "",
                      *(["## Numbers brought in", "", "| Input | Value | Unit | What it rests on | Source |", "|---|---:|---|---|---|", *theirs, ""] if theirs else []),
                      "Every other input and its source: `sources.csv`.", "", "```python", "import vlsr", 's = vlsr.open_study("FOLDER")', "print(s.run().tokens_per_s)", "```", ""])


def open_study(folder: Any) -> Study:
    """The study a folder of ``save`` holds. An edited file is refused by name."""
    import yaml
    from vlsr import bundle
    folder = Path(folder)
    try:
        held = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StudyError(f"{folder}: no study here") from None
    if held.get("schema") != SCHEMA:
        raise StudyError(f"{folder}: {held.get('schema')!r} is not a study; vlsr bundle --check runs a bundle again")
    if edited := [n for n, was in held["files"].items() if not (folder / n).is_file() or bundle.sha256((folder / n).read_bytes()) != was]:
        raise StudyError(f"{folder}: changed since it was saved: {', '.join(edited)}")
    told = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    chip = held["published_chip"] or yaml.safe_load((folder / "chip.yaml").read_text(encoding="utf-8"))
    return Study(chip, json.loads((folder / "model.json").read_text(encoding="utf-8")), **{**told, "names": tuple(told["names"])})


def study(chip: Any, model: Any, *, users: int = 16, context: int = 4096, work: str = "generate") -> Study:
    """``chip``: a name (``vlsr.list_chips()``), a chip file or its contents. ``model``: a bundled name, a config.json, its contents, or a Hugging Face id.
    ``work``: generate (one token for each user), prompt, forward, backward or train."""
    from vlsr import api, bundled, cli_input
    try:
        users, context = knobs.find("users").check(users), knobs.find("context").check(context)
        model_name = model if isinstance(model, str) else (knobs._text(model).get("model_type") or "your model")
        if not isinstance(model, Mapping):
            path = Path(cli_input.check_model(bundled.model(str(model))))
            path = path / "config.json" if path.is_dir() else path
            if not path.is_file():                      # a Hugging Face id: its config.json, and nothing else of it
                from workloads.hf import fetch_hub_config
                path = fetch_hub_config(str(model)).config
            model = json.loads(path.read_text(encoding="utf-8"))
        chip_name = Path(chip).stem if isinstance(chip, str) else str(chip.get("chip") or chip.get("name") or "your chip")
        if isinstance(chip, str) and chip not in api.preset_names():
            where = bundled.chip(chip)
            if not Path(where).is_file():
                raise ValueError(f"no chip {chip!r}{cli_input.did_you_mean(cli_input.similar_chips(chip)) or '; vlsr.list_chips() names them'}")
            chip = _absolute(api._read(where)[0], Path(where).parent)
        elif isinstance(chip, Mapping):
            chip = json.loads(json.dumps(chip))
    except ValueError as error:
        raise StudyError(str(error)) from None
    held = Study(chip, model, users, context, _work(work), names=(chip_name, Path(model_name).parent.name if str(model_name).endswith("config.json") else str(model_name)))
    return replace(held, start=held.values())


def _absolute(chip: Mapping[str, Any], folder: Path) -> Dict[str, Any]:
    """The chip file without its folder: a file it names beside itself gets its whole path."""
    from vlsr.ideas import _rebased
    return json.loads(json.dumps({k: v for k, v in _rebased(copy.deepcopy(dict(chip)), folder).items() if k != "_source"}))


def _work(work: str) -> str:
    if work not in WORK:
        raise StudyError(f"work {work!r}: one of {', '.join(WORK)}")
    return work


# ---- the engine ---------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Result:
    """What the engine says of one study. ``operations``: one row for each kind of operation; ``tensors``: where each tensor lives; ``raw``: everything kept."""
    study: Study = field(repr=False)
    raw: Mapping[str, Any] = field(repr=False)
    tokens_per_s: float = 0.0
    step_s: float = 0.0
    j_per_token: Optional[float] = None
    watts: Optional[float] = None
    used_mm2: Optional[float] = None
    kind: str = "simulation"
    chips: int = 1
    split: Optional[str] = None                 # how the chips share the model: tp, ep, pp or dp
    network: Optional[str] = None               # between the chips, by its name in ``vlsr rack --topology``

    @property
    def operations(self) -> List[Dict[str, Any]]:
        return self.raw["operations"]

    @property
    def tensors(self) -> List[Dict[str, Any]]:
        return self.raw["tensors"]

    @property
    def sources(self) -> List[Dict[str, Any]]:
        """Somebody's own numbers first, then every physical input of the chip, each with what it rests on."""
        return [*self.study.sources, *self.raw["sources"]]


_MEMORY: Dict[str, Dict[str, Any]] = {}


@lru_cache(maxsize=1)
def _engine() -> str:
    """A hash of the engine's source and of the mapper, so that a kept result is never older than either."""
    from vlsr.stack.answers import _mapper
    root = Path(__file__).resolve().parents[1]
    skip = tuple(str(root / name) for name in ("vlsr/ui_static", "vlsr/overview_answers", "vlsr/stack/answers", "vlsr/study.py", "vlsr/study_parts.py", "vlsr/study_machine.py", "vlsr/study_turns.py", "vlsr/study_best.py", "vlsr/estimate.py", "vlsr/knobs.py", "vlsr/workbench.py"))
    whole = hashlib.sha256(f"{VERSION} {_mapper()} {sys.version_info[:2]}".encode())
    for path in sorted(p for top in ("vlsr", "workloads", "silicon") for p in (root / top).rglob("*") if p.suffix in (".py", ".yaml", ".json") and "__pycache__" not in p.parts and not str(p).startswith(skip)):
        whole.update(f"{path.relative_to(root)} {hashlib.sha256(path.read_bytes()).hexdigest()}".encode())
    return whole.hexdigest()[:16]


def _kept(study: Study) -> Optional[Path]:
    from vlsr.follow import _folder
    from vlsr.rack import cache_disabled
    from vlsr.stack.answers import other_settings
    return None if cache_disabled() or other_settings() else _folder().with_name("study") / _engine() / f"{study.key}.json"


def _pool(work: Any, studies: Sequence[Study], workers: Optional[int] = None) -> List[Any]:
    """``work`` of each study, in processes of their own: they share nothing and take seconds."""
    import multiprocessing
    import os
    workers = min(len(studies), workers or max(1, (os.cpu_count() or 2) * 3 // 4))
    if workers <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return [work(s) for s in studies]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(work, studies, chunksize=1)


def run_all(studies: Sequence[Study], workers: Optional[int] = None, refused: Any = StudyError) -> List[Optional["Result"]]:
    """The engine's answer to each, those not yet known side by side. ``refused=None``: None for a study the engine refuses, in place of an error."""
    todo = []
    for s in dict.fromkeys(studies):
        if s.key in _MEMORY:
            continue
        path = _kept(s)
        try:
            _MEMORY[s.key] = json.loads(path.read_text())
        except (AttributeError, OSError, ValueError):
            todo.append(s)
    for s, found in zip(todo, _pool(_simulate, todo, workers) if todo else ()):
        _MEMORY[s.key] = found = json.loads(json.dumps(found, default=str))
        if "refused" not in found and (path := _kept(s)):
            from vlsr.rack import write_atomic
            with contextlib.suppress(OSError):
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(path, json.dumps(found))
    out: List[Optional[Result]] = []
    for s in studies:
        found = _MEMORY[s.key]
        if "refused" in found:
            if refused is None:
                out.append(None)
                continue
            raise StudyError(f"{s.names[1]} on {s.names[0]} ({s.words()}): {found['refused']}", _fixes(s))
        joules = found["energy_j"]
        out.append(Result(s, found, found["tokens"] / found["step_s"], found["step_s"], joules / found["tokens"] if joules else None, joules / found["step_s"] if joules else None, (found["die"] or {}).get("used_mm2")))
    return out


def _simulate(s: Study) -> Dict[str, Any]:
    from vlsr import bundle, export, rack
    from vlsr.ideas.circuits import _without_ranges
    from vlsr.same_traffic import of_report
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr), _without_ranges(), _installed(s) as machines:
        try:
            chip, model = _files(s, Path(tmp))
            report, result = export.capture(model, chip, phase=WORK[s.work], batch=s.users, context=s.context)
        except ValueError as error:
            return {"refused": re.sub(r"\s+", " ", str(error)).strip()[:600]}
        hw = machines[-1] if machines else None
        rep = result["report"]
        off = {level["name"] for level in rep["levels"] if level["location"] != "on_die"}
        ops: Dict[str, Dict[str, Any]] = {}
        for op in rep["ops"]:
            name = re.sub(r"(?<=[._])\d+(?=\.|$)", "#", re.sub(r"^L\d+\.", "", op["name"]))         # a recurrent state is a chain of numbered steps
            row = ops.setdefault(name, {"name": name, "layer": next(k for k, pattern, _ in LAYERS if re.search(pattern, name)), "count": 0, "time_s": 0.0, "energy_j": 0.0, "flops": 0.0, "terms_s": {}, "bytes": {}, "mapper": op.get("mapper") or ""})
            row["count"] += 1
            for k in ("time_s", "energy_j", "flops"):
                row[k] += op.get(k) or 0.0
            for held, given in (("terms_s", op.get("terms_s")), ("bytes", op.get("bytes_by_level"))):
                for k, v in (given or {}).items():
                    row[held][k] = row[held].get(k, 0.0) + (v or 0.0)
        slower = 0.0                                                        # somebody's measured kernels in place of ours: the work is the same, the step is longer or shorter by the difference
        for part in s.parts.values():
            if "kernel" in part:
                if part["kernel"] not in ops:
                    return {"refused": f"kernel time: this step has no operation {part['kernel']!r}. It has {', '.join(sorted(ops, key=lambda n: -ops[n]['time_s'])[:12])}, ..."}
                row = ops[part["kernel"]]
                slower += part["ms"] / 1e3 - row["time_s"]
                row.update(time_s=part["ms"] / 1e3, terms_s={"stated": part["ms"] / 1e3})
        if slower:
            summary = report["summary"]
            standing = sum(v for k, v in (report["background"].get("by_component_w") or {}).items())
            summary["step_time_s"] += slower
            summary["step_energy_j"] = summary["step_energy_j"] and summary["step_energy_j"] + slower * standing
        tensors: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for t in rep["residency"]:
            name = re.sub(r"^L\d+\.", "", t["tensor"])
            row = tensors.setdefault((name, t["level"]), {"tensor": name, "class": t["cls"], "level": t["level"], "bytes": 0.0, "count": 0})
            row["bytes"] += t["bytes"]
            row["count"] += 1
        dies = [] if study_machine.is_tables(s.chip) else bundle.area(result)
        clock = bundle.timing(chip) if knobs.is_design(s.chip) else None
        return {"tokens": report["tokens_per_step"], "step_s": report["summary"]["step_time_s"], "energy_j": report["summary"]["step_energy_j"], "idle_w": of_report(report),
                "operations": list(ops.values()), "tensors": list(tensors.values()), "off_chip": sorted(off), "levels": [{k: level[k] for k in ("name", "capacity_bytes", "used_bytes", "location")} for level in rep["levels"]],
                "die": {"used_mm2": sum(d["used_mm2"] for d in dies), "of_mm2": sum(d["area_mm2"] for d in dies), "parts": dies[0]["parts_mm2"]} if dies else study_machine.die(s.chip) if study_machine.is_tables(s.chip) else None,
                "clock": clock, "array": _array(hw), "one": rack.baseline_of(report), "sources": study_machine.rows(s.chip) if study_machine.is_tables(s.chip) else [r for r in bundle.sources(result) if not any(r["input"].startswith(f"memory.{p.get('level')}.") for p in s.parts.values())], "mappers": bundle.mappers(result)["warning"], "priced": {**_priced(hw, result, chip, model, s), "step_s": report["summary"]["step_time_s"]}}


def _priced(hw: Any, result: Mapping[str, Any], chip: str, model: str, s: Study) -> Dict[str, Any]:
    """The step as ``vlsr.compare`` takes it, to say how far a gap is settled. From the run that is already there."""
    from vlsr import compare, roofline
    inner = roofline._evaluate_one
    roofline._evaluate_one = lambda *a, **k: (hw, result, s.names[0], None)
    try:
        found = compare.price((model, chip, WORK[s.work], s.users, s.context))
    finally:
        roofline._evaluate_one = inner
    return {**found, "table": found["table"].tolist(), "count": found["count"].tolist(), "chip": s.names[0], "own_logic": found["own_logic"] or study_machine.is_tables(s.chip)}


def settled(before: "Result", after: "Result") -> Optional[Dict[str, Any]]:
    """How far the gap in speed is settled (docs/COMPARE.md): {size of the error each side may have of its own: of 100 assumed scenarios, how many keep the order}. None where both are the same number."""
    import numpy as np
    from vlsr.compare import judge
    sides = [{**r.raw["priced"], "name": n, "table": np.array(r.raw["priced"]["table"]), "count": np.array(r.raw["priced"]["count"])} for n, r in (("before", before), ("after", after))]
    found = judge(*sides)["speed"]
    return None if found["verdict"] == "same" else {row["side"]: math.floor(100 * row["share_of_draws"] + 1e-9) for row in found["sizes"]}


def _files(s: Study, folder: Path) -> Tuple[str, str]:
    import yaml
    chip, model = s.chip, s.model
    if isinstance(chip, Mapping):
        data = study_machine.hardware(chip) if study_machine.is_tables(chip) else knobs.plain(chip)
        chip = str(folder / "chip.yaml")
        Path(chip).write_text(yaml.safe_dump(json.loads(json.dumps(data)), sort_keys=False))
    if isinstance(model, Mapping):
        (folder / s.names[1].replace("/", "_")).mkdir()
        model = str(folder / s.names[1].replace("/", "_") / "config.json")
        Path(model).write_text(json.dumps(s.model))
    return chip, model


@contextlib.contextmanager
def _installed(s: Study):
    """The compiled machine as the engine takes it, somebody's own parts put in, for its counts and rates."""
    from vlsr import evaluate
    inner, seen = evaluate._evaluate, []

    def watch(hw, wl, **options):
        hw = study_parts.install(hw, s.parts, s.chip)
        seen.append(hw)
        return inner(hw, wl, **options)
    evaluate._evaluate = watch
    try:
        with study_parts.compiled_with(s.chip, s.parts), study_parts.longer_wait(s.parts, seen, s.chip):
            yield seen
    finally:
        evaluate._evaluate = inner


def _array(hw: Any) -> Optional[Dict[str, Any]]:
    """What a tile's equation needs."""
    unit = next((u for u in hw.compute if u.kind == "systolic"), None) if hw is not None else None
    level = next((m for m in hw.memory if m.name in ("local", "sram")), None) if unit is not None else None
    if level is None or not unit.shape:
        return None
    hz, bus = unit.freq_ghz * 1e9, (hw.links or {}).get("logic_controller_to_bank")
    return {"rows": unit.shape[0], "columns": {f: unit.shape[1] * n for f, n in unit.macs_per_pe_per_cycle.items()}, "count": unit.count, "load": unit.weight_load_rows_per_cycle or 1, "hz": hz,
            "ports_bytes": level.bandwidth_bytes_per_s / hz, "bus_bytes": bus.bandwidth_bytes_per_s / hz if bus and bus.bandwidth_bytes_per_s else None}


# ---- a study that is refused --------------------------------------------------------------------------------------------------------------------------------

def _used(s: Study) -> Tuple[Optional[float], bool]:
    """(mm2 the die needs, whether it has them), from a compile alone: a second or two."""
    if study_machine.is_tables(s.chip):
        room = study_machine.die(s.chip)
        return room["used_mm2"], room["used_mm2"] <= room["of_mm2"]
    from vlsr import node_scaling, packaging_compare
    from vlsr.bundled import model
    from vlsr.chipspec import compile_chip, runner
    from vlsr.design import inspect_config
    try:
        chip = compile_chip(knobs.plain(s.chip))
        path = chip.base_path.with_name(f"{chip.design_edits.get('package_kind', chip.base_path.stem)}.yaml")
        with study_parts.compiled_with(s.chip, s.parts), runner._design_scope(chip.design_edits), node_scaling.use(chip.design_edits.get("node_nm"), clock_basis=chip.design_edits.get("clock_basis")):
            design = packaging_compare._design(str(path), "decode", "shared", None, 1)
            runner._mutate(design, chip, str(Path(model("smollm2_135m")).resolve()))
            found = inspect_config(design, config_dir=path.parent)
    except ValueError as error:
        needs = re.search(r"needs ([\d.,]+) mm", str(error))
        return (float(needs[1].replace(",", "")) if needs else None), False
    return runner._find(found, "placement_budget")["die_used_mm2"], True


def _fixes(s: Study) -> List[Study]:
    """The changed chip knob nearest to what was asked that fits the die: alone, and with the shared SRAM cut to 2 MiB, which costs these chips little. Each is compiled, and the first is run."""
    asked = {k: knobs.find(k).check(v) for k, v in (s.changes.get("chip") or {}).items()}
    need, fits = _used(s) if knobs.is_design(s.chip) or study_machine.is_tables(s.chip) else (None, True)
    if fits or not asked or need is None:
        return []
    die, out = _die(s), []
    small = {"shared_sram.size": 2 * knobs.MIB} if knobs.is_design(s.chip) and s.values()["shared_sram.size"] > 2 * knobs.MIB else {}
    for name, value in asked.items():
        knob = knobs.find(name)
        if knob.choices or not s.start.get(name) or value <= s.start.get(name):
            continue
        for extra in ({}, small) if small and name != "shared_sram.size" else ({},):
            at_most, was = value, s.start.get(name)
            with contextlib.suppress(StudyError):
                low, high = _used(s.change(chip={name: was, **extra}))[0], _used(s.change(chip=extra))[0] if extra else need
                if low is None or high is None or high <= low:
                    continue
                at_most = was + math.floor((die - low) / (high - low) * (value - was) / knob.step) * knob.step
                while at_most > was:
                    near = s.change(chip={name: at_most, **extra})
                    if _used(near)[1]:
                        out.append((value - at_most, len(extra), near))
                        break
                    at_most -= knob.step
    return [near for *_, near in sorted(out, key=lambda x: x[:2])]


def _die(s: Study) -> float:
    if study_machine.is_tables(s.chip):
        return float(s.chip["tables"]["die"]["area_mm2"])
    return float(next(d for d in knobs._base_hardware(s.chip["base"])["dies"] if d["role"] == "logic")["area_mm2"])


# ---- side by side -------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Row:
    id: str
    level: str
    name: str
    unit: str
    better: str                                 # lower | higher
    before: float
    after: float
    kind: str                                   # floor | estimate | simulation | RTL | layout | measurement
    limit_before: Optional[str] = None
    limit_after: Optional[str] = None
    runner_up: Optional[str] = None             # what would limit it next
    runner_up_ratio: Optional[float] = None     # how much faster until then
    terms: Optional[Mapping[str, float]] = None
    of: Tuple[float, float] = (1.0, 1.0)        # what each side does in that time: a tile's row counts the multipliers of all arrays, before and after

    @property
    def ratio(self) -> float:
        """Above 1 is better, for the same work."""
        x, y = self.before / self.of[0], self.after / self.of[1]
        a, b = (x, y) if self.better == "lower" else (y, x)
        return a / b if b else math.inf if a else 1.0


class Rows(list):
    """Rows, printed as a table. ``row("chip.tokens_per_s")`` finds one."""

    def __init__(self, rows: Iterable[Row], title: str = "", settled: Optional[Mapping[float, int]] = None, notes: Sequence[str] = ()):
        super().__init__(rows)
        self.title, self.settled, self.notes = title, settled, list(notes)

    def row(self, name: str) -> Row:
        found = next((r for r in self if r.id == name), None)
        if found is None:
            raise StudyError(f"no row {name!r}; there are {', '.join(r.id for r in self)}")
        return found

    def __str__(self) -> str:
        num = lambda v: f"{v:,.4g}" if abs(v) < 1e4 else f"{v:,.0f}"
        lines = [self.title, "", f"{'':40s}{'before':>10s}{'after':>10s} {'unit':12s}{'better':>8s}  {'limit':44s}{'next limit':32s}kind"]
        for r in self:
            limit = r.limit_before or "" if r.limit_before == r.limit_after else f"{r.limit_before} -> {r.limit_after}"
            then = f"{r.runner_up}, {r.runner_up_ratio:.2f}x on" if r.runner_up else ""
            lines.append(f"{r.name:40s}{num(r.before):>10s}{num(r.after):>10s} {r.unit:12s}{r.ratio:7.3f}x  {limit:44s}{then:32s}{r.kind}")
        return "\n".join(lines + [""] * bool(self.notes) + self.notes)


def _tile(found: Mapping[str, Any], s: Study, expert: bool) -> Optional[Dict[str, float]]:
    """Clocks one tile of weights holds an array, term by term: the equation of docs/results/fixed_area.md. The longest is the time."""
    a, fmt = found["array"], s.values().get("format.products", "int8")
    text = knobs._text(s.model) if isinstance(s.model, Mapping) else {}
    if a is None or fmt not in a["columns"]:
        return None
    tokens = s.users if s.work == "generate" else s.users * s.context
    if expert:
        active, of = text.get("num_experts_per_tok"), next((text[k] for k in ("num_experts", "n_routed_experts", "num_local_experts") if text.get(k)), None)
        if not active or not of:
            return None
        share = active / of
        tokens = tokens * share / (1 - (1 - share) ** tokens)              # of an expert that gets any
    weight = {"int8": 1, "bf16": 2}.get(s.values().get("format.weights", fmt), 1)
    out = {"tokens": tokens, "weight loader": a["rows"] / a["load"], "sum ports": 8 * a["columns"][fmt] * tokens * a["count"] / a["ports_bytes"]}
    if a["bus_bytes"]:
        out["bus"] = weight * a["rows"] * a["columns"][fmt] * a["count"] / (a["bus_bytes"] / 1.25)          # an 8-byte request goes out for each 32 bytes that come back
    return {k: round(v, 9) for k, v in out.items()}


def _named(terms: Mapping[str, float]) -> List[Tuple[str, float]]:
    return sorted(terms.items(), key=lambda kv: -kv[1])                     # a tie stays in the order of the equation


def _limit(op: Mapping[str, Any], found: Mapping[str, Any], without: Optional[str] = None) -> Tuple[str, float]:
    """(what an operation waits for, seconds), and what it would be ``without`` that limit."""
    terms = {k: v for k, v in op["terms_s"].items() if k != "memory_completion"}
    late = max(0.0, op["time_s"] - max(terms.values(), default=0.0))
    named: Dict[str, float] = {}
    for k, v in terms.items():
        name = _say(k, op, found)
        named[name] = max(named.get(name, 0.0), v)
    named.pop(without, None)
    name, t = max(named.items(), key=lambda kv: kv[1], default=("nothing else", 0.0))
    return name, late + t


def _say(term: str, op: Mapping[str, Any], found: Mapping[str, Any]) -> str:
    term = ":".join(term.split(":")[:2])
    tile = found.get("tile_expert" if op["layer"] == "experts" else "tile_dense")
    if term == "compute:mxu" and tile and op["layer"] in ("experts", "dense") and tile["weight loader"] > tile["tokens"]:
        return "weight loader"
    if term == "memory:local" and op["layer"] in ("experts", "dense", "mixing"):
        return "sum ports"
    return LIMITS.get(term) or LIMITS.get("compute:" + term.split(":")[-1]) or term.split(":")[-1].replace("_", " ")


def _group(found: Mapping[str, Any], ops: Sequence[Mapping[str, Any]]) -> Tuple[float, str, Tuple[str, float]]:
    """(seconds, what most of them wait for, (what they would wait for without it, how much faster they were))."""
    whole = sum(o["time_s"] for o in ops)

    def most(without=None):
        by: Dict[str, float] = {}
        for o in ops:
            name, t = _limit(o, found, without)
            by[name] = by.get(name, 0.0) + t
        return max(by, key=by.get), sum(by.values())
    first = most()[0]
    then, rest = most(first)
    return whole, first, (then, whole / rest if rest else math.inf)


def _levels(before: Result, after: Result) -> List[Row]:
    b, a, out = dict(before.raw), dict(after.raw), []
    for found, r in ((b, before), (a, after)):
        found["tile_dense"], found["tile_expert"] = _tile(found, r.study, False), _tile(found, r.study, True)
    if b["clock"] and a["clock"]:
        out.append(Row("circuit.clock", "circuit", "clock of the arrays", "ns", "lower", b["clock"]["clock_ns"], a["clock"]["clock_ns"], "estimate", b["clock"]["set_by"], a["clock"]["set_by"], *_next(a["clock"]["periods_ns"])))
    for name, said in (("dense", "one tile of a dense product"), ("expert", "one tile of an expert")):
        x, y = b[f"tile_{name}"], a[f"tile_{name}"]
        if x and y:
            out.append(Row(f"tile.{name}", "tile", said, "clocks", "lower", max(x.values()), max(y.values()), "estimate", _named(x)[0][0], _named(y)[0][0], *_next(y), y, tuple(float(f["array"]["rows"] * f["array"]["columns"]["int8"] * f["array"]["count"]) for f in (b, a))))
    for layer, _, said in LAYERS:
        x, y = ([o for o in found["operations"] if o["layer"] == layer] for found in (b, a))
        if x and y:
            (t, limit, _), (u, limit_after, then) = _group(b, x), _group(a, y)
            out.append(Row(f"layer.{layer}", "layer", said, "ms", "lower", t * 1e3, u * 1e3, "simulation", limit, limit_after, *then))
        elif x or y:
            out.append(Row(f"layer.{layer}", "layer", said, "ms", "lower", 1e3 * sum(o["time_s"] for o in x), 1e3 * sum(o["time_s"] for o in y), "simulation"))
    (_, limit, _), (_, limit_after, then) = _group(b, b["operations"]), _group(a, a["operations"])
    chip = lambda id, name, unit, better, x, y, kind="simulation", *more: out.append(Row(f"chip.{id}", "chip", name, unit, better, x, y, kind, *more)) if x is not None and y is not None else None
    chip("tokens_per_s", "one chip", "tokens/s", "higher", before.tokens_per_s, after.tokens_per_s, "simulation", limit, limit_after, *then)
    if before.j_per_token and after.j_per_token:
        chip("mj_busy", "energy of a token, never idle", "mJ", "lower", 1e3 * before.j_per_token, 1e3 * after.j_per_token)
        if b["idle_w"] is not None and a["idle_w"] is not None:
            pace = max(b["step_s"] / b["tokens"], a["step_s"] / a["tokens"])         # both make a token each ``pace`` seconds; the faster one waits
            waits = lambda f: 1e3 * (f["energy_j"] / f["tokens"] + f["idle_w"] * (pace - f["step_s"] / f["tokens"]))
            chip("mj_same_traffic", "energy of a token, same traffic", "mJ", "lower", waits(b), waits(a))
        chip("watts", "power", "W", "lower", before.watts, after.watts)
    chip("used_mm2", "area used", "mm2", "lower", before.used_mm2, after.used_mm2, "estimate")
    out.append(Row(f"step.{after.study.work}", "step", "one step", "ms", "lower", 1e3 * before.step_s, 1e3 * after.step_s, "simulation", limit, limit_after, *then))
    return out + _many(before, after)


def _next(terms: Mapping[str, float]) -> Tuple[Optional[str], Optional[float]]:
    order = _named(terms)
    return (order[1][0], order[0][1] / order[1][1]) if len(order) > 1 and order[1][1] else (None, None)


def _counts(*sides: Result) -> List[int]:
    return sorted({*SCALES, *(n for r in sides if (n := r.study.scale.get("chips", 1)) > 1)})


def _many(before: Result, after: Result) -> List[Row]:
    """8 and 64 chips, and as many as either study names: the one-chip step split ideally, with the network of ``vlsr.rack``. Both sides are split the way that is fastest for the first,
    unless the split is what was changed: then each has its own. Where the number of chips was changed, the first row sets the two against each other."""
    out = []
    was, now = (r.study.scale.get("split", "best") for r in (before, after))
    waits = lambda r: "network" if r["comm_s"] > r["compute_s"] else "the chip"
    then = lambda y: ("the chip" if waits(y) == "network" else "network", y["step_s"] / min(y["comm_s"] or y["step_s"], y["compute_s"]))
    few, many = (r.study.scale.get("chips", 1) for r in (before, after))
    if few != many:
        x, y = ((_rack(r, n, _splits(told))[0] if n > 1 else {"tokens_per_s": r.tokens_per_s, "comm_s": 0.0, "compute_s": r.step_s}) for r, n, told in ((before, few, was), (after, many, now)))
        if x and y:
            out.append(Row("scale.changed", "scale", f"{few} -> {many} chips" + f", {SPLITS[y['strategy']]}" * (many > 1), "tokens/s", "higher", x["tokens_per_s"], y["tokens_per_s"], "estimate", waits(x), waits(y), *(then(y) if many > 1 else ())))
    for n in _counts(before, after):
        x, _ = _rack(before, n, _splits(was))
        y, _ = _rack(after, n, _splits(now) if was != now else (x["strategy"],)) if x else (None, None)
        if y:
            how = SPLITS[x["strategy"]] if x["strategy"] == y["strategy"] else f"{x['strategy']} -> {y['strategy']}"
            out.append(Row(f"scale.{n}", "scale", f"{n} chips, {how}", "tokens/s", "higher", x["tokens_per_s"], y["tokens_per_s"], "estimate", waits(x), waits(y), *then(y)))
    return out


def _network(study: "Study") -> str:
    return study.scale.get("network", TOPOLOGY)


def _splits(told: str) -> Tuple[str, ...]:
    return ("tp", "ep", "pp") if told == "best" else (told,)


def _no_split(before: Result, after: Result) -> List[str]:
    """A line for each number of chips that a study cannot be split over, with what would do."""
    out = []
    for n in _counts(before, after):
        for r in (before, after):
            told = r.study.scale.get("split", "best")
            row, why = _rack(r, n, _splits(told))
            if row is None and why:
                out.append(f"No row for {n} chips: {why}." + (' A copy on each chip, with users of its own: scale={"split": "dp"}.' if told != "dp" else ""))
                break
    return out


def _all_chips(one: Result) -> Result:
    chips, told = one.study.scale["chips"], one.study.scale.get("split", "best")
    row, why = _rack(one, chips, _splits(told))
    if row is None:
        raise StudyError(f"{one.study.names[1]} over {chips} chips: {why or 'this model is known by name only, so it cannot be split'}.", [one.study.change(scale={"split": "dp"})] if why and told != "dp" else ())
    return replace(one, tokens_per_s=row["tokens_per_s"], step_s=row["step_s"], j_per_token=row["j_per_token"], watts=row["rack_power_w"], kind="estimate", chips=chips, split=row["strategy"], network=_network(one.study))


def _rack(r: Result, chips: int, splits: Sequence[str]) -> Tuple[Optional[Dict[str, Any]], str]:
    """(the fastest of these splits, "") or (None, why none of them can be made)."""
    from vlsr import accuracy, rack
    if not isinstance(r.study.model, Mapping):
        return None, ""
    with tempfile.TemporaryDirectory() as tmp:
        chip, model = _files(r.study, Path(tmp))
        shape = rack.model_shape(model, r.raw["one"].get("activation_format"))
        with accuracy.network(chip):
            rows = [row for split in splits for row in rack._sweep_rows(shape, r.raw["one"], [chips], _network(r.study), split, "ring", 1.0)]
    return max((row for row in rows if "skipped" not in row), key=lambda row: row["tokens_per_s"], default=None), "; ".join(dict.fromkeys(row["skipped"] for row in rows if "skipped" in row))


# ---- why ----------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Operation:
    """One kind of operation on both sides. Milliseconds of a step, and bytes that go to memory outside the die."""
    name: str
    count: int
    before: float
    after: float
    limit_before: str
    limit_after: str
    off_chip_before: float
    off_chip_after: float


@dataclass(frozen=True)
class Limit:
    """An operation that waits for something else than before."""
    name: str
    before: str
    after: str
    ms_before: float
    ms_after: float


@dataclass(frozen=True)
class Crossed:
    """A tensor that lives in another memory than before: how many of its bytes, and of how many."""
    tensor: str
    bytes: float
    of: float
    before: str
    after: str


@dataclass(frozen=True)
class Why:
    moved: List[Operation]
    unmoved: List[Operation]
    crossed: List[Crossed]
    off_chip: List[Operation]                   # operations whose traffic to memory outside the die changed
    limits: List[Limit]
    only: Dict[str, List[str]]                  # operations one side alone has
    ms: Tuple[float, float]

    def __str__(self) -> str:
        gb = lambda v: f"{v / 1e9:.3g} GB" if v >= 1e9 else f"{v / 1e6:.3g} MB"
        step = self.ms[0] - self.ms[1]
        line = lambda o: f"  {o.name:34s}{o.before:9.3f} ->{o.after:9.3f} ms  " + (o.limit_before if o.limit_before == o.limit_after else f"{o.limit_before} -> {o.limit_after}")
        out = [f"The step: {self.ms[0]:.2f} -> {self.ms[1]:.2f} ms.", "", f"Moved ({len(self.moved)} of {len(self.moved) + len(self.unmoved)} kinds of operation, {sum(o.before - o.after for o in self.moved):+.2f} of {step:+.2f} ms):", *map(line, self.moved[:12])]
        out += [f"  and {len(self.moved) - 12} smaller"] * (len(self.moved) > 12)
        out += ["", f"Did not move ({sum(o.after for o in self.unmoved):.2f} ms):", *map(line, self.unmoved[:6])] + [f"  and {len(self.unmoved) - 6} smaller"] * (len(self.unmoved) > 6)
        out += ["", "Tensors that live in another memory:" if self.crossed else "No tensor lives in another memory.", *(f"  {c.tensor}: {gb(c.bytes)} of {gb(c.of)}, {c.before} -> {c.after}" for c in self.crossed)]
        if self.off_chip:
            out += ["", "Traffic to memory outside the die, a step:", *(f"  {o.name:34s}{gb(o.off_chip_before)} -> {gb(o.off_chip_after)}" for o in self.off_chip[:12])]
        return "\n".join(out + [f"  Only {side}: {', '.join(names)}" for side, names in self.only.items() if names])


def _why(before: Result, after: Result) -> Why:
    b, a = dict(before.raw), dict(after.raw)
    for found, r in ((b, before), (a, after)):
        found["tile_dense"], found["tile_expert"] = _tile(found, r.study, False), _tile(found, r.study, True)
    x, y = ({o["name"]: o for o in found["operations"]} for found in (b, a))
    outside = lambda o, found: sum(v for k, v in o["bytes"].items() if k in found["off_chip"])
    rows = [Operation(n, y[n]["count"], 1e3 * x[n]["time_s"], 1e3 * y[n]["time_s"], _limit(x[n], b)[0], _limit(y[n], a)[0], outside(x[n], b), outside(y[n], a)) for n in x if n in y]
    differs = lambda p, q: abs(p - q) > SAME * max(p, q)
    moved = sorted((o for o in rows if differs(o.before, o.after)), key=lambda o: -abs(o.before - o.after))
    unmoved = sorted((o for o in rows if not differs(o.before, o.after)), key=lambda o: -o.after)
    return Why(moved, unmoved, _crossed(b["tensors"], a["tensors"]), sorted((o for o in rows if differs(o.off_chip_before, o.off_chip_after)), key=lambda o: -abs(o.off_chip_before - o.off_chip_after)),
               [Limit(o.name, o.limit_before, o.limit_after, o.before, o.after) for o in sorted(rows, key=lambda o: -o.before) if o.limit_before != o.limit_after],
               {"before": [n for n in x if n not in y], "after": [n for n in y if n not in x]}, (1e3 * before.step_s, 1e3 * after.step_s))


def _crossed(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]]) -> List[Crossed]:
    """By the share of each tensor that every memory holds, so that a tensor that only grew has not crossed."""
    def shares(rows):
        out: Dict[str, Dict[str, float]] = {}
        for r in rows:
            out.setdefault(r["tensor"], {})[r["level"]] = r["bytes"]
        return out
    x, y, out = shares(before), shares(after), []
    for tensor in x:
        whole, was = sum(y.get(tensor, {}).values()), sum(x[tensor].values())
        if not whole or not was:
            continue
        change = {level: y[tensor].get(level, 0.0) / whole - x[tensor].get(level, 0.0) / was for level in {*x[tensor], *y[tensor]}}
        lost, gained = min(change, key=change.get), max(change, key=change.get)
        if change[gained] > 1e-9:
            out.append(Crossed(tensor, change[gained] * whole, whole, lost, gained))
    return sorted(out, key=lambda c: -c.bytes)

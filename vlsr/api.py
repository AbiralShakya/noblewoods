"""The Python way in: ``card = vlsr.run(model, chip, batch=..., context=...)``.

``model`` is a bundled model's id (``vlsr.list_models()``), a Hugging Face id or link, or the path of a ``config.json``
or of the folder that holds one. ``chip`` is any of

* a bundled chip spec's name (``vlsr.list_chips()``, e.g. ``"nw45_final_fast"``) or a hardware preset's name
  (``vlsr.list_presets()``, e.g. ``"nvidia_b200"``);
* a chip spec file or mapping (``chip:`` + ``base:`` keys, the one-page format of :mod:`vlsr.chipspec`);
* a design file (a YAML with a ``hardware:`` block, e.g. ``examples/process_packs/final_45nm.yaml``); its workload is
  replaced by ``model``, ``batch``, ``context`` and ``phase``;
* a hardware file or mapping (the ``hardware:`` block alone).

The ``examples/...`` and ``data/...`` paths of a source checkout work from any directory. A file or folder under the
working directory wins over a bundled name.

The result is a :class:`Card` with the fields the command-line design card prints for one point (``tokens_per_s``,
``energy_j_per_token``, ``energy_split``, ``limits``, ``source``), plus the full simulator result in ``card.result``.
A design the simulator refuses at this point (the model does not fit, a limit is exceeded, a needed number is not
published) is an answer: ``card.feasible`` is False and ``card.infeasible`` says why. An argument that is wrong in
itself raises ``ValueError``, or ``FileNotFoundError`` for a file or Hub model that does not exist. Nothing is written
to the working directory.
"""
from __future__ import annotations

import copy
import operator
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

__all__ = ["Card", "list_chips", "list_models", "list_presets", "run"]

# The energy groups of the design card (vlsr.firstanswer.GROUPS), first matching prefix wins.
GROUPS = (("compute", ("compute",)), ("on-die SRAM", ("memory:sram", "memory:local", "memory:sram_local")),
          ("HBM devices", ("memory:hbm",)), ("memory controllers", ("memory_controller",)),
          ("links and buses", ("link",)), ("clock (always on)", ("clock",)),
          ("static (leakage, standby)", ("static",)))
UNVERIFIED = "unverified: "        # how the reason of a point starts when a limit could not be checked


@dataclass
class Card:
    """One design point: what ``vlsr design`` and the design card print, as Python values.

    ``feasible`` is True only for a point the simulator fully checked. Otherwise ``infeasible`` holds the reason, which
    starts with ``unverified:`` when no limit was exceeded but one could not be checked."""

    chip: str
    model: str
    batch: int
    context: int
    phase: str
    feasible: bool
    tokens_per_s: Optional[float] = None
    energy_j_per_token: Optional[float] = None
    step_time_s: Optional[float] = None
    power_w: Optional[float] = None
    energy_split: List[Tuple[str, float]] = field(default_factory=list)   # (group, J/token), largest first
    limits: List[Tuple[str, float]] = field(default_factory=list)         # (component, seconds per step), largest first
    infeasible: Optional[str] = None
    source: str = "full simulator"
    process: Optional[Dict[str, Any]] = None       # the non-default process pack's summary (carried roles, label)
    notes: List[str] = field(default_factory=list)  # evaluator warnings that change how to read the numbers
    result: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def points(self) -> List[Dict[str, Any]]:
        """The card as a one-point list, in the layout of the command-line card's ``points``."""
        return [{k: v for k, v in self.to_dict().items() if k not in ("chip", "model", "result")}]

    def to_dict(self, result: bool = False) -> Dict[str, Any]:
        """The card as plain values that ``json.dumps`` takes; ``result=True`` adds the full simulator result."""
        d = asdict(self if result else replace(self, result={}))
        if not result:
            d.pop("result")
        return d

    def __str__(self) -> str:
        head = f"{self.chip} running {Path(self.model).parent.name if self.model.endswith('config.json') else self.model}"
        head += f", {self.phase}, batch {self.batch}, context {self.context}"
        if not self.feasible:
            reason = str(self.infeasible)
            return f"{head}\n  {reason if reason.startswith(UNVERIFIED) else f'infeasible: {reason}'}"
        def num(value, fmt, unit):
            return f"{value:{fmt}} {unit}" if value is not None else f"(no {unit})"

        step = num(self.step_time_s * 1e3 if self.step_time_s is not None else None, ".3f", "ms")
        lines = [head, f"  {num(self.tokens_per_s, ',.2f', 'tokens/s')}   {num(self.energy_j_per_token, '.4g', 'J/token')}"
                       f"   {num(self.power_w, '.1f', 'W')}   step {step}   ({self.source})"]
        total = sum(v for _, v in self.energy_split) or 1.0
        if self.energy_split:
            lines.append("  energy:  " + ", ".join(f"{g} {v / total:.0%}" for g, v in self.energy_split[:5]))
        if self.limits:
            lines.append("  time:    " + ", ".join(f"{k} {v * 1e3:.3g} ms" for k, v in self.limits[:4]))
        lines += [f"  note:    {note}" for note in self.notes]
        if self.process:
            lines.append(f"  process: {self.process['label']}")
            if self.process.get("carried_roles"):
                lines.append(f"           carried from 45 nm: {len(self.process['carried_roles'])} data roles, "
                             f"SRAM {bool(self.process.get('sram_technology'))}, "
                             f"off-die lanes {self.process.get('attachment_technology')}")
        return "\n".join(lines)

    def _repr_pretty_(self, p, cycle):    # IPython / notebooks
        p.text(str(self))


def step_tokens(res: Mapping[str, Any], batch: int, context: int, phase: str) -> int:
    """Tokens one step processes: the simulator's count, else a batch of one token (decode) or of prompts (prefill)."""
    return int(res.get("tokens_per_step_system") or batch * (context if phase == "prefill" else 1))


def energy_groups(by_component: Mapping[str, float], tokens: float) -> List[Tuple[str, float]]:
    """J/token per design-card group from the simulator's energy_by_component (J per step of ``tokens`` tokens)."""
    out: Dict[str, float] = {}
    for key, joules in by_component.items():
        group = next((g for g, prefixes in GROUPS if key.startswith(prefixes)), "other")
        if key.startswith("clock crossing"):
            group = "clock domain crossings"
        out[group] = out.get(group, 0.0) + joules / tokens
    return sorted(out.items(), key=lambda kv: -kv[1])


def _read(chip) -> Tuple[Optional[dict], Optional[Path]]:
    from vlsr.spec import load_mapping_file

    if isinstance(chip, Mapping):
        return dict(chip), None
    p = Path(str(chip)).expanduser()
    if p.suffix in (".yaml", ".yml", ".json") and p.is_file():
        return load_mapping_file(p), p.resolve().parent
    return None, None


def preset_names() -> List[str]:
    """The hardware presets, real chips included: what ``chip`` and ``hardware: {extends: <name>}`` may name."""
    root = Path(__file__).resolve().parent / "presets" / "hw"
    return sorted({p.stem for p in root.rglob("*.yaml")})


list_presets = preset_names


def list_models() -> List[str]:
    """The ids of the models that ship with VLSR and need no network (``data/models``)."""
    from vlsr import bundled

    return sorted(bundled.models())


def list_chips() -> List[str]:
    """The names of the chip specs that ship with VLSR (``examples/chips``)."""
    from vlsr.cli_input import chip_specs

    return sorted(chip_specs())


def _is_chip_spec(d: Mapping) -> bool:
    return "chip" in d and "base" in d


def _count(value: Any) -> int:
    """A positive whole number, numpy's integers included."""
    try:
        number = 0 if isinstance(value, bool) else operator.index(value)
    except TypeError:
        number = 0
    if number < 1:
        raise ValueError("batch and context must be positive integers")
    return number


def _model_ref(model: Any) -> str:
    """The model as the evaluator takes it: a resolved local path, or a Hugging Face reference."""
    from vlsr import bundled, cli_input
    from workloads.hub import looks_like_url, parse_hub_reference

    if not isinstance(model, (str, os.PathLike)):
        raise ValueError(f"model: give a bundled model id, a Hugging Face id or a config.json path, got "
                         f"{type(model).__name__}")
    ref = os.fspath(model)
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("the model is empty: give a bundled model id, a Hugging Face id or a config.json path")
    if looks_like_url(ref):
        return str(parse_hub_reference(ref))
    if not isinstance(model, os.PathLike):
        ref = bundled.model(ref)
    local = Path(ref).expanduser()
    if local.exists():
        if local.is_dir() and not (local / "config.json").is_file():
            raise FileNotFoundError(f"model {ref}: the directory has no config.json")
        cli_input.check_model(str(local))
        return str(local.resolve())
    if isinstance(model, os.PathLike) or local.is_absolute() or ref.startswith(("~", ".")) \
            or ref.lower().endswith(cli_input.YAML_SUFFIXES):
        raise FileNotFoundError(f"model {ref}: no such file"
                                + cli_input.did_you_mean(cli_input.similar_models(ref)))
    return str(parse_hub_reference(ref)) if "@" in ref else cli_input.check_model(ref)


def _chip_ref(chip: Any) -> Tuple[Any, Optional[dict], Optional[Path]]:
    """(chip, its declaration, the folder its relative paths start from)."""
    from vlsr import bundled, cli_input

    if isinstance(chip, Mapping):
        return chip, dict(chip), None
    names = "give a chip spec, a design or hardware YAML, a mapping, or a preset name"
    if not isinstance(chip, (str, os.PathLike)) or not isinstance(os.fspath(chip), str) or not os.fspath(chip).strip():
        raise ValueError(f"chip {chip!r}: {names}")
    ref = bundled.chip(os.fspath(chip))
    data, base_dir = _read(ref)
    if data is not None:
        return ref, data, base_dir
    if ref in preset_names():
        return ref, {"hardware": {"extends": ref}}, None
    path = Path(ref).expanduser()
    near = cli_input.did_you_mean(cli_input.similar_chips(ref))
    if ref.lower().endswith(cli_input.YAML_SUFFIXES) and not path.exists():
        raise FileNotFoundError(f"chip {ref}: no such file{near}")
    if path.exists():
        raise ValueError(f"chip {ref}: expected a .yaml, .yml or .json file")
    raise ValueError(f"chip {ref!r}: {names} ({', '.join(preset_names())}){near}")


def _own_circuits(hardware: dict, root: Path) -> bool:
    """A chip built from VLSR's circuits (vlsr.fabric/1), whose arrays multiply INT8 unless its design says otherwise."""
    from vlsr.design import _hardware

    return _hardware(copy.deepcopy(hardware), root).get("format") == "vlsr.fabric/1"


def _apply_process(hardware: dict, process: Any, root: Path) -> None:
    """Select a process pack and move the compute dies to its node: a die's node selects its routed compute and wires,
    so the pack alone would put its label on the old node's numbers."""
    from vlsr.design import _hardware
    from vlsr.techpack import DEFAULT, load_techpack

    pack = load_techpack(process)
    resolved = _hardware(hardware, root)            # the dies may come from the preset this hardware extends
    if resolved.get("format") != "vlsr.fabric/1":
        if pack.name == DEFAULT:
            return
        raise ValueError(f"process {str(process)!r}: {resolved.get('name') or 'this hardware'} states its own figures; "
                         "a process pack applies to chips built from VLSR's circuits (vlsr.fabric/1 hardware)")
    hardware["process"] = os.fspath(process)
    if dies := copy.deepcopy(resolved.get("dies")):
        for die in dies:
            if isinstance(die, dict) and die.get("role", "logic") == "logic" and "node" in die:
                die["node"] = pack.node
        hardware["dies"] = dies


def _check_declaration(config: Mapping[str, Any], root: Path) -> None:
    """Raise when a refused configuration is wrong in itself (a chip that names no hardware, an unknown format), rather
    than a design that cannot run this point."""
    from vlsr.design import _hardware, _scenario

    if not _hardware(config["hardware"], root).get("name"):
        raise ValueError("chip: the hardware has no name; name it, or extend a preset (extends: <preset name>)")
    _scenario(config["workload"])


def run(model: Union[str, os.PathLike], chip: Union[str, os.PathLike, Mapping[str, Any]], *, batch: int = 1,
        context: int = 4096, phase: str = "decode", process: Union[str, os.PathLike, None] = None,
        offline: Optional[bool] = None, detail: bool = False,
        precision: Optional[Mapping[str, str]] = None, build: Optional[Mapping[str, Any]] = None,
        format: Optional[str] = None) -> Card:
    """Evaluate ``model`` on ``chip`` at one (batch, context) point with the full simulator and return its card.

    ``batch`` is the number of sequences and ``context`` their length in tokens. ``phase`` is ``"decode"`` (one token
    per sequence) or ``"prefill"`` (the whole prompt).

    ``process`` selects a process pack (``vlsr.pack_names()`` or a pack YAML path) and moves the compute dies to its
    node, for chips built from VLSR's circuits. A chip spec states its own node, so it takes only packs of that node.

    ``offline=True`` reads Hugging Face models only from the local cache, as ``HF_HUB_OFFLINE=1`` does, for this call
    (the default for a local or bundled model).

    ``format`` names the number formats of every role at once, as serving software combines them: ``"nvfp4"``, ``"fp8"``, ``"int4-awq"``, ``"bf16"``
    (docs/NUMBER_FORMATS.md; not for chip specs). On a hardware preset or file, a format left out is the checkpoint's own, as on the command line. ``precision`` states single
    roles instead (``{"activations": "nvfp4"}``; not for chip specs); roles it leaves out come from the checkpoint on a preset, and from the design defaults in a design. ``detail``
    adds the per-operation tables to ``card.result``. ``build`` states workload build options, for example
    ``{"sampling_implementation": "gumbel_max"}``, the sampler of a GPU serving stack (docs/GPU_SAMPLER.md; not for chip specs).

    Raises ``ValueError`` for an argument that is wrong in itself and ``FileNotFoundError`` for a missing file or Hub
    model. A design that cannot run the point is returned as a card with ``feasible`` False."""
    return _run(model, chip, batch, context, phase, process, offline, detail, precision, build, format, bare="checkpoint")


def _run(model, chip, batch, context, phase="decode", process=None, offline=None, detail=False, precision=None, build=None, format=None, *, bare=None) -> Card:
    """``run``. ``bare`` is the format of a preset or hardware file that states none: "checkpoint", or None for the design defaults ``vlsr.roofline`` prices."""
    batch, context = _count(batch), _count(context)
    if phase not in ("decode", "prefill"):
        raise ValueError("phase must be 'decode' or 'prefill'")
    if precision is not None and not isinstance(precision, Mapping):
        raise ValueError('precision must map a tensor class to a format, such as {"activations": "nvfp4"}')
    if process is not None and not isinstance(process, (str, os.PathLike)):
        raise ValueError(f"process: give a pack name or a pack YAML path, got {type(process).__name__}")
    from workloads.hf import offline_scope

    chip, data, base_dir = _chip_ref(chip)
    model_ref = _model_ref(model)
    with offline_scope(Path(model_ref).exists() if offline is None else offline):
        if _is_chip_spec(data):
            if precision:
                raise ValueError("precision: chip specs carry their own formats; give a design or hardware YAML, or a "
                                 "preset")
            if format:
                raise ValueError("format: a chip spec states its own formats")
            if build:
                raise ValueError("build: a chip spec states its own choices (choices: {sampling: gumbel_max})")
            return _run_chip_spec(model_ref, chip, data, batch, context, phase, process)
        return _run_design(model_ref, chip, data, base_dir or Path.cwd(), batch, context, phase, process, detail,
                           precision, build, format, bare)


def _run_design(model, chip, data, root, batch, context, phase, process, detail, precision, build=None, format=None, bare=None) -> Card:
    config = copy.deepcopy(data if "hardware" in data else {"hardware": data})
    hardware = config["hardware"]
    if isinstance(hardware, str):                   # a design may name its hardware
        hardware = config["hardware"] = {"extends": hardware}
    if not isinstance(hardware, dict) or not hardware:
        raise ValueError("chip: hardware must be a preset name or a mapping with a name and compute, or one that "
                         "extends a preset (extends: <preset name>)")
    if process is not None:
        _apply_process(hardware, process, root)
    name = str(hardware.get("name") or (Path(str(chip)).stem if not isinstance(chip, Mapping) else "chip"))
    workload = config.get("workload") or {}
    if not isinstance(workload, Mapping):
        raise ValueError("chip: the design's workload must be a mapping")
    workload = {**workload, "model": model, "phase": phase, "batch": batch, "context": context}
    if precision:
        workload["precision"] = {**(workload.get("precision") or {}), **precision}
    if format is None and "workload" not in data and not (build or {}).get("format_recipe") and not _own_circuits(hardware, root):
        format = bare                       # "checkpoint": a bare GPU, TPU or other described chip: the model as it is stored, which is what ``vlsr run --hw`` prices
    if format is not None:
        workload["format"] = format
    if build:
        workload["build"] = {**(workload.get("build") or {}), **build}
    config["workload"] = workload
    from vlsr.design import evaluate_config
    from vlsr.mappers.base import EvaluationError

    try:
        result = evaluate_config(config, detail=detail, config_dir=root)
    except ValueError as error:     # a refused or infeasible design is an answer, not a crash
        if not isinstance(error, EvaluationError):
            _check_declaration(config, root)
        from vlsr.roofline import out_of_memory
        if out_of_memory(error):
            from vlsr.memory_advice import explain
            explain(error, model, chip, phase=phase, batch=batch, context=context, precision=precision)
        return Card(chip=name, model=model, batch=batch, context=context, phase=phase, feasible=False,
                    infeasible=f"{type(error).__name__}: {error}")
    return _card(name, model, batch, context, phase, result)


def _why_not(res: Mapping[str, Any]) -> str:
    """The reason of a point whose result is not feasible: the limits it exceeds, else the checks that are missing."""
    if reasons := res.get("infeasibility_reasons"):
        return "; ".join(map(str, reasons))
    if res.get("feasible") is not None:
        return "infeasible"
    missing = [*(res.get("unverified_reasons") or ()), *((res.get("board_power_constraint") or {}).get("missing") or ())]
    if res.get("metrics_scope") == "partial" or not missing:        # what no price could be given for
        missing += (res.get("memory_completion") or {}).get("missing") or ()
    thermal = res.get("thermal_detail") or {}
    if thermal.get("status") == "unchecked" and thermal.get("reason"):
        missing.append(thermal["reason"])
    return UNVERIFIED + ("; ".join(dict.fromkeys(map(str, missing))) or "a limit could not be checked")


def _card(name, model, batch, context, phase, result) -> Card:
    res = result.get("results", result)
    feasible = bool(res.get("feasible", True))
    times = res.get("time_by_component") or {}
    # energy_by_component is one mapped chip's step: times the mapped chips, over the step's tokens, J/token.
    tokens = step_tokens(res, batch, context, phase) / int(res.get("chips") or 1)
    # The chips that run the model, whose energy energy_split itemizes. A server preset's idle chips are a note; result["results"] keeps both.
    from vlsr.running_chips import box_note, running
    own = running(res, result.get("workload") if isinstance(result.get("workload"), Mapping) else None)
    tps, jpt, box = res.get("tokens_per_s"), own["j_per_token"], box_note(own, res.get("chips") or 1)
    return Card(chip=name, model=model, batch=batch, context=context, phase=phase, feasible=feasible,
                tokens_per_s=tps, energy_j_per_token=jpt, step_time_s=res.get("step_time_s"),
                power_w=tps * jpt if tps and jpt else None,
                energy_split=energy_groups(res.get("energy_by_component") or {}, tokens),
                limits=sorted(times.items(), key=lambda kv: -kv[1]),
                infeasible=None if feasible else _why_not(res),
                process=result.get("techpack"), notes=[*([res["lookup_tables"]["text"]] if res.get("lookup_tables") else ()), *([box] if box else ()),
                                                       *(str(d) for d in result.get("diagnostics") or () if "AccelForge" in str(d))], result=result)


def _run_chip_spec(model, chip, data, batch, context, phase, process) -> Card:
    from vlsr import techpack
    from vlsr.chipspec import compile_chip

    if process is not None and techpack.load_techpack(process).node != techpack.load_techpack().node:
        # The pack swaps data files; the dies would stay at the spec's node, under the pack's label.
        raise ValueError(f"process {str(process)!r}: a chip spec states its own node (process: {{node: 7}}); a pack of "
                         "another node needs a design YAML, such as examples/process_packs/final_7nm.yaml")
    compiled = compile_chip(chip if not isinstance(chip, Mapping) else dict(data))
    config = model
    if not Path(model).exists():                    # chip specs read a local config: the Hub's, from the cache
        from workloads.hf import hub_config_or_hint

        config = str(hub_config_or_hint(model).config)
    with techpack.use(process):
        row = compiled.evaluate(config, batch, context, phase=phase)
    feasible = bool(row.get("feasible"))
    # Per token and with the step's static and clock energy. The by_op aggregates are no substitute: no operation owns
    # the static energy, so a split built from them reads as a chip that draws nothing while it waits.
    comp = row.get("energy_j_per_token_by_component") or {}
    tps, jpt = row.get("tokens_per_s"), row.get("energy_j_per_token")
    return Card(chip=compiled.name, model=model, batch=batch, context=context, phase=phase, feasible=feasible,
                tokens_per_s=tps, energy_j_per_token=jpt, step_time_s=row.get("step_time_s"),
                power_w=tps * jpt if tps and jpt else None,
                energy_split=energy_groups(comp, 1) if jpt else [], limits=sorted((row.get("bound_s") or {}).items(), key=lambda kv: -kv[1]),
                infeasible=None if feasible else str(row.get("error") or "infeasible"),
                process=techpack.load_techpack(process).summary() if process else None, result=row)

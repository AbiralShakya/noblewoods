"""The Python way in: ``card = vlsr.run(model, chip, batch=..., context=...)``.

``model`` is a Hugging Face id or a ``config.json`` path; ``chip`` is any of

* a chip spec (``chip:`` + ``base:`` keys, the one-page format of :mod:`vlsr.chipspec`, when installed);
* a design file (a YAML with a ``hardware:`` block, e.g. ``examples/process_packs/final_45nm.yaml``); its workload is
  replaced by ``model``, ``batch``, ``context`` and ``phase``;
* a hardware file or mapping (the ``hardware:`` block alone), or a preset name (``vlsr.list_presets()``).

``process=`` selects a process pack (``"freepdk45"``, ``"asap7"``, or a pack YAML path) for chips built from our
circuits. The result is a :class:`Card` with the fields the command-line design card prints for one point
(``tokens_per_s``, ``energy_j_per_token``, ``energy_split``, ``limits``, ``source``), plus the full simulator result
in ``card.result``.
"""
from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

# The energy groups of the design card (vlsr.firstanswer.GROUPS), first matching prefix wins.
GROUPS = (("compute", ("compute",)), ("on-die SRAM", ("memory:sram", "memory:local", "memory:sram_local")),
          ("HBM devices", ("memory:hbm",)), ("memory controllers", ("memory_controller",)),
          ("links and buses", ("link",)), ("clock (always on)", ("clock",)),
          ("static (leakage, standby)", ("static",)))


@dataclass
class Card:
    """One design point: what ``vlsr design`` and the design card print, as Python values."""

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
        d = asdict(self)
        if not result:
            d.pop("result")
        return d

    def __str__(self) -> str:
        head = f"{self.chip} running {Path(self.model).parent.name if self.model.endswith('config.json') else self.model}"
        head += f", {self.phase}, batch {self.batch}, context {self.context}"
        if not self.feasible:
            return f"{head}\n  infeasible: {self.infeasible}"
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
    """Hardware presets a chip may name (``hardware: {extends: <name>}``)."""
    root = Path(__file__).resolve().parent / "presets" / "hw"
    return sorted({p.stem for p in root.rglob("*.yaml")})


def _is_chip_spec(d: Mapping) -> bool:
    return "chip" in d and "base" in d


def run(model: str, chip: Union[str, Path, Mapping[str, Any]], *, batch: int = 1, context: int = 4096,
        phase: str = "decode", process: Optional[str] = None, offline: Optional[bool] = None,
        detail: bool = False, precision: Optional[Mapping[str, str]] = None) -> Card:
    """Evaluate ``model`` on ``chip`` at one (batch, context) point with the full simulator and return its card.
    ``precision`` is merged into the workload's formats (``{"activations": "nvfp4"}``; not for chip specs)."""
    if type(batch) is not int or batch < 1 or type(context) is not int or context < 1:
        raise ValueError("batch and context must be positive integers")
    if phase not in ("decode", "prefill"):
        raise ValueError("phase must be 'decode' or 'prefill'")
    if offline or (offline is None and Path(str(model)).expanduser().is_file()):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    local = Path(str(model)).expanduser()
    if str(model).endswith((".json", ".yaml", ".yml")) and not local.is_file():
        raise FileNotFoundError(f"model {model}: no such file")
    model_ref = str(local.resolve()) if local.exists() else str(model)
    data, base_dir = _read(chip)

    if data is not None and _is_chip_spec(data):
        if precision:
            raise ValueError("precision: chip specs carry their own formats; give a design or hardware YAML, or a preset")
        return _run_chip_spec(model_ref, chip, data, batch, context, phase, process)

    if data is None:
        if isinstance(chip, str) and chip in preset_names():
            data, name = {"hardware": {"extends": chip}}, chip
        else:
            raise ValueError(f"chip {chip!r}: give a chip spec, a design or hardware YAML, a mapping, or a preset "
                             f"name ({', '.join(preset_names())})")
    if "hardware" not in data:
        data = {"hardware": data}
    config = copy.deepcopy(data)
    if process is not None:
        # The pack and the compute dies' node move together (a die's node selects its routed compute and wires).
        from vlsr.techpack import load_techpack

        pack = load_techpack(process)
        config["hardware"]["process"] = process
        for die in config["hardware"].get("dies") or ():
            if isinstance(die, dict) and die.get("role", "logic") == "logic" and "node" in die:
                die["node"] = pack.node
    name = str(config["hardware"].get("name") or (Path(str(chip)).stem if not isinstance(chip, Mapping) else "chip"))
    workload = dict(config.get("workload") or {})
    workload.update(model=model_ref, phase=phase, batch=batch, context=context)
    if precision:
        workload["precision"] = {**(workload.get("precision") or {}), **dict(precision)}
    config["workload"] = workload
    from vlsr.design import evaluate_config
    from vlsr.mappers.base import EvaluationError

    try:
        result = evaluate_config(config, detail=detail, config_dir=base_dir or Path.cwd())
    except (EvaluationError, ValueError) as error:     # a refused or infeasible design is an answer, not a crash
        return Card(chip=name, model=model_ref, batch=batch, context=context, phase=phase, feasible=False,
                    infeasible=f"{type(error).__name__}: {error}")
    return _card(name, model_ref, batch, context, phase, result)


def _card(name, model, batch, context, phase, result) -> Card:
    res = result.get("results", result)
    feasible = bool(res.get("feasible", True))
    reasons = res.get("infeasibility_reasons")
    times = res.get("time_by_component") or {}
    # energy_by_component is one mapped chip's step: times the mapped chips, over the step's tokens, J/token.
    tokens = step_tokens(res, batch, context, phase) / int(res.get("chips") or 1)
    # j_per_token covers every installed chip, idle ones included, so the card's power does too (tokens/s x J/token, as
    # the chip-spec path); one active chip's own power stays in result["results"]["power_w"].
    tps, jpt = res.get("tokens_per_s"), res.get("j_per_token")
    return Card(chip=name, model=model, batch=batch, context=context, phase=phase, feasible=feasible,
                tokens_per_s=tps, energy_j_per_token=jpt, step_time_s=res.get("step_time_s"),
                power_w=tps * jpt if tps and jpt else None,
                energy_split=energy_groups(res.get("energy_by_component") or {}, tokens),
                limits=sorted(times.items(), key=lambda kv: -kv[1]),
                infeasible=None if feasible else "; ".join(map(str, reasons or ())) or "infeasible",
                process=result.get("techpack"), notes=[str(d) for d in result.get("diagnostics") or ()
                                                       if "AccelForge" in str(d)], result=result)


def _run_chip_spec(model, chip, data, batch, context, phase, process) -> Card:
    try:
        from vlsr.chipspec import compile_chip
    except ImportError as error:
        raise ValueError("chip specs (chip: + base:) need vlsr.chipspec; give a design YAML instead") from error
    from vlsr import techpack

    compiled = compile_chip(chip if not isinstance(chip, Mapping) else dict(data))
    with techpack.use(process):
        row = compiled.evaluate(model, batch, context, phase=phase)
    feasible = bool(row.get("feasible"))
    # Per token and with the step's static and clock energy. The by_op aggregates are no substitute: no operation owns
    # the static energy, so a split built from them reads as a chip that draws nothing while it waits.
    comp = row.get("energy_j_per_token_by_component") or {}
    tps, jpt = row.get("tokens_per_s"), row.get("energy_j_per_token")
    return Card(chip=compiled.name, model=model, batch=batch, context=context, phase=phase, feasible=feasible,
                tokens_per_s=tps, energy_j_per_token=jpt, step_time_s=row.get("step_time_s"),
                power_w=tps * jpt if tps and jpt else None,
                energy_split=energy_groups(comp, 1) if jpt else [], limits=sorted((row.get("bound_s") or {}).items(), key=lambda kv: -kv[1]),
                infeasible=None if feasible else str(row.get("error")),
                process=techpack.load_techpack(process).summary() if process else None, result=row)

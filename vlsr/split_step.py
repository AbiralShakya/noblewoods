"""One rank's own step of a very large model: released number formats, splits people use, and identical layers priced once.

``vlsr.rack`` prices one chip's whole step and divides it. That is not enough for a model of a trillion parameters: the chip that holds
1/64 of the experts reads 1/64 of them, and the checkpoint's own formats decide whether it fits. Here the workload builder's graph of ONE RANK
(its own rows, heads and experts) goes through the full simulator, and the collectives that graph contains are priced by ``vlsr.rack``.

Everything here is asked for by name. Nothing in it runs in a default evaluation (``vlsr.run.ModelSource`` calls the plain builder).

* **Formats.** ``released``: every tensor in the format its checkpoint stores (config dtype and quantization_config, tensor by tensor);
  weights below 16 bits are widened to the model's own compute format, as the reference code does. ``native``: the same storage, but MXFP4 weights
  meet MXFP8 inputs in the tensor cores with no cast, at the FP8 rate, on a chip that multiplies both. Blackwell does ("Block scaled mixed precision MMA with
  A={mxf4,mxf6,mxf8} x B={mxf4,mxf6,mxf8}", 2x Hopper's FP8 rate, https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html), and SGLang
  serves MXFP4 experts so (https://github.com/sgl-project/sglang/pull/9667). ``None``: the chip's stated or default formats.
* **Splits.** ``ep``: experts dealt over the chips, everything else copied. ``ep_tp``: experts dealt over the chips and the dense parts split
  by tensor over groups of ``group`` chips. ``pp_ep_tp``: ``stages`` pipeline stages of such chips. Experts that do not divide over the
  chips are dealt over the largest chip count that divides them, and that many groups hold a copy each.
* **Layer reuse.** An operation's price depends on its shapes, formats and bytes. Layers whose operations agree in all of those (names aside)
  are simulated a few times and copied to the others. The first and last layers and one of every kind are always simulated,
  so a small SRAM that holds the first layer's cache, or a prefetch that looks one kernel ahead, sees its real neighbours.
"""
from __future__ import annotations

import copy
import math
import re
from collections import Counter, OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vlsr.ir import Op, Workload

SPLITS = ("ep_tp", "pp_ep_tp")
SIMPLE = ("tp", "ep", "pp", "dp")
FORMATS = ("released", "native")
ROLES = ("weights", "activations", "kv_cache", "state", "compute", "optimizer")
CHUNK = 64      # tokens a chunk of a recurrent prefill or training step: the reference kernels' own (flash-linear-attention, and vlsr.roofline's training step)
KEEP = 1        # simulated layers of each kind; tests/test_split_step.py compares the answer with every layer simulated

_edit: ContextVar[Optional["StepEdit"]] = ContextVar("vlsr_step_edit", default=None)
_LAYER = re.compile(r"(?<![A-Za-z0-9_])L(\d+)(?:\.p(\d+))?(?=\.|$)")


def current() -> Optional["StepEdit"]:
    return _edit.get()


@contextmanager
def editing(edit: "StepEdit"):
    token = _edit.set(edit)
    try:
        yield edit
    finally:
        _edit.reset(token)


# ---------------------------------------------------------------- identical layers

def application(name: str) -> Optional[Tuple[int, int]]:
    """The layer run (stored layer, pass) an operation or tensor name belongs to."""
    found = _LAYER.search(name)
    return (int(found.group(1)), int(found.group(2) or 0)) if found else None


def _rename(value: Any, rename) -> Any:
    """``value`` (an op, access, tensor or a container of them) with every layer name in it passed through ``rename``."""
    if isinstance(value, str):
        return rename(value) if "L" in value else value
    if isinstance(value, tuple):
        out = tuple(_rename(v, rename) for v in value)
        return value if all(a is b for a, b in zip(out, value)) else (type(value)(*out) if hasattr(value, "_fields") else out)
    if is_dataclass(value):
        changed = {}
        for name in _named(type(value)):
            before = getattr(value, name)
            after = _rename(before, rename) if before else before
            if after is not before:
                changed[name] = after
        return replace(value, **changed) if changed else value
    return value


@lru_cache(maxsize=None)
def _named(kind) -> Tuple[str, ...]:
    """Fields that can hold a layer's name."""
    return tuple(f.name for f in fields(kind) if f.init and f.name not in ("kind", "phase", "cls", "fmt", "compute_fmt"))


@dataclass
class LayerPlan:
    """Which layer runs were simulated and which copy whose price. ``source[run]`` is the simulated run behind ``run``."""
    runs: List[Tuple[int, int]] = field(default_factory=list)
    kinds: List[int] = field(default_factory=list)
    source: Dict[Tuple[int, int], Tuple[int, int]] = field(default_factory=dict)

    @property
    def simulated(self) -> List[Tuple[int, int]]:
        return [run for run in self.runs if self.source[run] == run]


def layer_kinds(ops: Sequence[Op], homes: Optional[Mapping[str, str]] = None) -> LayerPlan:
    """Group the layer runs whose operations are the same but for their names, and whose tensors live in the same memories (``homes``)."""
    order: "OrderedDict[Tuple[int, int], List[Op]]" = OrderedDict()
    for op in ops:
        run = application(op.name)
        if run is not None:
            order.setdefault(run, []).append(op)
    runs = sorted(order, key=list(order).index)
    place = {run: i for i, run in enumerate(runs)}
    seen: Dict[Any, int] = {}
    kinds = []
    for i, run in enumerate(runs):
        def relative(name, i=i):
            def one(found):
                j = place.get((int(found.group(1)), int(found.group(2) or 0)))
                return f"L[{j - i}]" if j is not None and abs(j - i) <= 1 else found.group(0)
            return _LAYER.sub(one, name)
        signature = tuple(repr(replace(_rename(op, relative), layer=None)) for op in order[run])
        if homes:
            signature += (tuple(homes.get(a.tensor.name) for op in order[run] for a in op.accesses),)
        kinds.append(seen.setdefault(signature, len(seen)))
    return LayerPlan(runs, kinds, {run: run for run in runs})


def reduce_layers(wl: Workload, keep: int = KEEP, homes: Optional[Mapping[str, str]] = None) -> Tuple[Workload, LayerPlan]:
    """``wl`` with ``keep`` runs of each layer kind, and the plan that says whose price each dropped run takes."""
    plan = layer_kinds(wl.ops, homes)
    n, by_kind = len(plan.runs), defaultdict(list)
    for i, kind in enumerate(plan.kinds):
        by_kind[kind].append(i)
    kept = {0, n - 1} if n else set()
    for members in by_kind.values():
        kept.update(members[:keep])
    for members in by_kind.values():
        # The first layer follows the embedding and the last ends the step: copy an inner one.
        own = [i for i in members if i in kept]
        inner = [i for i in own if i not in (0, n - 1)] or own
        for i in members:
            if i not in kept:
                plan.source[plan.runs[i]] = plan.runs[inner[-1]]
    if len(kept) == n:
        return wl, plan
    dropped = {run for run in plan.runs if plan.source[run] != run}

    def to_source(name):
        def one(found):
            run = (int(found.group(1)), int(found.group(2) or 0))
            layer, turn = plan.source.get(run, run)
            return f"L{layer}" + (f".p{turn}" if found.group(2) is not None else "")
        return _LAYER.sub(one, name)

    ops = [_rename(op, to_source) for op in wl.ops if application(op.name) not in dropped]
    names = {op.name for op in ops}
    meta = dict(wl.meta)
    for key in ("collectives", "serving_ops"):
        if isinstance(meta.get(key), Mapping):
            meta[key] = {name: row for name, row in meta[key].items() if name in names}
    if "gradient_sync_ops" in meta:
        meta["gradient_sync_ops"] = tuple(name for name in meta["gradient_sync_ops"] if name in names)
    return replace(wl, ops=ops, meta=meta), plan


def _copied(name: str, run: Tuple[int, int], source: Tuple[int, int]) -> str:
    def one(found):
        if (int(found.group(1)), int(found.group(2) or 0)) != source:
            return found.group(0)
        return f"L{run[0]}" + (f".p{run[1]}" if found.group(2) is not None else "")
    return _LAYER.sub(one, name)


def expand_result(result: Dict[str, Any], plan: LayerPlan, hw=None) -> Dict[str, Any]:
    """The evaluation of the reduced step as that of the whole one: the copied layers' kernels, residency, time and energy added.

    A layer adds the time from its first kernel to the next layer's first, so kernels that overlap are counted once. Energy that no kernel
    owns (leakage, clocks, standby) grows with the step."""
    dropped = [run for run in plan.runs if plan.source[run] != run]
    if not dropped:
        return result
    result = {**result, "report": dict(result["report"]), "results": dict(result["results"])}
    report, res = result["report"], result["results"]
    ops = report["ops"]
    own = defaultdict(list)
    for op in ops:
        own[application(op["name"])].append(op)
    copies = Counter(plan.source[run] for run in dropped)
    step = float(res["step_time_s"])
    span: Dict[Tuple[int, int], float] = defaultdict(float)
    for i, op in enumerate(ops):
        run = application(op["name"])
        if run in copies:
            end = ops[i + 1]["start_s"] if i + 1 < len(ops) else step
            span[run] += end - op["start_s"]
    whole = step + sum(span[run] * count for run, count in copies.items())
    # -- kernels, in layer order inside each phase
    out, added = [], Counter()
    by_phase: "OrderedDict[str, List[dict]]" = OrderedDict()
    for op in ops:
        by_phase.setdefault(op["phase"], []).append(op)
    place = {run: i for i, run in enumerate(plan.runs)}
    for phase, rows in by_phase.items():
        have, last = defaultdict(list), max(place.values(), default=0)
        backward = phase == "train_bwd"
        head, tail, seen = [], [], False
        for op in rows:
            run = application(op["name"])
            if run is None:
                (tail if seen else head).append(op)
            else:
                seen = True
                have[run].append(op)
        out += head
        for run in (reversed(plan.runs) if backward else plan.runs):
            source = plan.source[run]
            for op in have.get(source, ()):
                if source == run:
                    out.append(op)
                    continue
                twin = {**op, "name": _copied(op["name"], run, source), "layer": run[0], "ops": [_copied(x, run, source) for x in op.get("ops") or ()],
                        "priced_as": op["name"]}
                out.append(twin)
                for key, joules in (op.get("energy_by_component") or {}).items():
                    added[key] += joules or 0.0
        out += tail
    clock = 0.0
    if all(abs(b["start_s"] - a["start_s"] - a["time_s"]) <= 1e-9 * step for a, b in zip(ops, ops[1:])):
        fresh = []
        for op in out:                      # kernels one after another: give the copies their own start times
            fresh.append({**op, "start_s": clock})
            clock += op["time_s"]
        out = fresh
    report["ops"] = out
    # -- energy
    energy = res.get("energy_by_component")
    if energy:
        owned = Counter()
        for op in ops:
            for key, joules in (op.get("energy_by_component") or {}).items():
                owned[key] += joules or 0.0
        gates = (report.get("options") or {}).get("array_clock_gating") or {}
        arrays, gates = gates.get("power_modes") or {}, {row["unit"]: row for row in (gates, gates.get("vector") or {}) if row.get("unit")}
        modes = (((hw.meta.get("fabric") or {}).get("logic") or {}).get("array_power_modes") if hw is not None else None) or {}

        def clocked(unit, rows, span_s):
            """The share of an ungated clock's power a gated one draws (vlsr.array_clock_gating, rule 2)."""
            row = gates[unit]
            busy = min(1.0, sum((op.get("terms_s") or {}).get(f"compute:{unit}") or 0.0 for op in rows) / span_s)
            return row["gateable_fraction"] * (busy + (1 - busy) * row["ratio_gated"]) + 1 - row["gateable_fraction"]

        def rested(unit):
            """Clock and leakage of the matrix arrays with idle stretches powered off (vlsr.array_power_modes), over the whole step."""
            from vlsr.array_power_modes import idle_stretches
            row, off, wake = gates[unit], float(modes["off_ratio"]), float(modes["t_breakeven_s"])
            busy = [(op.get("terms_s") or {}).get(f"compute:{unit}") or 0.0 for op in out]
            long_ = [s for s in idle_stretches([op["time_s"] for op in out], busy) if s > wake]
            watts, idle = row["clock_j_ungated"] / step, max(0.0, whole - sum(busy))
            worth = (1 - off) * arrays["power_gated_s"] - arrays["gated_stretches"] * wake
            leak_w = arrays["leak_saved_j"] / worth if worth > 0 else 0.0
            live = row["gateable_fraction"]
            return (watts * (1 - live) * whole + watts * live * (sum(busy) + row["ratio_gated"] * (idle - sum(long_))),
                    arrays["static_old_j"] * whole / step - max(0.0, leak_w * ((1 - off) * sum(long_) - len(long_) * wake)))

        grown = {}
        for key, total in energy.items():
            if "grid_loss" in key:
                continue
            rest = total - owned[key]
            rest = 0.0 if owned[key] and abs(rest) <= 1e-9 * total else rest
            unit = key.partition(":")[2]
            factor = whole / step
            if key.startswith("clock:") and unit in gates:
                factor *= clocked(unit, out, whole) / clocked(unit, ops, step)
            grown[key] = total + added[key] + rest * (factor - 1)
        if arrays.get("mode") == modes.get("mode") == "race_to_idle":
            unit = next(unit for unit in gates if f"clock:{unit}_new_j" in arrays)
            grown[f"clock:{unit}"], grown["static"] = rested(unit)
        carried = sum(grown.values()) / (sum(v for k, v in energy.items() if k in grown) or 1.0)
        lost = carried * carried * step / whole             # a resistive loss goes with the square of the mean current
        grown = {key: grown.get(key, total * (whole / step if key.startswith("static") else lost)) for key, total in energy.items()}
        res["energy_by_component"] = report["energy_by_component"] = grown
        gained = sum(grown.values()) - sum(energy.values())
    else:
        gained = None
    chips = int(res.get("chips") or 1)
    idle = float(((res.get("thermal_detail") or {}).get("installed_idle") or {}).get("energy_j") or 0.0)
    if idle:                                # GPUs the board installs beside this one wait for as long as the step takes
        detail = res["thermal_detail"]
        res["thermal_detail"] = {**detail, "installed_idle": {**detail["installed_idle"], "energy_j": idle * whole / step}}
    for table in (res, report):
        for key in ("time_by_component",):
            if table.get(key):
                more = Counter()
                for run in dropped:
                    for op in own[plan.source[run]]:
                        for term, seconds in (op.get("terms_s") or {}).items():
                            more[term] += seconds or 0.0
                table[key] = {k: v + more.get(k, 0.0) for k, v in table[key].items()}
        table["step_time_s"] = whole
        if table.get("tokens_per_s"):
            table["tokens_per_s"] *= step / whole
        if gained is not None:
            tokens = float(res.get("tokens_per_step_system") or report["tokens_per_step"])
            for key, per, wait in (("j_per_token", tokens, idle), ("energy_j_per_token", tokens, idle), ("chip_energy_j", 1.0, 0.0), ("system_energy_j", 1.0, 0.0)):
                if table.get(key):
                    table[key] += (gained * (1 if key == "chip_energy_j" else chips) + wait * (whole / step - 1)) / per
            for key, joules in (("power_w", "chip_energy_j"), ("system_power_w", "system_energy_j")):
                if table.get(key) and table.get(joules):
                    table[key] = table[joules] / whole
            if table.get("tokens_per_j") and table.get("j_per_token"):
                table["tokens_per_j"] = 1 / table["j_per_token"]
        if table.get("kernels_per_step"):
            table["kernels_per_step"] = table["kernels_per_step"] * len(out) / len(ops)
    # -- residency
    held = report.get("residency") or []
    copied = [{**row, "tensor": _copied(row["tensor"], run, plan.source[run])} for run in dropped for row in held
              if application(row["tensor"]) == plan.source[run]]
    report["residency"] = [*held, *copied]
    report["layer_reuse"] = {"simulated": [list(run) for run in plan.simulated], "layers": len(plan.runs), "kinds": len(set(plan.kinds))}
    return result


class _Homes(BaseException):
    """Raised by the first, probing evaluation once the whole step's tensors have been placed. Not an error: nothing may catch it as one."""


# ---------------------------------------------------------------- the edit of one evaluation

@dataclass
class StepEdit:
    """What to build in place of the plain one-chip step, and, once built, what that step is."""
    formats: Optional[str] = None
    parallelism: Mapping[str, int] = field(default_factory=dict)
    stage: Optional[int] = None
    reuse: bool = True
    keep: int = KEEP
    build: Mapping[str, Any] = field(default_factory=dict)
    widen: bool = False                      # the chip has no FP8 products: widen FP8 weights to the model's own format, as the reference code does on such GPUs
    recompute: Optional[str] = None          # "layers": keep each layer's input only and run its forward operations again (vlsr.training_step)
    zero: bool = False                       # shard the optimizer's state over the data-parallel chips (vlsr.training_step)
    lookup: Optional[str] = None             # "host" or "nvme": n-gram tables outside the chip (vlsr.lookup_tables)
    host_link: Optional[Mapping[str, Any]] = None      # {"bytes_per_s": ...} for a chip whose host link no preset states
    train_format: Optional[str] = None       # how training software stores gradients, master weights and moments: vlsr.training_step.RECIPES
    train_table: Optional[str] = None        # "rows": update a lookup table by touched rows; "host": and keep it, with its optimizer state, in host memory
    moved: List[Dict[str, Any]] = field(default_factory=list)      # rows with their state that cross the host link in a training step
    narrow_ids: bool = False                 # the chip reads no 64-bit integers: expert ids of a hash-routed layer stored in 32 bits
    # filled by the build
    reads: List[Dict[str, Any]] = field(default_factory=list)      # the table reads that leave the chip
    workload: Optional[Workload] = None      # the rank's whole graph, collectives included
    plan: Optional[LayerPlan] = None
    whole: Optional[Workload] = None         # the same graph without collectives, before layers are dropped
    homes: Optional[Dict[str, str]] = None   # where each tensor of the whole step lives
    used: Optional[Dict[str, float]] = None  # and how full that leaves each memory

    def pins(self, place, hw, wl, pin, skip, reserved):
        """Pins that give the simulated layers the memories they have in the whole step. On-die memory holds the caches and gains of some
        layers and not of others; a step of a few layers would let all of them in."""
        if self.plan is None:
            return pin
        if self.homes is None:
            tensors = self.whole.tensors()
            hidden = {name for name in tensors if self._source_name(name) in skip}
            self.homes, _, self.used = place(hw, self.whole, pin=pin, skip=hidden, reserved_bytes=reserved)
            raise _Homes
        return {**{name: self.homes[name] for name, t in wl.tensors().items() if name in self.homes and not t.scratch and name not in skip},
                **(pin or {})}

    def occupied(self, used):
        """Bytes in each memory as the whole step fills it, so that no simulated layer finds room its real neighbours would have taken."""
        return used if self.homes is None else {name: max(size, self.used.get(name, 0.0)) for name, size in used.items()}

    def _source_name(self, name):
        run = application(name)
        return name if run is None else _copied(name, self.plan.source.get(run, run), run)

    def key(self) -> tuple:
        return (self.formats, tuple(sorted(self.parallelism.items())), self.stage, self.reuse, self.keep, tuple(sorted(self.build.items())), self.recompute, self.zero, self.train_format, self.train_table, self.lookup, tuple(sorted((self.host_link or {}).items())))

    def make(self, cfg, scenario, options, local_group=None) -> Workload:
        from workloads.builders import build_workload
        self.workload = rank_workload(cfg, scenario, options, self, local_group)
        if self.lookup:
            from vlsr.lookup_tables import off_chip
            self.workload, self.reads = off_chip(self.workload, self.lookup)
        wl = replace(self.workload, ops=[op for op in self.workload.ops if op.kind != "collective" and op.name not in {r["name"] for r in self.reads}])
        one = dict.fromkeys(("tp", "pp", "ep", "dp"), 1)
        meta = dict(wl.meta, chips=1, collectives={}, parallelism={**wl.meta["parallelism"], **one}, replicas=1,
                    tokens_per_step_system=None)
        meta.pop("tokens_per_step_system")
        meta["scenario"] = {**meta["scenario"], "batch": wl.batch, "parallelism": meta["parallelism"]}
        meta["per_chip_of"] = dict(self.workload.meta["parallelism"])
        gone = {op.name for op in self.workload.ops if op.kind == "collective"}
        ops = [replace(op, deps=tuple(d for d in op.deps if d not in gone)) if gone.intersection(op.deps) else op for op in wl.ops]
        wl = replace(wl, ops=ops, meta=meta, tokens_per_step=int(wl.meta["tokens_per_step_replica"] if "tokens_per_step_replica" in wl.meta else wl.tokens_per_step))
        if self.reuse:
            self.whole = wl
            wl, self.plan = reduce_layers(wl, self.keep, self.homes)
        return wl


def rank_workload(cfg, scenario, options, edit: StepEdit, local_group=None) -> Workload:
    """The builder's graph of one rank. ``scenario.batch`` is the sequences of one tensor-parallel group."""
    from workloads.builders import BuildOptions, build_workload
    from vlsr.ir import Parallelism
    par = Parallelism(**{**dict.fromkeys(("tp", "pp", "ep", "dp"), 1), **dict(edit.parallelism)})
    precision = scenario.precision
    if edit.formats in FORMATS:
        precision = replace(precision, **{role: None for role in ("weights", "activations", "kv_cache", "state", "compute")})
    elif edit.formats is not None:
        raise ValueError(f"formats: {', '.join(FORMATS)}, or none for the chip's own (got {edit.formats!r})")
    training = scenario.phase not in ("decode", "prefill")
    if training and edit.formats is not None:
        raise ValueError("formats: released and native are for inference; training runs in the model's floating-point format")
    if training and precision.weights is None and cfg.checkpoint_formats:
        precision = replace(precision, weights=cfg.weight_dtype or "bf16")
    mixed = {part for part, fmt in cfg.checkpoint_formats.items() if fmt == "mxfp4"} if edit.formats == "native" else set()
    if mixed:
        cfg = replace(cfg, checkpoint_compute_formats={**cfg.checkpoint_compute_formats, **dict.fromkeys(mixed, "mxfp8")})
    if edit.widen:
        cfg = replace(cfg, fp8_linear=None, checkpoint_compute_formats={})
    options = options or BuildOptions()
    if options.gdn_chunk_size is None and scenario.phase != "decode":
        options = replace(options, gdn_chunk_size=CHUNK)
    if edit.build:
        options = replace(options, **dict(edit.build))
    wl = build_workload(cfg, replace(scenario, batch=scenario.batch * par.dp, precision=precision, parallelism=par), options,
                        pp_stage=edit.stage, _training_local_group=local_group)
    if edit.recompute not in (None, "layers"):
        raise ValueError(f"recompute: layers, or none (got {edit.recompute!r})")
    if edit.recompute or edit.zero or edit.train_format or edit.train_table:
        from vlsr import training_step
        if scenario.phase != "train":
            raise ValueError("recompute, zero, train_format and train_table change a whole training step: ask for phase train")
        if edit.train_table:
            if edit.train_table not in ("rows", "host"):
                raise ValueError(f"train_table: rows or host (got {edit.train_table!r})")
            wl, edit.moved = training_step.table_rows(wl, "host" if edit.train_table == "host" else None)
        wl = training_step.store_as(wl, edit.train_format) if edit.train_format else wl
        wl = training_step.recompute_layers(wl) if edit.recompute else wl
        wl = training_step.shard_optimizer(wl, par.dp) if edit.zero else wl
    if edit.narrow_ids:
        wl = replace(wl, ops=[_narrow_ids(op) for op in wl.ops])
    if not mixed:
        return wl
    cast = {op.name for op in wl.ops if op.name.endswith(".dequant") and any(row[:2] == ("mxfp4", "mxfp8") for row in op.vector_conversions)}
    ops = [replace(op, deps=tuple(d for d in op.deps if d not in cast)) if cast.intersection(op.deps) else op for op in wl.ops if op.name not in cast]
    return replace(wl, ops=ops)


def _narrow_ids(op: Op) -> Op:
    """``op`` with a stored table of 64-bit expert ids read as 32-bit ones: an id is below the expert count."""
    if not any(a.tensor.fmt == "int64" and a.tensor.cls == "weight" for a in op.accesses):
        return op
    half = lambda a: replace(a, tensor=replace(a.tensor, fmt="int32", bytes=a.tensor.bytes / 2), read_bytes=a.read_bytes / 2) if (
        a.tensor.fmt == "int64" and a.tensor.cls == "weight") else a
    return replace(op, accesses=tuple(map(half, op.accesses)))


# ---------------------------------------------------------------- bytes

def _on_chip(wl: Workload) -> Workload:
    """``wl`` without the operations that fetch from outside the chip: their tables are not the chip's to hold."""
    from vlsr.lookup_tables import FETCH
    return replace(wl, ops=[op for op in wl.ops if not op.name.endswith(FETCH)]) if any(op.name.endswith(FETCH) for op in wl.ops) else wl


def held_bytes(wl: Workload) -> Dict[str, float]:
    """Bytes one rank keeps by tensor class. A training step's activations are those alive at once at their peak (vlsr.training_step)."""
    wl = _on_chip(wl)
    if wl.phase in ("train", "train_bwd"):
        from vlsr.training_step import held
        return held(wl.ops)
    out: Dict[str, float] = defaultdict(float)
    for tensor in wl.tensors().values():
        if not tensor.transient and not tensor.scratch:
            out[tensor.cls] += tensor.bytes
    return dict(out)


def weight_bytes(wl: Workload) -> List[Dict[str, Any]]:
    """The rank's parameters by component and stored format: count and bytes."""
    tensors = _on_chip(wl).tensors()
    rows: Dict[Tuple[str, str], List[float]] = OrderedDict()
    for name, info in wl.meta["weights"].items():
        if name in tensors:
            row = rows.setdefault((info["component"], info["fmt"]), [0.0, 0.0])
            row[0] += info["numel"]
            row[1] += tensors[name].bytes
    return [{"component": c, "format": f, "parameters": n, "bytes": b} for (c, f), (n, b) in rows.items()]


def formats_used(wl: Workload) -> Dict[str, Any]:
    """The formats a step ran in: one per role, the stored formats of the weights with their share of the bytes, and the formats of the matrix
    products with their share of the FLOPs."""
    stored = Counter()
    for row in weight_bytes(wl):
        stored[row["format"]] += row["bytes"]
    total = sum(stored.values()) or 1.0
    precision = {role: row["value"] for role, row in (wl.meta.get("precision") or {}).items() if row.get("value")}
    products = Counter()
    for op in wl.ops:
        if op.kind == "matmul":
            products[op.compute_fmt] += op.flops
    flops = sum(products.values()) or 1.0
    return {**precision, "stored": {fmt: b / total for fmt, b in stored.most_common()}, "weight_bytes": total if stored else 0.0,
            "products": {fmt: f / flops for fmt, f in products.most_common()}}


# ---------------------------------------------------------------- one priced rank

def priced_report(model: str, chip: Any, *, phase: str, batch: int, context: int, edit: StepEdit, build=None, options=None,
                  precision=None) -> Dict[str, Any]:
    """The roofline report of one rank on ``chip`` with enough memory; ``hooks.split_step`` holds what it needs and what the chip has."""
    from vlsr.step_memo import remembered
    path = Path(str(model)).expanduser()
    model = str(path.resolve()) if path.exists() else str(model)
    point = dict(phase=phase, batch=batch, context=context, build=build, options=options, precision=precision)
    return remembered("rank", model, chip, {**point, "edit": repr(edit.key())}, lambda: _simulate(model, chip, edit, point)[0])


def _simulate(model, chip, edit, point) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(report, the simulator's whole result) of one rank."""
    from vlsr import api, roofline
    from workloads.hf import load_config
    if Path(str(model)).expanduser().exists():
        model = str(Path(str(model)).expanduser().resolve())
    if point["phase"] in roofline.TRAINING_PHASES and not point.get("precision") and not api._is_chip_spec(api._read(chip)[0] or {}):
        cfg = load_config(model)
        if cfg.checkpoint_formats:              # a quantized release is trained in the format its other weights have
            point = {**point, "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), cfg.weight_dtype or "bf16")}
    with editing(edit), roofline._enlarged_memory() as real:
        while True:
            try:
                hw, result, name, process = roofline._evaluate_one(model, chip, *(point[k] for k in ("phase", "batch", "context", "build", "options",
                                                                                                    "precision")))
                break
            except _Homes:                  # the whole step's tensors are placed: simulate its layers in those places
                continue
            except ValueError as refused:
                if "int64" in str(refused) and not edit.narrow_ids:
                    edit.narrow_ids, edit.homes, edit.used = True, None, None
                    continue
                if edit.formats not in FORMATS or edit.widen or not re.search(r"requires 'fp8\w*' matrix compute|computes in 'fp8\w*' but no matmul unit", str(refused)):
                    raise
                edit.widen, edit.homes, edit.used = True, None, None
    roofline._require_feasible(name, result)
    if edit.plan is not None:
        result = expand_result(result, edit.plan, hw)
    tables = None
    if edit.reads:
        from vlsr.lookup_tables import fetch_into
        result, tables = fetch_into(result, edit.reads, hw, edit.lookup, edit.host_link)
    if edit.moved:
        from vlsr.lookup_tables import move_rows
        result, tables = move_rows(result, edit.moved, hw, edit.host_link)
    report = roofline.report_from_result(hw, result, model=model, chip=name, phase=point["phase"], batch=point["batch"], context=point["context"])
    if process:
        from vlsr.node_scaling import provenance_lines
        report["hooks"]["process"] = process
        report["assumptions"] = provenance_lines(process) + report["assumptions"]
    training = point["phase"] in roofline.TRAINING_PHASES
    if training:
        report["hooks"]["training"] = roofline._training_passes(result, (point["build"] or {}).get("optimizer", roofline.OPTIMIZER))
    level = next(row for row in result["report"]["levels"] if row["name"] == real["level"])
    held = held_bytes(edit.workload)
    reserved = level["reserved_staging_bytes"] + level["reserved_scratch_bytes"]
    report["hooks"]["precision"] = {"choice": edit.formats or "chip", **({"widened": "FP8 weights cast to the model's format: this chip has no FP8 products"}
                                                                         if edit.widen else {}),
                                    **({"expert_ids": "int32: this chip reads no 64-bit integers"} if edit.narrow_ids else {}), **formats_used(edit.workload)}
    report["hooks"]["split_step"] = {
        "level": real["level"], "capacity_bytes": real["capacity_bytes"], "held_bytes": held, "reserved_bytes": reserved,
        "needed_bytes": reserved + sum(held.values()), "weights": weight_bytes(edit.workload),
        "parallelism": dict(edit.workload.meta["parallelism"]), "layer_reuse": result["report"].get("layer_reuse"),
        "fits": reserved + sum(held.values()) <= real["capacity_bytes"]}
    if tables:
        report["hooks"]["split_step"]["lookup"] = tables
    return report, result


# ---------------------------------------------------------------- splits over chips

def expert_ranks(experts: Sequence[int], chips: int, group: int) -> int:
    """The most chips the experts can be dealt over: divides the chips and every layer's expert count, and pairs with the groups."""
    for n in range(chips, 0, -1):
        if chips % n == 0 and all(e % n == 0 for e in experts) and (n % group == 0 or group % n == 0):
            return n
    return 1


def layout(cfg, split: str, chips: int, group: int, stages: int) -> Dict[str, int]:
    """tp, pp, ep and dp of a named split over ``chips`` chips."""
    if split not in SIMPLE + SPLITS:
        raise ValueError(f"split: one of {', '.join(SIMPLE + SPLITS)} (got {split!r})")
    one = dict.fromkeys(("tp", "pp", "dp", "ep"), 1)
    if split in ("tp", "pp", "dp"):
        return {**one, split: chips}
    stages, group = (stages if split == "pp_ep_tp" else 1), (group if split != "ep" else 1)
    if stages < 1 or group < 1 or chips % stages or (chips // stages) % group:
        raise ValueError(f"{split}: {chips} chips do not make {stages} stage(s) of groups of {group}")
    inside = chips // stages
    experts = sorted({m.n_experts for layer in cfg.layers if (m := layer.mlp) is not None and m.kind == "moe"})
    if not experts:
        raise ValueError(f"{split}: the model has no experts")
    return {"tp": group, "pp": stages, "dp": inside // group, "ep": expert_ranks(experts, inside, group)}


def rank_collectives(wl: Workload) -> List[Tuple[str, float, int, int, str]]:
    """The rank's collectives: (kind, bytes of its buffer, chips in the group, how many, phase), equal ones counted together."""
    rows: Dict[tuple, int] = OrderedDict()
    for op in wl.ops:
        if op.kind != "collective":
            continue
        info = wl.meta["collectives"].get(op.name, {})
        if int(info.get("group_size", 1)) > 1:
            key = (op.collective, float(op.collective_bytes), int(info["group_size"]), op.phase)
            rows[key] = rows.get(key, 0) + 1
    return [(kind, size, group, count, phase) for (kind, size, group, phase), count in rows.items()]


def split_rack(model: str, chip: Any, **point) -> Dict[str, Any]:
    """``_split_rack`` with the chip file's own network options (vlsr.accuracy.NETWORK)."""
    from vlsr import accuracy
    with accuracy.network(chip):
        return _split_rack(model, chip, **point)


def _split_rack(model: str, chip: Any, *, chips: int, split: str, group: int = 8, stages: int = 1, topology: str = "nvl72",
               algorithm: str = "ring", batch: int = 16, context: int = 4096, phase: str = "decode", formats: Optional[str] = None,
               port_fraction: float = 1.0, build=None, options=None, precision=None, recompute: Optional[str] = None, zero: bool = False,
               expert_tokens: Optional[str] = None) -> Dict[str, Any]:
    """One step on ``chips`` chips with every distinct stage's rank simulated. ``batch`` is sequences per chip, as in ``vlsr.rack``'s ep.

    A pipeline keeps ``stages`` microbatches in flight, one a stage: a step is the slowest stage, and moves one microbatch on. A training step with a pipeline runs
    ``stages`` microbatches through it, fills and drains once, and updates once. ``recompute`` and ``zero``: vlsr.training_step.
    ``expert_tokens``: distribution or busiest_rank (workloads.expert_routing) in place of the average number of tokens an expert gets."""
    from vlsr import rack
    from vlsr.roofline import TRAINING_PHASES
    training = phase in TRAINING_PHASES
    from workloads.hf import load_config
    cfg = load_config(str(model))
    par = layout(cfg, split, chips, group, stages)
    inside = chips // par["pp"]
    ranks = []
    known: Dict[Any, Dict[str, Any]] = {}
    for stage in range(par["pp"]):
        edit = StepEdit(formats=formats, parallelism=par, stage=stage if par["pp"] > 1 else None, recompute=recompute, zero=zero,
                        build={"expert_tokens": expert_tokens} if expert_tokens else {})
        report = _priced_stage(model, chip, edit, known, phase=phase, batch=batch * par["tp"], context=context, build=build, options=options,
                               precision=precision)
        ranks.append((report, edit))
    lv = rack.levels(topology, chips, port_fraction)
    rows = []
    for stage, (report, edit) in enumerate(ranks):
        s, memory = report["summary"], dict(report["hooks"]["split_step"])
        held = dict(memory["held_bytes"])
        # Every microbatch in flight keeps its cache on every stage; in training the first stage keeps the activations of all of them.
        for cls in ("kv_cache", "recurrent_state", *(("activation",) if training else ())):
            if cls in held:
                held[cls] *= par["pp"]
        memory.update(held_bytes=held, needed_bytes=memory["reserved_bytes"] + sum(held.values()))
        network = network_time(rank_collectives(edit.workload), chips, topology, algorithm, port_fraction, lv)
        rows.append({"stage": stage, "layers": report["hooks"]["stage_layers"], "chip_s": s["step_time_s"], "network_s": network["seconds"],
                     "chip_j": s["step_energy_j"], "static_w": (report["background"]["energy_j"] or 0.0) / s["step_time_s"],
                     "bound_by": s["time_bound_by"], "network": network, "memory": memory,
                     "chip_phases": {k: v["time_s"] for k, v in ((report["hooks"].get("training") or {}).get("passes") or {}).items()}})
    fullest = max(rows, key=lambda r: r["memory"]["needed_bytes"])["memory"]
    if fullest["needed_bytes"] > fullest["capacity_bytes"]:
        raise ValueError(f"{split} on {chips} chips: each chip needs {fullest['needed_bytes'] / 1e9:,.1f} GB of {fullest['level']} and has "
                         f"{fullest['capacity_bytes'] / 1e9:,.1f} GB")
    slow = max(rows, key=lambda r: r["chip_s"] + r["network_s"])
    step = slow["chip_s"] + slow["network_s"]
    tokens = inside * batch * (1 if phase == "decode" else context)
    if training and par["pp"] > 1:
        # stages microbatches of forward and backward, stages - 1 more to fill and drain, then every stage updates at once
        update = max(r["chip_phases"].get("optimizer", 0.0) + r["network"]["phases"].get("optimizer", 0.0) for r in rows)
        passes = max(r["chip_s"] + r["network_s"] - r["chip_phases"].get("optimizer", 0.0) - r["network"]["phases"].get("optimizer", 0.0) for r in rows)
        step, tokens = (2 * par["pp"] - 1) * passes + update, tokens * par["pp"]
    out = {"model": rack.model_name(str(model)), "chip": ranks[0][0]["chip"], "phase": phase, "gpus": chips, "topology": topology, "strategy": split,
           "algorithm": algorithm, "parallelism": par, "formats": ranks[0][0]["hooks"]["precision"], "rack_tokens_per_step": tokens, "step_s": step,
           "compute_s": slow["chip_s"], "comm_s": slow["network_s"], "tokens_per_s": tokens / step, "requests": chips * batch,
           "seconds_per_token_of_a_request": step * par["pp"] if phase == "decode" else None,
           **({"phases": {name: {"chip_s": slow["chip_phases"].get(name, 0.0), "network_s": slow["network"]["phases"].get(name, 0.0)}
                          for name in ("train_fwd", "train_bwd", "optimizer")}, "recompute": recompute, "zero": zero} if training else {}), "memory_per_chip": fullest, "stages": rows}
    out.update(_power(rows, chips, inside, lv, step, tokens, par["pp"] if training else 1))
    if expert_tokens:
        out["expert_tokens"] = expert_tokens
        shapes = ranks[0][1].workload.meta.get("moe_gemms") or {}
        out["busiest_rank"] = next((row["busiest_rank"] for row in shapes.values() if "busiest_rank" in row), None)
    out["assumptions"] = _notes(out, par, chips, batch, cfg)
    return out


def _priced_stage(model, chip, edit, known, **point) -> Dict[str, Any]:
    """A stage's report; a stage whose layers match an earlier one's takes its price."""
    from vlsr.run import make_scenario
    if edit.stage is None:
        report = priced_report(model, chip, edit=edit, **point)
        if edit.workload is None:               # the step came from the memo: build the graph it priced
            edit.workload = _graph(model, edit, point)
        report["hooks"]["stage_layers"] = [0, len({application(op.name) for op in edit.workload.ops} - {None}) - 1]
        return report
    graph = _graph(model, edit, point)
    runs = sorted({run for op in graph.ops if (run := application(op.name))})
    plan = layer_kinds(graph.ops)
    ends = [op for op in graph.ops if application(op.name) is None]
    shape = (tuple(plan.kinds), tuple(repr(replace(_rename(op, lambda n: "x"), name="x", layer=None)) for run in plan.runs
                                      for op in graph.ops if application(op.name) == run), tuple(map(repr, ends)))
    shape = hash(shape)
    if shape not in known:
        known[shape] = priced_report(model, chip, edit=edit, **point)
    edit.workload = graph
    report = copy.deepcopy(known[shape])
    report["hooks"]["stage_layers"] = [runs[0][0], runs[-1][0]] if runs else []
    return report


def _graph(model, edit, point) -> Workload:
    from vlsr.roofline import OPTIMIZER, TRAINING_PHASES
    from vlsr.run import build_options, make_scenario
    from workloads.hf import load_config
    build = {k: v for k, v in (point.get("build") or {}).items() if k != "optimizer"}
    # The builder asks for an optimizer in every training phase. One pass alone prices none, and a whole step takes vlsr.roofline's own.
    optimizer = (point.get("build") or {}).get("optimizer") or (OPTIMIZER if point["phase"] in TRAINING_PHASES else None)
    # Formats of a step priced in the chip's own formats are the simulator's; without them the graph's bytes are the released ones.
    scenario = make_scenario(point["phase"], point["batch"], point["context"], point.get("precision") or {}, None, optimizer)
    return rank_workload(load_config(str(model)), scenario, build_options(build), edit)


def network_time(collectives, chips, topology, algorithm, port_fraction, lv) -> Dict[str, Any]:
    """Seconds and bytes of one rank's collectives on each level. A group sits on neighbouring chips, inside one domain where it fits."""
    from vlsr import rack
    names = [level.name for level in lv]
    levels = {name: {"seconds": 0.0, "bytes_per_gpu": 0.0, "label": "", "overlapped_s": 0.0} for name in names}
    phases: Dict[str, float] = defaultdict(float)
    rows, total = [], 0.0
    size_up = lv[0].gpus
    for kind, size, group, count, phase in collectives:
        near = [replace(lv[0], gpus=group)] if group <= size_up else [lv[0], replace(lv[1], gpus=group // size_up)]
        priced = rack.collective(kind, size, group, near, algorithm)
        seconds = rack.elapsed(priced)
        total += seconds * count
        phases[phase] += seconds * count
        for name, row in priced.items():
            for key in ("seconds", "bytes_per_gpu", "overlapped_s"):
                levels[name][key] += row.get(key, 0.0) * count
            levels[name]["label"] = max(levels[name]["label"], row["label"], key=len)
        rows.append({"kind": kind, "buffer_bytes": size, "chips": group, "count": count, "phase": phase, "seconds_each": seconds,
                     "sent_bytes_each": sum(row["bytes_per_gpu"] for row in priced.values())})
    return {"seconds": total, "levels": levels, "collectives": rows, "phases": dict(phases)}


def _power(rows, chips, inside, lv, step, tokens, rounds=1) -> Dict[str, Any]:
    """Joules a step: the chips' own, their static power while they wait, and the links, switches and NICs as vlsr.rack counts them. ``rounds``: how many
    microbatches each stage runs in the step (its passes; the update once)."""
    if any(r["chip_j"] is None for r in rows):
        return {"energy_j_per_step": None, "rack_power_w": None, "j_per_token": None}
    def busy(r):
        return r["chip_s"] + (rounds - 1) * (r["chip_s"] - r["chip_phases"].get("optimizer", 0.0))
    energy = {"chips_compute_j": sum(r["chip_j"] * busy(r) / r["chip_s"] for r in rows) * inside,
              "chips_waiting_j": sum(r["static_w"] * (step - busy(r)) for r in rows) * inside}
    for level in lv:
        bits = sum(r["network"]["levels"][level.name]["bytes_per_gpu"] for r in rows) * inside * 8 * rounds
        energy[f"{level.name}_link_j"] = bits * level.link_pj_per_bit * 1e-12
        energy[f"{level.name}_switch_j"] = level.switches * level.switch_w * step
        energy[f"{level.name}_nic_j"] = level.nics * level.nic_w * step
        hops = 1 if level.name != "scale_out" or not level.idle_pj_per_bit else level.link_pj_per_bit / level.idle_pj_per_bit
        energy[f"{level.name}_lanes_idle_j"] = level.lanes_idle_w(bits * hops / step) * step
    total = sum(energy.values())
    return {"energy_j_per_step": energy, "rack_power_w": total / step, "j_per_token": total / tokens}


def format_split(row: Mapping[str, Any]) -> str:
    """One line a chip count, as ``vlsr rack`` prints them, and one for the memory and formats."""
    p, m = row["parallelism"], row["memory_per_chip"]
    levels = "  ".join(f"{name} {v['seconds'] * 1e3:.3f} ms [{v['label']}]" for name, v in max(
        row["stages"], key=lambda r: r["chip_s"] + r["network_s"])["network"]["levels"].items() if v["seconds"])
    energy = f"  {row['rack_power_w'] / 1e3:.2f} kW  {row['j_per_token']:.4g} J/tok" if row["j_per_token"] is not None else "  (no chip energy)"
    stored = ", ".join(f"{fmt} {share:.0%}" for fmt, share in row["formats"]["stored"].items())
    return (f"  N={row['gpus']:>3}  step {row['step_s'] * 1e3:8.3f} ms (chip {row['compute_s'] * 1e3:.3f}, network {row['comm_s'] * 1e3:.3f})  "
            f"{row['tokens_per_s']:,.1f} tok/s{energy}\n         {p['pp']} stage(s), tensor groups of {p['tp']}, experts over {p['ep']} chips; "
            f"{m['needed_bytes'] / 1e9:,.1f} of {m['capacity_bytes'] / 1e9:,.1f} GB a chip; weights stored as {stored}"
            + (f"\n         {levels}" if levels else ""))


def _notes(out, par, chips, batch, cfg) -> List[str]:
    f = out["formats"]
    say = lambda table: ", ".join(f"{fmt} {share:.0%}" for fmt, share in table.items() if share >= 0.005)
    notes = [f"formats: {f['choice']}. Weights stored as {say(f['stored'])} of the bytes; products in {say(f['products'])} of the FLOP; activations "
             f"{f.get('activations')}, cache {f.get('kv_cache')}" + (f"; {f['widened']}" if f.get("widened") else ""),
             f"each chip's own share of the model is simulated ({par['pp']} stage(s), tensor groups of {par['tp']}, experts over {par['ep']} chips); "
             "no share of a one-chip step is assumed", f"{batch} sequences a chip, {chips * batch} in all; uniform routing"]
    inside = chips // par["pp"]
    if peak := out.get("busiest_rank"):
        notes.append(f"every layer waits for the chip with the most tokens for its experts: {peak['assignments']:.1f} +- {peak['standard_error']:.1f} (token, expert) pairs over "
                     f"{peak['samples']} draws, where the average is {peak['average']:.1f}. The energy is that chip's times all chips, so it is high by the work the others do not have")
    if cfg.is_moe and par["ep"] < inside:
        notes.append(f"the experts do not divide over {inside} chips: dealt over {par['ep']}, {inside // par['ep']} copies")
    if out.get("recompute"):
        notes.append("recomputation: each layer keeps its input only and runs its forward operations again before its backward pass")
    if out.get("zero"):
        notes.append(f"ZeRO stage 1 over {par['dp']} chips: each updates its share, then the new weights are gathered")
    if par["pp"] > 1 and "phases" in out:
        notes.append(f"{par['pp']} microbatches a step; the pipeline fills and drains once, {par['pp'] - 1} extra stage times")
    elif par["pp"] > 1:
        notes.append(f"{par['pp']} microbatches in flight, one a stage; the slowest stage sets the pace, the others wait")
    notes.append("the network's time is added to the chip's: no overlap of the two")
    return notes

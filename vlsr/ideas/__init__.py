"""An idea is a small function that edits a step or a machine. The engine prices the edited one exactly as it prices the original.

    from vlsr.ideas import Idea, compare, fuse

    epilogue = Idea("norm and residual inside the GEMM", step=lambda s: fuse(s, "o_proj", "attn_residual_add", "post_attn_norm"),
                    source="arXiv:2605.19269")
    found = compare(epilogue, "qwen3_0p6b", "nvidia_a100_sxm4_80gb", phase="train_fwd", batch=1, context=4096)
    print(found)                      # step, energy, bytes at every boundary: before, after
    found.tables()["operations"]      # rows for pandas

``step``  Workload -> Workload: the operations of one chip (``vlsr.ir.Op``: FLOPs, bytes read and written per tensor, order, communication).
``chip``  dict -> dict: the chip file or preset, before it is compiled.
Both are pure functions. An idea never sets a time, an energy or a rate of its own: it changes work or parts, and the engine does the rest. A number the
engine cannot derive (somebody's circuit) enters as a characterized part with its source, never as a speedup.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from vlsr.ir import Workload

_active: ContextVar[Tuple[Callable[[Workload], Workload], ...]] = ContextVar("vlsr_ideas", default=())


def active() -> bool:
    return bool(_active.get())


def edited(step: Workload) -> Workload:
    """Called by the one place that builds a step (``vlsr.run.ModelSource``)."""
    for change in _active.get():
        step = change(step)
        if not isinstance(step, Workload):
            raise TypeError("an idea's step function returns the edited Workload")
    return step


@contextmanager
def applied(*changes: Callable[[Workload], Workload]):
    token = _active.set((*_active.get(), *changes))
    try:
        yield
    finally:
        _active.reset(token)


@dataclass(frozen=True)
class Idea:
    name: str
    step: Optional[Callable[[Workload], Workload]] = None
    chip: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    source: Optional[str] = None                      # paper, repository, measurement
    assumes: Tuple[str, ...] = ()                     # what the edit takes for granted, one line each

    def __add__(self, other: "Idea") -> "Idea":
        def both(f, g):
            return g if f is None else f if g is None else (lambda x: g(f(x)))
        return Idea(f"{self.name} + {other.name}", both(self.step, other.step), both(self.chip, other.chip),
                    "; ".join(filter(None, (self.source, other.source))) or None, self.assumes + other.assumes)


@dataclass
class Side:
    report: Dict[str, Any]
    result: Dict[str, Any] = field(repr=False)
    step: Optional[Workload] = field(default=None, repr=False)      # the operations as the engine got them

    def tables(self) -> Dict[str, List[Dict[str, Any]]]:
        from vlsr.export import rows
        return rows(self.report, self.result)

    def held(self) -> Dict[str, float]:
        """Bytes the step needs by class: what stays for the whole step, and activations at their peak (``vlsr.training_step.held``). The engine's own
        placement does not use lifetimes; this does."""
        from vlsr.training_step import held
        return held(self.step.ops) if self.step is not None else {}


@dataclass
class Comparison:
    idea: Idea
    before: Side
    after: Side

    def rows(self) -> List[Dict[str, Any]]:
        """Step time and energy, then bytes, busy time and energy at every boundary and unit: before, after, ratio."""
        b, a = self.before.report, self.after.report
        out = [{"what": k, "part": "step", "before": b["summary"].get(k), "after": a["summary"].get(k)} for k in ("step_time_s", "step_energy_j", "tokens_per_s", "j_per_token")]
        for table, name, keys in (("boundaries", "name", ("bytes_per_step", "actual_time_s", "actual_energy_j")), ("compute", "unit", ("flops_per_step", "actual_time_s", "actual_energy_j"))):
            after = {r[name]: r for r in a[table]}
            for r in b[table]:
                for k in keys:
                    x, y = r.get(k), (after.get(r[name]) or {}).get(k)
                    if x or y:
                        out.append({"what": k, "part": r[name], "before": x, "after": y})
            old = {r[name] for r in b[table]}                  # a part the idea adds
            out += [{"what": k, "part": r[name], "before": None, "after": r[k]} for r in a[table] if r[name] not in old for k in keys if r.get(k)]
        for r in out:
            r["ratio"] = r["after"] / r["before"] if r["before"] and r["after"] is not None else None
        return out

    def tables(self) -> Dict[str, List[Dict[str, Any]]]:
        """``operations``, ``resources`` and ``background`` of both sides, with a ``side`` column, and ``comparison``."""
        b, a = self.before.tables(), self.after.tables()
        return {**{k: [{"side": s, **r} for s, t in (("before", b), ("after", a)) for r in t[k]] for k in b}, "comparison": self.rows()}

    def save(self, folder: Any) -> Any:
        """``index.html`` with both sides drawn, ``trace.json``, and every table as CSV. Returns the page's path."""
        from vlsr.ideas.view import save
        return save(self, folder)

    def __str__(self) -> str:
        num = lambda v: "-" if v is None else f"{v:.4g}"
        lines = [self.idea.name + (f"  [{self.idea.source}]" if self.idea.source else ""), f"{'':30s}{'':18s}{'before':>12s}{'after':>12s}{'ratio':>9s}"]
        lines += [f"{r['part']:30s}{r['what']:18s}{num(r['before']):>12s}{num(r['after']):>12s}{num(r['ratio']):>9s}" for r in self.rows() if r["part"] == "step" or r["ratio"] is None or abs(r["ratio"] - 1) > 1e-6]
        return "\n".join(lines + [f"assumes: {line}" for line in self.idea.assumes])


def compare(idea: Idea, model: str, chip: Any, *, phase: str = "decode", batch: int = 1, context: int = 4096, enough_memory: bool = False, **point: Any) -> Comparison:
    """The same step with and without the idea. ``point`` goes to ``vlsr.roofline.roofline_report`` (build, options, precision, optimizer).

    ``enough_memory``: both sides run as if the largest memory were 4,096 times as large, at the same rates and power, for a step that fits only with the idea,
    or not at all. ``Side.held()`` says what each side really needs."""
    from contextlib import nullcontext
    import yaml
    from vlsr import api, bundled, cli_input, export
    from vlsr.evaluate import without_assertion_replays
    from vlsr.roofline import _enlarged_memory
    model = cli_input.check_model(bundled.model(str(model)))
    chip = bundled.chip(chip) if isinstance(chip, str) else chip

    def run(c: Any) -> Side:
        steps: List[Workload] = []
        # How the step moves with each asserted input is not compared, and takes most of the time.
        with applied(lambda step: steps.append(step) or step), without_assertion_replays(), (_enlarged_memory() if enough_memory else nullcontext()):
            report, result = export.capture(model, c, phase=phase, batch=batch, context=context, **point)
        return Side(report, result, steps[-1] if steps else None)

    before = run(chip)
    if idea.chip is not None:
        data, folder = api._read(chip)
        data = {"hardware": {"extends": chip}} if data is None else _rebased(copy.deepcopy(dict(data)), folder)
        chip = idea.chip(yaml.safe_load(yaml.safe_dump(data)))
    if idea.step is None:
        return Comparison(idea, before, run(chip))
    with applied(idea.step):
        return Comparison(idea, before, run(chip))


def _rebased(data: Dict[str, Any], folder: Any) -> Dict[str, Any]:
    """A chip file's mapping whose ``extends`` names a file beside it, with that name made absolute: the edited mapping no longer has a folder."""
    from pathlib import Path
    for where in (data, data.get("hardware") if isinstance(data.get("hardware"), dict) else None):
        ref = where and where.get("extends")
        if folder is not None and isinstance(ref, str) and ref.endswith((".yaml", ".yml", ".json")) and not Path(ref).is_absolute() and (Path(folder) / ref).is_file():
            where["extends"] = str((Path(folder) / ref).resolve())
    return data


from vlsr.ideas.verbs import each, fuse, touch        # noqa: E402
from vlsr.ideas.memory import bypass, chosen, dataflow, place, split        # noqa: E402
from vlsr.ideas.machine import add, machine, parts_table, remove, resize    # noqa: E402
from vlsr.ideas.single import operation, price        # noqa: E402

__all__ = ["Idea", "Comparison", "Side", "applied", "compare", "each", "fuse", "touch", "machine", "resize", "add", "remove", "parts_table",
           "place", "bypass", "dataflow", "split", "chosen", "operation", "price"]

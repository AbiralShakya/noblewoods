"""Whether a product and the activation function after it run as one kernel. Chip spec ``choices: {epilogue: fused | faster}``.

Fused, the product hands its sums to the vector lanes as they finish, and nothing is written in between. But the kernel is then planned by the analytic mapper, which reads the activations through the
ports beside the array, the ports its partial sums need, and keeps the sums nowhere else. Apart, each product is mapped by AccelForge, which reads activations from the shared SRAM and may keep the
sums there too; the result is written once and read once more. Which is faster depends on what the product waits for (docs/results/training_ports.md).

``faster`` prices the step both ways, keeps each pair in its faster form, and prices that. A step is never slower than fused. It takes up to three times as long.
``fused`` is the default, and every number published before 27 December 2026 is priced with it."""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Mapping

KIND = "gemm_epilogue"
CHOICES = ("fused", "faster")
_choice: ContextVar[str] = ContextVar("epilogue", default=CHOICES[0])


@contextmanager
def scope(choice):
    token = _choice.set(choice or CHOICES[0])
    try:
        yield
    finally:
        _choice.reset(token)


def _apart(wl, groups):
    return dataclasses.replace(wl, ops=[dataclasses.replace(op, fusion_group=None, fusion_kind=None) if op.fusion_group in groups else op for op in wl.ops])


def _seconds(report, members: Mapping[str, str]) -> Dict[str, float]:
    """{group: seconds of the kernels that run its operations}. A kernel that also runs others counts whole, in both reports."""
    out: Dict[str, float] = {}
    for record in report.ops:
        for group in {members[name] for name in (record.ops or [record.name]) if name in members}:
            out[group] = out.get(group, 0.0) + record.time_s
    return out


def choose(evaluate: Callable[..., Any], hw, wl, options: Mapping[str, Any]):
    """``evaluate(workload, **options)`` prices a step."""
    plan = options.get("_fixed_plan")
    groups = {g for g, kind in wl.fusion_group_kinds().items() if kind == KIND} if _choice.get() == "faster" and hw.fusion.patterns and KIND in hw.fusion.patterns else set()
    if not groups or wl.expert_program or plan is not None and plan.replaying:
        return evaluate(wl, **options)
    from vlsr.mappers import CapacityError, EvaluationError
    free = {k: v for k, v in options.items() if k != "_fixed_plan"}
    members = {op.name: op.fusion_group for op in wl.ops if op.fusion_group in groups}

    def rank(report):
        return report.feasible is not True, report.step_time_s

    tried = [(evaluate(wl, **free), wl, set())]
    try:
        all_apart = _apart(wl, groups)
        tried.append((evaluate(all_apart, **free), all_apart, groups))
        one, other = (_seconds(report, members) for report, *_ in tried)
        faster = {g for g in groups if other.get(g, float("inf")) < one.get(g, 0.0)}
        if faster and faster != groups:
            mixed = _apart(wl, faster)
            tried.append((evaluate(mixed, **free), mixed, faster))
    except (CapacityError, EvaluationError):          # apart, something no longer fits: fused is an answer
        pass
    best, work, chosen = min(tried, key=lambda t: rank(t[0]))
    if plan is not None:                              # the plan to be replayed records one evaluation: the chosen one
        best = evaluate(work, **options)
    fused = tried[0][0]
    best.provenance["epilogue"] = {"apart": sorted(chosen), "fused": len(groups) - len(chosen), "fused_step_s": fused.step_time_s, "kept_step_s": best.step_time_s,
                                   "fused_over_kept": fused.step_time_s / best.step_time_s if best.step_time_s else 1.0}
    return best

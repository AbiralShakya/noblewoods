"""What an on-die memory should hold first: state and caches, or the room that products work in. Chip spec ``memory: {placement_order: state_first | faster}``.

``plan_residency`` fills the nearest memory with recurrent state, then keys and values, then working buffers. Partial sums are not in its list: a mapper takes what is left. On a chip whose
shared SRAM the state fills, the sums then go through the fewer ports beside the arrays, and the working buffers go to DRAM (docs/results/placement.md).

A byte of state saves its own trip to DRAM, once or twice a step. A byte of working room is used again by every layer. Which is worth more depends on what each kernel waits for, so both are
priced under ``faster`` and the faster is kept: today's order; no state on the die, which shows how much room the mapper takes when it can; and state in what that leaves. A step is never slower than in today's order.
It runs only where it can matter: our own designs, a memory that is full, and state or caches in it.

``state_first`` is the default, and every published number is priced with it. ``faster`` prices a step up to three times, so a run takes up to three times as long."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Mapping

STATE = ("recurrent_state", "kv_cache")
CLIFF = 0.10                    # a loss that the report names
ORDERS = ("state_first", "faster")
_order: ContextVar[str] = ContextVar("placement_order", default=ORDERS[0])


@contextmanager
def scope(order):
    """The chip file's ``memory.placement_order`` for the evaluations inside. None: the default."""
    token = _order.set(order or ORDERS[0])
    try:
        yield
    finally:
        _order.reset(token)


def _applies(hw, wl, options: Mapping[str, Any]) -> bool:
    from vlsr.hardware_coverage import reserves_scratch
    plan = options.get("_fixed_plan")
    # A machine of a user's own tables says which classes its SRAM may hold. A GPU's caches hold what they like, and its files are fitted to measurements in the first order.
    stated = any("activation" in classes and set(STATE) & set(classes) for classes in ((hw.meta.get("residency") or {}).get("allowed_classes") or {}).values())
    ours = reserves_scratch(hw) or stated and not any(unit.kind == "tensor_core" for unit in hw.compute)
    return (ours and not wl.expert_program and wl.phase in ("decode", "prefill") and options.get("priority") is None and "_working_room" not in options
            and not any(level.kind == "cache" for level in hw.memory) and not hw.capabilities.installation.get("wafer_stitch")
            and not options.get("_wafer_layout_only") and options.get("_pool_reserved_bytes") is None
            and not (plan is not None and plan.replaying))


def _crowded(hw, report) -> Dict[str, float]:
    """{memory: bytes of state in it}, for each memory but the farthest that holds state while something it may hold lies farther out."""
    order = [m.name for m in hw.memory]
    held: Dict[str, float] = {}
    for r in report.residency:
        if r.cls in STATE and not r.is_transient and r.level != order[-1]:
            held[r.level] = held.get(r.level, 0.0) + r.charged_bytes
    farther = {name: any(order.index(r.level) > order.index(name) and r.cls in (*STATE, "activation") for r in report.residency if not r.is_transient) for name in held}
    return {name: size for name, size in held.items() if farther[name]}


def _mib(size: float) -> str:
    return f"{size / 2**20:.2f} MiB" if size >= 2**19 else f"{size / 1024:.1f} KiB" if size >= 1024 else f"{size:.0f} bytes"


def _row(report, name):
    return next(level for level in report.levels if level.name == name)


def choose(evaluate: Callable[..., Any], hw, wl, options: Mapping[str, Any]):
    """The report of the faster order. ``evaluate(**options)`` prices one."""
    options = dict(options)
    if _order.get() != "faster" or not _applies(hw, wl, options):
        return evaluate(**options)
    capture = options.pop("_fixed_plan", None)
    from vlsr.mappers import CapacityError, EvaluationError

    def rank(report):
        return report.feasible is not True, report.step_time_s

    today = evaluate(**options)
    crowded = _crowded(hw, today)
    best, room = today, None
    if crowded:
        try:
            out = evaluate(**options, _working_room=dict.fromkeys(crowded, float("inf")))
            if rank(out) < rank(today):
                best, room = out, dict.fromkeys(crowded, float("inf"))
                # What the products took with nothing in their way, in whole stripes of the banks.
                stripes = (hw.meta.get("residency") or {}).get("bank_stripe_bytes", {})
                asked = {name: _row(out, name).reserved_scratch_bytes + stripes.get(name, 0) for name in crowded}
                filled = evaluate(**options, _working_room=asked)
                if rank(filled) <= rank(best):
                    best, room = filled, asked
        except (CapacityError, EvaluationError):
            pass
    if capture is not None:                 # the plan to be replayed records one evaluation: the chosen one
        best = evaluate(**options, _fixed_plan=capture, **({"_working_room": room} if room else {}))
    if crowded:
        best.provenance["placement_order"] = _account(hw, today, best, crowded, room)
        lost = best.provenance["placement_order"]["today_over_kept"] - 1
        if room and lost > CLIFF:
            best.warnings.append(best.provenance["placement_order"]["reason"])
    return best


def _account(hw, today, best, crowded, room):
    out = {"kept": "working room first" if room else "state first", "today_step_s": today.step_time_s, "kept_step_s": best.step_time_s,
           "today_over_kept": today.step_time_s / best.step_time_s if best.step_time_s else 1.0, "memories": {}}
    parts = []
    for name in crowded:
        a, b = _row(today, name), _row(best, name)
        free = a.capacity_bytes - a.used_bytes - a.reserved_staging_bytes
        moved = crowded[name] - _crowded(hw, best).get(name, 0.0) if room else 0.0
        out["memories"][name] = {"capacity_bytes": a.capacity_bytes, "state_first_free_bytes": free, "working_room_used_bytes": b.reserved_scratch_bytes, "state_moved_out_bytes": moved}
        missed = b.reserved_scratch_bytes - free
        buffers = {r.tensor if hasattr(r, "tensor") else r.name for r in today.residency if r.cls == "activation" and not r.is_transient and r.level != name} - {
            r.tensor if hasattr(r, "tensor") else r.name for r in best.residency if r.cls == "activation" and not r.is_transient and r.level != name}
        if room:
            parts.append(f"{name}: with state and caches placed first {_mib(max(0.0, free))} were free"
                         + (f"; partial sums and tiles take {_mib(b.reserved_scratch_bytes)}, {_mib(missed)} more" if missed > 0 else "")
                         + (f"; {len(buffers)} working buffer{'s' if len(buffers) > 1 else ''} had no room" if buffers else "") + f". {_mib(moved)} of state moved out for them")
    share = out["today_over_kept"] - 1
    out["reason"] = (f"Working room was placed before state. In the other order this step takes {100 * share:.1f}% longer. " + "; ".join(parts) + "." if room else
                     "State and caches were placed first: keeping them out of " + ", ".join(crowded) + " did not make the step faster.")
    return out

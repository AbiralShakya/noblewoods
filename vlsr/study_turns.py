"""Where a conclusion stops holding: the crossing on the whole-step estimate, then a bracket by the engine.

The estimate is the spreadsheet of docs/results/what_vlsr_adds.md, an operation at the pace of its slowest term. It plans nothing and is 5 to 12% fast, so it only says where to look:
the answer is the engine's, from runs on both sides of the turn.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vlsr import knobs, study_parts
from vlsr.study import WORK, Study, StudyError, run_all

STEPS, NEAR = 7, 1.05                          # points a round, and how close the two sides of a turn come


@dataclass(frozen=True)
class Turn:
    knob: str
    found: bool
    at: Optional[float]                         # the first value looked at, from the first end on, where the answer is another
    last: Optional[float]                       # and the last where it still was the old one
    before: str                                 # faster | the same | slower
    after: str
    estimate_at: Optional[float]
    ratios: Mapping[float, float]               # value -> times as fast as the base, by the engine
    checked_by: str = "engine"
    more: Tuple[float, ...] = ()                # further turns the estimate sees in the range

    def __str__(self) -> str:
        points = ", ".join(f"{k:,g}: {v:.3f}x" for k, v in sorted(self.ratios.items()))
        if not self.found:
            return f"{self.knob}: {self.before} throughout ({points}; engine)" + (f". The estimate alone has a turn at {self.estimate_at:,g}" if self.estimate_at is not None else "")
        near = "the estimate has none" if self.estimate_at is None else f"the estimate said {self.estimate_at:,g}"
        return f"{self.knob}: {self.before} up to {self.last:,g}, {self.after} from {self.at:,g} on ({near}; engine: {points})" + (f". The estimate has more turns at {', '.join(f'{m:,g}' for m in self.more)}" if self.more else "")


def turn(new: Study, base: Study, name: str, between: Tuple[Any, Any], margin: float) -> Turn:
    try:
        knob = knobs.find(name)
        ends = [knob.check(v) for v in between]
    except knobs.KnobError as error:
        raise StudyError(str(error)) from None
    if knob.where == "scale":
        raise StudyError(f"{name}: turns are looked for on one chip; against() has 8 and 64 chips")
    if ends[0] == ends[1] or isinstance(ends[0], str):
        raise StudyError(f"{name}: give two different numbers in between=")
    put = lambda s, v: s.change(**({name: v} if knob.where == "work" else {knob.where: {name: v}}))
    said = lambda ratio: "faster" if ratio > 1 + margin else "slower" if ratio < 1 / (1 + margin) else "the same"
    points = _between(knob, *ends, 2 * STEPS)
    guess = _ratios([(put(base, v), put(new, v)) for v in points], estimates)
    guess = dict(zip(points, guess))
    flips = [b for a, b in zip(points, points[1:]) if guess[a] and guess[b] and said(guess[a]) != said(guess[b])]
    # The engine: both ends and, closer and closer, both sides of the first change.
    low, high, seen = ends[0], ends[1], {}
    aim = flips[0] if flips else None
    for _ in range(4):
        inside = _between(knob, low, high, STEPS)
        if aim is not None and aim in points:                                   # the first round looks where the estimate turns
            i = points.index(aim)
            inside, aim = list(dict.fromkeys([low, *points[max(0, i - 2):i + 2], high])), None
        todo = [v for v in inside if v not in seen]
        if todo:
            seen.update(zip(todo, _ratios([(put(base, v), put(new, v)) for v in todo], _by_engine)))
        order = sorted((v for v in seen if seen[v] is not None), reverse=ends[0] > ends[1])
        pair = next(((a, b) for a, b in zip(order, order[1:]) if said(seen[a]) != said(seen[b])), None)
        if pair is None or max(pair) / max(min(pair), 1e-9) <= NEAR or len(_between(knob, *pair, STEPS)) < 3:
            break
        low, high = pair
    ran = {v: r for v, r in seen.items() if r is not None}
    if not ran:
        raise StudyError(f"{name}: none of {', '.join(f'{v:,g}' for v in seen)} can be run on both sides")
    order = sorted(ran, reverse=ends[0] > ends[1])
    pair = next(((a, b) for a, b in zip(order, order[1:]) if said(ran[a]) != said(ran[b])), None)
    first = flips[0] if flips else None
    if pair is None:
        return Turn(name, False, None, None, said(ran[order[0]]), said(ran[order[-1]]), first, ran)
    return Turn(name, True, pair[1], pair[0], said(ran[pair[0]]), said(ran[pair[1]]), first, ran, more=tuple(flips[1:]))


def _between(knob: knobs.Knob, a: float, b: float, n: int) -> List[float]:
    """``n`` values the knob takes from a to b, evenly in their logarithm."""
    if knob.choices:
        inside = [c for c in knob.choices if isinstance(c, (int, float)) and min(a, b) <= c <= max(a, b)]
        return inside if a < b else inside[::-1]
    step, shift = knob.step or 1, 1 if min(a, b) == 0 else 0
    out = [a, *(round(((a + shift) * ((b + shift) / (a + shift)) ** (i / (n - 1)) - shift) / step) * step for i in range(1, n - 1)), b]
    return list(dict.fromkeys(out))


def _ratios(pairs: Sequence[Tuple[Study, Study]], price) -> List[Optional[float]]:
    found = price([s for pair in pairs for s in pair])
    return [b / a if a and b else None for a, b in zip(found[::2], found[1::2])]


def _by_engine(studies: Sequence[Study]) -> List[Optional[float]]:
    return [None if r is None else r.tokens_per_s for r in run_all(studies, refused=None)]


# ---- the estimate -------------------------------------------------------------------------------------------------------------------------------------------

def _estimate(s: Study) -> Optional[Dict[str, Any]]:
    """The whole-step estimate of a study (``vlsr/estimate.py``), somebody's own parts included. None where the sheet cannot read the chip or the work."""
    from vlsr import accuracy, estimate
    if not knobs.is_design(s.chip) or not isinstance(s.model, Mapping) or s.work == "train" or any(p.get("outside") or "kernel" in p for p in s.parts.values()):
        return None
    folder = Path(tempfile.gettempdir()) / f"vlsr-study-{os.getuid() if hasattr(os, 'getuid') else 0}" / hashlib.sha256(json.dumps(s.model, sort_keys=True).encode()).hexdigest()[:20]
    model, phase = folder / "config.json", WORK[s.work]
    if not model.is_file():
        from vlsr.rack import write_atomic
        folder.mkdir(parents=True, exist_ok=True)
        write_atomic(model, json.dumps(s.model))
    spec = knobs.plain(s.chip)
    own = json.dumps([s.parts, s.chip.get(knobs.BESIDE)], sort_keys=True, default=str) if s.parts or s.chip.get(knobs.BESIDE) else None
    kept = estimate._chips
    try:
        if own:                                                                  # chips with somebody's parts in them are not to be taken for ours
            estimate._chips = _theirs.setdefault(own, estimate._Kept(4096))
        with study_parts.compiled_with(s.chip, s.parts):
            if not any("level" in p for p in s.parts.values()) and not set(s.chip.get(knobs.BESIDE) or ()) - {"buffer_kib", "circuits"}:
                found = estimate.estimate(spec, str(model), phase, s.users, s.context)
                return found if found["memory"]["fits"] else None
            found = estimate._hardware(spec)
            with accuracy.scope(estimate.check(spec)):
                hw = study_parts.install(found["hw"], s.parts, s.chip)
            sums = s.values()["array.sums"]
            cells = estimate.fitted_chip(estimate.chip(hw, estimate.SUMS if sums == "best" else sums))
            more = study_parts.extra_clocks(s.parts, s.chip, cells["hz"] / 1e9, estimate.check(spec).get("corner"))
            cells["row_clocks"] = {f: h + more / cells["rows"] for f, h in cells["row_clocks"].items()}               # the wait of a sum is h R + 2 clocks, and as many more as its SRAM takes
            ops, joules = estimate._rows(cells, estimate._work(spec, found, str(model), phase, s.users, s.context, None, 1)[0]["ops"])
    except (ValueError, KeyError, StopIteration, AttributeError):
        return None
    finally:
        estimate._chips = kept
    seconds, tokens = sum(o["time_s"] for o in ops), s.users * (1 if phase == "decode" else s.context)
    return {"kind": "estimate", "step_s": seconds, "tokens_per_s": tokens / seconds, "tokens": tokens, "energy_j": joules + cells["standing_w"] * seconds, "ops": ops, "die": found["die"]}


_theirs: Dict[str, Any] = {}


def estimates(studies: Sequence[Study]) -> List[Optional[float]]:
    """Tokens a second of each by the estimate, None where it has no answer."""
    return [found and found["tokens_per_s"] for found in map(_estimate, studies)]

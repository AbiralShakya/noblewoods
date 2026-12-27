"""The best use of a fixed budget: ``study.best("area", over={...}, among=[...])``.

Every combination of the knobs is priced by the whole-step estimate (tens of milliseconds each). The engine then runs a few that look best and differ from each other. What it says corrects the estimate
near them, and the next few are chosen on the corrected one, until nothing that has not been run is expected to beat what has. Only the engine's numbers are given back; ``left`` says how near the best
of the rest is expected to come. Two designs are level where fewer than 95 of 100 assumed scenarios keep their order with an error of
x1.04 of each side's own, the smallest that ``vlsr compare`` assumes for chips nobody has built (docs/COMPARE.md).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr import knobs, study_machine
from vlsr.study import Result, Study, StudyError, _die, run_all, settled
from vlsr.study_turns import _estimate

BUDGETS = {"area": "mm2", "watts": "W"}
# Values tried for a knob that is named without any.
VALUES = {"arrays": (2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32), "array.rows": (64, 128), "array.columns": (32, 64), "array.load_rows": (8, 16, 32), "array.ports": (32, 64, 128),
          "lanes": tuple(1024 * x // 8 for x in (4, 6, 8, 12, 16, 20, 24, 28, 32, 40)), "local_sram.size": tuple(knobs.MIB * x for x in (2, 4, 8)), "local_sram.ports": (256, 512, 1024), "shared_sram.size": tuple(knobs.MIB * x for x in (2, 4, 8, 16)),
          "hbm.stacks": (2, 3, 4), "bus.clocks": (1, 2, 3), "hbm.buffer": (256, 512, 768)}
W = "watts"                                     # beside the pieces of work in an estimate
MOST = 60000                                    # combinations


@dataclass(frozen=True)
class Point:
    """One design, by the engine: tokens/s for each piece of work, mm2 and the most watts any of them draws."""
    study: Study = field(repr=False)
    set: Mapping[str, Any]
    tokens_per_s: Mapping[str, float]
    used_mm2: Optional[float]
    watts: float
    estimate: Mapping[str, float] = field(repr=False)
    results: Mapping[str, Result] = field(repr=False)

    def words(self) -> str:
        return ", ".join(f"{k} {knobs.size_text(v) if knobs.find(k).size else format(v, ',') if isinstance(v, int) else v}" for k, v in self.set.items())


@dataclass(frozen=True)
class Best:
    budget: str
    most: float
    works: Tuple[str, ...]
    frontier: List[Point]                       # none of them is beaten by another in everything
    points: List[Point]                         # all the engine ran, within the budget
    first: Dict[str, Point]                     # the fastest for each piece of work
    level: Dict[str, List[Point]]               # those that cannot be told from it
    start: Point
    tried: int
    fit: int
    left: Dict[str, float]                      # for each piece of work, the most that a design not run is expected to reach, over the first. An estimate

    def __str__(self) -> str:
        unit = BUDGETS[self.budget]
        names = {w: (w if len(w) <= 20 else w[:19] + "…") for w in self.works}
        lines = [f"{self.budget}, at most {self.most:,.4g} {unit}: {self.tried:,} designs, {self.fit:,} within it by the estimate, {len(self.points)} of them run by the engine.", "",
                 f"{'':3s}{'mm2':>7s}{'W':>7s}" + "".join(f"{names[w]:>22s}" for w in self.works) + "   design"]
        shown = [*self.frontier, *(p for w in self.works for p in (self.first[w], *self.level[w][:3]))]
        for p in sorted((p for p in self.points if any(p is q for q in shown)), key=lambda p: -p.tokens_per_s[self.works[0]]):
            mark = "*" if any(p is f for f in self.frontier) else " "
            cells = "".join(f"{p.tokens_per_s[w]:12,.1f}{p.tokens_per_s[w] / self.start.tokens_per_s[w]:6.2f}x{'1st' if p is self.first[w] else ' = ' if any(p is q for q in self.level[w]) else '   '}" for w in self.works)
            lines.append(f" {mark} {p.used_mm2 or 0:7.0f}{p.watts:7.1f}{cells}   {p.words()}")
        s = self.start
        lines.append(f" . {s.used_mm2 or 0:7.0f}{s.watts:7.1f}" + "".join(f"{s.tokens_per_s[w]:12,.1f}{1:6.2f}x   " for w in self.works) + "   where it started")
        lines += ["", "* on the frontier: no other design run here is at least as good in everything. 1st: fastest. =: cannot be told from the first (docs/COMPARE.md)."]
        for w in self.works:
            others = self.level[w]
            lines.append(f"{w}: {self.first[w].words()}" + (f"; level with it: {len(others)}, the nearest {others[0].words()} ({others[0].tokens_per_s[w] / self.first[w].tokens_per_s[w]:.3f}x)" if others else "; ahead of every other that was run") + f". The best not run is expected at {self.left[w]:.2f}x (estimate)")
        return "\n".join(lines)


def best(base: Study, budget: str, over: Union[Sequence[str], Mapping[str, Sequence[Any]]], among: Optional[Sequence[Mapping[str, Any]]], most: Optional[float], confirm: int) -> Best:
    if budget not in BUDGETS:
        raise StudyError(f"best({budget!r}): one of {', '.join(BUDGETS)}")
    if not knobs.is_design(base.chip):
        raise StudyError("best: the search is on the whole-step estimate, which reads our own designs. " + ("Try the few sizes of a machine of tables one by one" if study_machine.is_tables(base.chip) else "A published chip has no knobs"))
    if most is None and budget == "watts":
        raise StudyError("best('watts'): give the most in watts, most=")
    most = float(most) if most is not None else _die(base)
    grid = _grid(over)
    works = {_said(w) or "as it is": base.change(**w) for w in (among or [{}])}
    start = _points({(): base}, [()], works, {})[0]
    # The estimate is low on power (docs/results/what_vlsr_adds.md): its watts are scaled by what the engine says of the starting point.
    scale = {w: start.results[w].watts / (found["energy_j"] / found["step_s"]) for w, s in works.items() if (found := _estimate(s))}
    if len(scale) < len(works):
        raise StudyError(f"best: the estimate cannot read {', '.join(w for w in works if w not in scale)} on this chip, so there is nothing to search on")
    sets = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    if len(sets) > MOST:
        raise StudyError(f"best: {len(sets):,} combinations; at most {MOST:,}. Give fewer values: over={{'arrays': [4, 8, 16], ...}}")
    kept = {}
    for given, found in zip(sets, _priced(base, works, sets)):
        if found is None:
            continue
        speeds, watts, used = found
        watts = max(watts[w] * scale[w] for w in works)
        if budget == "watts" or used <= most:
            kept[tuple(given.items())] = ({**speeds, W: watts}, used)
    if not kept:
        raise StudyError(f"best: none of {len(sets):,} combinations fits {most:,.4g} {BUDGETS[budget]} and the die")
    # Rounds: what the engine said of a design corrects the estimate of those near it.
    near, points, ran = _nearness(grid), [], {}
    for apart in APART:
        guess = {k: _corrected(k, kept[k][0], ran, near) for k in kept}
        if budget == "watts":                                                    # power is corrected like speed, so the edge of the budget moves as the engine speaks
            guess = {k: g for k, g in guess.items() if g[W] <= most}
        chosen = _choose(guess, {k: guess[k][W] if budget == "watts" else kept[k][1] for k in guess}, ran, list(works), max(len(works), confirm // len(APART)), near, apart)
        if not chosen:
            break
        for k, p in zip(chosen, _points({k: base.change(chip=dict(k)) for k in chosen}, chosen, works, {k: kept[k][0] for k in chosen})):
            ran[k] = p
            if p is not None and (p.used_mm2 if budget == "area" else p.watts) <= most * (1 + 1e-9):
                points.append(p)
    if not points:
        raise StudyError(f"best: the engine puts every design the estimate chose above {most:,.4g} {BUDGETS[budget]}")
    score = lambda p: (*p.tokens_per_s.values(), *([-(p.used_mm2 if budget == "area" else p.watts)] if len(works) == 1 else []))
    front = [p for p in points if not any(_beats(score(q), score(p)) for q in points)]
    first, level = {}, {}
    for w in works:
        order = sorted(points, key=lambda p: -p.tokens_per_s[w])
        first[w] = order[0]
        told = [(p, settled(p.results[w], order[0].results[w])) for p in order[1:]]
        level[w] = [p for p, kept_ in told if kept_ is None or next(iter(kept_.values())) < 95]
    guess = {k: g for k in kept if k not in ran and ((g := _corrected(k, kept[k][0], ran, near))[W] <= most or budget == "area")}
    left = {w: max((g[w] for g in guess.values()), default=0.0) / first[w].tokens_per_s[w] for w in works}
    fit = len(kept) if budget == "area" else sum(p.watts <= most for p in points) + len(guess)
    return Best(budget, most, tuple(works), front, points, first, level, start, len(sets), fit, left)


def _grid(over) -> Dict[str, Sequence[Any]]:
    given = dict(over) if isinstance(over, Mapping) else {name: None for name in over}
    out = {}
    try:
        for name, values in given.items():
            knob = knobs.find(name, "chip")
            if values is None and name not in VALUES:
                raise StudyError(f"best: say which values of {name} to try: over={{{name!r}: [...]}}")
            out[name] = list(dict.fromkeys(knob.check(v) for v in (values if values is not None else VALUES[name])))
    except knobs.KnobError as error:
        raise StudyError(str(error)) from None
    if {"array.ports", "local_sram.ports"} <= set(out):
        raise StudyError("best: array.ports and local_sram.ports set the same thing; name one")
    if not out:
        raise StudyError("best: name the knobs to turn: over=['arrays', 'array.load_rows', 'lanes']")
    return out


def _said(work: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" if not isinstance(v, Mapping) else _said(v) for k, v in work.items())


def _priced(base: Study, works: Mapping[str, Study], sets: Sequence[Mapping[str, Any]]) -> List[Any]:
    """({work: tokens/s}, {work: watts}, mm2) of each by the estimate, None where it does not fit. In processes that each keep what they have compiled."""
    import multiprocessing
    import os
    jobs = [(base, works, sets[i:i + 64]) for i in range(0, len(sets), 64)]
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) * 3 // 4))
    if workers == 1 or "fork" not in multiprocessing.get_all_start_methods():
        found = map(_some, jobs)
    else:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            found = pool.map(_some, jobs, chunksize=1)
    return [row for part in found for row in part]


def _some(job) -> List[Any]:
    base, works, sets = job
    out = []
    for given in sets:
        try:
            rows = {}
            for w, s in works.items():
                rows[w] = _estimate(s.change(chip=given))
                if rows[w] is None:
                    raise StudyError(w)
            out.append(({w: r["tokens_per_s"] for w, r in rows.items()}, {w: r["energy_j"] / r["step_s"] for w, r in rows.items()}, next(iter(rows.values()))["die"]["used_mm2"]))
        except StudyError:
            out.append(None)
    return out


def _beats(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


APART = (0.6, 0.35, 0.2, 0.0)                    # how different the designs of a round are from each other, in shares of each knob's range


def _nearness(grid: Mapping[str, Sequence[Any]]):
    """Distance of two designs: each knob by its place among the values tried."""
    place = {name: {v: i / max(1, len(values) - 1) for i, v in enumerate(values)} for name, values in grid.items()}
    return lambda a, b: math.sqrt(sum((place[n][x] - place[n][y]) ** 2 for (n, x), (_, y) in zip(a, b)))


def _corrected(k: Any, estimate: Mapping[str, float], ran: Mapping[Any, Optional[Point]], near) -> Dict[str, float]:
    """The estimate times what the engine made of it for the designs around this one."""
    seen = [(math.exp(-(near(k, q) / 0.3) ** 2), p) for q, p in ran.items() if p is not None]
    whole = sum(weight for weight, _ in seen)
    if whole < 1e-12:
        return dict(estimate)
    return {w: v * math.exp(sum(weight * math.log((p.watts if w == W else p.tokens_per_s[w]) / p.estimate[w]) for weight, p in seen) / whole) for w, v in estimate.items()}


def _choose(guess: Mapping[Any, Mapping[str, float]], cost: Mapping[Any, float], ran: Mapping[Any, Any], works: List[str], many: int, near, apart: float) -> List[Any]:
    """The designs of a round: in turn the best of each piece of work, not nearer than ``apart`` to one already chosen, and none that is expected to be worse than the best run by more than a tenth."""
    out: List[Any] = []
    lists = {w: iter(sorted((k for k in guess if k not in ran), key=lambda k: -guess[k][w])) for w in works}
    floor = {w: 0.9 * max((p.tokens_per_s[w] for p in ran.values() if p is not None), default=0.0) for w in works}
    if len(works) == 1:                                          # the frontier along the budget: the fastest that costs no more than this
        w, top, front = works[0], 0.0, []
        for k in sorted(guess, key=lambda k: (cost[k], -guess[k][w])):
            if guess[k][w] > top * 1.03:
                top = guess[k][w]
                front.append(k)
        front = [k for k in front if k not in ran]
        out = front[::-max(1, math.ceil(len(front) / max(1, many // 2)))]
    while len(out) < many and lists:
        for w in list(lists):
            k = next((k for k in lists[w] if k not in out and all(near(k, q) >= apart for q in out)), None)
            if k is None or guess[k][w] < floor[w]:
                del lists[w]
            elif len(out) < many:
                out.append(k)
    return out


def _points(studies: Mapping[Any, Study], order: Iterable[Any], works: Mapping[str, Study], estimate: Mapping[Any, Mapping[str, float]]) -> List[Optional[Point]]:
    """Each design with each piece of work, by the engine. None for one that it refuses."""
    order = list(order)
    todo = [w_study.change(chip=dict(k)) if k else w_study for k in order for w_study in works.values()]
    found, out = run_all(todo, refused=None), []
    for i, k in enumerate(order):
        rows = dict(zip(works, found[i * len(works):(i + 1) * len(works)]))
        if any(r is None for r in rows.values()):
            out.append(None)
            continue
        out.append(Point(studies[k], dict(k), {w: r.tokens_per_s for w, r in rows.items()}, next(iter(rows.values())).used_mm2, max(r.watts for r in rows.values()), estimate.get(k, {}), rows))
    return out

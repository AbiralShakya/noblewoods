"""What a serving step costs, for ``vlsr traffic``: a few steps priced by the engine, kept on disk, and straight lines between them.

A step generates for some requests and reads prompt tokens for others. Its time is

    decode(requests, their mean context) + work(requests + prompt tokens) - work(requests) + q x the sum over the prompt pieces of (end^2 - start^2)

``work(n)`` is what one pass over n tokens takes without looking back: the weights are read and each kernel started once, and arithmetic takes over as n grows. ``q`` is what a token pays for each
one before it, from the prices of two long prompts. A piece that starts behind other tokens of its prompt so pays for attending to them, and prompts side by side do not attend to each other.
For one prompt and nothing to generate this is the engine's own price of that prompt."""
from __future__ import annotations

import hashlib
import json
import os
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

BATCHES = (1, 8, 32, 64, 128, 256, 512, 1024)
CONTEXTS = (256, 2048, 8192, 16384, 32768, 131072)
PROMPTS = (1, 128, 512, 2048, 4096, 8192, 16384, 32768, 131072)
LOOKING_BACK = (2048, 4096)          # the two prompts q comes from: long enough for arithmetic to set the time


def upto(grid: Sequence[int], most: int) -> Tuple[int, ...]:
    """The points of a grid that reach ``most``, the last one past it."""
    return tuple(g for i, g in enumerate(grid) if i == 0 or grid[i - 1] < most)


def _one(job):
    from vlsr.api import run
    from vlsr.asserted import studied
    from vlsr.ideas.circuits import _without_ranges
    model, chip, phase, batch, context, fmt = job
    with studied(False), _without_ranges():
        card = run(model, chip, batch=batch, context=context, phase=phase, **({"format": fmt} if fmt else {}))
    if not card.step_time_s or not card.energy_j_per_token:
        raise ValueError(f"{phase}, batch {batch}, context {context}: {card.infeasible or 'the engine gives no time or no energy'}")
    return card.step_time_s, card.power_w * card.step_time_s


def _named(job):
    return job[0], _one(job[1])


def _files(chip: str) -> List[Path]:
    """The chip's file and every file and preset it rests on, so that an edit of any of them is a new chip."""
    import yaml
    from vlsr.presets import HW_DIR
    presets = {p.stem: p for p in sorted(HW_DIR.rglob("*.yaml"))}
    found, to_read = [], [Path(chip) if Path(chip).is_file() else presets.get(chip)]
    while to_read:
        path = to_read.pop()
        if path is None or path in found:
            continue
        found.append(path)
        said = yaml.safe_load(path.read_text()) or {}
        hardware = said.get("hardware")
        for ref in (said.get("base"), said.get("extends"), hardware.get("extends") if isinstance(hardware, dict) else hardware):
            if isinstance(ref, str):
                near = path.parent / ref.removeprefix("file:")
                to_read.append(near.resolve() if near.is_file() else presets.get(ref.removeprefix("preset:")))
    return found


def _store(model: str, chip: str, fmt: Optional[str] = None) -> Path:
    from vlsr.engine_behaviour import tag
    from vlsr.user_state import cache_dir
    h = hashlib.sha256(Path(model).read_bytes() if Path(model).is_file() else model.encode())
    for path in _files(chip):
        h.update(path.read_bytes())
    h.update(f"{'' if Path(chip).is_file() else chip}|{fmt or ''}".encode())
    return cache_dir() / "traffic" / f"{h.hexdigest()[:16]}{tag()}.json"


def _priced(model: str, chip: str, points: Sequence[Tuple[str, int, int]], workers: Optional[int] = None, say=None, fmt: Optional[str] = None) -> Dict[Tuple[str, int, int], Tuple[float, float]]:
    """(seconds, joules) of each (phase, batch, context), from the store or from the engine."""
    import multiprocessing
    from vlsr._resources import resource_path
    from vlsr.rack import cache_disabled
    path = _store(model, chip, fmt)
    kept = {}
    if not cache_disabled():
        for file in (resource_path("data", "traffic", path.name), path):       # what ships with VLSR, then what this machine priced
            kept.update(json.loads(file.read_text()) if file.is_file() else {})
    name = "{}-{}-{}".format
    todo = [p for p in points if name(*p) not in kept]
    if todo:
        if say:
            say(f"pricing {len(todo)} steps of {model} on {chip}; kept for next time")
        todo.sort(key=lambda p: (p[0] != "prefill", -p[2]))       # long prompts take longest
        with multiprocessing.get_context("fork").Pool(min(len(todo), workers or os.cpu_count() or 1)) as pool:
            for point, got in pool.imap_unordered(_named, [(p, (model, chip, *p, fmt)) for p in todo]):         # kept as they come: a run cut short loses only what it was at
                kept[name(*point)] = got
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(f".{os.getpid()}")
                part.write_text(json.dumps({**(json.loads(path.read_text()) if path.is_file() else {}), **kept}, indent=0))      # another run may have added some
                part.replace(path)
    return {p: tuple(kept[name(*p)]) for p in points}


def _line(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Between the points straight, and past the last one with the last slope."""
    if len(xs) == 1:
        return ys[0]
    i = min(max(bisect_right(xs, x), 1), len(xs) - 1)
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])


class Steps:
    """Seconds and joules of any step, from tables of decode steps {(batch, context): (s, J)} and of prompts {tokens: (s, J)}."""

    def __init__(self, decode: Mapping[Tuple[int, int], Tuple[float, float]], prefill: Mapping[int, Tuple[float, float]]):
        self.batches, self.contexts = sorted({b for b, _ in decode}), sorted({c for _, c in decode})
        self.lengths = sorted(prefill)
        self._d = [[[decode[b, c][q] for c in self.contexts] for b in self.batches] for q in (0, 1)]
        n, m = LOOKING_BACK if all(k in prefill for k in LOOKING_BACK) else (0, 0)
        self.q = [max(0.0, (prefill[m][q] - m / n * prefill[n][q]) / (m * m - m * n)) if n else 0.0 for q in (0, 1)]
        self._w = [[prefill[k][q] - self.q[q] * k * k for k in self.lengths] for q in (0, 1)]
        self._seen: Dict[Any, Tuple[float, float]] = {}

    def decode(self, batch: int, context: float) -> Tuple[float, float]:
        key = batch, int(context) // 16
        if key not in self._seen:
            c = 16 * key[1] + 8
            self._seen[key] = tuple(_line(self.batches, [_line(self.contexts, row, c) for row in t], batch) for t in self._d)
        return self._seen[key]

    def work(self, tokens: int) -> Tuple[float, float]:
        if ("w", tokens) not in self._seen:
            self._seen["w", tokens] = tuple(_line(self.lengths, w, tokens) for w in self._w)
        return self._seen["w", tokens]

    def read(self, generating: int, pieces: Sequence[Tuple[int, int]]) -> List[Tuple[float, float]]:
        """(seconds, joules) each piece of a prompt, tokens (start, end), adds to a step in which ``generating`` requests get a token."""
        total = sum(b - a for a, b in pieces)
        whole, bare = self.work(generating + total), self.work(generating) if generating else (0.0, 0.0)
        return [tuple(max(0.0, whole[k] - bare[k]) * (b - a) / total + self.q[k] * (b * b - a * a) for k in (0, 1)) for a, b in pieces]


def engine_steps(model: str, chip: str, batch: int, context: int, prompt: int, room: Optional[float] = None, **how) -> Steps:
    """The steps of ``model`` on one ``chip``, up to this many requests, tokens held by one and tokens of a prompt. ``room``: the tokens its cache holds, when known."""
    batches, contexts, prompts = upto(BATCHES, batch), upto(CONTEXTS, context), upto(PROMPTS, max(prompt, LOOKING_BACK[1]))
    held = memory(model, chip) if room is None else None
    fits = lambda b, c: b == 1 or (b * c < room if room is not None else held["weights"] + b * (held["request"] + c * held["token"]) < 0.97 * held["capacity"])
    batches = tuple(b for b in batches if fits(b, contexts[0]))
    got = _priced(model, chip, [("decode", b, c) for b in batches for c in contexts if fits(b, c)] + [("prefill", 1, n) for n in prompts], **how)
    decode = {}
    for i, b in enumerate(batches):
        for c in contexts:
            # A batch that does not fit at this context: a longer cache costs each request what it costs in the largest batch that does.
            decode[b, c] = got.get(("decode", b, c)) or tuple(near + b / batches[i - 1] * (far - at) for near, far, at in
                                                               zip(decode[b, contexts[0]], decode[batches[i - 1], c], decode[batches[i - 1], contexts[0]]))
    return Steps(decode, {n: got["prefill", 1, n] for n in prompts})


def idle_watts(model: str, chip: str) -> float:
    """What the chip draws between steps: the static share of a step, which the engine charges all the time."""
    from vlsr.api import run
    from vlsr.asserted import studied
    from vlsr.ideas.circuits import _without_ranges
    with studied(False), _without_ranges():
        card = run(model, chip, batch=1, context=256)
    return dict(card.energy_split).get("static (leakage, standby)", 0.0) / card.step_time_s


def memory(model: str, chip: str) -> Dict[str, float]:
    """Bytes the chip's memory holds, the weights take, one request takes whatever its length, and one token of it takes."""
    from vlsr.memory_advice import advise
    rows = {n: advise(model, chip, phase="decode", batch=1, context=n) for n in (4096, 8192)}
    held = {n: sum(r["bytes"] for r in rows[n]["by_component"] if r["place"] == "chip" and r["class"] != "weights") for n in rows}
    token = (held[8192] - held[4096]) / 4096
    return {"capacity": rows[4096]["capacity_bytes"], "weights": sum(r["bytes"] for r in rows[4096]["by_component"] if r["place"] == "chip" and r["class"] == "weights"),
            "request": max(0.0, held[4096] - 4096 * token), "token": token}

"""What a serving step costs, for ``vlsr traffic``: a few steps priced by the engine, kept on disk, and straight lines between them.

A step generates for some requests and reads prompt tokens for others. Its time is

    decode(requests, their mean context) + the sum over prompt pieces of [prefill(end of the piece) - prefill(start of the piece)]

where prefill(0) is the prefill of one token. So the weights are read, and each kernel started, once a step, and a piece that starts
behind other tokens of its prompt pays for attending to them. Without anything to generate, prefill(0) is paid once instead of decode."""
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


def upto(grid: Sequence[int], most: int) -> Tuple[int, ...]:
    """The points of a grid that reach ``most``, the last one past it."""
    return tuple(g for i, g in enumerate(grid) if i == 0 or grid[i - 1] < most)


def _one(job):
    from vlsr.api import run
    from vlsr.asserted import studied
    from vlsr.ideas.circuits import _without_ranges
    model, chip, phase, batch, context = job
    with studied(False), _without_ranges():
        card = run(model, chip, batch=batch, context=context, phase=phase)
    if not card.step_time_s or not card.energy_j_per_token:
        raise ValueError(f"{phase}, batch {batch}, context {context}: {card.infeasible or 'the engine gives no time or no energy'}")
    return card.step_time_s, card.power_w * card.step_time_s


def _store(model: str, chip: str) -> Path:
    from vlsr.engine_behaviour import tag
    from vlsr.user_state import cache_dir
    h = hashlib.sha256(Path(model).read_bytes() if Path(model).is_file() else model.encode())
    folder = Path(chip)
    h.update(folder.read_bytes() if folder.is_file() else chip.encode())
    if folder.is_file():                       # the files a chip file rests on
        import yaml
        base = str((yaml.safe_load(folder.read_text()) or {}).get("base", ""))
        if base.startswith("file:") and (f := (folder.parent / base[5:])).is_file():
            h.update(f.read_bytes())
    return cache_dir() / "traffic" / f"{h.hexdigest()[:16]}{tag()}.json"


def _priced(model: str, chip: str, points: Sequence[Tuple[str, int, int]], workers: Optional[int] = None, say=None) -> Dict[Tuple[str, int, int], Tuple[float, float]]:
    """(seconds, joules) of each (phase, batch, context), from the store or from the engine."""
    import multiprocessing
    from vlsr._resources import resource_path
    from vlsr.rack import cache_disabled
    path = _store(model, chip)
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
            for point, got in zip(todo, pool.imap(_one, [(model, chip, *p) for p in todo], chunksize=1)):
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
        self._p = [[prefill[n][q] for n in self.lengths] for q in (0, 1)]
        self._seen: Dict[Any, Tuple[float, float]] = {}

    def decode(self, batch: int, context: float) -> Tuple[float, float]:
        key = batch, int(context) // 16
        if key not in self._seen:
            c = 16 * key[1] + 8
            self._seen[key] = tuple(_line(self.batches, [_line(self.contexts, row, c) for row in t], batch) for t in self._d)
        return self._seen[key]

    def piece(self, start: int, end: int) -> Tuple[float, float]:
        """Prompt tokens ``start`` to ``end`` of one request, in a step that already runs."""
        key = "p", start, end
        if key not in self._seen:
            self._seen[key] = tuple(max(0.0, _line(self.lengths, t, end) - _line(self.lengths, t, max(start, 1))) for t in self._p)
        return self._seen[key]

    def start(self) -> Tuple[float, float]:
        return self._p[0][0], self._p[1][0]


def engine_steps(model: str, chip: str, batch: int, context: int, prompt: int, **how) -> Steps:
    """The steps of ``model`` on one ``chip``, up to this many requests, tokens held by one and tokens of a prompt."""
    batches, contexts, prompts = upto(BATCHES, batch), upto(CONTEXTS, context), upto(PROMPTS, prompt)
    held = memory(model, chip)
    fits = lambda b, c: b == 1 or held["weights"] + b * (held["request"] + c * held["token"]) < 0.97 * held["capacity"]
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

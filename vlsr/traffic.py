"""``vlsr traffic``: requests that arrive at random, with real prompt and answer lengths, served by one chip with continuous batching.

    vlsr traffic llama3_1_8b a100_vllm_graph --lengths azure-conv --rate 2
    vlsr traffic llama3_1_8b a100_vllm_graph --lengths my_requests.csv --rate 2 --first-token 0.5 --per-token 0.05

``answer`` is the same in Python. ``serve`` runs any requests through any table of step times; tests/test_traffic.py holds it against queues whose waiting time is known."""
from __future__ import annotations

import csv
import hashlib
import random
import textwrap
from collections import deque
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from math import ceil, inf
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vlsr.latency import _summarize

AZURE = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"
TRACES = {name: (AZURE + f"AzureLLMInferenceTrace_{file}.csv", "Azure LLM inference trace 2023, CC BY 4.0, Patel et al., Splitwise, ISCA 2024", digest)
          for name, file, digest in (("azure-conv", "conv", "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"),
                                     ("azure-code", "code", "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"))}
WHY_FIRST = ("running", "slots", "memory", "tokens", "own", "shared", "host")
WHY_AFTER = ("decode", "prompts", "host", "evicted")
WHY = {"running": "steps already running or planned when it arrived", "slots": "every place in the batch taken", "memory": "no room in memory for its cache",
       "tokens": "other prompts ahead of it", "own": "reading its own prompt", "shared": "other requests in the steps that read it", "host": "the host between steps",
       "decode": "generating", "alone": "what it would take alone", "crowd": "others generating in the same steps", "prompts": "other requests' prompts read between its tokens", "evicted": "put out of memory and read again",
       "moved": "moving its cache to the decoding chip", "place": "waiting for the decoding chip to take it"}
LONG = 50
FAST = 5e-3             # a time per token below which the host, and not the chip, sets the pace: the 1B model of docs/results/traffic.md has 3 ms on the chip and took 9 to 30
STEP_ERROR = 1.25       # the most a busy A100 took over what VLSR now says, docs/results/traffic.md


@dataclass(frozen=True)
class Server:
    """One chip's scheduler. ``slots`` and ``tokens`` are vLLM's max_num_seqs and max_num_batched_tokens."""

    slots: int = 256
    tokens: int = 2048
    memory_tokens: float = inf      # tokens the cache holds
    request_tokens: float = 0       # tokens' worth a request holds whatever its length: half a block, recurrent state
    host_s: float = 0.0             # the host's time between two steps, with the chip waiting
    host_request_s: float = 0.0     # and for each request in the step
    idle_w: float = 0.0
    prompt_first: bool = False      # vLLM before chunked prefill: whole prompts in steps of their own, before any decoding
    mixed: float = 1.0              # how often a step that also reads prompts goes over the caches of those that generate, against once in a step that only generates
    ahead: bool = False             # the next step is planned while this one runs, so who comes during a step waits for that one and the next
    receives: bool = False          # a decoding chip: prompts come read, with their first token made, and only need room


# What the host of a vLLM version takes between two steps while the GPU waits: seconds, seconds a request, prompts first, and where it comes from.
VLLM = {
    "0.35": (0.0, 0.0, False, "vLLM 0.35 plans the next step while the GPU runs this one (default since pull request 27614, December 2025), and its measured steps at 8 and 32 requests "
                              "leave no time over (data/validation/a100_vllm_graph.json)"),
    "0.7": (0.78e-3, 0.0184e-3, False, "derived from two published statements on vLLM V1 of November 2024 and January 2025: 5 to 6 ms between steps at 256 requests (issue 10634), and pull request 12094, "
                                       "where a fifth of the gap was 1 to 2% of an 18.3 ms step at 32 requests, so 1.4 ms"),
    "0.5": (0.0, 0.070e-3, True, "derived: 17.2 to 18.8 ms a step on A100s under ShareGPT with up to 256 requests in a batch (WukLab, 10 September 2024, figures 2 and 3, read from the bars)"),
}


@dataclass
class Served:
    """One row a request, in the order they came."""

    first_s: List[float]
    last_s: List[float]
    wait: List[Dict[str, float]]        # seconds before the first token, by WHY
    after: List[Dict[str, float]]       # seconds from the first to the last token, by WHY
    end_s: float
    busy_s: float
    joules: float
    steps: int
    mean_running: float
    evictions: int
    gaps: List[Tuple[float, int]]       # (seconds between two tokens of a request, how often)
    busy_by: Optional[Dict[str, float]] = None          # seconds a chip of each kind works, where there are two kinds


def serve(arrive: Sequence[float], prompt: Sequence[int], output: Sequence[int], steps: Any, server: Server, at_once: Optional[int] = None) -> Served:
    """Every request to its last token. A step takes one token for each request that generates, then pieces of prompts in order of arrival
    until ``server.tokens`` are used. Nobody overtakes. When the cache is full the request that came last gives its place up and is read again.
    With ``at_once`` the times in ``arrive`` are not used: that many users each send their next request when the last one is answered. ``arrive`` is filled in."""
    n = len(arrive)
    if at_once:
        arrive[:] = [0.0] * min(n, at_once) + [inf] * (n - at_once)
    first, last = [0.0] * n, [0.0] * n
    wait, after = [dict.fromkeys(WHY_FIRST, 0.0) for _ in range(n)], [dict.fromkeys(WHY_AFTER, 0.0) for _ in range(n)]
    waiting: deque = deque()                # not admitted yet
    reading: deque = deque()                # [request, tokens read, tokens to read]: hold a place, generate nothing yet
    ends: List[Tuple[int, int, int]] = []   # (tick of its last token, request, stamp) of those that generate; a stale stamp is a request that left
    latest: List[Tuple[int, int]] = []      # the same requests, the last admitted on top
    stamp, made, since = [0] * n, [0] * n, [0] * n      # admissions and departures; tokens made before tick ``since``
    snap: List[Any] = [None] * n            # what had been spent when it began to wait, then when it began to generate, or the time it was put out
    blocked = dict.fromkeys(("slots", "memory", "tokens"), 0.0)     # seconds so far in which the first in line was held up by each
    spent = (0.0, 0.0, 0.0)                 # seconds so far of decoding, of prompts and of the host
    generating = held = tick = i = count = evictions = done = 0     # held: tokens in the cache of those that generate
    reserved = now = busy = joules = area = 0.0                     # reserved: tokens of the prompts being read, whole
    room, extra = server.memory_tokens, server.request_tokens
    gaps: List[Tuple[float, int]] = []
    fresh: List[float] = []                 # when those that made their first token since the last decoding did so
    decoded = 0.0                           # end of the last step that decoded

    def finished(r):
        nonlocal done
        last[r] = now
        done += 1
        if at_once and at_once + done <= n:
            arrive[at_once + done - 1] = now

    def leaves(r):
        nonlocal generating
        stamp[r] += 1
        generating -= 1
        after[r]["decode"] += spent[0] - snap[r][0]
        after[r]["prompts"] += spent[1] - snap[r][1]
        after[r]["host"] += spent[2] - snap[r][2]

    began = 0.0                             # start of the last step
    while done < n:
        if not (server.ahead and (generating or reading or waiting)):
            began = now
        while i < n and arrive[i] <= began:
            wait[i]["running"] = now - arrive[i]
            snap[i] = dict(blocked)
            waiting.append(i)
            i += 1
        if not (generating or reading or waiting):
            joules += server.idle_w * (arrive[i] - now)
            now = arrive[i]
            continue
        # Room for the token each of them is about to add, the last come leaving first.
        while generating and held + generating * (1 + extra) + reserved > room:
            r, mark = latest.pop()
            if stamp[r] != mark:
                continue
            if generating == 1 and not reading:
                raise ValueError(f"a request of {prompt[r]:,} prompt and {output[r]:,} answer tokens does not fit in a cache of {room:,.0f} tokens")
            made[r] += tick - since[r]
            held -= prompt[r] + made[r]
            leaves(r)
            snap[r] = now
            waiting.appendleft(r)
            evictions += 1
        # Who takes part.
        pieces, budget, reason = [], server.tokens - (0 if server.prompt_first else generating), None
        for row in reading:
            if budget <= 0:
                break
            take = min(budget, row[2] - row[1])
            pieces.append((row, row[1], row[1] + take))
            budget -= take
        while waiting:
            r = waiting[0]
            need = prompt[r] + made[r]
            if generating + len(reading) >= server.slots:
                reason = "slots"
            elif held + generating * (1 + extra) + reserved + need + extra > room:
                reason = "memory"
                if not (generating or reading):
                    raise ValueError(f"a prompt of {need:,} tokens does not fit in a cache of {room:,.0f} tokens")
            elif budget <= 0 or (server.prompt_first and pieces and need > budget):
                reason = "tokens"
            if reason:
                break
            waiting.popleft()
            if not made[r]:
                for k, v in blocked.items():
                    wait[r][k] = v - snap[r][k]
            if server.receives and not made[r]:
                first[r], made[r], since[r], snap[r] = now, 1, tick, spent
                heappush(ends, (tick + output[r] - 1, r, stamp[r]))
                latest.append((r, stamp[r]))
                fresh.append(now)
                generating += 1
                held += need + 1
                budget -= 1
                continue
            row = [r, 0, need]
            take = need if server.prompt_first else min(budget, need)
            reading.append(row)
            reserved += need + extra
            pieces.append((row, 0, take))
            budget -= take
        # What the step costs.
        decoding = generating > 0 and not (server.prompt_first and pieces)
        base, joule = steps.decode(generating, held / generating) if decoding else (0.0, 0.0)
        if decoding and pieces and server.mixed > 1:
            bare, less = steps.decode(generating, 0)
            base, joule = base + (server.mixed - 1) * max(0.0, base - bare), joule + (server.mixed - 1) * max(0.0, joule - less)
        costs = steps.read(generating if decoding else 0, [(a, b) for _, a, b in pieces]) if pieces else []
        read = sum(c[0] for c in costs)
        host = server.host_s + server.host_request_s * (generating + len(reading))
        length = base + read + host
        joules += joule + sum(c[1] for c in costs) + host * server.idle_w
        began = now if server.ahead else now + length
        busy += base + read
        area += (generating + len(reading)) * length
        count += 1
        now += length
        if reason:
            blocked[reason] += length
        spent = (spent[0] + base, spent[1] + read, spent[2] + host) if decoding else (spent[0], spent[1] + base + read, spent[2] + host)
        # Who is a token further.
        if decoding:
            tick += 1
            held += generating
            gaps += [(now - t, 1) for t in fresh]
            if generating > len(fresh):
                gaps.append((now - decoded, generating - len(fresh)))
            fresh, decoded = [], now
            while ends and ends[0][0] <= tick:
                _, r, mark = heappop(ends)
                if stamp[r] == mark:
                    held -= prompt[r] + output[r]
                    leaves(r)
                    finished(r)
        for (row, a, b), (own, _) in zip(pieces, costs):
            r, row[1] = row[0], b
            if not made[r]:
                wait[r]["own"] += own
                wait[r]["host"] += host
                wait[r]["shared"] += base + read - own
            if b < row[2]:
                continue
            reading.popleft()
            reserved -= row[2] + extra
            if not made[r]:
                first[r] = now
            else:
                after[r]["evicted"] += now - snap[r]
            made[r] += 1
            if made[r] == output[r]:
                finished(r)
                continue
            fresh.append(now)
            since[r], snap[r] = tick, spent
            heappush(ends, (tick + output[r] - made[r], r, stamp[r]))
            latest.append((r, stamp[r]))
            generating += 1
            held += prompt[r] + made[r]
    return Served(first, last, wait, after, now, busy, joules, count, area / now if now else 0.0, evictions, gaps)


def lengths(source: str) -> Tuple[List[Tuple[int, int]], str]:
    """[(prompt tokens, answer tokens)] and where they come from: a named trace, a CSV of yours, or ``512:128`` for every request."""
    if source in TRACES:
        from vlsr.user_state import cache_dir
        url, credit, digest = TRACES[source]
        path = cache_dir() / "traces" / url.rsplit("/", 1)[1]
        if not path.is_file():
            import urllib.request
            with urllib.request.urlopen(url, timeout=60) as reply:
                data = reply.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{url} is not the file this was written for; download it yourself and give its path")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    elif ":" in source and all(p.isdigit() and int(p) > 0 for p in source.split(":", 1)):
        a, b = source.split(":")
        return [(int(a), int(b))], f"every prompt {a} tokens and every answer {b}"
    else:
        path, credit = Path(source).expanduser(), "your file"
        if not path.is_file():
            raise ValueError(f"lengths {source!r}: give {', '.join(TRACES)}, a CSV file with a column of prompt and a column of answer tokens, or 512:128")
    with open(path, newline="", encoding="utf-8-sig") as f:
        table = csv.DictReader(f)
        names = {str(c).strip().lower(): c for c in table.fieldnames or ()}
        a, b = (next((names[k] for k in keys if k in names), None) for keys in (("contexttokens", "prompt", "prompt_tokens", "input_tokens"), ("generatedtokens", "output", "output_tokens", "answer")))
        if a is None or b is None:
            raise ValueError(f"{path}: name a column prompt and a column output")
        try:
            rows = [(int(r[a]), int(r[b])) for r in table]
        except (TypeError, ValueError):
            raise ValueError(f"{path}: a row without two whole numbers of tokens") from None
    rows = [(p, o) for p, o in rows if p > 0 and o > 0]
    if not rows:
        raise ValueError(f"{path}: no request with at least one token in and one out")
    return rows, credit


def draw(rows: Sequence[Tuple[int, int]], n: int, seed: int) -> Tuple[List[float], List[int], List[int]]:
    """``n`` requests with lengths drawn from ``rows``, and arrivals at random at one a second (Poisson). Divide the times by the rate."""
    r = random.Random(seed)
    now, arrive, chosen = 0.0, [], []
    for _ in range(n):
        now += r.expovariate(1.0)
        arrive.append(now)
        chosen.append(rows[r.randrange(len(rows))])
    return arrive, [p for p, _ in chosen], [o for _, o in chosen]


class Slower:
    """The same steps, each ``by`` times as long and as costly."""

    def __init__(self, steps, by):
        self.steps, self.by = steps, by

    def decode(self, batch, context):
        return tuple(self.by * v for v in self.steps.decode(batch, context))

    def read(self, generating, pieces):
        return [tuple(self.by * v for v in piece) for piece in self.steps.read(generating, pieces)]


# Splitwise, ISCA 2024, figure 14: 42.5 ms to move the cache of 2,048 tokens between two machines of eight A100s with a 200 Gb/s port each. Read as BLOOM-176B, 4.01 MB a token, that is 193 GB/s, 24 a GPU
# and 97% of the ports; the same reading gives 98% of the 400 Gb/s ports of the H100 machines. The paper does not name the model of the figure.
LINK_BYTES_PER_S = 24e9


@dataclass(frozen=True)
class Shape:
    """How many chips, and what each does. ``read`` chips only read prompts and ``write`` chips only generate; without them all ``chips`` do both.
    Requests go round the chips of a kind in turn, whatever they already have to do."""

    steps: Any
    server: Server
    chips: int = 1
    read: int = 0
    write: int = 0
    token_bytes: float = 0.0            # one token's cache, moved from a reading to a decoding chip
    link: float = LINK_BYTES_PER_S      # each reading chip's own

    def __call__(self, arrive, prompt, output) -> Served:
        n = len(arrive)
        if not self.read:
            return self._merge(n, [(range(c, n, self.chips), serve(*([v[k] for k in range(c, n, self.chips)] for v in (arrive, prompt, output)), self.steps, self.server)) for c in range(min(self.chips, n))], self.chips)
        halves = [(range(c, n, self.read), serve(*([v[k] for k in range(c, n, self.read)] for v in (arrive, prompt, [1] * n)), self.steps, self.server)) for c in range(min(self.read, n))]
        front = self._merge(n, halves, self.read)
        there = [0.0] * n
        for own, _ in halves:                                      # one cache at a time leaves a chip
            free = 0.0
            for k in sorted(own, key=front.last_s.__getitem__):
                free = there[k] = max(free, front.last_s[k]) + prompt[k] * self.token_bytes / self.link
        going = sorted((k for k in range(n) if output[k] > 1), key=there.__getitem__)
        parts = [going[c::self.write] for c in range(self.write)]
        back = self._merge(n, [(own, serve(*([v[k] for k in own] for v in (there, prompt, output)), self.steps, replace(self.server, receives=True))) for own in parts if own], self.write)
        for k in going:
            back.after[k].update(moved=there[k] - front.last_s[k], place=back.first_s[k] - there[k])
        end = max(front.end_s, back.end_s)
        idle = self.server.idle_w * (self.read * (end - front.end_s) + self.write * (end - back.end_s))
        return Served(front.first_s, [back.last_s[k] if output[k] > 1 else front.last_s[k] for k in range(n)], front.wait, back.after, end, (front.busy_s * self.read + back.busy_s * self.write) / (self.read + self.write),
                      front.joules + back.joules + idle, front.steps + back.steps, front.mean_running * front.end_s / end + back.mean_running * back.end_s / end, back.evictions, back.gaps, {"reading": front.busy_s, "generating": back.busy_s})

    def _merge(self, n, runs, chips) -> Served:
        """Several chips as one: ``busy_s`` is the mean of a chip."""
        if chips == 1:
            own, got = runs[0]
            if own == range(n):
                return got
        first, last, wait, after = [0.0] * n, [0.0] * n, [{}] * n, [dict.fromkeys(WHY_AFTER, 0.0) for _ in range(n)]
        end = max((got.end_s for _, got in runs), default=0.0)
        for own, got in runs:
            for i, k in enumerate(own):
                first[k], last[k], wait[k], after[k] = got.first_s[i], got.last_s[i], got.wait[i], got.after[i]
        total = lambda what: sum(getattr(got, what) for _, got in runs)
        return Served(first, last, wait, after, end, total("busy_s") / chips, total("joules") + self.server.idle_w * sum(end - got.end_s for _, got in runs) + self.server.idle_w * end * (chips - len(runs)),
                      total("steps"), sum(got.mean_running * got.end_s for _, got in runs) / end if end else 0.0, total("evictions"), [g for _, got in runs for g in got.gaps])


def _weighted(pairs: Sequence[Tuple[float, int]]) -> Dict[str, Optional[float]]:
    pairs, total = sorted(pairs), sum(n for _, n in pairs)
    out: Dict[str, Optional[float]] = {"mean": sum(v * n for v, n in pairs) / total if total else None, "p50": None, "p95": None, "p99": None}
    seen = 0
    for v, n in pairs:
        seen += n
        for q, share in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
            if out[q] is None and seen >= share * total:
                out[q] = v
    return out


def measure(requests, rate: Optional[float], steps, server: Server, *, shape: Optional[Shape] = None, limit: Optional[Dict[str, float]] = None, skip: float = 0.1, at_once: Optional[int] = None) -> Dict[str, Any]:
    """What the requests saw at ``rate`` a second, the first ``skip`` of them left out while the server fills. Or with ``at_once`` users, each sending the next request when the last is answered."""
    arrive, prompt, output = requests
    arrive = [x / (rate or 1.0) for x in arrive]
    got = shape(arrive, prompt, output) if shape else serve(arrive, prompt, output, steps, server, at_once)
    seen = range(int(skip * len(arrive)), len(arrive))
    first = {k: got.first_s[k] - arrive[k] for k in seen}
    token = {k: (got.last_s[k] - got.first_s[k]) / (output[k] - 1) for k in seen if output[k] > 1}
    alone = lambda k: steps.decode(1, prompt[k] + output[k] / 2)[0]

    def later(k):
        n, a = output[k] - 1, got.after[k]
        return {"alone": min(alone(k), a["decode"] / n), "crowd": max(0.0, a["decode"] / n - alone(k)), "prompts": a["prompts"] / n, "host": a["host"] / n, "evicted": a["evicted"] / n, "moved": a.get("moved", 0.0) / n, "place": a.get("place", 0.0) / n}

    cut = lambda s: {q: getattr(s, f"{q}_s") for q in ("mean", "p50", "p95", "p99")}
    met = sum(first[k] <= limit["first_token_s"] and token.get(k, 0.0) <= limit["per_token_s"] for k in seen) / len(seen) if limit else None
    return {"met": met, "rate": rate, "requests": len(arrive), "first_token_s": cut(_summarize(list(first.values()))), "per_token_s": cut(_summarize(list(token.values()))), "between_tokens_s": _weighted(got.gaps), "requests_per_s": len(arrive) / got.end_s,
            "tokens_per_s": sum(output) / got.end_s, "j_per_token": got.joules / sum(output), "busy": got.busy_s / got.end_s, "busy_by": got.busy_by and {k: v / got.end_s for k, v in got.busy_by.items()}, "in_the_batch": got.mean_running, "evictions": got.evictions, "steps": got.steps,
            "why_first": _why(first, lambda k: got.wait[k]), "why_per_token": _why(token, later) if token else None}


def _why(values: Dict[int, float], parts) -> Dict[str, Any]:
    """The slowest one in a hundred: their mean, and the share of it each cause takes."""
    slow = sorted(values, key=values.get)[-max(1, ceil(0.01 * len(values))):]
    total = sum(values[k] for k in slow)
    split = [parts(k) for k in slow]
    shares = {name: sum(p[name] for p in split) / total if total else 0.0 for name in split[0]}
    return {"mean_s": total / len(slow), "requests": len(slow), "shares": dict(sorted(((k, v) for k, v in shares.items() if v > 0.005), key=lambda kv: -kv[1]))}


def highest_rate(rows, requests: int, seed: int, steps, server: Server, limit: Dict[str, float], share: float = 0.99, close: float = 0.01, shape: Optional[Shape] = None) -> float:
    """The most requests a second of which ``share`` still meet both limits, to ``close``; 0 when a request alone does not.
    A server that falls behind shows it only after a while, so requests come for at least ``LONG`` times the longest first token allowed."""
    drawn: List[Any] = [draw(rows, requests, seed)]

    def good(rate):
        n = max(requests, ceil(LONG * limit["first_token_s"] * rate))
        if n > len(drawn[0][0]):
            drawn[0] = draw(rows, n, seed)
        return measure([v[:n] for v in drawn[0]], rate, steps, server, shape=shape, limit=limit)["met"] >= share

    low, high = 0.0, 1.0
    if good(high):
        while good(high):
            low, high = high, 2 * high
            if high > 1e6:
                raise ValueError("no rate breaks these limits")
    else:
        while not good(high / 2):
            high /= 2
            if high < 1e-3:
                return 0.0
        low = high / 2
    while high / low > 1 + close:
        middle = (low * high) ** 0.5
        low, high = (middle, high) if good(middle) else (low, middle)
    return low


MIXED = ("In a step that reads and generates, FlashAttention-2, vLLM's kernel on an A100, goes over each cache once a query head and not once a group of heads. Measured: 5.6 times the attention time "
         "with 7 query heads a group (vLLM pull request 58013, comment 7047433969) and 3.9 times with 4 (its table 1).")


def repeated(heads_a_group: float) -> float:
    """The two measurements of MIXED, a line between and past them, and below 4 heads a group in proportion."""
    return max(1.0, 3.9 / 4 * heads_a_group if heads_a_group <= 4 else 3.9 + (heads_a_group - 4) * (5.6 - 3.9) / 3)


def mixed_reads(model: str, chip: str) -> float:
    """How often a step that also reads goes over a cache on an A100, and 1 elsewhere: later chips have kernels that split the work by tiles."""
    from workloads.hf import AttentionSpec, load_config
    if not any(n in Path(chip).stem.lower() for n in ("a100", "a800")):
        return 1.0
    ratios = [m.n_heads / m.n_kv_heads for layer in load_config(str(model)).layers if isinstance(m := layer.mixer, AttentionSpec) and m.n_kv_heads]
    return repeated(max(ratios, default=1.0))


def _ways(split: str, chips: int) -> List[Tuple[int, int]]:
    if split == "all":
        if chips < 2:
            raise ValueError("--split all: give --chips, two or more, to part")
        return [(p, chips - p) for p in range(1, chips)]
    p, _, d = split.partition(":")
    if not (p.isdigit() and d.isdigit() and int(p) and int(d)):
        raise ValueError(f"split {split!r}: give two numbers such as 1:3, or all")
    if chips not in (1, int(p) + int(d)):
        raise ValueError(f"split {split} is {int(p) + int(d)} chips, not {chips}")
    return [(int(p), int(d))]


def _searches(jobs):
    import multiprocessing
    import os
    with multiprocessing.get_context("fork").Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        return pool.starmap(highest_rate, jobs)


def answer(model: str, chip: str, *, source: str = "azure-conv", rate: Optional[float] = None, first_token: float = 2.0, per_token: float = 0.1, share: float = 0.99, requests: int = 4000, seed: int = 0, slots: int = 256,
           tokens: int = 2048, prompt_first: Optional[bool] = None, vllm: str = "0.35", host_ms: Optional[float] = None, memory_share: float = 0.9, chips: int = 1, split: Optional[str] = None, link: Optional[float] = None,
           say=None) -> Dict[str, Any]:
    """This traffic on ``chips`` that each do everything. Without a ``rate``: at the highest one that meets the limits. With ``split`` ("1:3", or "all" for every way to part them):
    beside as many chips of which some only read prompts and the others only generate."""
    from vlsr import bundled, cli_input
    from vlsr.traffic_prices import engine_steps, idle_watts, memory
    name = model
    model, chip = cli_input.check_model(bundled.model(str(model))), bundled.chip(str(chip))
    rows, credit = lengths(source)
    held = memory(model, chip)
    cache = memory_share * held["capacity"] - held["weights"]
    if cache <= 0:
        raise ValueError(f"the weights take {held['weights'] / 1e9:.0f} GB of the chip's {held['capacity'] / 1e9:.0f} GB")
    extra = held["request"] / held["token"] + 8 if held["token"] else 0.0     # half a block of 16 tokens
    if vllm not in VLLM:
        raise ValueError(f"vllm {vllm!r}: one of {', '.join(VLLM)}")
    host_s, host_request_s, before, why = VLLM[vllm]
    if host_ms is not None:
        host_s, host_request_s, why = host_ms / 1e3, 0.0, "as you stated it"
    server = Server(slots=slots, tokens=tokens, memory_tokens=cache / held["token"] if held["token"] else inf, request_tokens=extra, host_s=host_s, host_request_s=host_request_s,
                    idle_w=idle_watts(model, chip), prompt_first=before if prompt_first is None else prompt_first,
                    mixed=mixed_reads(model, chip), ahead=vllm == "0.35" and host_ms is None)
    # The same server with the host of early 2025, or without a host when it has one.
    other = "0.7" if not (host_s or host_request_s) else None
    unlike = replace(server, host_s=VLLM[other][0] if other else 0.0, host_request_s=VLLM[other][1] if other else 0.0)
    steps = engine_steps(model, chip, slots, max(p + o for p, o in rows), max(p + o for p, o in rows), say=say)
    limit = {"first_token_s": first_token, "per_token_s": per_token}
    drawn = draw(rows, requests, seed)
    token = {"token_bytes": held["token"], "link": link * 1e9 if link else LINK_BYTES_PER_S}
    if split:
        ways = _ways(split, chips)
        shapes = [Shape(steps, server, chips=sum(ways[0]))] + [Shape(steps, server, read=p, write=d, **token) for p, d in ways]
        rates = _searches([(rows, requests, seed, steps, server, limit, share, 0.01, shape) for shape in shapes])
        rate = rate or rates[0] or 0.01
        found = [{"read": x.read, "write": x.write, "highest_rate": best, "seen": measure(drawn, rate, steps, server, shape=x)} for x, best in zip(shapes, rates)]
        return {"model": str(name), "chip": Path(chip).stem, "chips": sum(ways[0]), "source": source, "credit": credit, "mean_prompt": sum(drawn[1]) / requests, "mean_answer": sum(drawn[2]) / requests, "limit": limit, "share": share,
                "server": vars(server).copy(), "rate": rate, "link_bytes_per_s": token["link"], "moved_bytes": held["token"] * sum(drawn[1]) / requests, "shapes": found, "limits": _limits(chip, True)}
    shape = Shape(steps, server, chips=chips) if chips > 1 else None
    slow = Slower(steps, STEP_ERROR)
    best, again, slower, hosted = _searches([(rows, requests, k, table, one, limit, share, 0.01, shape and replace(shape, steps=table, server=one)) for k, table, one in
                                                 ((seed, steps, server), (seed + 1, steps, server), (seed, slow, server), (seed, steps, unlike))])
    rate = rate or best or 0.01
    return {"model": str(name), "chip": Path(chip).stem, "source": source, "credit": credit, "mean_prompt": sum(drawn[1]) / requests, "mean_answer": sum(drawn[2]) / requests, "limit": limit, "share": share, "chips": chips, "server": vars(server).copy(),
            "seen": measure(drawn, rate, steps, server, shape=shape), "highest_rate": best, "highest_rate_other_draw": again,
            "slower": {"by": STEP_ERROR, "seen": measure(drawn, rate, slow, server, shape=shape and replace(shape, steps=slow)), "highest_rate": slower},
            "host": {"source": why, "seen_as": f"the host of vLLM {other}" if other else "no host time", "highest_rate": hosted, "seen": measure(drawn, rate, steps, unlike, shape=shape and replace(shape, server=unlike))}, "limits": _limits(chip)}


# (what, whether it holds for this chip, shapes)
CHECKED = ("Checked on A100s under vLLM, each run published by others and predicted before it was opened (docs/results/traffic.md). The highest rate itself: 1.21 a second measured for a 33B model in 4 bits, 0.85 to 1.38 "
           "predicted. The most that 16 to 64 users get out of an 8B model: within 6%. On a PCIe board the first try was 63% too high; two faults were fixed, and it is now 17 to 24% too high.")
UNCHECKED = "No server on this chip has been compared: the steps are the engine's, and the highest rate is worked out."
SPLIT_UNCHECKED = "No server with separate chips has been compared."
LIMITS = ("First tokens at the median came out up to 50% too low on busy servers, and a 1B model several times too fast, because the host sets the pace there: not for steps of a few milliseconds.",
          "Not in here: the web server, splitting text into tokens, prompts that share a beginning, requests that are cancelled.")


def _limits(chip: str, split: bool = False) -> List[str]:
    known = any(n in Path(chip).stem.lower() for n in ("a100", "a800"))
    return [CHECKED if known else UNCHECKED, *([SPLIT_UNCHECKED] if split else []), *LIMITS]


def _wrapped(lines: Sequence[str]) -> List[str]:
    return [out for line in lines for out in textwrap.wrap(line, 170, initial_indent="  ", subsequent_indent="    ")]


def _time(s: Optional[float]) -> str:
    return "-" if s is None else f"{s:.2f} s" if s >= 1 else f"{1e3 * s:.0f} ms" if s >= 0.01 else f"{1e3 * s:.1f} ms"


def shapes_text(found: Dict[str, Any]) -> str:
    """The same chips together and parted, a line each."""
    n, limit, shapes = found["chips"], found["limit"], found["shapes"]
    name = lambda x: f"{x['read']} read, {x['write']} generate" if x["read"] else f"{n} that do both"
    lines = [f"{found['model']} on {n} {found['chip']}, {found['rate']:.3g} requests a second at random",
             f"  Lengths: {found['source']} ({found['credit']}); prompts of {found['mean_prompt']:,.0f} tokens and answers of {found['mean_answer']:,.0f} at the mean", "",
             f"  {'':22s}{'first token':>18s}{'per token':>18s}{'gap':>10s}{'J a':>9s}{'busy':>17s}{'highest':>10s}", f"  {'':22s}{'median':>9s}{'99%':>9s}{'median':>9s}{'99%':>9s}{'99%':>10s}{'token':>9s}{'':>17s}{'rate':>10s}"]
    for x in shapes:
        s = x["seen"]
        busy = f"{s['busy_by']['reading']:.0%} and {s['busy_by']['generating']:.0%}" if s["busy_by"] else f"{s['busy']:.0%}"
        lines.append(f"  {name(x):22s}{_time(s['first_token_s']['p50']):>9s}{_time(s['first_token_s']['p99']):>9s}{_time(s['per_token_s']['p50']):>9s}{_time(s['per_token_s']['p99']):>9s}"
                     f"{_time(s['between_tokens_s']['p99']):>10s}{s['j_per_token']:>9.3g}{busy:>17s}{x['highest_rate']:>10.3g}")
    pool, best = shapes[0], max(shapes[1:], key=lambda x: x["highest_rate"])
    ratio = best["highest_rate"] / pool["highest_rate"] if pool["highest_rate"] else inf
    verdict = "wins" if ratio > 1.03 else "loses" if ratio < 0.97 else "changes nothing"
    lines += ["", f"  Highest rate: with {found['share']:.0%} of requests getting their first token within {_time(limit['first_token_s'])} and the rest within {_time(limit['per_token_s'])} a token.",
              f"  Parting them {verdict} here: {best['highest_rate']:.3g} requests a second ({name(best)}) against {pool['highest_rate']:.3g} together."]
    for x in shapes[1:]:
        s = x["seen"]
        short = [kind for kind, what in (("reading", "first_token_s"), ("generating", "per_token_s")) if (s[what]["p99"] or 0) > limit[what]]
        if short:
            lines.append(f"    {name(x)}: too few {' and '.join(short)} chips for this rate.")
    lines += [f"  A cache of {found['moved_bytes'] / 1e6:,.0f} MB moves for each request, {_time(found['moved_bytes'] / found['link_bytes_per_s'])} at {found['link_bytes_per_s'] / 1e9:.3g} GB a second"
              + (", measured between A100 machines with a 200 Gb/s port a GPU (derived from Splitwise, ISCA 2024, figure 14)." if found["link_bytes_per_s"] == LINK_BYTES_PER_S else ", as you stated."),
              "  Requests go round the chips in turn, not to the one with the least to do. The cache moves once the whole prompt is read."]
    return "\n".join([*lines, "", *_wrapped(found["limits"])])


def text(found: Dict[str, Any]) -> str:
    if "shapes" in found:
        return shapes_text(found)
    seen, slower, limit = found["seen"], found["slower"], found["limit"]
    head = f"  {'':26s}{'median':>10s}{'95%':>10s}{'99%':>10s}"
    row = lambda name, v: f"  {name:26s}" + "".join(f"{_time(v[q]):>10s}" for q in ("p50", "p95", "p99"))
    lines = [f"{found['model']} on {'one' if found['chips'] == 1 else found['chips']} {found['chip']}, {seen['rate']:.3g} requests a second at random", f"  Lengths: {found['source']} ({found['credit']}); {seen['requests']:,} requests, "
             f"prompts of {found['mean_prompt']:,.0f} tokens and answers of {found['mean_answer']:,.0f} at the mean", "", head, row("Time to first token", seen["first_token_s"]), row("Time per token after it", seen["per_token_s"]), row("Gap between two tokens", seen["between_tokens_s"]), "",
             f"  {seen['tokens_per_s']:,.0f} tokens a second and {seen['j_per_token']:.3g} J a token, idle time included. The chip is busy {seen['busy']:.0%} of the time, with {seen['in_the_batch']:.1f} requests in the batch.", ""]
    if (seen["per_token_s"]["p50"] or 1.0) < FAST and found["host"]["source"] != "as you stated it":
        lines += [f"  DO NOT USE THIS ANSWER: a token takes {_time(seen['per_token_s']['p50'])}, and below {_time(FAST)} the host sets the pace. A 1B model on an A100 took 3 to 10 times what this says.", ""]
    limits = f"{found['share']:.0%} of requests getting their first token within {_time(limit['first_token_s'])} and the rest within {_time(limit['per_token_s'])} a token"
    a, b = sorted((found["highest_rate"], found["highest_rate_other_draw"]))
    lines += [f"  Highest rate with {limits}:", f"    {found['highest_rate']:.3g} requests a second" + (f" ({a:.3g} to {b:.3g} over two draws of the same traffic)" if a else ": a request alone misses it")]
    lines += [f"    {slower['highest_rate']:.3g} if every step takes {slower['by']:.2f} times as long as we say, as on the worst busy A100 compared;",
              f"    at the rate above the 99% then become {_time(slower['seen']['first_token_s']['p99'])} and {_time(slower['seen']['per_token_s']['p99'])}", ""]
    server, host = found["server"], found["host"]
    takes = " and ".join([f"{1e3 * server['host_s']:.3g} ms"] * bool(server["host_s"] or not server["host_request_s"]) + [f"{1e3 * server['host_request_s']:.3g} ms a request"] * bool(server["host_request_s"]))
    lines += [*textwrap.wrap(f"Host between two steps, the GPU waiting: {takes}. {host['source'] if host['source'].startswith('vLLM') else host['source'][0].upper() + host['source'][1:]}.", 170, initial_indent="  ", subsequent_indent="    "),
              f"    With {host['seen_as']}: {host['highest_rate']:.3g} requests a second; at the rate above, 99% within {_time(host['seen']['first_token_s']['p99'])} and {_time(host['seen']['per_token_s']['p99'])} a token.", ""]
    for title, why in (("The slowest 1% to their first token", seen["why_first"]), ("The slowest 1% per token", seen["why_per_token"])):
        if why:
            lines.append(f"  {title}: {_time(why['mean_s'])} at the mean, of which")
            lines += [f"    {share:>4.0%}  {WHY[k]}" for k, share in why["shares"].items()]
    if seen["evictions"]:
        lines.append(f"  {seen['evictions']:,} times a request was put out of memory and read again.")
    return "\n".join([*lines, "", *_wrapped(found["limits"])])

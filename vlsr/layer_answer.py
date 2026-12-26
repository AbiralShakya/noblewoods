"""``vlsr layer``: count what a layer written in PyTorch does, and say on which chips it wins against another one.

    vlsr layer my_layer.py:MyMixer                                       against grouped-query attention
    vlsr layer my_layer.py:MyMixer --against other.py:Other --context 32768 --users 16
    vlsr layer mla --against gqa                                         gqa, mla, gdn and mamba2 ship, in examples/layers

A layer is a ``torch.nn.Module`` whose ``forward(x)`` takes [batch, tokens, width]. For generating it also has ``state(batch, context)``, what is kept for each user, and
``step(x, state)``, one new token. Everything printed is a count. A chip enters with two published numbers only, its peak rate of BF16 products and the rate of its memory:
the two limits of a plain roofline. ``--time`` adds times on one A100, which are rough. ``answer`` is the same in Python."""
from __future__ import annotations

import inspect
import linecache
import math
import logging
import runpy
import sys
import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from vlsr.layer_trace import LayerError, build, needs_torch, trace

SHIPPED = {"gqa": ("examples/layers/attention.py", "GQA"), "mla": ("examples/layers/attention.py", "MLA"), "gdn": ("examples/layers/recurrent.py", "GatedDeltaNet"),
           "mamba2": ("examples/layers/recurrent.py", "Mamba2")}
WIDTH = ("width", "d_model", "dim", "hidden_size", "embed_dim", "n_embd", "d")
STEPS = {"decode": "one new token", "train_fwd": "forward pass", "train_bwd": "backward pass"}
SHORTEST, LONGEST, MOST = 256, 131072, 1024            # where a turning point is looked for: context from, context to, users to


class Chip(NamedTuple):
    name: str
    flops: float                # dense BF16, a second
    bytes: float                # of its memory, a second
    source: str

    @property
    def balance(self) -> float:
        return self.flops / self.bytes


# The numbers of our own chip files, which tests/test_layer.py holds them to.
CHIPS = (
    Chip("VLSR's 45 nm chip (a design)", 5.4387e12, 1.1273e12, "examples/chips/nw45_vlsr_realistic.yaml, as vlsr roofline prints it: the arrays' BF16 peak, half their INT8 one, over the on-die bus that every byte from HBM crosses. Its HBM alone brings 4.10 TB/s: 1.3 FLOP/B"),
    Chip("NVIDIA A100 SXM 80 GB", 311.87e12, 2.039e12, "NVIDIA A100 datasheet: 312 TFLOPS BF16, 2,039 GB/s"),
    Chip("Google TPU v5p", 459e12, 2.765e12, "Google Cloud TPU v5p documentation: 459 TFLOPs, 2,765 GB/s"),
    Chip("AMD MI300X", 1307.4e12, 5.3248e12, "AMD Instinct MI300X data sheet: 1,307 TFLOPS BF16, 5.3 TB/s"),
    Chip("NVIDIA B200 SXM", 2250e12, 7.7e12, "NVIDIA HGX B200: 2.25 PFLOPS dense BF16 and 7.7 TB/s a GPU"),
    Chip("NVIDIA H100 SXM", 989.4e12, 3.35e12, "NVIDIA H100 datasheet: 1,979 TFLOPS BF16 with sparsity, half of it dense, 3.35 TB/s"),
    Chip("Google TPU v6e", 918e12, 1.638e12, "Google Cloud TPU v6e documentation: 918 TFLOPs, 1,638 GB/s"),
)
EXACT = ("Cost, not quality: nothing here says how well a model with either layer learns. Counts, not times: operations, and the bytes that have to move if each moves once. A chip is its peak rate and its memory's rate and nothing else. Left out: values passed "
         "between calls, caches, launches, and how much of its peak a chip reaches. How it counts, and where the chips' numbers come from: docs/LAYER.md.")
ROUGH = ("ROUGH, do not choose a layer on these. Every call is a kernel launched from Python. Plain attention, predicted before its published A100 times were opened, came out 1.6 to 2 times too "
         "fast. Half of that is now found, and on 171 published points the times lie between half of what was measured and 1.35 times it (docs/results/layer_attention_miss.md).")


def load(spec: str, width: int, given: Mapping[str, Any]) -> Tuple[str, Callable[[], Any], str]:
    """``file.py:Class`` (or a function that makes the layer) as (name, make, file)."""
    from vlsr._resources import resource_path
    if spec in SHIPPED:
        path, name = SHIPPED[spec]
        path = resource_path(*path.split("/"))
    else:
        path, _, name = spec.rpartition(":")
        if not path or not name:
            raise LayerError(f"{spec!r}: give FILE.py:CLASS, or one of {', '.join(SHIPPED)}")
        path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise LayerError(f"{path}: no such file")
    file = str(path)
    sys.path.insert(0, str(path.parent))                        # the file may import what lies beside it
    try:
        scope = runpy.run_path(file, run_name="vlsr_layer")
    except Exception as error:
        raise LayerError(f"{path.name} does not run: {_why(error, file)}") from error
    finally:
        sys.path.remove(str(path.parent))
    found = scope.get(name)
    if not callable(found):
        import torch
        there = [k for k, v in scope.items() if isinstance(v, type) and issubclass(v, torch.nn.Module) and v.__module__ == "vlsr_layer"]
        raise LayerError(f"{path.name} has no {name}" + (f"; it has {', '.join(there)}" if there else ""))
    takes = inspect.signature(found).parameters
    args = dict(given)
    named = {k: p for k, p in takes.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    unknown = sorted(set(args) - set(named)) if not any(p.kind is p.VAR_KEYWORD for p in takes.values()) else []
    if unknown:
        raise LayerError(f"{name} takes no {', '.join(unknown)}; it takes {', '.join(named)}")
    wide = next((w for w in WIDTH if w in named), None)
    if wide and wide not in args:
        args[wide] = width
    missing = [k for k, p in named.items() if p.default is p.empty and k not in args]
    if missing:
        raise LayerError(f"{name} needs {', '.join(missing)}: add " + " ".join(f"--set {k}=VALUE" for k in missing))
    return name, lambda: found(**args), file


def _why(error: BaseException, file: str) -> str:
    """What went wrong, and the line of the layer's own file it went wrong on."""
    line = None
    trail = error.__traceback__
    while trail is not None:
        if trail.tb_frame.f_code.co_filename == file:
            line = trail.tb_lineno
        trail = trail.tb_next
    if isinstance(error, SyntaxError):
        line = error.lineno
    kind = type(error).__name__
    if "DataDependent" in kind or "DynamicOutputShape" in kind:
        said = "the code looks at a value (an if, .item(), nonzero, a mask as an index). Tensors here have a shape and no contents, so make that choice from shapes"
    else:
        said = f"{kind}: {(str(error).strip().splitlines() or [''])[0]}"
    return f"{said}\n    {Path(file).name}:{line}:  {linecache.getline(file, line).strip()}" if line else said


class Layer:
    """A layer with the counts of its steps, each traced once."""

    def __init__(self, name: str, make: Callable[[], Any], file: str, width: int, given: Optional[Mapping[str, float]] = None):
        self.name, self.file, self.width, self.given = name, file, width, dict(given or {})
        self.seen: Dict[Any, Dict[str, float]] = {}
        self.unknown: Dict[str, str] = {}
        self.notes: List[str] = []
        self.loops: Dict[str, float] = {}               # calls for each token, of the passes that loop over them
        try:
            self.built = build(make)
        except LayerError:
            raise
        except Exception as error:
            raise LayerError(f"{name} could not be made: {_why(error, file)}") from error
        self.generates = all(callable(getattr(self.built[1], f, None)) for f in ("step", "state"))

    def trace(self, step: str, batch: int, length: int):
        log = logging.getLogger("torch._subclasses.fake_tensor")            # it prints a page before the exception that says the same
        level = log.level
        log.setLevel(logging.CRITICAL + 1)
        try:
            t = trace(self.built, self.width, batch, 1 if step == "decode" else length, context=length if step == "decode" else None, gradient=step == "train_bwd", given=self.given, file=self.file)
        except LayerError as error:
            raise LayerError(f"{self.name}: {error}") from error
        except Exception as error:
            raise LayerError(f"{self.name}, {STEPS[step]} with x of [{batch}, {1 if step == 'decode' else length}, {self.width}]: {_why(error, self.file)}") from error
        finally:
            log.setLevel(level)
        for call in t.unknown:
            self.unknown.setdefault(call, t.where[call])
        return t

    def _count(self, step: str, length: int) -> Dict[str, float]:
        from vlsr.layer_price import counts
        return counts(self.trace(step, 1, length), "backward" if step == "train_bwd" else "forward")

    def _loop(self, length: int) -> Optional[Dict[str, Dict[str, float]]]:
        """Both passes of a layer that loops over its tokens, or None. Such a pass makes more calls the longer it is: it is counted at 8, 16 and 24 tokens and carried on to ``length`` as a
        polynomial of the second degree, once that polynomial has given the counts at 32 tokens, and the forward pass's at 64, exactly."""
        from vlsr.layer_price import counts
        if self._count("train_fwd", 8)["calls"] == self._count("train_fwd", 16)["calls"]:
            return None
        both = {n: self.trace("train_bwd", 1, n) for n in (8, 16, 24, 32)}
        out = {}
        for step, phase in (("train_fwd", "forward"), ("train_bwd", "backward")):
            seen = {n: counts(t, phase) for n, t in both.items()}
            if step == "train_fwd":
                seen[64] = self._count(step, 64)
            keys = set().union(*seen.values())

            def at(key: str, n: int) -> float:
                a, b, c = (seen[m].get(key, 0.0) for m in (8, 16, 24))
                u = n / 8 - 1
                return a + (b - a) * u + (c - 2 * b + a) * u * (u - 1) / 2
            if any(not math.isclose(at(k, n), seen[n].get(k, 0.0), rel_tol=1e-9, abs_tol=1e-6) for k in keys for n in seen):
                raise LayerError(f"{self.name} makes a number of calls that is not regular in the number of tokens. Give --tokens 64 or less, which is followed call by call")
            out[step] = {k: at(k, length) for k in keys}
            self.loops[step] = (seen[16]["calls"] - seen[8]["calls"]) / 8
        return out

    def count(self, step: str, length: int) -> Dict[str, float]:
        """One user, or one sequence. ``shared operations`` are those one step does once for all its users, such as a sigmoid of a weight: two users tell them apart."""
        if (step, length) not in self.seen:
            loop = self._loop(length) if step != "decode" and length > 64 else None
            for name, row in (loop or {step: self._count(step, length)}).items():
                self.seen[name, length] = row
            if step == "decode":
                from vlsr.layer_price import counts
                one, two = self.seen[step, length], counts(self.trace(step, 2, length))["operations"]
                one["shared operations"] = 2 * one["operations"] - two
                one["operations"] = two - one["operations"]
        return self.seen[step, length]

    def kept(self, context: int) -> float:
        """Bytes of state one user holds."""
        return self.count("decode", context)["state kept"]

    def check(self, context: int) -> None:
        """Mistakes that PyTorch lets pass."""
        t = self.trace("train_fwd", 1, 16)
        read = {i for k in t.kernels for i, _ in k.reads}
        if idle := [t.label[i] for i, role in t.role.items() if role == "weight" and i not in read]:
            self.notes.append(f"{self.name}: forward never uses {', '.join(idle)}")
        if self.generates:
            row = self.count("decode", context)
            if not row.get("state written"):
                self.notes.append(f"{self.name}: step writes nothing into its state, so the next token cannot see this one. Write into the tensors of state, or return (output, new state)")
            elif not row.get("state read"):
                self.notes.append(f"{self.name}: step never reads its state")


def moved(row: Mapping[str, float], users: int = 1) -> Tuple[float, float]:
    """(operations, bytes) a user has to wait for: its own, and its share of what is done once for all, such as reading the weights."""
    return row["operations"] + row.get("shared operations", 0) / users, (row.get("weights read", 0) + row.get("gradients written", 0)) / users + row.get("state read", 0) + row.get("state written", 0)


def crossover(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[Optional[float], Optional[str]]:
    """(operations, bytes) of each. The chip, in operations a byte, on which the two take the same time under two limits, and which wins above it. (None, "a" or "b") when one never loses."""
    (fa, ba), (fb, bb) = a, b
    if a == b:
        return None, None
    if fa <= fb and ba <= bb:
        return None, "a"
    if fb <= fa and bb <= ba:
        return None, "b"
    return (fa / bb, "a") if fa > fb else (fb / ba, "b")          # the one with more operations and fewer bytes wins above


def winner(a: Tuple[float, float], b: Tuple[float, float], balance: float) -> Optional[str]:
    """Which has the shorter of max(operations / peak, bytes / memory rate), or None when neither."""
    x, y = (max(f / balance, n) for f, n in (a, b))
    return None if math.isclose(x, y, rel_tol=1e-9) else "a" if x < y else "b"


def _turns(who: Callable[[int], Optional[str]], grid: Sequence[int]) -> List[Tuple[int, Optional[str]]]:
    """[(from, winner)]: the first number of the grid, then every point after it where the winner changes, to the unit."""
    out = [(grid[0], who(grid[0]))]
    for lo, hi in zip(grid, grid[1:]):
        if who(hi) != out[-1][1]:
            top = who(hi)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if who(mid) == top else (mid, hi)
            out.append((hi, top))
    return out


def _between(layer: Layer) -> Callable[[int], Tuple[float, ...]]:
    """(operations, bytes of state, bytes of weights, shared operations) of one new token at any context: traced at the powers of two and half way, and read off the line between them where the three agree."""
    def exact(n: int) -> Tuple[float, ...]:
        row = layer.count("decode", n)
        return row["operations"], row.get("state read", 0) + row.get("state written", 0), row.get("weights read", 0), row["shared operations"]

    def at(n: int) -> Tuple[float, ...]:
        lo = 2 ** int(math.log2(n))
        if n == lo:
            return exact(n)
        a, m, b = exact(lo), exact(lo + lo // 2), exact(2 * lo)
        if any(not math.isclose(2 * y, x + z, rel_tol=1e-12) for x, y, z in zip(a, m, b)):
            return exact(n)
        return tuple(x + (z - x) * (n - lo) / lo for x, z in zip(a, b))
    return at


def answer(layer: str, against: str = "gqa", *, width: int = 2048, given: Optional[Mapping[str, Any]] = None, users: int = 16, context: int = 32768, tokens: int = 4096,
           operations: Optional[Mapping[str, float]] = None, time: bool = False) -> Dict[str, Any]:
    needs_torch()
    pair = [Layer(*load(layer, width, given or {}), width, operations), Layer(*load(against, width, {}), width, operations)]
    if pair[0].name == pair[1].name:
        pair[0].name = f"your {pair[0].name}"
    a, b = pair
    generates = a.generates and b.generates
    for x in pair:
        x.check(context)
    out: Dict[str, Any] = {"layer": a.name, "against": b.name, "width": width, "users": users, "context": context, "tokens": tokens, "steps": {}, "chips": [], "says": EXACT}
    points = {**({"decode": context} if generates else {}), "train_fwd": tokens, "train_bwd": tokens}
    for step, length in points.items():
        rows = []
        for x in pair:
            row = dict(x.count(step, length))
            if step == "train_fwd" and x.generates:             # what a forward pass leaves for generating
                row["state written"] = x.kept(tokens)
            f, n = moved(row, users if step == "decode" else 1)
            row["operations a byte"] = f / n if n else None
            rows.append(row)
        load_ = [moved(r, users if step == "decode" else 1) for r in rows]
        level, above = crossover(*load_)
        out["steps"][step] = {"a": rows[0], "b": rows[1], "same_at": level, "wins_above": above}
    if generates:
        at = [_between(x) for x in pair]
        load_at = lambda n, u: [(f + c / u, s + w / u) for f, s, w, c in (g(n) for g in at)]
        contexts, crowd = [2 ** i for i in range(int(math.log2(SHORTEST)), int(math.log2(LONGEST)) + 1)], [2 ** i for i in range(int(math.log2(MOST)) + 1)]
        slope = [[(y - x) / LONGEST * 2 for x, y in zip(g(LONGEST // 2)[:2], g(LONGEST)[:2])] for g in at]
        level, above = crossover(*(tuple(s) for s in slope))
        out["per_token_of_context"] = {"a": dict(zip(("operations", "bytes"), slope[0])), "b": dict(zip(("operations", "bytes"), slope[1])), "same_at": level, "wins_above": above}
    for chip in sorted(CHIPS, key=lambda c: c.balance):
        row: Dict[str, Any] = {"chip": chip.name, "operations_a_byte": chip.balance, "source": chip.source}
        for step, s in out["steps"].items():
            n = users if step == "decode" else 1
            row[step] = winner(*(moved(s[k], n) for k in "ab"), chip.balance)
        if generates:
            row["context"] = _turns(lambda n: winner(*load_at(n, users), chip.balance), contexts)
            row["users"] = _turns(lambda u: winner(*load_at(context, u), chip.balance), crowd)
        out["chips"].append(row)
    out["not_counted"] = {x.name: dict(x.unknown) for x in pair if x.unknown}
    for x in pair:
        if x.loops:
            x.notes.append(f"{x.name} loops over its tokens: " + " and ".join(f"{n:.0f} calls for each in the {STEPS[step]}" for step, n in x.loops.items())
                           + f". Counted at 8 to 64 tokens and carried on to {tokens:,}. A kernel that works in chunks does other sums")
    out["notes"] = [n for x in pair for n in dict.fromkeys(x.notes)] + [f"{x.name} has no state(batch, context) and step(x, state), so generating is not counted" for x in pair if not x.generates]
    if time:
        from vlsr.layer_time import seconds
        out["times"] = {"chip": "NVIDIA A100 SXM 80 GB", "says": ROUGH, "steps": {step: {k: seconds(x, step, users if step == "decode" else 1, n) for k, x in zip("ab", pair)} for step, n in points.items()}}
    return out


def _n(v: float, unit: str = "") -> str:
    for size, letter in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= size:
            return f"{v / size:.3g} {letter}{unit}"
    return f"{v:.3g} {unit}".strip()


def _r(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:,.0f}" if v >= 10 else f"{v:.1f}"


def text(found: Mapping[str, Any]) -> str:
    a, b, users, context, tokens, steps = (found[k] for k in ("layer", "against", "users", "context", "tokens", "steps"))
    name = {"a": a, "b": b, None: "either"}
    lines = [f"{a} against {b}: one layer, {found['width']:,} wide, BF16. Counted, not timed.", "", f"  {'':50s}{a[:16]:>17s}{b[:16]:>17s}"]
    row = lambda what, x, y: lines.append(f"  {what:50s}{x:>17s}{y:>17s}")
    both = lambda s, f: [f(s[k]) for k in "ab"]
    get = lambda *keys: lambda r: _n(sum(r.get(k, 0) for k in keys), "B")
    any_step = next(iter(steps.values()))
    row("weights", *both(any_step, get("weights kept")))
    for step, s in steps.items():
        if step == "decode":
            lines.append(f"  One new token for one of {users} users, {context:,} tokens of context")
            row("  operations", *both(s, lambda r: _n(r["operations"] + r["shared operations"] / users, "FLOP")))
            row("  state it keeps", *both(s, get("state kept")))
            row("  state read, and written", *both(s, lambda r: f"{_n(r.get('state read', 0), 'B')}, {_n(r.get('state written', 0), 'B')}"))
        elif step == "train_fwd":
            lines.append(f"  Forward pass over {tokens:,} tokens")
            row("  operations", *both(s, lambda r: _n(r["operations"], "FLOP")))
            if "decode" in steps:
                row("  state it leaves", *both(s, get("state written")))
        else:
            lines.append(f"  Backward pass over {tokens:,} tokens")
            row("  operations", *both(s, lambda r: _n(r["operations"], "FLOP")))
            row("  gradients of weights written", *both(s, get("gradients written")))
        row("  operations a byte" + (", weights shared by the users" if step == "decode" and users > 1 else ""), *both(s, lambda r: _r(r["operations a byte"])))
    lines.append("")
    partly = found["not_counted"]
    if partly:
        lines += [f"  NOT COUNTED: {'; '.join(f'{c} in {who} ({at})' for who, calls in partly.items() for c, at in calls.items())}.",
                  f"    Those operations are missing from every number here, so {' and '.join(partly)} may lose where it is said to win.",
                  f"    If you know them, for each output element: --op {next(iter(next(iter(partly.values()))))}=N", ""]
    if "decode" in steps:
        s, per = steps["decode"], found["per_token_of_context"]
        if per["same_at"]:
            lines += [f"  With a long context {name[per['wins_above']]} wins on a chip with more than {per['same_at']:.1f} operations a byte. Each token of context adds:",
                      "    " + "; ".join(f"{name[k]} {_n(per[k]['operations'], 'FLOP')} on {_n(per[k]['bytes'], 'B')}" for k in "ab"), ""]
        elif s["same_at"]:
            lines += [f"  Here {name[s['wins_above']]} wins on a chip with more than {s['same_at']:.1f} operations a byte.", ""]
        elif s["wins_above"]:
            lines += [f"  At this point {name[s['wins_above']]} does no more operations and moves no more bytes, so by this count it costs less on any chip" + (", if what is not counted is small." if partly else "."), ""]

        def path(turns):
            return ", ".join(name[w] if i == 0 else f"{name[w]} from {n:,}" for i, (n, w) in enumerate(turns)) if len(turns) > 1 else f"{name[turns[0][1]]} throughout"
        cells = [(c["chip"], _r(c["operations_a_byte"]), name[c["decode"]], path(c["context"]), path(c["users"])) for c in found["chips"]]
        head = ("one new token", "FLOP/B", "favours", f"by context, {users} users", f"by users, {context:,} tokens")
        size = [max(len(r[i]) for r in (head, *cells)) for i in range(5)]
        for r in (head, *cells):
            lines.append("  " + f"{r[0]:{size[0]}s}  {r[1]:>{size[1]}s}  " + "  ".join(f"{r[i]:{size[i]}s}" for i in (2, 3, 4)).rstrip())
        lines.append(f"  FLOP/B: peak rate of BF16 products over the rate of the memory. Looked at from {SHORTEST:,} to {LONGEST:,} tokens and from 1 to {MOST:,} users.")
    for step in ("train_fwd", "train_bwd"):
        wins = {c[step] for c in found["chips"]}
        what = f"  {STEPS[step].capitalize()}: "
        low = min(steps[step][k]["operations a byte"] or 0 for k in "ab")
        if len(wins) == 1:
            why = " It does fewer operations, and by this count neither waits for bytes; the values passed between calls are left out." if low > max(c["operations_a_byte"] for c in found["chips"]) else ""
            lines.append(f"{what}{name[wins.pop()]} on every chip.{why}")
        else:
            lines.append(what + "; ".join(f"{name[w]} on {', '.join(c['chip'] for c in found['chips'] if c[step] == w)}" for w in sorted(wins, key=str)))
    slow = [(name[k], 1 - r["in products"] / r["operations"]) for k, r in ((k, steps[max(steps, key=lambda s: s == "decode")][k]) for k in "ab") if r["operations"] and r.get("in products", 0) < 0.9 * r["operations"]]
    lines += [f"  {who}: {share:.0%} of the operations are not matrix products. A chip does those more slowly than its peak, so {who} is worse than this table says." for who, share in slow]
    wrap = lambda words: textwrap.wrap(words, 108, initial_indent="  ", subsequent_indent="    ")
    for n in found["notes"]:
        lines += wrap(f"Note: {n}")
    if "times" in found:
        t = found["times"]
        lines += ["", f"  Times on one {t['chip']}, eager PyTorch"]
        for step, s in t["steps"].items():
            row(f"  {STEPS[step]}" + (f", {users} users together" if step == "decode" else ""), *(f"{s[k] * 1e6:,.0f} us" for k in "ab"))
        lines += wrap(t["says"])
    return "\n".join([*lines, "", *wrap(found["says"])])

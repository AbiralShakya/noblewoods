"""``vlsr layer``: a layer written in PyTorch, on an A100, against another one: which is faster, and where that turns.

    vlsr layer my_layer.py:MyMixer                              against grouped-query attention
    vlsr layer my_layer.py:MyMixer --against other.py:Other --context 32768 --batch 16
    vlsr layer mla --against gqa                                the two that ship, in examples/layers

A layer is a ``torch.nn.Module`` whose ``forward(x)`` takes [batch, tokens, width]. For decoding it also has ``state(batch, context)``, what is kept for each user,
and ``step(x, state)``, one new token. ``answer`` is the same in Python."""
from __future__ import annotations

import inspect
import runpy
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from vlsr.layer_trace import LayerError, build, trace

CHIP, EAGER_CHIP = "examples/systems/calibrated/a100_train_kernels.yaml", "examples/systems/calibrated/a100_train_eager.yaml"
SHIPPED = {"gqa": ("examples/layers/attention.py", "GQA"), "mla": ("examples/layers/attention.py", "MLA")}
WIDTH = ("width", "d_model", "dim", "hidden_size", "embed_dim", "d")
STEPS = {"decode": "One new token", "train_fwd": "Forward pass", "train_bwd": "Backward pass"}
LONGEST, MOST = 131072, 1024            # how far a turning point in context and in batch is looked for
WRITTEN = "Each layer is priced as if somebody had written its kernels well: what lies between two products with weights is one kernel. --eager prices PyTorch as you wrote it."
AS_IS = "PyTorch as written: every call is a kernel, launched one at a time from Python."
LIMITS = ("Not counted: the rest of the model, whether the model fits. Rough: predicted blind for two layers on an A100, a loop over tokens came within 1.33 times and a plain attention",
          "was 1.6 to 2 times too fast. Operations and bytes were checked by hand. (docs/LAYER.md)")


def load(spec: str, width: int, given: Mapping[str, Any]) -> Tuple[str, Callable[[], Any]]:
    """``file.py:Class`` (or a function that makes the layer) as (name, make)."""
    from vlsr._resources import resource_path
    if spec in SHIPPED:
        path, name = SHIPPED[spec]
        path = resource_path(*path.split("/"))
    else:
        path, _, name = spec.rpartition(":")
        if not path or not name:
            raise LayerError(f"{spec!r}: give FILE.py:CLASS, or one of {', '.join(SHIPPED)}")
        path = Path(path).expanduser()
    if not path.is_file():
        raise LayerError(f"{path}: no such file")
    try:
        found = runpy.run_path(str(path), run_name="vlsr_layer").get(name)
    except Exception as error:
        raise LayerError(f"{path} does not run: {type(error).__name__}: {error}") from error
    if not callable(found):
        raise LayerError(f"{path} has no class or function {name}")
    takes = inspect.signature(found).parameters
    args = dict(given)
    if any(p.kind is p.VAR_KEYWORD for p in takes.values()):
        unknown = []
    else:
        unknown = sorted(set(args) - set(takes))
    if unknown:
        raise LayerError(f"{name} takes no {', '.join(unknown)}; it takes {', '.join(takes)}")
    for w in WIDTH:
        if w in takes and w not in args:
            args[w] = width
            break
    return name, lambda: found(**args)


class Layer:
    """A layer with what its steps cost, each traced and priced once."""

    def __init__(self, name: str, make: Callable[[], Any], width: int, eager: bool = False):
        self.name, self.width, self.eager, self.seen = name, width, eager, {}
        try:
            self.built = build(make)
        except LayerError:
            raise
        except Exception as error:
            raise LayerError(f"{name} could not be built: {type(error).__name__}: {error}") from error
        self.decodes = all(callable(getattr(self.built[1], f, None)) for f in ("step", "state"))

    def trace(self, step: str, batch: int, length: int):
        try:
            if step == "decode":
                return trace(self.built, self.width, batch, 1, context=length)
            return trace(self.built, self.width, batch, length, gradient=step == "train_bwd")
        except LayerError:
            raise
        except Exception as error:
            raise LayerError(f"{self.name}, {STEPS[step].lower()} of {batch} x {length}: {type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}") from error

    def at(self, step: str, batch: int, length: int, time: bool = True) -> Dict[str, Any]:
        from vlsr.layer_price import counts, operations
        key = step, batch, length
        if key not in self.seen:
            t = self.trace(*key)
            self.seen[key] = {**counts(t, "backward" if step == "train_bwd" else "forward", self.eager), "unknown": dict(t.unknown), "trace": t}
        row = self.seen[key]
        if time and "time_s" not in row:
            row.update(_time(operations(row["trace"], "backward" if step == "train_bwd" else "forward", step, self.eager), step, batch, self.eager))
        return row


def _hardware(eager: bool = False):
    from dataclasses import replace
    from vlsr._resources import resource_path
    from vlsr.spec import load_hardware
    kept = _hardware.__dict__.setdefault("kept", {})
    if eager not in kept:
        hw = load_hardware(str(resource_path(*(EAGER_CHIP if eager else CHIP).split("/"))))
        # One kernel for all that lies between two products, whose loads and arithmetic overlap as the file says they do in its attention kernel (assumed).
        kept[eager] = replace(hw, fusion=replace(hw.fusion, patterns=(*hw.fusion.patterns, "open_core"), overlap={**hw.fusion.overlap, "open_core": hw.fusion.overlap.get("attention", True)}))
    return kept[eager]


def balance() -> float:
    """Operations the A100's matrix units can do for each byte its memory can deliver."""
    hw = _hardware()
    unit = next(u for u in hw.compute if "matmul" in u.executes and "bf16" in u.macs_per_pe_per_cycle)
    return 2 * unit.peak_macs_per_s("bf16") / max(hw.memory, key=lambda m: m.capacity_bytes).bandwidth_bytes_per_s


def _time(ops: List[Any], step: str, batch: int, eager: bool = False, hw: Any = None) -> Dict[str, Any]:
    """Eager kernels carry the launch time the A100 file states for a PyTorch call from the host, one after the other. Written kernels carry none."""
    from vlsr.evaluate import evaluate, without_assertion_replays
    from vlsr.ir import Workload
    with without_assertion_replays():
        report = evaluate(hw or _hardware(eager), Workload("layer", step, batch, 1, 1, ops, meta={"eager_kernels": {o.name: "layer" for o in ops if o.kind == "vector"}} if eager else {}),
                          mapper="analytic", exclude_terms=("thermal",) if eager else ("thermal", "launch"))
    slowest = max(report.ops, key=lambda o: o.time_s)
    waits = {"memory:hbm": "HBM", "memory:": "caches", "compute:sm_tensor": "matrix", "gemm_tiles": "matrix", "compute:": "vector"}
    bound = next((v for k, v in waits.items() if str(slowest.bound_by).startswith(k)), "HBM" if slowest.bound_by == "memory_completion" else str(slowest.bound_by))
    return {"time_s": report.step_time_s, "bound": bound}


def crossover(a: Mapping[str, float], b: Mapping[str, float]) -> Tuple[Optional[float], Optional[str]]:
    """Two limits only, operations over a peak rate and bytes over a memory rate. The machine balance, in operations a byte, at which ``a`` and ``b`` take the
    same time, and which is faster above it. (None, "a" or "b") when one is never slower."""
    (fa, ba), (fb, bb) = ((x["operations"], x["bytes"]) for x in (a, b))
    if (fa <= fb and ba <= bb) or (fb <= fa and bb <= ba):
        return None, "a" if (fa, ba) <= (fb, bb) and ba <= bb else "b"
    return (fa / bb, "a") if fa > fb else (fb / ba, "b")          # the one with more operations and fewer bytes wins above


def growth(layer: Layer, batch: int, length: int) -> Dict[str, float]:
    """Operations and bytes a user adds for one more token of context, while decoding."""
    small, large = (layer.at("decode", batch, n, time=False) for n in (length, 2 * length))
    return {k: (large[k] - small[k]) / (batch * length) for k in ("operations", "bytes")}


def turning(a: Layer, b: Layer, step: str, along: str, batch: int, length: int) -> Dict[str, Any]:
    """Where the faster of the two changes, looked for in powers of two and then halved down to 2%. The search ends where the state of one layer no longer fits."""
    from vlsr.roofline import out_of_memory

    def gap(n: int) -> float:
        point = (step, batch, n) if along == "context" else (step, n, length)
        return a.at(*point)["time_s"] / b.at(*point)["time_s"]
    grid, seen = [2 ** i for i in range(8, LONGEST.bit_length())] if along == "context" else [2 ** i for i in range(0, MOST.bit_length())], []
    for n in grid:
        try:
            seen.append((n, gap(n)))
        except ValueError as refused:
            if not seen or not out_of_memory(refused):
                raise
            break
    turns = []
    for (lo, x), (hi, y) in zip(seen, seen[1:]):
        if (x < 1) != (y < 1):
            first = "a" if x < 1 else "b"
            while hi - lo > max(1, 0.02 * lo):
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if (gap(mid) < 1) == (x < 1) else (lo, mid)
            turns.append({"at": hi, "before": first, "after": "b" if first == "a" else "a"})
    return {"along": along, "turns": turns, "always": None if turns else ("a" if seen[0][1] < 1 else "b"), "from": seen[0][0], "to": seen[-1][0]}


def answer(layer: str, against: str = "gqa", *, width: int = 2048, given: Optional[Mapping[str, Any]] = None, batch: int = 16, context: int = 32768, tokens: int = 4096, eager: bool = False) -> Dict[str, Any]:
    pair = [Layer(*load(layer, width, given or {}), width, eager), Layer(*load(against, width, {}), width, eager)]
    if pair[0].name == pair[1].name:
        pair[0].name, pair[1].name = "yours", pair[1].name
    a, b = pair
    points = {"decode": (batch, context), "train_fwd": (1, tokens), "train_bwd": (1, tokens)}
    decodes = a.decodes and b.decodes
    out: Dict[str, Any] = {"layer": a.name, "against": b.name, "chip": "A100 SXM4 80 GB", "balance": balance(), "width": width, "batch": batch, "context": context, "tokens": tokens, "steps": {},
                           "no_step": [x.name for x in pair if not x.decodes], "eager": eager, "limits": [AS_IS if eager else WRITTEN, *LIMITS]}
    for step, point in points.items():
        if step == "decode" and not decodes:
            continue
        rows = [{k: v for k, v in x.at(step, *point).items() if k != "trace"} for x in pair]
        level, above = crossover(*rows)
        out["steps"][step] = {"a": rows[0], "b": rows[1], "balance_at_equal_time": level, "faster_above": above, "speed": rows[1]["time_s"] / rows[0]["time_s"]}
    out["unknown"] = {x.name: {k: v for step in out["steps"] for k, v in x.at(step, *points[step])["unknown"].items()} for x in pair}
    if decodes:
        each = growth(a, batch, context), growth(b, batch, context)
        level, above = crossover(*each) if any(x["bytes"] or x["operations"] for x in each) else (None, None)
        out["per_token_of_context"] = {"a": each[0], "b": each[1], "balance_at_equal_time": level, "faster_above": above}
        out["turns"] = [turning(a, b, "decode", "context", batch, context), turning(a, b, "decode", "batch", batch, context)]
    return out


def _n(v: float, unit: str = "") -> str:
    for size, letter in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= size:
            return f"{v / size:.3g} {letter}{unit}"
    return f"{v:.3g} {unit}".strip()


def text(found: Mapping[str, Any]) -> str:
    a, b, batch = found["layer"], found["against"], found["batch"]
    name = {"a": a, "b": b}
    lines = [f"{a} against {b}: one layer, {found['width']:,} wide, BF16, on an {found['chip']}", "", f"  {'':42s}{a[:14]:>15s}{b[:14]:>15s}"]
    row = lambda what, x, y: lines.append(f"  {what:42s}{x:>15s}{y:>15s}")
    for step, s in found["steps"].items():
        x, y, users = s["a"], s["b"], batch if step == "decode" else 1
        if step == "decode":
            lines.append(f"  {STEPS[step]}, {batch} users, {found['context']:,} tokens of context")
        else:
            lines.append(f"  {STEPS[step]}, {found['tokens']:,} tokens")
        row("  operations" + (" a user" if users > 1 else ""), *(_n(r["operations"] / users, "FLOP") for r in (x, y)))
        row("  bytes of weights" + (", read once for all" if users > 1 else ""), *(_n(r.get("weights read", 0) + r.get("weights written", 0), "B") for r in (x, y)))
        if step == "decode":
            row("  bytes of state a user: read", *(_n(r.get("state read", 0) / users, "B") for r in (x, y)))
            row("                          written", *(_n(r.get("state written", 0) / users, "B") for r in (x, y)))
        else:
            row("  bytes of values between kernels", *(_n(r.get("values read", 0) + r.get("values written", 0), "B") for r in (x, y)))
        row("  time", *(f"{r['time_s'] * 1e6:,.0f} us" for r in (x, y)))
        row("  its slowest kernel waits for", *(r["bound"] for r in (x, y)))
        speed = s["speed"]
        lines.append(f"    {a if speed >= 1 else b} is {max(speed, 1 / speed):.2f} times as fast" + (", with operations missing from the count (below)" if x["unknown"] or y["unknown"] else ""))
    lines += ["", "  Where it turns"]
    per = found.get("per_token_of_context")
    if per and per["balance_at_equal_time"]:
        up = name[per["faster_above"]]
        lines += [f"    Chip: with a long context {up} wins above {per['balance_at_equal_time']:.0f} FLOP a byte. This A100 has {found['balance']:.0f}.",
                  f"      each token of context: {a} {_n(per['a']['operations'], 'FLOP')} and {_n(per['a']['bytes'], 'B')}; {b} {_n(per['b']['operations'], 'FLOP')} and {_n(per['b']['bytes'], 'B')}"]
    elif per and per["faster_above"]:
        lines.append(f"    Chip: with a long context {name[per['faster_above']]} does no more operations and moves no more bytes, so it wins on any chip.")
    for t in found.get("turns", ()):
        what = f"Context, {batch} users" if t["along"] == "context" else f"Users, {found['context']:,} tokens"
        if t["turns"]:
            lines.append(f"    {what}: " + "; ".join(f"{name[u['before']]} below {u['at']:,}, {name[u['after']]} from there" for u in t["turns"]))
        else:
            lines.append(f"    {what}: {name[t['always']]} everywhere from {t['from']:,} to {t['to']:,}")
    if found["no_step"]:
        lines.append(f"    No decoding: {' and '.join(found['no_step'])} has no state(batch, context) and step(x, state)")
    for who, calls in found["unknown"].items():
        if calls:
            lines.append(f"  NOT COUNTED in {who}: {', '.join(f'{k} ({n} calls)' for k, n in calls.items())}. Its bytes are in, its operations are not: the time is a lower bound.")
    return "\n".join([*lines, "", *(f"  {line}" for line in found["limits"])])

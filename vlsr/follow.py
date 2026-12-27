"""``vlsr follow``: one change, followed from the circuit to the clock, the operations, one chip and many chips.

Two kinds of change. A circuit (``mac:bf16 --period x0.8``) goes into the chip and the chip is simulated again. A gain somebody assumes (``attention --faster 20%``)
shortens the operations of that name in a step already simulated: it says what the gain would be worth and nothing about how to get it.

One chip is simulated, which takes seconds to minutes, and kept on disk with the hash of every file it rests on. Splitting it over chips takes microseconds
(``vlsr.rack``), so another chip count, split or assumed gain is answered at once.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PHASES = {"generating": "decode", "prompt": "prefill", "forward": "train_fwd", "backward": "train_bwd", "training": "train"}
SAID = {"generating": "one new token for each user", "prompt": "reading the prompts", "forward": "a forward pass", "backward": "a backward pass", "training": "a training step: forward, backward and optimizer"}
SPLITS = {"tp": "by tensor", "dp": "by data", "pp": "by layers", "ep": "by experts"}
# The first that matches. What is left is "other". Names are the engine's, one per kind of operation (``vlsr.ir``).
PARTS = (("embedding", r"embed|lm_head|unembed|logits|sampl|vocab|loss|cross_entropy"),
         ("optimizer", r"optim|adam|muon|sgd|lion|newton"),
         ("norms and sums", r"norm|residual|grad_acc"),
         ("experts", r"expert|router|moe|gate_probs"),
         ("feed-forward", r"mlp|ffn|feed_forward|gate_up|(?:^|\.)down(?:$|\.)|swiglu"),
         ("recurrence", r"state|kv_mem|readout|in_proj|out_proj|gdn|delta|conv|recurrent|ssm|mamba"),
         ("attention", r"attn|attention|q_proj|k_proj|v_proj|o_proj|qkv|kv|softmax|score|rope|rotary|latent|indexer"))
NETWORK = "network"


class FollowError(ValueError):
    pass


def part_of(name: str) -> str:
    return next((part for part, pattern in PARTS if re.search(pattern, name, re.I)), "other")


# ---------------------------------------------------------------- one chip, simulated once

def _folder() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vlsr" / "follow"


def _identity(chip: Any) -> str:
    return chip if isinstance(chip, str) and not Path(chip).is_file() else hashlib.sha256((Path(chip).read_text() if isinstance(chip, str) else json.dumps(chip, sort_keys=True, default=str)).encode()).hexdigest()


def one_chip(model: str, chip: Any, phase: str, batch: int, context: int) -> Dict[str, Any]:
    """``{"one": what rack() splits, "operations": [...], "limit": ...}`` of one step on one chip. ``chip``: a preset's name, a file or a chip file's contents."""
    from vlsr.rack import cache_disabled
    from vlsr.stack import answers as kept
    key = hashlib.sha256(json.dumps([Path(model).read_text(), _identity(chip), phase, batch, context, kept._mapper(), sys.version_info[:2]]).encode()).hexdigest()[:32]
    path = _folder() / f"{key}.json"
    usable = not cache_disabled() and not kept.other_settings()
    if usable and path.is_file():
        try:
            stored = json.loads(path.read_text())
            if kept.unchanged(stored["files"]):
                return stored["found"]
        except (OSError, ValueError, KeyError):
            pass
    seen = kept.watch()
    found = _simulate(model, chip, phase, batch, context)
    if usable:
        from vlsr.rack import write_atomic
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(path, json.dumps({"files": {k: v for k, v in kept.files(seen).items() if k not in ("vlsr/cli.py", "vlsr/follow.py")}, "found": found}))
    return found


def _simulate(model: str, chip: Any, phase: str, batch: int, context: int) -> Dict[str, Any]:
    from vlsr import rack, roofline, step_memo
    from vlsr.ideas.circuits import _without_ranges
    from vlsr.stack.point import _operations
    step_memo.clear()                       # a remembered step has the report but not its operations
    seen, inner, reports, of = [], roofline._evaluate_one, [], rack.baseline_of

    def watch(*a, **k):
        out = inner(*a, **k)
        seen.append(out[1])
        return out

    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr), _without_ranges():
        target = chip
        if isinstance(chip, Mapping):
            import yaml
            target = str(Path(tmp) / "chip.yaml")
            Path(target).write_text(yaml.safe_dump({k: v for k, v in chip.items() if k != "_source"}, sort_keys=False))
        roofline._evaluate_one, rack.baseline_of = watch, lambda report: (reports.append(report), of(report))[1]
        try:
            one = rack._training_baseline(model, target, dict(phase=phase, batch=batch, context=context, build=None, options=None, precision=None))
        finally:
            roofline._evaluate_one, rack.baseline_of = inner, of
    if not one["feasible"]:
        raise FollowError(one["infeasible"])
    rows = _operations(seen[-1])["by_name"] if seen else []
    from vlsr.same_traffic import idle_w
    return json.loads(json.dumps({"one": one, "idle_w": idle_w(reports[-1]["background"].get("by_component_w")) if reports else None, "operations": [{k: r[k] for k in ("name", "count", "time_s", "energy_j", "bound_by")} for r in rows]}, default=str))


def _job(arguments):
    try:
        return one_chip(*arguments), None
    except ValueError as error:
        return None, str(error)


def _simulate_all(jobs: Sequence[tuple], workers: Optional[int] = None) -> List[Dict[str, Any]]:
    """Each in a process of its own: they take seconds to minutes and share nothing. One worker: here, one after another."""
    import multiprocessing
    if len(jobs) == 1 or workers == 1 or "fork" not in multiprocessing.get_all_start_methods():
        out = [_job(j) for j in jobs]
    else:
        with multiprocessing.get_context("fork").Pool(len(jobs)) as pool:
            out = pool.map(_job, jobs, chunksize=1)
    for found, why in out:
        if why:
            raise FollowError(why)
    return [found for found, _ in out]


# ---------------------------------------------------------------- the change

def gain(text: str) -> float:
    """``20%`` and ``1.2x`` are 1.2 times as fast."""
    word = str(text).strip().lower().replace("×", "x")
    if re.fullmatch(r"\+?[0-9.]+", word):       # 20 is as likely to mean 20% as 20 times
        raise FollowError(f"--faster {text}: {word.lstrip('+')}% or {word.lstrip('+')}x? Give a share (20%) or a factor (1.5x)")
    if m := re.fullmatch(r"\+?([0-9.]+)\s*%", word):
        times = 1 + float(m[1]) / 100
    elif m := re.fullmatch(r"x?\s*([0-9.]+)\s*x?", word):
        times = float(m[1])
    else:
        raise FollowError(f"--faster {text}: give a share (20%) or a factor (1.5x)")
    if not 1 < times <= 1e6:
        raise FollowError(f"--faster {text}: must be faster than now (20%, or 1.5x)")
    return times


def _shares(found: Mapping[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in found["operations"]:
        part = part_of(row["name"])
        out[part] = out.get(part, 0.0) + row["time_s"]
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _with_gain(found: Mapping[str, Any], what: str, times: float) -> Tuple[Dict[str, Any], float, List[str]]:
    """The step with the operations of one part ``times`` as fast: they do the same work, so only the time and what the chip draws meanwhile are saved."""
    names = [r["name"] for r in found["operations"] if part_of(r["name"]) == what or r["name"] == what]
    if not names:
        raise FollowError(f"no operation called {what!r} in this step. Parts: {', '.join(_shares(found))}, {NETWORK}. Operations: {', '.join(r['name'] for r in found['operations'][:12])}")
    busy = sum(r["time_s"] for r in found["operations"] if r["name"] in names)
    whole = sum(r["time_s"] for r in found["operations"])
    saved = min(busy, found["one"]["step_s"] * busy / whole) * (1 - 1 / times)
    new = copy.deepcopy(found)
    new["one"]["step_s"] -= saved
    if new["one"].get("energy_j_per_step") is not None and new["one"].get("static_w"):
        new["one"]["energy_j_per_step"] -= new["one"]["static_w"] * saved
    for row in new["operations"]:
        if row["name"] in names:
            row["time_s"] /= times
    return new, busy / whole, names


# ---------------------------------------------------------------- many chips

def _rows(model: str, chip: Any, found: Mapping[str, Any], chips: Sequence[int], splits: Sequence[str], topology: str, network: float = 1.0) -> Dict[Tuple[str, int], Dict[str, Any]]:
    from vlsr import accuracy, rack
    shape = rack.model_shape(model, found["one"].get("activation_format"))
    out = {}
    with accuracy.network(chip):
        for split in splits:
            for row in rack._sweep_rows(shape, found["one"], list(chips), topology, split, "ring", 1.0):
                if network != 1.0 and "skipped" not in row and row["comm_s"]:
                    row = _faster_network(row, found["one"], network)
                out[split, row["gpus"]] = row
    return out


def _faster_network(row: Dict[str, Any], one: Mapping[str, Any], times: float) -> Dict[str, Any]:
    """The same rack with every collective ``times`` as fast. Switches and links keep their power, so they are paid for less long; the chips wait less."""
    saved = row["comm_s"] * (1 - 1 / times)
    new = {**row, "comm_s": row["comm_s"] - saved, "step_s": row["step_s"] - saved}
    new["tokens_per_s"] = row["rack_tokens_per_step"] / new["step_s"]
    new["scaling_efficiency"] = row["scaling_efficiency"] * row["step_s"] / new["step_s"]
    if row["energy_j_per_step"]:
        moved = sum(v for k, v in row["energy_j_per_step"].items() if k.endswith("link_j") or k == "chips_compute_j")
        waiting = row["energy_j_per_step"]["chips_waiting_j"] - row["gpus"] * (one.get("static_w") or 0.0) * saved
        always = sum(v for k, v in row["energy_j_per_step"].items() if not k.endswith("link_j") and not k.startswith("chips_"))
        total = moved + waiting + always * new["step_s"] / row["step_s"]
        new["j_per_token"], new["rack_power_w"] = total / row["rack_tokens_per_step"], total / new["step_s"]
    return new


def answer(what: Optional[str] = None, given: Optional[Mapping[str, str]] = None, *, faster: Optional[str] = None, model: str = "qwen3_8b", chip: Any = "nw45_vlsr_realistic", phase: str = "forward",
           batch: Optional[int] = None, context: int = 4096, chips: Sequence[int] = (1, 8, 32, 576), splits: Sequence[str] = ("tp", "dp"), topology: str = "nvl72", source: Optional[str] = None,
           workers: Optional[int] = None) -> Dict[str, Any]:
    from vlsr import bundled, circuit_answer, cli_input
    from vlsr.rack import _topology
    if phase not in PHASES:
        raise FollowError(f"--phase is one of {', '.join(PHASES)}")
    if bad := [s for s in splits if s not in SPLITS]:
        raise FollowError(f"--split {bad[0]}: one of {', '.join(SPLITS)}")
    chips = sorted({1, *chips})
    batch = batch or (16 if phase == "generating" else 1)
    path = cli_input.check_model(bundled.model(str(model)))
    path = str(Path(path) / "config.json") if Path(path).is_dir() else path
    where = bundled.chip(chip) if isinstance(chip, str) else chip
    try:
        _topology(topology)
    except Exception as error:
        from vlsr.rack import TOPOLOGIES
        raise FollowError(f"--topology {topology}: one of {', '.join(TOPOLOGIES)}, or a torus such as torus2d:8x8") from error
    point = (PHASES[phase], batch, context)
    circuit = what in circuit_answer.BLOCKS
    base: Dict[str, Any] = {"model": str(model), "chip": Path(chip).stem if isinstance(chip, str) else "your chip", "phase": phase, "batch": batch, "context": context, "topology": topology, "chips": list(chips), "splits": list(splits)}
    if what is None:
        found = _simulate_all([(path, where, *point)], workers)[0]
        return {**base, "kind": "limits", **_limits(path, where, found, chips, splits, topology), "trust": _trust(chip, phase, _rows(path, where, found, chips, splits, topology))}
    if circuit:
        if faster:
            raise FollowError(f"{what} is a circuit: say what is different about it, such as --period x0.8 or --energy -30%")
        from vlsr.ideas.circuits import _resolved, _spec, clock, installed
        _, put_in = _resolved(model, chip)
        spec, have = _spec(put_in), installed(put_in)
        if what not in have:
            raise FollowError(f"{chip} has no {what}; it has {', '.join(have) or 'no blocks of ours: circuits go into our own designs'}")
        spec, have, mine, edited = circuit_answer.put(spec, have, what, dict(given or {}), name="yours", source=source or "assumed")
        before, after = _simulate_all([(path, spec, *point), (path, edited, *point)], workers)
        old, new = clock(spec), clock(edited)
        change = {"kind": "circuit", "what": what, "is": circuit_answer.BLOCKS[what][0], "source": source or "assumed", "given": dict(given or {}),
                  "clock": {"before_ns": old.period_ns, "after_ns": new.period_ns, "before_by": old.set_by, "after_by": new.set_by}}
        rows = _rows(path, where, before, chips, splits, topology), _rows(path, where, after, chips, splits, topology)
    else:
        if given:
            raise FollowError(f"{', '.join('--' + g for g in given)} describe a circuit; {what} is not one of {', '.join(circuit_answer.BLOCKS)}. For a part of the model or the {NETWORK}, use --faster 20%")
        if not faster:
            raise FollowError(f"say how much faster: vlsr follow {what} --faster 20%")
        times = gain(faster)
        before = _simulate_all([(path, where, *point)], workers)[0]
        change = {"kind": "assumed", "what": what, "times": times, "source": source or "assumed"}
        if what == NETWORK:
            after = before
            rows = _rows(path, where, before, chips, splits, topology), _rows(path, where, before, chips, splits, topology, times)
        else:
            after, share, names = _with_gain(before, what, times)
            change.update(share=share, operations=names)
            rows = _rows(path, where, before, chips, splits, topology), _rows(path, where, after, chips, splits, topology)
    return {**base, "kind": "change", "change": change, "levels": _levels(*rows, chips, splits, before.get("idle_w"), after.get("idle_w")), "limits": [_limit(before), _limit(after)], "trust": _trust(chip, phase, rows[0])}


def _limit(found: Mapping[str, Any]) -> Dict[str, Any]:
    by: Dict[str, float] = {}
    for r in found["operations"]:
        by[r["bound_by"]] = by.get(r["bound_by"], 0.0) + r["time_s"]
    whole = sum(by.values()) or 1.0
    top = max(by, key=by.get) if by else None
    return {"resource": top, "share": by.get(top, 0.0) / whole if top else None}


def _same_traffic(a, b, idle_a: Optional[float], idle_b: Optional[float]) -> Optional[float]:
    """Energy of the whole rack for the same work at the same times: the faster one waits with its chips idle and its switches, network cards and lanes on."""
    from vlsr.same_traffic import ratio
    if idle_a is None or idle_b is None or not a["j_per_token"] or not b["j_per_token"]:
        return None
    network = sum(v for k, v in a["energy_j_per_step"].items() if not k.endswith("link_j") and not k.startswith("chips_")) / a["step_s"]
    tokens, n = a["rack_tokens_per_step"], a["gpus"]
    return ratio(a["j_per_token"] * tokens, a["step_s"], n * idle_a + network, b["j_per_token"] * tokens, b["step_s"], n * idle_b + network)


def _levels(before, after, chips, splits, idle_a=None, idle_b=None) -> List[Dict[str, Any]]:
    out = []
    for n in chips:
        for split in splits if n > 1 else splits[:1]:
            a, b = before[split, n], after[split, n]
            if "skipped" in a or "skipped" in b:
                out.append({"chips": n, "split": split, "skipped": a.get("skipped") or b.get("skipped")})
                continue
            out.append({"chips": n, "split": split, **{f"{k}_{side}": r[k] for side, r in (("before", a), ("after", b)) for k in ("step_s", "j_per_token", "tokens_per_s", "rack_power_w")},
                        "network_share": a["comm_s"] / a["step_s"], "waiting_share": a["bubble_s"] / a["step_s"], "faster": a["step_s"] / b["step_s"],
                        "energy": b["j_per_token"] / a["j_per_token"] if a["j_per_token"] and b["j_per_token"] else None,
                        "energy_same_traffic": _same_traffic(a, b, idle_a, idle_b),
                        "chips_energy_share": sum(a["energy_j_per_step"][k] for k in ("chips_compute_j", "chips_waiting_j")) / sum(a["energy_j_per_step"].values()) if a["energy_j_per_step"] else None})
    return out


def _limits(path, where, found, chips, splits, topology) -> Dict[str, Any]:
    """For each part of the step, how much faster the whole gets when that part takes no time, at every number of chips."""
    plain = _rows(path, where, found, chips, splits, topology)
    parts = []
    whole = sum(r["time_s"] for r in found["operations"])
    for part, seconds in _shares(found).items():
        free = _rows(path, where, _with_gain(found, part, 1e6)[0], chips, splits, topology)
        parts.append({"part": part, "share": seconds / whole, "most": {f"{s}:{n}": None if "skipped" in plain[s, n] else plain[s, n]["step_s"] / free[s, n]["step_s"] for s in splits for n in chips}})
    parts.append({"part": NETWORK, "share": None, "most": {f"{s}:{n}": None if "skipped" in plain[s, n] else plain[s, n]["step_s"] / (plain[s, n]["step_s"] - plain[s, n]["comm_s"]) for s in splits for n in chips}})
    return {"parts": parts, "steps": {f"{s}:{n}": {"step_s": r.get("step_s"), "j_per_token": r.get("j_per_token"), "skipped": r.get("skipped")} for (s, n), r in plain.items()}, "limit": _limit(found)}


def _trust(chip: Any, phase: str, rows: Mapping[Any, Mapping[str, Any]]) -> Dict[str, str]:
    record = json.loads((Path(__file__).resolve().parent / "track_record.json").read_text(encoding="utf-8"))["chips"]
    name = Path(chip).stem if isinstance(chip, str) else ""
    past = next((r.get("short") or r["found"] for r in record.get(name, []) if r["phase"] == PHASES[phase]), None)
    ours = name.startswith("nw") or not isinstance(chip, str)
    labels = sorted({v["label"] for r in rows.values() if "levels" in r for v in r["levels"].values()})
    return {"one chip": "modelled; this chip was never built, only its parts were compared" if ours else past or "never compared with a measurement in this phase",
            "many chips": "; ".join(labels) or "one chip only"}


# ---------------------------------------------------------------- the screen

def _time(s: float) -> str:
    return f"{s:,.2f} s" if s >= 1 else f"{s * 1e3:,.1f} ms" if s >= 1e-2 else f"{s * 1e3:,.3f} ms"


def _x(times: Optional[float]) -> str:
    return "" if times is None else "same" if abs(times - 1) < 5e-4 else f"{times:.3g}x" if times >= 9.995 else f"{times:.2f}x" if times > 1.01 or times < 0.99 else f"{times:.3f}x"


def _pc(ratio: Optional[float]) -> str:
    return "" if ratio is None else "same" if abs(ratio - 1) < 5e-4 else f"{100 * (ratio - 1):+.1f}%"


RESOURCE = {"memory:local": "the SRAM at the arrays", "memory:sram": "the shared SRAM", "compute:mxu": "the matrix arrays", "compute:vpu": "the vector lanes", "link:logic_controller_to_bank": "the bus across the die",
            "compute:sm_tensor": "the matrix units", "compute:tensor_core": "the matrix units", "compute:sm_fp32": "the vector units", "compute:sm_sfu": "the special-function units"}


def _resource(name: Optional[str]) -> str:
    if not name:
        return ""
    kind, _, rest = name.partition(":")
    return RESOURCE.get(name) or (f"{rest.upper()} reads and writes" if kind == "memory" else rest.replace("_", " ") or name)


def ran(found: Mapping[str, Any]) -> bool:
    """Whether any number of chips has an answer."""
    return any("skipped" not in r for r in found["levels"]) if "levels" in found else any(not r["skipped"] for r in found["steps"].values())


def refusals(found: Mapping[str, Any]) -> List[str]:
    return list(dict.fromkeys(r["skipped"] for r in (found["levels"] if "levels" in found else found["steps"].values()) if r.get("skipped")))


def _ways_on(found: Mapping[str, Any]) -> List[str]:
    from vlsr.cli_input import ways_on
    ways = list(dict.fromkeys(way for why in refusals(found) for way in ways_on(why)))
    if found["phase"] == "training" and any("--batch" in way for way in ways):
        ways.append("vlsr rack --phase train also takes --recompute layers and --zero, which need less.")
    return [f"  {way}" for way in ways]


def text(found: Mapping[str, Any], options: str = "") -> str:
    """The answer as a screen. ``options``: what was typed beside the change, for the command it suggests next."""
    head = f"{found['model']} on {found['chip']}, {SAID[found['phase']]}: batch {found['batch']}, {found['context']:,} tokens"
    if found["kind"] == "limits":
        return _limits_text(found, head, options)
    c, lines = found["change"], []
    if c["kind"] == "circuit":
        said = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in c["given"].items())
        lines += [f"{c['what']}, {said} ({c['source']})", head, "", f"  {'':<34}{'before':>12}{'after':>12}{'faster':>9}{'energy':>9}{'same traffic':>14}"]
        k = c["clock"]
        lines.append(f"  {'clock of the chip':<34}{k['before_ns']:>9.2f} ns{k['after_ns']:>9.2f} ns{_x(k['before_ns'] / k['after_ns']):>9}")
    else:
        share = f", {100 * c['share']:.0f}% of one chip's step" if "share" in c else ""
        lines += [f"{c['what']} {c['times']:.4g} times as fast ({c['source']}){share}", head, "", f"  {'':<34}{'before':>12}{'after':>12}{'faster':>9}{'energy':>9}{'same traffic':>14}"]
    for r in found["levels"]:
        title = "one chip" if r["chips"] == 1 else f"{r['chips']} chips, split {SPLITS[r['split']]}"
        if "skipped" in r:
            lines.append(f"  {title:<34}cannot: {r['skipped']}")
            continue
        why = "" if r["chips"] == 1 else f"   network {100 * r['network_share']:.0f}% of the step" + (f", chips {100 * r['chips_energy_share']:.0f}% of the energy" if r["chips_energy_share"] else "")
        lines.append(f"  {title:<34}{_time(r['step_s_before']):>12}{_time(r['step_s_after']):>12}{_x(r['faster']):>9}{_pc(r['energy']):>9}{_pc(r['energy_same_traffic']):>14}{why}")
    if why := _ways_on(found):
        lines += ["", *why]
    if not ran(found):
        return "\n".join(lines)
    if why := _why(found):
        lines += ["", *why]
    lines += _trust_text(found)
    lines.append("  Energy is a token's on chips that are never idle. Same traffic: both get the same work at the same times, and the faster one waits with leakage, memory standby and network on.")
    if c["kind"] == "assumed":
        lines.append("  The gain is assumed. This says what it would be worth, not how to get it. The work stays the same, so only standing power is saved.")
    return "\n".join(lines)


def _trust_text(found) -> List[str]:
    return ["", f"  One chip: {found['trust']['one chip']}.", f"  Many chips: {found['trust']['many chips']}. The step is split ideally; failures, slow machines and storage are not in it."]


def _why(found) -> List[str]:
    c, out = found["change"], []
    if c["kind"] == "circuit":
        k = c["clock"]
        if k["before_by"] != c["what"] and abs(k["before_ns"] / k["after_ns"] - 1) < 5e-4 and any("period" in g for g in c["given"]):
            out.append(f"  The clock does not move: {k['before_by']} sets it, not {c['what']}.")
        elif k["after_by"] != k["before_by"]:
            out.append(f"  The clock stops at {k['after_ns']:.2f} ns because {k['after_by']} sets it now.")
        a, b = found["limits"]
        out.append(f"  One chip waits most for {_resource(a['resource'])}" + (f", and now for {_resource(b['resource'])}." if b["resource"] != a["resource"] else ", before and after."))
    ran = [r for r in found["levels"] if "skipped" not in r and r["chips"] > 1]
    alone = next((r for r in found["levels"] if r["chips"] == 1 and "skipped" not in r), None)
    if ran and alone and c["what"] != NETWORK and alone["faster"] > 1.0005:
        worst = min(ran, key=lambda r: r["faster"])
        kept = (worst["faster"] - 1) / (alone["faster"] - 1)
        if kept < 0.95:
            out.append(f"  Of the {_x(alone['faster'])} on one chip, {_x(worst['faster'])} is left on {worst['chips']} chips split {SPLITS[worst['split']]}: the network takes {100 * worst['network_share']:.0f}% of that step and did not get faster.")
    return out


def _limits_text(found, head, options="") -> str:
    columns = [("tp", 1)] + [(s, n) for n in found["chips"] if n > 1 for s in found["splits"]]
    columns[0] = (found["splits"][0], 1)
    ok = [(s, n) for s, n in columns if not found["steps"][f"{s}:{n}"]["skipped"]]
    lines = [head, "How much faster the whole step gets if one part takes no time at all. Nothing done to that part can give more.", ""]
    lines.append(f"  {'':<18}{'share':>7}" + "".join(f"{'1 chip' if n == 1 else f'{n} {s}':>10}" for s, n in ok))
    for p in found["parts"]:
        if p["share"] is None and not ok:
            continue
        lines.append(f"  {p['part']:<18}{'' if p['share'] is None else '<1%' if p['share'] < 0.005 else format(p['share'], '.0%'):>7}" + "".join(f"{_x(p['most'][f'{s}:{n}']):>10}" for s, n in ok))
    if ok:
        lines.append(f"  {'the step':<18}{'':>7}" + "".join(f"{_time(found['steps'][f'{s}:{n}']['step_s']):>10}" for s, n in ok))
    for s, n in columns:
        if why := found["steps"][f"{s}:{n}"]["skipped"]:
            lines.append(f"  {'one chip' if n == 1 else f'{n} chips, split {SPLITS[s]}'}: cannot, {why}")
    lines += _ways_on(found)
    if not ok:
        return "\n".join(lines)
    from vlsr.cli_input import presets
    part = next((p["part"] for p in found["parts"] if p["part"] == "attention"), found["parts"][0]["part"])
    typed = f" {options}" if options else ""
    circuit = "" if found["chip"] in presets() else f", or a circuit: vlsr follow mac:bf16 --period x0.8 --energy -30%{typed}"
    lines += ["", f"  One chip waits most for {_resource(found['limit']['resource'])}, {100 * found['limit']['share']:.0f}% of its step. " + ", ".join(f"{s}: split {SPLITS[s]}" for s in found["splits"]) + ".",
              *_trust_text(found), "", f"  Next: vlsr follow {repr(part) if ' ' in part else part} --faster 20%{typed}{circuit}"]
    return "\n".join(lines)


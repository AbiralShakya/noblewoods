"""One step of a model as a file that another team can run: ``vlsr.run``'s operation table, with a page about it that people and other programs read. docs/WORKLOAD_FILE.md.

    from vlsr import workload_file as wf
    wf.write("qwen4_35b_a3b", "step.json", "nvidia_a100_sxm4_80gb", users=16)         # the model team
    step = wf.read("step.json")                                                      # anyone, with vlsr installed and no model at hand
    wf.Engine("nvidia_a100_sxm4_80gb").price(step)["step_s"]                         # the engine, to the digit what the model itself gives there
    wf.Estimate(my_chip_file).price(step)["step_s"]                                  # the estimate (vlsr/estimate.py), in milliseconds
    wf.compare(before, after, wf.Estimate(my_chip_file))                             # what changed, and what the machine makes of it

The operations are ``vlsr.ir``'s, field for field. ``about`` is worked out from them, and ``read`` refuses a file whose two halves disagree, so there is one representation and not two."""
from __future__ import annotations

import copy
import json
import math
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

from vlsr.ir import Workload

VERSION = "vlsr.workload-file/1"
NUMBERS = {
    "flops": "FLOP on one chip in one step, a multiply-add is 2; counted from the model's shapes", "reads, writes": "bytes on one chip in one step; counted from the shapes and formats", "bytes": "bytes that the tensor takes; counted",
    "vector_ops": "element operations; counted for the kernel that the builder writes", "times": "how many equal ones the step has", "extents": "elements; counted",
    "experts": "how many experts a step touches, and with how many tokens, is an expected value for even routing, rounded to whole experts", "sent": "bytes of each chip's own buffer; counted",
}
KEPT = {"weight": ("always", "nobody while the model is served"), "embedding_table": ("always", "nobody while the model is served"), "kv_cache": ("request", "the server, when the request ends or its place is taken; reading the request again rebuilds it"),
        "recurrent_state": ("request", "the server, when the request ends or its place is taken; reading the request again rebuilds it"), "activation": ("step", "the chip, after its last reader"),
        "gradient": ("training step", "the chip, after the optimizer has read it"), "optimizer_state": ("always", "nobody while the model is trained"), "master_weight": ("always", "nobody while the model is trained")}


def _plain(name: str) -> str:
    return re.sub(r"\bL\d+\.", "", name)


# ---------------------------------------------------------------- what the operations say

def _index(op) -> Dict[str, Any]:
    if op.kind == "matmul":
        return {"index": "Y[c,m,n] += A[c,m,k] B[c,k,n]" if op.count > 1 else "Y[m,n] += A[m,k] B[k,n]", "extents": {**({"c": op.count} if op.count > 1 else {}), "m": op.m, "n": op.n, "k": op.k}, "sums_over": "k"}
    if op.kind == "gather":
        return {"index": "rows picked by address", "extents": {"rows": op.gather_rows, "bytes_a_row": op.gather_row_bytes}}
    if op.kind == "collective":
        return {"index": op.collective, "extents": {"sent": op.collective_bytes}}
    return {"index": "elementwise over [m,n]", "extents": {"m": op.m, "n": op.n, **({"c": op.count} if op.count > 1 else {})}, "vector_ops": dict(op.vector_ops), **({"sums_over": "n"} if op.vector_ops.get("reduce") else {})}


def about(wl: Workload) -> Dict[str, Any]:
    """The page about a workload, worked out from its operations alone. Equal operations of several layers are one row."""
    rows: Dict[str, Dict[str, Any]] = {}
    groups: Dict[tuple, Dict[str, Any]] = {}
    waits: Dict[str, Dict[str, Any]] = {}
    tensors: Dict[tuple, Dict[str, Any]] = {}
    members: Dict[str, List[str]] = {}
    seen: Dict[str, List[Any]] = {}
    retained = wl.retained_activations()
    for i, op in enumerate(wl.ops):
        name = _plain(op.name)
        traffic = {way: {} for way in ("reads", "writes")}
        for a in (*op.accesses, *op.vector_extra_accesses):
            for way, size in (("reads", a.read_bytes), ("writes", a.write_bytes)):
                if size:
                    traffic[way][_plain(a.tensor.name)] = traffic[way].get(_plain(a.tensor.name), 0.0) + size
            seen.setdefault(a.tensor.name, [a.tensor, name, name])[2] = name
        row = {"name": name, "kind": op.kind, "format": op.compute_fmt, **_index(op), "flops": op.flops, **traffic}
        rows.setdefault(json.dumps(row, sort_keys=True), {**row, "times": 0})["times"] += 1
        if op.fusion_group:
            members.setdefault(op.fusion_group, [op.fusion_kind]).append(name)
        if op.kind == "collective":
            chips = int((wl.meta.get("collectives") or {}).get(op.name, {}).get("group_size", 1))
            before = [_plain(d) for d in op.deps] or ([_plain(wl.ops[i - 1].name)] if i else [])
            wait = {"name": name, "what": op.collective, "chips": chips, "sent": op.collective_bytes, "waits_for": f"{', '.join(before)} on all {chips} chips", "holds_up": _plain(wl.ops[i + 1].name) if i + 1 < len(wl.ops) else "the end of the step"}
            waits.setdefault(json.dumps(wait), {**wait, "times": 0})["times"] += 1
    for name, (t, first, last) in seen.items():
        kept, by = KEPT[t.cls]
        if name in retained:
            kept, by = "request", KEPT["kv_cache"][1]
        key = _plain(name), t.cls, t.fmt, t.bytes, first, last
        tensors.setdefault(key, {"name": key[0], "class": t.cls, "format": t.fmt, "bytes": t.bytes, "shared_by_requests": t.shared_across_batch, "kept": kept, "dropped_by": by, "first": first, "last": last, "times": 0})["times"] += 1
    for kind, *names in members.values():
        groups.setdefault((kind, *names), {"kind": kind, "members": names, "times": 0})["times"] += 1
    return {"version": VERSION, "numbers": NUMBERS, "scenario": {"model": wl.meta.get("model", wl.name), "phase": wl.phase, "users": wl.batch, "context": wl.seq_len, "tokens_a_step": wl.tokens_per_step, "chips": int(wl.meta.get("chips", 1)),
            "parallelism": wl.meta.get("parallelism", {}), "ops": len(wl.ops)}, "operations": list(rows.values()), "synchronize": list(waits.values()), "tensors": list(tensors.values()), "launch_groups": list(groups.values())}


# ---------------------------------------------------------------- write and read

class _Stop(BaseException):
    pass


def build(model: str, chip: Any, phase: str = "decode", users: int = 1, context: int = 4096, *, split: Optional[str] = None, chips: int = 1) -> Workload:
    """The engine's own workload of this point: what it builds for ``chip`` (whose formats and sampler it takes), before anything is priced. ``split``: one chip's share under tp or ep, with its collectives; ``users`` as in ``vlsr.estimate``."""
    from vlsr import accuracy, evaluate, roofline, split_step
    from vlsr.estimate import PHASES, _config
    from workloads.hf import load_config
    model, phase = (str(Path(model).resolve()) if Path(model).is_file() else _config(model)), PHASES.get(phase, phase)
    if (split is None) != (chips == 1) or split not in (None, "tp", "ep"):
        raise ValueError("split: tp or ep, and then more than one chip")
    edit = split_step.StepEdit(parallelism=split_step.layout(load_config(model), split, chips, 1, 1)) if split else None
    made: List[Workload] = []

    def stop(hw, wl, **_):
        made.append(wl)
        raise _Stop
    with accuracy.TURN:
        inner, evaluate._evaluate = evaluate._evaluate, stop
        try:
            point = dict(phase=phase, batch=users, context=context, build=None, options=None, precision=None)
            split_step.priced_report(model, chip, edit=edit, **{k: point[k] for k in ("phase", "batch", "context")}) if edit else roofline._simulate_one_chip(model, chip, enlarge=phase.startswith("train"), **point)
        except _Stop:
            pass
        finally:
            evaluate._evaluate = inner
    return edit.workload if edit else made[0]


def dump(wl: Workload) -> str:
    from vlsr.run import workload_to_dict
    table = workload_to_dict(wl)
    # The page is worked out from what a reader will have, so that reading it back can never differ by a tuple or an integer key.
    return json.dumps({**table, "about": about(_parsed(json.loads(json.dumps(table))))}, separators=(",", ":")) + "\n"


def write(model: str, path: Any, chip: Any, phase: str = "decode", users: int = 1, context: int = 4096, *, split: Optional[str] = None, chips: int = 1) -> Workload:
    wl = build(model, chip, phase, users, context, split=split, chips=chips)
    Path(path).write_text(dump(wl))
    return wl


def _parsed(table: Mapping[str, Any]) -> Workload:
    from vlsr.run import workload_from_dict
    return workload_from_dict(table)


def read(path: Any) -> Workload:
    """The workload of a file, after its page has been worked out again and found the same."""
    from vlsr.run import WORKLOAD_FORMAT
    table = json.loads(Path(path).read_text())
    if table.get("format") != WORKLOAD_FORMAT:
        raise ValueError(f"{path}: format {table.get('format')!r}; this release reads {WORKLOAD_FORMAT}")
    said = table.pop("about", None)
    wl = _parsed(table)
    if said is not None:
        if said.get("version") != VERSION:
            raise ValueError(f"{path}: about.version {said.get('version')!r}; this release reads {VERSION}")
        mine = json.loads(json.dumps(about(wl)))
        if wrong := [k for k in mine if k != "numbers" and mine[k] != said.get(k)]:
            raise ValueError(f"{path}: about.{wrong[0]} is not what the operations say. Change the operations and write the file again; the page about them is worked out")
    return wl


# ---------------------------------------------------------------- machines

def _on_one_chip(wl: Workload) -> Workload:
    if int(wl.meta.get("chips", 1)) > 1 or any(op.kind == "collective" for op in wl.ops):
        raise ValueError("this file holds one chip's share of a split step: price the one-chip file, or the share with vlsr.workload_file.Estimate")
    return wl


@contextmanager
def _instead_of_the_model(wl: Workload):
    """The engine with this workload where it would build one from a model. As vlsr.arch_scale does for a rank's graph, it replaces the engine's loader while it runs."""
    from vlsr import accuracy, design, training_design
    from vlsr.clock_domains import MODEL_INFERENCE, run_time_traffic
    from vlsr.run import make_scenario
    training = wl.phase.startswith("train") or wl.phase == "optimizer"
    source = SimpleNamespace(is_fixed=True, fixed=wl, ref=str(wl.meta.get("model", wl.name)), revision=None, build={}, cfg=None, note=None, workload=lambda *a, **k: wl)
    scenario = make_scenario(wl.phase, wl.batch, wl.seq_len, {}, None, (wl.meta.get("scenario") or {}).get("optimizer"))
    with accuracy.TURN:
        saved = design._source_and_scenario, design._workload, training_design.validate_training_workload, design._capacity_disclosure
        design._source_and_scenario, design._workload = (lambda *a, **k: (source, scenario)), (lambda *a, **k: wl)
        training_design.validate_training_workload, design._capacity_disclosure = (lambda *a, **k: None), (lambda *a, **k: ({}, {}))          # both read the model's config: it was checked when the file was written
        try:
            # A die that serves a model takes whatever batch its requests bring, also when the step comes from a file.
            with nullcontext() if training else run_time_traffic(MODEL_INFERENCE):
                yield
        finally:
            design._source_and_scenario, design._workload, training_design.validate_training_workload, design._capacity_disclosure = saved


def _few_layers(wl: Workload, point):
    from vlsr import roofline, split_step
    edit = split_step.StepEdit(parallelism=dict.fromkeys(("tp", "pp", "ep", "dp"), 1))
    edit.workload = edit.whole = wl
    while True:
        few, edit.plan = split_step.reduce_layers(wl, edit.keep, edit.homes)
        try:
            with split_step.editing(edit), _instead_of_the_model(few):
                hw, result, name, _ = roofline._evaluate_one(*point)
            return hw, split_step.expand_result(result, edit.plan, hw), name
        except split_step._Homes:                             # the whole step's tensors now have their places: price its layers there
            continue


class Engine:
    """A chip as the engine prices it (simulation): a preset's name, a chip file's path or its mapping.
    ``reuse``: simulate each kind of layer once and copy it to the others, as ``vlsr rack --formats`` does: a few times quicker, and no longer the model's answer to the last digit.
    ``boundaries``: every memory and wire that the step was charged at. ``price(step, hbm=2)`` divides the times of that boundary by two in the ledger of the step already simulated:
    the plan stays, so this one is an estimate, and it takes no time. ``all`` is all of them at once."""

    kind = "simulation"

    def __init__(self, chip: Any, reuse: bool = False):
        self.chip, self.reuse, self.boundaries, self._kept = chip, reuse, (), []

    def price(self, wl: Workload, *, enlarge: bool = False, **times: float) -> Dict[str, Any]:
        """Seconds and joules of the step, and of each operation its time, its use of the unit's peak and what binds it. ``enlarge``: as if the memory were large enough."""
        whole = next((p for w, large, p in self._kept if w is wl and large == enlarge), None)
        if whole is None:
            whole = self._simulated(wl, enlarge)
            self._kept.append((wl, enlarge, whole))
            self.boundaries = tuple(dict.fromkeys((*self.boundaries[:-1], *sorted({b for o in whole["ops"] for t in o["terms_s"] if (b := _boundary(t))}), "all")))
        if set(times) - set(self.boundaries):
            raise ValueError(f"this machine scales {', '.join(self.boundaries)}")
        if not times:
            return whole
        step = whole["step_s"] - sum(o["time_s"] for o in whole["ops"])          # launches, which belong to no operation
        for o in whole["ops"]:
            scaled = {t: v / (times.get(b, 1.0) * times.get("all", 1.0) if (b := _boundary(t)) else 1.0) for t, v in o["terms_s"].items()}
            step += o["time_s"] - max(o["terms_s"].values(), default=0.0) + max(scaled.values(), default=0.0)
        return {**whole, "kind": "estimate from the engine's ledger", "step_s": step, "energy_j": None}

    def _simulated(self, wl: Workload, enlarge: bool) -> Dict[str, Any]:
        from vlsr import roofline
        point = str(wl.meta.get("model", wl.name)), self.chip, wl.phase, wl.batch, wl.seq_len, None, None, None
        with roofline._enlarged_memory() if enlarge else nullcontext():
            if self.reuse:
                hw, result, name = _few_layers(_on_one_chip(wl), point)
            else:
                with _instead_of_the_model(_on_one_chip(wl)):
                    hw, result, name, _ = roofline._evaluate_one(*point)
        roofline._require_feasible(name, result)
        report = roofline.report_from_result(hw, result, model=wl.name, chip=name, phase=wl.phase, batch=wl.batch, context=wl.seq_len)
        ops = [{"name": _plain(o["name"]), "time_s": o["time_s"], "use": o.get("utilization"), "limit": str(o.get("bound_by")), "matrix": bool(o.get("flops")) and o.get("kind") != "vector",
                "terms_s": {k: v for k, v in (o.get("terms_s") or {}).items() if v}} for o in result["report"]["ops"]]
        return {"kind": self.kind, "step_s": result["report"]["step_time_s"], "energy_j": result["report"]["chip_energy_j"], "arithmetic_s": sum(c["time_floor_s"] or 0.0 for c in report["compute"]), "ops": ops,
                "capacity_bytes": max(m.capacity_bytes for m in hw.memory)}


def _boundary(term: str) -> Optional[str]:
    """The boundary a ledger's term belongs to: HBM with its pins and its command wires is one."""
    kind, _, name = term.partition(":")
    return None if kind not in ("memory", "link") else "hbm" if name.startswith("hbm") else name


class Estimate:
    """A chip file as ``vlsr.estimate`` reads it (analytical estimate), in milliseconds. ``price(step, bus=2)`` doubles a boundary: hbm, bus, local (the sum ports), shared, or all of them."""

    kind, boundaries = "analytical estimate", ("hbm", "bus", "local", "shared", "all")

    def __init__(self, spec: Mapping[str, Any]):
        self.spec = spec

    def price(self, wl: Workload, **times: float) -> Dict[str, Any]:
        from vlsr import estimate as sheet
        if set(times) - set(self.boundaries):
            raise ValueError(f"this machine scales {', '.join(self.boundaries)}")
        found = sheet._hardware(self.spec)
        c = {**found["cells"], **{k: found["cells"][k] * times.get(k, 1.0) * times.get("all", 1.0) for k in self.boundaries[:-1]}}
        same: Dict[str, List[Any]] = {}
        for op in wl.ops:
            if op.kind != "collective":
                same.setdefault(sheet._same(op), [op, 0])[1] += 1
        rows, joules = sheet._rows(c, list(same.values()))
        plain, ops = {**c, "rate": {**c["rate"], "reduce": c["rate"]["reduce"] * c["late"]["reduce"]}}, []
        peak = 0.0
        for row, (op, n) in zip(rows, same.values()):
            if op.kind == "matmul":
                fmt, passes = ("bf16", 3) if op.compute_fmt == "fp32" else (op.compute_fmt, 1)
                best = op.m * op.n * op.k * op.count * passes / (c["rows"] * c["columns"][fmt] * c["arrays"] * c["hz"]) * n
                why = _why(op, row["tile"], c, row["limit"])
            else:
                best, why = sum(v / (plain["banks"] * plain["rate"][k]) for name, v in op.vector_ops.items() for k in sheet.EXTRA.get(name, (name,))) / c["hz"] * n, None
            peak += best
            ops.append({"name": row["name"], "time_s": row["time_s"], "use": best / row["time_s"] if row["time_s"] else None, "limit": row["limit"], "matrix": op.kind == "matmul", "why": why})
        step = sum(r["time_s"] for r in rows)
        return {"kind": self.kind, "step_s": step, "energy_j": joules + c["standing_w"] * step, "arithmetic_s": peak, "ops": ops, "capacity_bytes": found["hbm_bytes"]}


def _why(op, tile, c, limit) -> str:
    """The tile equation with this operation's numbers in it."""
    R, C = c["rows"], c["columns"][tile["format"]]
    rows, columns = op.k / (math.ceil(op.k / R) * R), op.n / (math.ceil(op.n / C) * C)
    parts = [f"a tile serves {tile['M']} token{'s' * (tile['M'] != 1)} and holds an array for {tile['clocks']:.3g} clocks: loader {tile['loader']:.3g}, sum ports {tile['sum_ports']:.3g}, bus {tile['bus']:.3g}"]
    if rows * columns < 0.99:
        parts.append(f"{rows * columns:.0%} of the tile is used")
    blocks = math.ceil(op.n / C) * op.count
    if (busy := blocks / math.ceil(blocks / c["arrays"]) / c["arrays"]) < 0.99:
        parts.append(f"{blocks} output block{'s' * (blocks != 1)} keep{'s' * (blocks == 1)} {busy:.0%} of the arrays busy")
    return "; ".join(parts) + f"; {limit.replace('_', ' ')} set the time"


# ---------------------------------------------------------------- before and after

def _counted(rows, keep) -> Dict[str, Tuple[Dict[str, Any], int]]:
    return {json.dumps({k: v for k, v in r.items() if k != "times"}, sort_keys=True): (r, r["times"]) for r in rows if keep(r)}


def _changed(before, after, keep=lambda r: True):
    a, b = _counted(before, keep), _counted(after, keep)
    out: Dict[str, List[Dict[str, Any]]] = {"added": [], "gone": []}
    for key in dict.fromkeys((*a, *b)):
        n = b.get(key, (None, 0))[1] - a.get(key, (None, 0))[1]
        if n:
            out["added" if n > 0 else "gone"].append({**(b.get(key) or a[key])[0], "times": abs(n)})
    return out


def recover(before: Workload, after: Workload, machine, boundary: str, advantage: float, most: float = 64.0, close: float = 0.02) -> Optional[float]:
    """The multiple of a boundary's bandwidth nearest to today's at which ``after`` becomes, or stops being, ``advantage`` times as fast as ``before``: above 1, the least that gives the advantage;
    below 1, the least that keeps it (1 / ``most``: less was not tried). None when no multiple up to ``most`` gives it. In steps of two, then by bisection."""
    def enough(x):
        a, b = (machine.price(w, **{boundary: x})["step_s"] for w in (before, after))
        return a / b >= advantage * (1 - 1e-9)
    if enough(1.0):
        low, high = 0.5, 1.0
        while enough(low):
            if low <= 1 / most:
                return low
            low, high = low / 2, low
    else:
        low, high = 1.0, 2.0
        while not enough(high):
            if high >= most:
                return None
            low, high = high, high * 2
    while high / low > 1 + close:
        middle = math.sqrt(low * high)
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


def compare(before: Workload, after: Workload, machine, split: Optional[Tuple[Workload, Workload]] = None, *, half: float = 0.5, close: float = 0.02) -> Dict[str, Any]:
    """What ``after`` changes against ``before``, and what ``machine`` makes of it. ``split``: the same two as one chip's share of a split step, for the reductions that wait on other chips.

    ``advantage``: the ratio of the arithmetic, every operation at its unit's peak. ``gain``: the ratio of the steps. ``recover``: for each boundary that the machine can scale, the multiple of its bandwidth at which the gain reaches the advantage (:func:`recover`). ``under_half``: matrix products of ``after`` that use less than ``half`` of the peak."""
    one, two = about(before), about(after)
    a, b = machine.price(before), machine.price(after)
    advantage = a["arithmetic_s"] / b["arithmetic_s"]
    resident = {}
    for name, page in (("before", one), ("after", two)):
        held: Dict[str, float] = {}
        for t in page["tensors"]:
            if t["kept"] in ("always", "request"):
                held[t["class"]] = held.get(t["class"], 0.0) + t["bytes"] * t["times"]
        resident[name] = {**held, "all": sum(held.values()), "fits": sum(held.values()) <= a["capacity_bytes"]}
    small: Dict[tuple, Dict[str, Any]] = {}
    for o in b["ops"]:
        if o["matrix"] and o["use"] is not None and o["use"] < half and o["time_s"]:
            row = small.setdefault((o["name"], o["limit"], o.get("why")), {"name": o["name"], "limit": o["limit"], "why": o.get("why"), "time_s": 0.0, "use": o["use"]})
            row["time_s"] += o["time_s"]
    kept = lambda r: r["kept"] in ("always", "request")
    slower = advantage < 1                                    # ask for the advantage of whichever has less arithmetic
    pair = (after, before) if slower else (before, after)
    return {"kind": machine.kind, "scenario": two["scenario"], "contractions": _changed(one["operations"], two["operations"], lambda r: r["kind"] == "matmul"), "other_operations": _changed(one["operations"], two["operations"], lambda r: r["kind"] in ("vector", "gather")),
            "flops": [sum(o.flops for o in wl.ops) for wl in (before, after)], "synchronize": None if split is None else _changed(*(about(w)["synchronize"] for w in split)), "resident_bytes": resident,
            "resident_tensors": _changed(one["tensors"], two["tensors"], kept), "step_s": [a["step_s"], b["step_s"]], "energy_j": [a["energy_j"], b["energy_j"]], "gain": a["step_s"] / b["step_s"], "advantage": advantage,
            "recover_for": "before" if slower else "after", "recover": {x: recover(*pair, machine, x, 1 / advantage if slower else advantage, close=close) for x in machine.boundaries}, "under_half": sorted(small.values(), key=lambda r: -r["time_s"])}



def page(found: Mapping[str, Any]) -> str:
    """The answers of :func:`compare` as Markdown, in the order in which two teams would ask."""
    ms, gb = (lambda s: f"{s * 1e3:.4g} ms"), (lambda b: f"{b / 1e9:.3g} GB")
    row = lambda r: f"{r['times']} x `{r['name']}`" + (f" {r['index']}, {', '.join(f'{k} {v:,}' for k, v in r['extents'].items())}" if "extents" in r else "")
    out = [f"Step: {ms(found['step_s'][0])} before, {ms(found['step_s'][1])} after, {found['gain']:.3f} times as fast ({found['kind']}). Arithmetic alone, every unit at its peak: {found['advantage']:.3f} times."]
    for title, part in (("Contractions", found["contractions"]), ("Waits on other chips", found["synchronize"]), ("Kept between steps", found["resident_tensors"])):
        for way in ("added", "gone") if part else ():
            for r in part[way]:
                extra = f"; {r['what']} of {r['sent']:,.0f} bytes over {r['chips']} chips, waits for {r['waits_for']}" if "waits_for" in r else f"; {r['bytes']:,.0f} bytes each, dropped by {r['dropped_by']}" if "bytes" in r else ""
                out.append(f"- {title}, {way}: {row(r)}{extra}")
    out += [f"- Resident {k}: {gb(v['all'])}, {'fits' if v['fits'] else 'does not fit'}" for k, v in found["resident_bytes"].items()]
    for name, x in found["recover"].items():
        out.append(f"- Bandwidth of {name} for the arithmetic's advantage ({found['recover_for']}): " + ("no multiple up to 64 gives it" if x is None else f"at least {x:.2f} times today's" if x > 1 else f"it has it today, and keeps it down to {x:.2f} of it" + (", the least tried" if x <= 1 / 64 else "")))
    out += [f"- Under half of peak: `{r['name']}` {r['use']:.0%}, {ms(r['time_s'])}; {r['why'] or r['limit']}" for r in found["under_half"]]
    return "\n".join(out) + "\n"

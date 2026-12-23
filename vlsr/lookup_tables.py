"""N-gram lookup tables off the chip: what their rows cost to fetch, and whether the layers before them hide it.

Some models read a few rows of a very large table for every token (Qwen4's per-layer embedding, DeepSeek V4.1's Engram). Servers keep the table in host memory
(vLLM and SGLang by default). The row numbers depend only on the tokens, so every read can start with the step; the layer that wants the rows waits only for what is late.

    window of a read   = the time from the start of the step to the operation that uses the rows
    read               = one round trip + bytes with headers / min(link x efficiency, requests on their way x payload / round trip)
    reads share the link, the earliest layer's first; what a layer waited gives the later ones as much more time

The last line is equation 1 of Huang and Liu (arXiv:2611.13413). Constants and their sources: ``data/host/host_memory.yaml``.
A chip whose host link nobody states has none here: the refusal says what link the step would need.

Two ways in. ``vlsr.split_step.StepEdit.lookup`` asks for it. And ``vlsr.run.run_point``, where ``vlsr run``, ``vlsr.run()`` and the workbench meet, falls back to it (``served``) when a
preset with a sourced host link would refuse a decode or prefill step for lack of memory, as a server would. A step that fits never comes here.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from vlsr._resources import resource_path
from vlsr.ir import Access, Op, Tensor, Workload

PLACES = ("host", "nvme")
FETCH = ".host_read"


@lru_cache(maxsize=None)
def constants() -> Dict[str, Any]:
    return yaml.safe_load(resource_path("data", "host", "host_memory.yaml").read_text(encoding="utf-8"))


def is_table(tensor_name: str) -> bool:
    return tensor_name.endswith(".ple.table")


def off_chip(wl: Workload, place: str) -> Tuple[Workload, List[Dict[str, Any]]]:
    """``wl`` with every lookup table outside the chip: the gather reads the rows that were fetched, and a ``.host_read`` operation, which no chip unit runs,
    names the table they came from."""
    if place not in PLACES:
        raise ValueError(f"lookup: {' or '.join(PLACES)} (got {place!r})")
    ops: List[Op] = []
    reads: List[Dict[str, Any]] = []
    for op in wl.ops:
        found = next((a for a in op.accesses if is_table(a.tensor.name) and a.read_bytes and op.kind == "gather"), None)
        if found is None:
            ops.append(op)
            continue
        table, size = found.tensor, found.read_bytes
        rows = Tensor(table.name.replace(".table", ".rows"), "activation", size, table.fmt, shared_across_batch=False)
        name = op.name.replace(".gather", FETCH)
        ops.append(Op(name, "gather", op.phase, 0.0, op.compute_fmt, (Access(table, read_bytes=size), Access(rows, write_bytes=size)), layer=op.layer,
                      gather_rows=op.gather_rows, gather_row_bytes=op.gather_row_bytes))
        ops.append(replace(op, accesses=tuple(Access(rows, read_bytes=size) if a is found else a for a in op.accesses)))
        reads.append({"name": name, "consumer": op.name, "table": table.name, "table_bytes": table.bytes, "format": table.fmt, "rows": op.gather_rows,
                      "row_bytes": op.gather_row_bytes, "bytes": size, "place": place})
    return replace(wl, ops=ops), reads


def without_reads(wl: Workload) -> Workload:
    """The part of an ``off_chip`` step the chip runs, for the simulator."""
    gone = {op.name for op in wl.ops if op.name.endswith(FETCH)}
    return replace(wl, ops=[replace(op, deps=tuple(d for d in op.deps if d not in gone)) if gone.intersection(op.deps) else op for op in wl.ops if op.name not in gone])


def link_of(hw, stated: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The chip's host link: what the caller states, else the preset's sourced one, else none."""
    if stated:
        return {"name": "stated by the caller", "source": "stated", **stated}
    names = [str(hw.name), *(str(v) for v in ((hw.meta or {}).get("extends"),) if v)]
    for key, link in constants()["links"].items():
        if any(name == key or name.startswith(key) for name in names):
            return dict(link)
    return None


def rate(link: Mapping[str, Any]) -> float:
    """Bytes a second of rows with their headers that 128-byte reads reach: the link's own rate or what the requests on their way carry."""
    r = constants()["requests"]
    return min(link["bytes_per_s"] * r["link_efficiency"], r["outstanding"] * (r["payload_bytes"] + r["header_bytes"]) / r["round_trip_s"])


def read_seconds(read: Mapping[str, Any], link: Mapping[str, Any]) -> float:
    r = constants()["requests"]
    lines = read["rows"] * math.ceil(read["row_bytes"] / r["payload_bytes"])
    return r["round_trip_s"] + lines * (r["payload_bytes"] + r["header_bytes"]) / rate(link)


def finish_times(reads: Sequence[Mapping[str, Any]], link: Mapping[str, Any], place: str) -> List[float]:
    """When each read's last row arrives, from the start of the step, the reads issued in layer order."""
    host = [read_seconds(read, link) for read in reads]
    out, clock = [], 0.0
    if place == "host":
        for seconds in host:
            clock += seconds
            out.append(clock)
        return out
    disk = constants()["nvme"]              # one 4 KiB page a row; the other tables' pages take a little of the same disk
    pages = [read["rows"] for read in reads]
    for i, seconds in enumerate(host):
        ahead = sum(pages[:i])
        after = sum(pages[i + 1:])
        out.append(disk["base_s"] + disk["first_page_s"] * (pages[i] + ahead) + disk["other_page_s"] * after + seconds)
    return out


def waits(finish: Sequence[float], windows: Sequence[float]) -> List[float]:
    """What each reader waits: ``max(0, finish - window - waits before it)``."""
    out: List[float] = []
    for done, window in zip(finish, windows):
        out.append(max(0.0, done - window - sum(out)))
    return out


def energy(read: Mapping[str, Any]) -> Dict[str, float]:
    e = constants()["energy"]
    r = constants()["requests"]
    lines = read["rows"] * math.ceil(read["row_bytes"] / r["payload_bytes"])
    return {"link:host": lines * (r["payload_bytes"] + r["header_bytes"]) * 8 * e["link_pj_per_bit"]["value"] * 1e-12,
            "memory:host": lines * r["payload_bytes"] * 8 * e["dram_pj_per_bit"]["value"] * 1e-12}


def needed_link(reads, windows) -> Dict[str, float]:
    """The slowest link that hides every read: each must finish its bytes and those before it inside its window."""
    r = constants()["requests"]
    lines = [read["rows"] * math.ceil(read["row_bytes"] / r["payload_bytes"]) * (r["payload_bytes"] + r["header_bytes"]) for read in reads]
    need = 0.0
    for i, window in enumerate(windows):
        left = window - (i + 1) * r["round_trip_s"]
        need = max(need, sum(lines[:i + 1]) / left if left > 0 else math.inf)
    return {"bytes_per_s": need, "round_trip_s": r["round_trip_s"], "shortest_window_s": min(windows)}


def fetch_into(result: Dict[str, Any], reads: Sequence[Mapping[str, Any]], hw, place: str, stated=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The priced step with its table reads: (result, what the reads did). ``result`` is the whole step's (after ``split_step.expand_result``)."""
    ops = result["report"]["ops"]
    where = {}
    for i, op in enumerate(ops):
        for name in op.get("ops") or [op["name"]]:
            where.setdefault(name, i)
    at = [where[read["consumer"]] for read in reads]
    windows = [ops[i]["start_s"] for i in at]
    link = link_of(hw, stated)
    if link is None:
        need = needed_link(reads, windows)
        raise ValueError(f"lookup: {hw.name} has no host link, and none is assumed. This step reads {sum(r['bytes'] for r in reads) / 1e6:,.3f} MB of table rows; to hide them behind "
                         f"the layers before the first table ({need['shortest_window_s'] * 1e6:,.0f} us) it needs a link of at least {need['bytes_per_s'] / 1e9:,.2f} GB/s one way at "
                         f"{need['round_trip_s'] * 1e6:.1f} us a round trip. State one (host_link: {{bytes_per_s: ...}}) or keep the tables in the chip's memory")
    finish = finish_times(reads, link, place)
    late = waits(finish, windows)
    result = {**result, "report": dict(result["report"]), "results": dict(result["results"])}
    report, res = result["report"], result["results"]
    out, shift, done, joules = [], 0.0, [], {}
    first = {i: k for k, i in enumerate(at)}
    for i, op in enumerate(ops):
        if i in first:
            k = first[i]
            read, spent = reads[k], energy(reads[k])
            for name, value in spent.items():
                joules[name] = joules.get(name, 0.0) + value
            out.append({"name": read["name"], "kind": "gather", "phase": op["phase"], "layer": op["layer"], "units": [], "compute_fmt": read["format"], "flops": 0.0,
                        "time_s": late[k], "start_s": op["start_s"] + shift, "energy_j": sum(spent.values()), "bound_by": "link:host", "utilization": 0.0,
                        "terms_s": {"link:host": finish[k]}, "bytes_by_level": {"host": read["bytes"]}, "energy_by_component": spent, "ops": [],
                        "bytes_by_link": {"host": {"read_bytes": read["bytes"], "write_bytes": 0.0}}})
            shift += late[k]
            done.append({**read, "window_s": windows[k], "arrives_s": finish[k], "waited_s": late[k], "energy_j": sum(spent.values())})
        out.append({**op, "start_s": op["start_s"] + shift} if shift else op)
    report["ops"] = out
    lengthen(result, shift, joules)
    return result, {"place": place, "link": {**link, "row_bytes_per_s": rate(link)}, "reads": done, "waited_s": shift, "off_chip_bytes": sum(read["table_bytes"] for read in reads)}


def move_rows(result: Dict[str, Any], moved: Sequence[Mapping[str, Any]], hw, stated=None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The priced training step whose table lives in host memory (vlsr.training_step.table_rows): the rows with their optimizer state come in before the layer reads them, and go back
    after the update, while the next step begins. PCIe carries both ways at once, so the step waits only for rows that come in late, or for a link busier than the step is long."""
    link = link_of(hw, stated)
    if link is None:
        raise ValueError(f"train_table: {hw.name} has no host link, and none is assumed. State one (host_link: {{bytes_per_s: ...}}) or use train_table: rows")
    starts = [op["start_s"] for op in result["report"]["ops"] for name in (op.get("ops") or [op["name"]]) for m in moved if name == m["table"].replace(".table", ".gather")]
    finish = finish_times(moved, link, "host")
    late = sum(waits(finish, starts)) if len(starts) == len(moved) else sum(finish)
    seconds = sum(read_seconds(m, link) for m in moved)
    result = {**result, "report": dict(result["report"]), "results": dict(result["results"])}
    late = max(late, seconds - float(result["results"]["step_time_s"]))
    joules: Dict[str, float] = {}
    for m in moved:
        for name, value in energy(m).items():
            joules[name] = joules.get(name, 0.0) + 2 * value
    lengthen(result, late, joules)
    return result, {"place": "host", "link": {**link, "row_bytes_per_s": rate(link)}, "one_way_s": seconds, "waited_s": late, "one_way_bytes": sum(m["bytes"] for m in moved),
                    "off_chip_bytes": sum(m["off_chip_bytes"] for m in moved), "energy_j": sum(joules.values()), "tables": [dict(m) for m in moved]}


def lengthen(result: Dict[str, Any], seconds: float, joules: Mapping[str, float]) -> None:
    """Add waiting time and energy to a result's totals. Leakage and clocks go on while the chip waits."""
    report, res = result["report"], result["results"]
    step = float(res["step_time_s"])
    whole = step + seconds
    own: Dict[str, float] = {}
    for op in report["ops"]:
        for key, value in (op.get("energy_by_component") or {}).items():
            own[key] = own.get(key, 0.0) + (value or 0.0)
    gained = sum(joules.values())
    if res.get("energy_by_component"):
        grown = {}
        for key, total in res["energy_by_component"].items():
            rest = total - own.get(key, 0.0)
            rest = 0.0 if own.get(key) and abs(rest) <= 1e-9 * total else rest
            grown[key] = total + rest * seconds / step
        gained += sum(grown.values()) - sum(res["energy_by_component"].values())
        res["energy_by_component"] = report["energy_by_component"] = {**grown, **{k: grown.get(k, 0.0) + v for k, v in joules.items()}}
    chips = int(res.get("chips") or 1)
    tokens = float(res.get("tokens_per_step_system") or report["tokens_per_step"])
    for table in (res, report):
        table["step_time_s"] = whole
        if table.get("tokens_per_s"):
            table["tokens_per_s"] *= step / whole
        for key, per in (("j_per_token", tokens / chips), ("energy_j_per_token", tokens / chips), ("chip_energy_j", 1.0), ("system_energy_j", 1.0 / chips)):
            if table.get(key):
                table[key] += gained / per
        if table.get("tokens_per_j") and table.get("j_per_token"):
            table["tokens_per_j"] = 1 / table["j_per_token"]
        for key, total in (("power_w", "chip_energy_j"), ("system_power_w", "system_energy_j")):
            if table.get(key) and table.get(total):
                table[key] = table[total] / whole


# ---------------------------------------------------------------- the fallback of every entry point

_PLANNED = ("lookup tables in host memory", None)          # where a captured plan remembers it, so that replays do the same
_on_chip_only: ContextVar[bool] = ContextVar("vlsr_lookup_tables_on_chip", default=False)


@contextmanager
def on_chip_only():
    """Keep the tables in the chip's memory whatever the capacity: ``vlsr.rack`` and the split reports do their own memory accounting."""
    token = _on_chip_only.set(True)
    try:
        yield
    finally:
        _on_chip_only.reset(token)


def kept_on_chip() -> bool:
    return _on_chip_only.get()


def may_leave(hw, wl: Workload, options: Mapping[str, Any]) -> bool:
    """Whether a step refused for lack of memory may run with its tables in host memory: a sourced host link, inference, a table, and no stated placement."""
    from vlsr.split_step import current
    return (not kept_on_chip() and current() is None and wl.phase in ("decode", "prefill") and not options.get("placement") and link_of(hw) is not None
            and any(is_table(a.tensor.name) for op in wl.ops for a in op.accesses))


def served(evaluate, hw, wl: Workload, options: Mapping[str, Any]):
    """``evaluate(wl)``, or, when memory refuses it and the tables may leave, the same step with them in host memory: (the simulator's report, the reads or None)."""
    from vlsr import fixed_plan
    from vlsr.mappers.base import CapacityError
    active = fixed_plan._active.get()
    known = active is not None and active.plan.decisions.get(_PLANNED)
    if not known:
        before = len(active.plan.evaluations) if active is not None else 0
        try:
            return evaluate(wl), None
        except CapacityError as refused:
            if not may_leave(hw, wl, options):
                raise
            if active is not None:                  # the refused attempt is not part of the plan
                del active.plan.evaluations[before:]
            lighter, reads = off_chip(wl, "host")
            try:
                report = evaluate(without_reads(lighter))
            except CapacityError:                   # it does not fit without the tables either: the first refusal stands
                raise refused from None
            if active is not None:
                active.plan.decisions[_PLANNED] = True
            return report, reads
    lighter, reads = off_chip(wl, "host")
    return evaluate(without_reads(lighter)), reads


def size_text(done: Mapping[str, Any]) -> str:
    n = len(done["reads"])
    return f"n-gram table{'s' if n > 1 else ''}, {done['off_chip_bytes'] / 1e9:,.0f} GB{' a chip' if done.get('chips', 1) > 1 else ''}, in host memory"


def charge(report, reads: Sequence[Mapping[str, Any]], hw):
    """A copy of ``report`` with its table reads: the wait, if any, the energy, one kernel record a read, and what was done in ``provenance`` and ``warnings``."""
    from vlsr.evaluate import OpRecord
    result = {"report": {"ops": [{"name": op.name, "ops": op.ops, "phase": op.phase, "layer": op.layer, "start_s": op.start_s, "energy_by_component": op.energy_by_component,
                                  "record": op} for op in report.ops], "tokens_per_step": report.tokens_per_step},
              "results": {"step_time_s": report.step_time_s, "tokens_per_s": report.tokens_per_s, "chips": report.chips, "tokens_per_step_system": report.tokens_per_step,
                          "energy_by_component": report.energy_by_component,
                          **{key: getattr(report, key) for key in ("j_per_token", "tokens_per_j", "chip_energy_j", "system_energy_j", "power_w", "system_power_w")}}}
    result, done = fetch_into(result, reads, hw, "host")
    done["chips"] = int(report.chips or 1)          # a split model's chips each hold a share of the rows and read it over their own link
    res, waited = result["results"], done["waited_s"]
    ops = []
    for row in result["report"]["ops"]:
        if "record" in row:
            ops.append(replace(row["record"], start_s=row["start_s"]) if waited else row["record"])
        else:
            ops.append(OpRecord(**{key: value for key, value in row.items() if key not in ("bytes_by_level", "bytes_by_link")}, bytes_by_level={},
                                notes=[f"{row['bytes_by_level']['host'] / 1e6:,.3f} MB of table rows from host memory over {done['link']['name']}"]))
    note = (f"{size_text(done)}: the step does not fit with {'them' if len(reads) > 1 else 'it'} on the chip. "
            + "; ".join(f"layer {row['layer']} needs its rows after {read['window_s'] * 1e6:,.0f} us and they arrive after {read['arrives_s'] * 1e6:,.1f} us"
                        + (f", so it waits {read['waited_s'] * 1e6:,.1f} us" if read["waited_s"] else "")
                        for read, row in zip(done["reads"], [r for r in result["report"]["ops"] if "record" not in r]))
            + f" over {done['link']['name']}")
    grown = {key: res[key] for key in ("step_time_s", "tokens_per_s", "energy_by_component", "j_per_token", "tokens_per_j", "chip_energy_j", "system_energy_j", "power_w", "system_power_w")}
    times = dict(report.time_by_component)
    if waited:
        times["link:host"] = waited
    return replace(report, ops=ops, time_by_component=times, warnings=[*report.warnings, note], provenance={**report.provenance, "lookup_tables": {**done, "text": size_text(done)}}, **grown)

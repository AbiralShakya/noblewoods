"""Fit ``ComputeUnit.efficiency`` from a measured trace and report prediction error.

Input: a torch.profiler Chrome trace (``prof.export_chrome_trace(path)``), the Workload
that was run (same model/scenario), and an explicit mapping table
``{op-name regex: kernel-name regex}``. The evaluator never matches names; this module
does, but only through that user-written table.

Method
------
1. Kernels: complete events (``ph == "X"``) whose ``cat`` is a GPU kernel category
   (``kernel``/``Kernel``/``gpu_op``). Steps in the trace: ``steps=`` or the number of
   ``ProfilerStep#N`` annotations, else 1. Each kernel is assigned to the first mapping
   entry whose kernel regex matches (``re.search``).
2. Ops: the Report's kernels (an op, or a fused group) whose name or member op name
   fully matches the entry's op regex (``re.fullmatch``).
3. Per class ``(unit, op kind, compute format)`` (efficiency key ``"<kind>.<fmt>"``):
   efficiency = sum of ideal-roofline time of the matched
   kernels / measured time per step (ratio of sums, so the class total is reproduced
   exactly; per-entry errors remain and are reported). Entries mixing classes split
   measured time in proportion to ideal time. Fused multi-kind kernels are reported
   but not fitted.
4. Error before (``baseline`` mapper, default analytic) and after (``calibrated``):
   per entry relative error, mean absolute percentage error, and total-time error over
   matched entries. Calibration uses the evaluator's timing options and ignores
   thermal throttling because the trace already reflects the clock it ran at.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr.evaluate import EvaluationError, Report, evaluate
from vlsr.ir import Workload
from vlsr.spec import HardwareSpec, load_yaml

KERNEL_CATS = ("kernel", "Kernel", "gpu_op", "cuda_kernel")
US = 1e-6     # s per us (Chrome-trace timestamps and durations are in microseconds)


@dataclass
class KernelEvent:
    name: str
    dur_s: float
    ts_us: float


@dataclass
class Trace:
    kernels: List[KernelEvent]
    profiler_steps: int
    source: str = ""


def load_trace(src: Union[str, Path, Mapping[str, Any]]) -> Trace:
    if isinstance(src, Mapping):
        d, name = src, "<dict>"
    else:
        name = str(src)
        try:
            d = json.loads(Path(src).read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"trace {name}: not valid JSON: {error}") from error
    events = d.get("traceEvents") if isinstance(d, Mapping) else d
    if not isinstance(events, list):
        raise ValueError(f"trace {name}: expected a torch.profiler Chrome trace (a traceEvents list)")
    kernels, steps = [], 0
    for e in events:
        if not isinstance(e, dict) or e.get("ph") != "X":
            continue
        if e.get("cat") in KERNEL_CATS:
            if "dur" not in e or "ts" not in e:
                raise ValueError(f"trace {name}: kernel event {e.get('name')!r} has no ts/dur")
            kernels.append(KernelEvent(str(e.get("name", "")), float(e["dur"]) * US, float(e["ts"])))
        elif re.fullmatch(r"ProfilerStep#\d+", str(e.get("name", ""))):
            steps += 1
    if not kernels:
        raise ValueError(f"trace {name} has no kernel events (cat in {KERNEL_CATS})")
    return Trace(kernels=kernels, profiler_steps=steps, source=name)


def load_mapping(src: Union[str, Path, Mapping[str, str], Sequence[Mapping[str, str]]]) -> List[Tuple[str, str]]:
    """``{op_regex: kernel_regex}`` or ``[{ops: .., kernels: ..}, ...]`` (YAML or JSON file, or object)."""
    if isinstance(src, (str, Path)):
        src = load_yaml(src)
    if isinstance(src, Mapping):
        items = list(src.items())
    elif isinstance(src, (list, tuple)) and all(isinstance(x, Mapping) and {"ops", "kernels"} <= x.keys() for x in src):
        items = [(x["ops"], x["kernels"]) for x in src]
    else:
        raise ValueError("kernel map: expected {op-name regex: kernel-name regex} or a list of {ops: .., kernels: ..}")
    if not items:
        raise ValueError("kernel map: no entries; give at least one {op-name regex: kernel-name regex}")
    for pattern in (text for item in items for text in item):
        try:
            re.compile(str(pattern))
        except re.error as error:
            raise ValueError(f"kernel map: {pattern!r} is not a regular expression: {error}") from error
    return [(str(o), str(k)) for o, k in items]


@dataclass
class EntryFit:
    ops: str
    kernels: str
    classes: List[str]
    n_ops: int
    n_kernel_events: int
    measured_s: float               # per step
    ideal_s: float
    before_s: float
    after_s: float = math.nan       # filled after fitting

    @property
    def err_before(self) -> float:
        return (self.before_s - self.measured_s) / self.measured_s if self.measured_s else float("nan")

    @property
    def err_after(self) -> float:
        return (self.after_s - self.measured_s) / self.measured_s if self.measured_s else float("nan")


@dataclass
class CalibrationResult:
    hardware: HardwareSpec
    efficiency: Dict[str, Dict[str, float]]          # unit -> class -> efficiency
    entries: List[EntryFit]
    steps: int
    baseline: str
    mape_before: float
    mape_after: float
    total_err_before: float
    total_err_after: float
    unmatched_kernel_s: float
    unmatched_kernels: List[str]
    unmatched_ops: List[str]
    notes: List[str] = field(default_factory=list)
    trace_source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in ("efficiency", "steps", "baseline", "mape_before", "mape_after",
                                           "total_err_before", "total_err_after", "unmatched_kernel_s",
                                           "unmatched_kernels", "unmatched_ops", "notes", "trace_source")}
        d["hardware"] = self.hardware.name
        d["entries"] = [dict(dataclasses.asdict(e), err_before=e.err_before, err_after=e.err_after)
                        for e in self.entries]
        return d


def _record_class(rec) -> str:
    """Fitting class of a kernel record: "<unit>:<kind>.<compute_fmt>" (the key the calibrated
    mapper looks up first), so formats with different efficiencies are fitted separately.
    Fused multi-unit kernels and kernels mixing formats are not fitted."""
    if len(rec.units) == 1 and rec.kind != "fused" and "/" not in rec.compute_fmt:
        return f"{rec.units[0]}:{rec.kind}.{rec.compute_fmt}"
    return f"{'+'.join(rec.units)}:fused"


def calibrate(hw: HardwareSpec, wl: Workload, trace: Trace, mapping: Sequence[Tuple[str, str]],
              steps: Optional[int] = None, baseline: str = "analytic", **opts: Any) -> CalibrationResult:
    opts = dict(opts, thermal_policy="ignore", provenance=False)
    n_steps = steps or trace.profiler_steps or 1
    before = evaluate(hw, wl, mapper=baseline, **opts)
    ideal = evaluate(hw, wl, mapper="ideal", **opts)
    ideal_t = {r.name: r.time_s for r in ideal.ops}
    recs = {r.name: r for r in before.ops}

    # kernels -> entries
    measured = [0.0] * len(mapping)
    n_ev = [0] * len(mapping)
    pats = [(re.compile(o), re.compile(k)) for o, k in mapping]
    unmatched: Dict[str, float] = {}
    for ev in trace.kernels:
        for i, (_, kp) in enumerate(pats):
            if kp.search(ev.name):
                measured[i] += ev.dur_s
                n_ev[i] += 1
                break
        else:
            unmatched[ev.name] = unmatched.get(ev.name, 0.0) + ev.dur_s
    # ops -> entries
    taken: Dict[str, int] = {}
    members: List[List[str]] = [[] for _ in mapping]
    for name, r in recs.items():
        names = [name] + list(r.ops)
        for i, (op_p, _) in enumerate(pats):
            if any(op_p.fullmatch(n) for n in names):
                members[i].append(name)
                taken[name] = i
                break
    notes: List[str] = []
    entries: List[EntryFit] = []
    cls_ideal: Dict[str, float] = {}
    cls_meas: Dict[str, float] = {}
    for i, (o, k) in enumerate(mapping):
        ms = measured[i] / n_steps
        ids = sum(ideal_t[n] for n in members[i])
        classes = sorted({_record_class(recs[n]) for n in members[i]})
        entries.append(EntryFit(o, k, classes, len(members[i]), n_ev[i], ms, ids,
                                sum(recs[n].time_s for n in members[i])))
        if not members[i] or ms <= 0:
            notes.append(f"entry {o!r} -> {k!r}: {len(members[i])} ops, {n_ev[i]} kernel events; not fitted")
            continue
        for n in members[i]:
            c = _record_class(recs[n])
            if c.endswith(":fused"):
                continue
            share = ideal_t[n] / ids if ids > 0 else 1.0 / len(members[i])
            cls_ideal[c] = cls_ideal.get(c, 0.0) + ideal_t[n]
            cls_meas[c] = cls_meas.get(c, 0.0) + ms * share
        if any(c.endswith(":fused") for c in classes):
            notes.append(f"entry {o!r} contains fused kernels; reported, not fitted")
    eff: Dict[str, Dict[str, float]] = {}
    for c, it in cls_ideal.items():
        unit, kind = c.split(":", 1)
        if cls_meas[c] > 0:
            eff.setdefault(unit, {})[kind] = it / cls_meas[c]
    compute = []
    for u in hw.compute:
        if u.name in eff:
            u = dataclasses.replace(u, efficiency={**u.efficiency, **eff[u.name]},
                                    source=(u.source + " | " if u.source else "") +
                                    f"efficiency fitted by vlsr.calibrate from {trace.source}")
        compute.append(u)
    hw_cal = dataclasses.replace(hw, compute=compute)
    after = evaluate(hw_cal, wl, mapper="calibrated", **opts)
    after_t = {r.name: r.time_s for r in after.ops}
    for e, mem in zip(entries, members):
        e.after_s = sum(after_t[n] for n in mem)
    fitted = [e for e in entries if e.measured_s > 0 and e.n_ops]

    def mape(attr: str) -> float:
        return sum(abs(getattr(e, attr)) for e in fitted) / len(fitted) if fitted else float("nan")

    def tot(attr: str) -> float:
        m = sum(e.measured_s for e in fitted)
        return (sum(getattr(e, attr) for e in fitted) - m) / m if m else float("nan")

    return CalibrationResult(
        hardware=hw_cal, efficiency=eff, entries=entries, steps=n_steps, baseline=baseline,
        mape_before=mape("err_before"), mape_after=mape("err_after"), total_err_before=tot("before_s"),
        total_err_after=tot("after_s"), unmatched_kernel_s=sum(unmatched.values()) / n_steps,
        unmatched_kernels=sorted(unmatched, key=lambda n: -unmatched[n])[:20],
        unmatched_ops=sorted(n for n in recs if n not in taken), notes=notes, trace_source=trace.source)


def format_calibration(res: CalibrationResult) -> str:
    L = [f"calibration of {res.hardware.name} ({res.steps} step(s) in trace, baseline {res.baseline})"]
    for unit, d in res.efficiency.items():
        L.append(f"  {unit}: " + ", ".join(f"efficiency[{k}] = {v:.3f}" for k, v in sorted(d.items())))
    L.append(f"  {'ops regex':<28} {'kernels regex':<24} {'meas':>10} {'before':>10} {'after':>10} {'err0':>7} {'err1':>7}")
    for e in res.entries:
        L.append(f"  {e.ops[:28]:<28} {e.kernels[:24]:<24} {e.measured_s * 1e6:>8.1f}us {e.before_s * 1e6:>8.1f}us "
                 f"{e.after_s * 1e6:>8.1f}us {100 * e.err_before:>6.1f}% {100 * e.err_after:>6.1f}%")
    L.append(f"  MAPE {100 * res.mape_before:.1f}% -> {100 * res.mape_after:.1f}%; total-time error "
             f"{100 * res.total_err_before:+.1f}% -> {100 * res.total_err_after:+.1f}%")
    if res.unmatched_kernels:
        L.append(f"  unmatched kernels: {res.unmatched_kernel_s * 1e6:.1f} us/step, e.g. {res.unmatched_kernels[:3]}")
    if res.unmatched_ops:
        L.append(f"  unmatched ops: {len(res.unmatched_ops)} (e.g. {res.unmatched_ops[:3]})")
    for n in res.notes:
        L.append(f"  note: {n}")
    return "\n".join(L)


def write_calibrated_yaml(hw_ref: Union[str, Path], res: CalibrationResult, out: Union[str, Path]) -> None:
    """Copy the hardware YAML with fitted ``efficiency`` per unit (comments are not preserved).

    A YAML that extends another hardware file is written with its inherited records resolved."""
    import yaml

    from vlsr.run import _hardware_definition

    d = _hardware_definition(hw_ref)
    for c in d["compute"]:
        if c["name"] in res.efficiency:
            c["efficiency"] = {**(c.get("efficiency") or {}), **res.efficiency[c["name"]]}
            c["source"] = (c.get("source", "") + f" | efficiency fitted by vlsr.calibrate from "
                           f"{res.trace_source} (MAPE {res.mape_before:.1%} -> {res.mape_after:.1%})")
            c["mapper"] = "calibrated"
    Path(out).write_text(yaml.safe_dump(d, sort_keys=False))

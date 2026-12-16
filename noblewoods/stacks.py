"""Software-stack profiles: what one IR op costs when a given software stack runs it.

The IR describes the work (fused where ``FusionSpec`` says so); a stack profile says how a
real software stack executes an op that it does not fuse: how many kernels it launches and how
many times it moves the op's compulsory bytes. Pass a profile to ``evaluate(..., stack=...)``.
Without a profile the evaluator charges one kernel and the compulsory bytes per IR op (stated in
``Report.excludes``).

Profile YAML::

    name: pytorch_2_14_eager_a100
    fusion_patterns: [attention]        # optional: what this stack fuses (sets FusionSpec.patterns)
    fusion_overlap: {attention: true}   # optional: overlap of those fused kernels where the hw is silent
    collective_stack: a100_nccl_2.29.3  # optional: measured collective stack (backends/astrasim)
    host: {sync_us: 581, source: ...}   # optional: host cost of one synchronisation (entries' `sync`)
    step: {kernels: 9, kernel_us: 2.9, source: ...}   # optional: kernels per step outside the IR
    ops:                                # entry per op key; each a record with source / assumptions
      norm: {kernels: 8, bytes_factor: 9.0, bandwidth_fraction: 0.955, kernel_us: 2.9, source: ...}
      softmax: {kernels: 1, bytes_factor: 1.0, source: ...,
                regimes: [{when: {n_min: 2049}, set: {read_factor: 3.0, write_factor: 1.0}}]}
      matmul: {kernels: 1, bytes_factor: 1.0, calls: [count, split_gate_up], source: ...}
      default: {kernels: 1, bytes_factor: 1.0, source: ...}
    source: ...

Each key is tried in its phase- and role-specific forms first (``qualified_keys``:
``router.gemm_epilogue@prefill``, ``router.gemm_epilogue``, ``gemm_epilogue@prefill``,
``gemm_epilogue``). An entry with ``kernels: 0`` (and bytes_factor 0) is a view: the op launches
nothing and takes no time.

Op keys, most specific first: the fused kernel's declared fusion kind, or an individual
operation's optional stack_kind, then ``rope`` (an op with rotate element-ops), ``convert`` (an op that only converts and
scales), the structural kind (``softmax`` / ``norm`` / ``activation`` / ``elementwise``),
``Op.kind`` (``matmul``, ``gather``, ``vector``, ``collective``), then ``default``. An op no
entry matches is an error.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from noblewoods.ir import Op
from noblewoods.mappers.base import EvaluationError

STACK_DIR = Path(__file__).resolve().parent / "presets" / "stacks"
_ENTRY_KEYS = ("kernels", "bytes_factor", "read_factor", "write_factor", "kernel_us", "calls",
               "bandwidth_fraction", "compute_efficiency", "row_ns", "index_us", "host_us", "sync", "overlap_units",
               "cta_rows", "cta_columns", "cta_gbs", "ctas_per_sm", "cta_from", "cta_unit", "kv_per_query_head",
               "gemm_tiling",
               "regimes",
               "source", "assumptions")
# Shape-regime conditions (StackOp.regimes): <dim>_min / <dim>_max, inclusive, on these Op fields.
REGIME_DIMS = ("m", "n", "k", "count", "gather_rows")
# Calls rules (StackOp.calls): how many times the stack calls its implementation for one IR op.
CALLS_RULES = {
    "outputs": "one call per tensor the op writes (the builder's qk_norm writes q and k: 2 norms)",
    "count": "one call per instance of the op (Op.count, e.g. one GEMM per expert)",
    "layer_experts": "one call per expert of the op's layer (the largest Op.count of a matmul in that layer; "
                     "a per-expert loop around a non-matmul op)",
    "split_gate_up": "2 when the op's fusion group also holds an activation (a merged gate_up projection the "
                     "stack runs as two linears feeding SiLU*mul), else 1",
}


@dataclass(frozen=True)
class StackOp:
    # GPU kernels the stack launches for one such IR op; may be non-integer: the expected count
    # when it depends on data the IR does not fix (cuBLAS split-K extras for grouped-GEMM groups
    # with >= 2 tokens: an expectation over routing).
    kernels: float
    read_factor: float               # bytes read / compulsory bytes read
    write_factor: float              # bytes written / compulsory bytes written
    source: str = ""
    # Fixed GPU time per kernel, us, added to the modelled time (launch ramp, first loads, tail):
    # t = modelled + kernels x kernel_us. None = no fixed term (ComputeUnit.min_kernel_us is a floor).
    kernel_us: Optional[float] = None
    # Calls per IR op: integers and rules (CALLS_RULES), tried in order; the first giving more
    # than one call is used. Kernels launched = kernels x calls. Empty = one call.
    calls: Tuple[Union[int, str], ...] = ()
    # Share of each level's (and link's) stream rate these kernels reach, and of each compute
    # unit's rate, so the byte factors stay physical traffic (energy) and time is set here.
    # None = the hardware's rates (1).
    bandwidth_fraction: Optional[float] = None
    compute_efficiency: Optional[float] = None
    # Per-row time floor of a row-wise op, ns: kernel time >= rows (Op.m x Op.count) x row_ns
    # (single-row-per-CTA kernels on short rows). None = no floor.
    row_ns: Optional[float] = None
    # Per-index time of a serial gather, us: kernel time >= Op.gather_rows x index_us (PyTorch's
    # index_select runs small index sets one after another; state it in a gather_rows_max regime).
    index_us: Optional[float] = None
    # Shape regimes, tried in order: (conditions, the entry with that regime's fields). The first
    # whose conditions all hold replaces this entry for the op (for_op).
    regimes: Tuple[Tuple[Dict[str, float], "StackOp"], ...] = ()
    # Host dispatch time per kernel of this implementation, us (eager; replaces the units'
    # launch_overhead_us for these kernels). None = the hardware's launch cost.
    host_us: Optional[float] = None
    # Host synchronisations per call of the op: the host waits until the GPU has finished
    # everything issued so far, then spends StackProfile.sync_us before issuing again (MoE
    # dispatch's device-to-host copies: 2 per layer). 0 = asynchronous.
    sync: int = field(default_factory=int)
    # The implementation's kernels run their units concurrently (FlashAttention / cuDNN: MMA and
    # softmax warps at once): its compute terms combine as max, not sum. False (default) = the
    # chip's own ComputeUnit.concurrent_with, which on a GPU serializes tensor cores and SM pipes.
    overlap_units: bool = field(default_factory=bool)
    # Few-CTA streaming: kernels that give each CTA cta_rows rows (row-wise ops: Op.m x count rows)
    # or cta_columns output columns (skinny GEMMs: Op.n x count) stream at most cta_gbs GB/s per CTA,
    # ctas_per_sm resident per SM (SMs = the executing unit's count): time >= waves x bytes per CTA /
    # cta_gbs, waves = ceil(CTAs / (SMs x ctas_per_sm)). None = not limited (default).
    cta_rows: Optional[float] = None
    cta_columns: Optional[float] = None
    cta_gbs: Optional[float] = None
    ctas_per_sm: Optional[float] = None
    # Fused kernels: the member op whose shape the CTAs follow, by an individual stack role
    # (qk, pv, ...). None = the fused kernel's first matmul (an unfused op uses its own shape).
    cta_from: Optional[str] = None
    # The compute unit whose count is the number of SMs (CTA slot groups) the waves are counted on
    # (A100: cuda_cores, one per SM; not tensor_core, 4 per SM). Required with cta_gbs.
    cta_unit: Optional[str] = None
    # The implementation reads K and V once per query head (efficient / math SDPA without
    # grouped-query sharing): an attention matmul's kv_cache read becomes count x m x n x k
    # elements (every query row streams its keys or values). False (default) = the IR's reads.
    kv_per_query_head: bool = field(default_factory=bool)
    # Whether this implementation's matmuls are tiled as library GEMMs: on a unit that states
    # ComputeUnit.gemm_tiling (cuBLAS-like tiles, waves, stall), true runs them through that tile model,
    # false through the unit's plain matrix rate (fused attention kernels such as FlashAttention / cuDNN /
    # efficient SDPA are not cuBLAS GEMMs). True (default) = the unit decides. No effect elsewhere.
    gemm_tiling: bool = True


def regime_matches(cond: Mapping[str, float], op: Op) -> bool:
    for key, v in cond.items():
        dim, _, side = key.rpartition("_")
        x = float(getattr(op, dim))
        if (side == "min" and x < v) or (side == "max" and x > v):
            return False
    return True


def for_op(stack_op: StackOp, op: Op) -> Tuple[StackOp, Optional[Dict[str, float]]]:
    """The entry that prices ``op``: its first matching regime, else the entry itself."""
    for cond, sub in stack_op.regimes:
        if regime_matches(cond, op):
            return sub, cond
    return stack_op, None


@dataclass(frozen=True)
class StackProfile:
    name: str
    ops: Dict[str, StackOp]
    fusion_patterns: Optional[Tuple[str, ...]] = None
    fusion_overlap: Dict[str, Any] = field(default_factory=dict)
    collective_stack: Optional[str] = None
    # Host cost of one synchronisation (StackOp.sync), us; required when an entry synchronises.
    sync_us: Optional[float] = None
    # GPU kernels the stack launches once per step outside any IR op (HF's rotary-embedding setup:
    # 9), each taking step_kernel_us on the GPU and step_host_us on the host (None = the hardware's
    # launch cost). 0 = none.
    step_kernels: int = field(default_factory=int)
    step_kernel_us: Optional[float] = None
    step_host_us: Optional[float] = None
    source: str = ""
    path: str = ""
    assumptions: Dict[str, Any] = field(default_factory=dict)

    def entry(self, keys: List[str]) -> Tuple[str, StackOp]:
        for k in keys:
            if k in self.ops:
                return k, self.ops[k]
        raise EvaluationError(f"software stack {self.name!r} has no entry for an op with keys {keys}; add one of "
                              f"them (or `default`) to {self.path or 'the profile'}")


def _op_entry(name: str, key: str, d: Mapping[str, Any]) -> StackOp:
    unknown = sorted(set(d) - set(_ENTRY_KEYS))
    if unknown:
        raise EvaluationError(f"stack {name!r} ops.{key}: unknown fields {unknown} (allowed {list(_ENTRY_KEYS)})")
    if "kernels" not in d:
        raise EvaluationError(f"stack {name!r} ops.{key}: `kernels` is required")
    both = d.get("bytes_factor")
    rf, wf = d.get("read_factor", both), d.get("write_factor", both)
    if rf is None or wf is None:
        raise EvaluationError(f"stack {name!r} ops.{key}: give bytes_factor, or read_factor and write_factor")
    kernels = float(d["kernels"])
    if kernels.is_integer():
        kernels = int(kernels)
    if kernels == 0:                         # a view (HF indexing stacked expert weights): no kernel, no bytes
        if float(rf) != 0 or float(wf) != 0:
            raise EvaluationError(f"stack {name!r} ops.{key}: kernels 0 (a view) moves no bytes: give bytes_factor 0")
    elif kernels < 0 or float(rf) <= 0 or float(wf) <= 0:
        raise EvaluationError(f"stack {name!r} ops.{key}: kernels must be >= 0 and byte factors > 0")
    kus = d.get("kernel_us")
    if kus is not None and float(kus) < 0:
        raise EvaluationError(f"stack {name!r} ops.{key}: kernel_us must be >= 0")
    raw = d.get("calls")
    rules = () if raw is None else tuple(raw) if isinstance(raw, (list, tuple)) else (raw,)
    for r in rules:
        if isinstance(r, bool) or not (isinstance(r, (int, float)) and r >= 1 or r in CALLS_RULES):
            raise EvaluationError(f"stack {name!r} ops.{key}: calls {r!r} is neither a number >= 1 (non-integer: an "
                                  f"expected count) nor one of {sorted(CALLS_RULES)}")
    bwf, ceff = d.get("bandwidth_fraction"), d.get("compute_efficiency")
    if bwf is not None and not float(bwf) > 0:
        raise EvaluationError(f"stack {name!r} ops.{key}: bandwidth_fraction must be > 0")
    if ceff is not None and not 0 < float(ceff) <= 1:
        raise EvaluationError(f"stack {name!r} ops.{key}: compute_efficiency must be in (0, 1]")
    floors = {f_: d.get(f_) for f_ in ("row_ns", "index_us", "host_us", "cta_rows", "cta_columns", "cta_gbs",
                                         "ctas_per_sm")}
    if floors["cta_gbs"] is not None and (floors["cta_rows"] is None) == (floors["cta_columns"] is None):
        raise EvaluationError(f"stack {name!r} ops.{key}: cta_gbs needs exactly one of cta_rows, cta_columns")
    if (floors["cta_rows"] is not None or floors["cta_columns"] is not None) and floors["cta_gbs"] is None:
        raise EvaluationError(f"stack {name!r} ops.{key}: cta_rows / cta_columns need cta_gbs")
    if floors["cta_gbs"] is not None and not d.get("cta_unit"):
        raise EvaluationError(f"stack {name!r} ops.{key}: cta_gbs needs cta_unit (the compute unit whose count is the "
                              f"number of SMs the CTAs are resident on)")
    for f_, v in floors.items():
        if v is not None and float(v) < 0:
            raise EvaluationError(f"stack {name!r} ops.{key}: {f_} must be >= 0")
    regimes = []
    for i, rg in enumerate(d.get("regimes") or ()):
        where = f"ops.{key}.regimes[{i}]"
        if not isinstance(rg, Mapping) or set(rg) - {"when", "set", "source"} or not rg.get("when") or \
                not isinstance(rg.get("set"), Mapping):
            raise EvaluationError(f"stack {name!r} {where}: give `when` (conditions) and `set` (fields)")
        cond = {}
        for ck, cv in dict(rg["when"]).items():
            dim, _, side = str(ck).rpartition("_")
            if dim not in REGIME_DIMS or side not in ("min", "max"):
                raise EvaluationError(f"stack {name!r} {where}: condition {ck!r} is not <dim>_min / <dim>_max with "
                                      f"dim in {list(REGIME_DIMS)}")
            cond[str(ck)] = float(cv)
        bad = sorted(set(rg["set"]) & {"regimes", "source", "assumptions"})
        if bad:
            raise EvaluationError(f"stack {name!r} {where}: `set` cannot change {bad}")
        base = {k_: v_ for k_, v_ in d.items() if k_ not in ("regimes",)}
        if "bytes_factor" in rg["set"]:
            base = {k_: v_ for k_, v_ in base.items() if k_ not in ("read_factor", "write_factor")}
        regimes.append((cond, _op_entry(name, f"{key}.regimes[{i}]", {**base, **dict(rg["set"])})))
    return StackOp(kernels=kernels, read_factor=float(rf), write_factor=float(wf), source=str(d.get("source", "")),
                   kernel_us=None if kus is None else float(kus), calls=rules,
                   bandwidth_fraction=None if bwf is None else float(bwf),
                   compute_efficiency=None if ceff is None else float(ceff),
                   row_ns=None if floors["row_ns"] is None else float(floors["row_ns"]),
                   index_us=None if floors["index_us"] is None else float(floors["index_us"]),
                   host_us=None if floors["host_us"] is None else float(floors["host_us"]),
                   **{f_: None if floors[f_] is None else float(floors[f_])
                      for f_ in ("cta_rows", "cta_columns", "cta_gbs", "ctas_per_sm")},
                   sync=_syncs(name, key, d.get("sync")), overlap_units=_flag(name, key, d, "overlap_units"),
                   kv_per_query_head=_flag(name, key, d, "kv_per_query_head"),
                   gemm_tiling=_flag(name, key, d, "gemm_tiling", default=True),
                   cta_from=None if d.get("cta_from") is None else str(d["cta_from"]),
                   cta_unit=None if d.get("cta_unit") is None else str(d["cta_unit"]),
                   regimes=tuple(regimes))


def _flag(name: str, key: str, d: Mapping[str, Any], f_: str, default: bool = False) -> bool:
    v = d.get(f_, default)
    if not isinstance(v, bool):
        raise EvaluationError(f"stack {name!r} ops.{key}: {f_} must be true or false, got {v!r}")
    return v


def _syncs(name: str, key: str, v: Any) -> int:
    if v is None or v is False:
        return 0
    if v is True:
        return int(v)
    if not isinstance(v, int) or v < 0:
        raise EvaluationError(f"stack {name!r} ops.{key}: sync must be true/false or a count >= 0, got {v!r}")
    return v


def stack_from_dict(d: Mapping[str, Any], path: str = "") -> StackProfile:
    name = str(d.get("name") or Path(path).stem or "stack")
    ops = {str(k): _op_entry(name, str(k), v) for k, v in (d.get("ops") or {}).items()}
    if not ops:
        raise EvaluationError(f"stack {name!r} lists no ops")
    fp = d.get("fusion_patterns")
    host = dict(d.get("host") or {})
    unknown = sorted(set(host) - {"sync_us", "source"})
    if unknown:
        raise EvaluationError(f"stack {name!r} host: unknown fields {unknown} (allowed ['sync_us', 'source'])")
    sync_us = None if host.get("sync_us") is None else float(host["sync_us"])
    if sync_us is not None and sync_us < 0:
        raise EvaluationError(f"stack {name!r} host.sync_us must be >= 0")
    syncing = sorted(k for k, o in ops.items() if o.sync or any(r.sync for _, r in o.regimes))
    if syncing and sync_us is None:
        raise EvaluationError(f"stack {name!r}: ops {syncing} synchronise the host but host.sync_us is not stated")
    step = dict(d.get("step") or {})
    unknown = sorted(set(step) - {"kernels", "kernel_us", "host_us", "source"})
    if unknown:
        raise EvaluationError(f"stack {name!r} step: unknown fields {unknown} (allowed kernels, kernel_us, host_us, "
                              f"source)")
    n_step = step["kernels"] if "kernels" in step else int()
    if isinstance(n_step, bool) or not isinstance(n_step, int) or n_step < 0:
        raise EvaluationError(f"stack {name!r} step.kernels must be an integer >= 0, got {n_step!r}")
    if n_step and step.get("kernel_us") is None:
        raise EvaluationError(f"stack {name!r}: step.kernels {n_step} needs step.kernel_us (GPU time per kernel)")
    for f_ in ("kernel_us", "host_us"):
        if step.get(f_) is not None and float(step[f_]) < 0:
            raise EvaluationError(f"stack {name!r} step.{f_} must be >= 0")
    return StackProfile(name=name, ops=ops, fusion_patterns=tuple(fp) if fp is not None else None,
                        fusion_overlap=dict(d.get("fusion_overlap") or {}),
                        collective_stack=d.get("collective_stack"), sync_us=sync_us, step_kernels=n_step,
                        step_kernel_us=None if step.get("kernel_us") is None else float(step["kernel_us"]),
                        step_host_us=None if step.get("host_us") is None else float(step["host_us"]),
                        source=str(d.get("source", "")), path=path, assumptions=dict(d.get("assumptions") or {}))


def load_stack(ref: Union[str, Path, Mapping[str, Any], StackProfile]) -> StackProfile:
    """A profile by name (``noblewoods/presets/stacks/<name>.yaml``), path, dict or object."""
    if isinstance(ref, StackProfile):
        return ref
    if isinstance(ref, Mapping):
        return stack_from_dict(ref)
    import yaml

    p = Path(ref)
    candidates = [p]
    if str(ref) == p.name and p.suffix not in (".yaml", ".yml"):
        candidates.insert(0, STACK_DIR / f"{p.name}.yaml")
    for candidate in candidates:
        if candidate.is_file():
            return stack_from_dict(yaml.safe_load(candidate.read_text()) or {}, str(candidate))
    raise EvaluationError(f"no software stack {str(ref)!r}; profiles: {list_stacks()}")


def list_stacks() -> List[str]:
    return sorted(p.stem for p in STACK_DIR.glob("*.yaml"))


def op_keys(op: Op, pattern_of_group: Optional[str], kind: str) -> List[str]:
    """Profile keys for one op, most specific first (see the module docstring)."""
    keys: List[str] = []
    if pattern_of_group:
        keys.append(pattern_of_group)
    if op.kind == "vector":
        cls = {c for c, n in op.vector_ops.items() if n}
        if "rotate" in cls:
            keys.append("rope")
        if "convert" in cls and cls <= {"convert", "mul", "fma"}:
            keys.append("convert")
        keys.append(kind)
    keys += [op.kind, "default"]
    return list(dict.fromkeys(keys))


def calls_of(stack_op: StackOp, op: Op, group_ops: List[Op], layer_experts: Mapping[Any, int],
             kind_of: Any) -> float:
    """Calls of the stack's implementation for one IR op (StackOp.calls). ``group_ops``: the
    other ops of the op's fusion group; ``layer_experts``: layer -> largest matmul Op.count;
    ``kind_of(op)``: the op's structural kind."""
    n = 0
    for r in stack_op.calls:
        if isinstance(r, (int, float)):
            n = r
        elif r == "outputs":
            n = len({a.tensor.name for a in op.accesses if a.write_bytes > 0})
        elif r == "count":
            n = int(op.count)
        elif r == "layer_experts":
            n = int(layer_experts.get(op.layer, 0))
        else:                                      # split_gate_up
            two = op.kind == "matmul" and any(o.kind == "vector" and kind_of(o) == "activation" for o in group_ops)
            n = 2 if two else 0
        if n > 1:
            break
    return max(n, 1)                               # no rule gives more: one call


def qualified_keys(keys: List[str], op: Op) -> List[str]:
    """Phase- and role-specific profile keys before each plain key, most specific first:
    ``<role>.<key>@<phase>``, ``<role>.<key>``, ``<key>@<phase>``, ``<key>``, in the order of
    the declared stack_group_roles, followed by stack_roles. ``default`` takes only the phase form."""
    out: List[str] = []
    for k in keys:
        if k != "default":
            for r in (*op.stack_group_roles, *op.stack_roles):
                if r and r != k:
                    out += [f"{r}.{k}@{op.phase}", f"{r}.{k}"]
        out += [f"{k}@{op.phase}", k]
    return list(dict.fromkeys(out))


def scaled(stack_op: StackOp, traffic: Mapping[str, Mapping[str, Any]], *, indexed_levels=()) -> Dict[str, Dict[str, Any]]:
    """Traffic with reads and writes scaled by the profile's factors (copies; input untouched)."""
    out: Dict[str, Dict[str, Any]] = {}
    for lname, per in traffic.items():
        out[lname] = {}
        for t, tr in per.items():
            gathers = tr.gather_reads
            if gathers and lname in indexed_levels:
                gathers = tuple((row, extent * stack_op.read_factor) for row, extent in gathers)
            out[lname][t] = dataclasses.replace(tr, read_bytes=tr.read_bytes * stack_op.read_factor,
                                                write_bytes=tr.write_bytes * stack_op.write_factor, gather_reads=gathers)
    return out

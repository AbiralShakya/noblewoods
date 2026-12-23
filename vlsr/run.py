"""Build and evaluate workload points from hardware, model and scenario inputs.

Hardware definitions can be loaded by name or path with optional patches and
dotted-path overrides. Model definitions can come from model dimensions or a
serialized operator table. The sweep API evaluates combinations of the same
inputs and records a refusal for each point it cannot evaluate.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import datetime as _dt
import itertools
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from vlsr.gpu_sampler import serving_source
from vlsr.released_formats import for_chip
from vlsr.evaluate import (EvaluationError, Report, apply_overrides, evaluate, git_info, hardware_sources,
                                 sensitivity, tool_versions)
from vlsr.ir import Access, FORMAT_BITS, Op, Parallelism, Precision, Scenario, Tensor, Workload, ordered_spans
from vlsr.ir import RotaryTable, SoftmaxReduction
from vlsr.presets import HW_DIR, resolve_hardware_path
from vlsr.spec import HardwareSpec, hardware_from_dict, load_mapping_file

WORKLOAD_FORMAT = "vlsr.workload/1"
_INFERENCE_FORMATS = ("weights", "activations", "kv_cache", "compute", "state")


# ======================================================================================
# Hardware
# ======================================================================================

def _merge(base: Any, patch: Any, compose: bool = False) -> Any:
    """Deep-merge ``patch`` into ``base``: dicts key by key (a ``null`` value deletes the key),
    lists of named entries by ``name`` (``_delete: true`` removes the entry), anything else
    replaced.

    ``compose``: ``base`` is itself a patch (see :func:`compose_patches`), so deletions are kept
    as markers (``null``, ``{name, _delete: true}``) for the preset they will be applied to,
    replacing what the earlier patch said about that key or entry. Without it the markers are
    applied, and dropped where ``base`` has nothing to delete, also inside keys the patch adds.
    A deletion followed by a new value composes to a replacement (``{"_replace": value}`` for a
    key, ``_replace: true`` on a named entry): applied, it replaces the preset's value instead of
    merging into it, exactly as applying the two patches in order does."""
    if isinstance(patch, dict) and set(patch) == {"_patch_sequence"}:
        for step in patch["_patch_sequence"]:
            base = _merge(base, step, compose)
        return base
    if isinstance(patch, dict) and not isinstance(base, dict):
        base = {} if not compose or base is None else base
        if not isinstance(base, dict):
            return copy.deepcopy(patch)
    if isinstance(base, dict) and isinstance(patch, dict):
        attachment = patch.get("attachment", base.get("attachment"))
        if _is_replace(attachment):
            attachment = attachment["_replace"]
        if not compose and "attachment" in base and attachment != base["attachment"]:
            # Physical evidence and media declarations belong to their original attachment.
            base = base.copy()
            base.pop("endpoint_characterization", None)
            base.pop("fiber_type", None)
        out = dict(base)
        for k, v in patch.items():
            if v is None:
                if compose:
                    out[k] = None
                else:
                    out.pop(k, None)
                continue
            if _is_replace(v) and not compose:        # a composed delete-then-set: the new value only
                out[k] = _merge(None, v["_replace"])
                continue
            if compose and k in base and base[k] is None:
                out[k] = {"_replace": copy.deepcopy(v)}   # deleted, then given again: replace the preset's
                continue
            if compose and _is_replace(base.get(k)):
                out[k] = v if _is_replace(v) else {"_replace": _merge(base[k]["_replace"], v, compose)}
                continue
            out[k] = _merge(base.get(k), v, compose)
        return out
    named = isinstance(patch, list) and all(isinstance(x, dict) and "name" in x for x in patch)
    if named and base is None and not compose:
        base = []
    if named and isinstance(base, list) and all(isinstance(x, dict) and "name" in x for x in base):
        out = [dict(x) for x in base]
        names = [x["name"] for x in out]
        for p in patch:
            i = names.index(p["name"]) if p["name"] in names else None
            if p.get("_delete"):
                if compose:                       # keep the marker for the preset
                    if i is None:
                        out.append({"name": p["name"], "_delete": True})
                        names.append(p["name"])
                    else:
                        out[i] = {"name": p["name"], "_delete": True}
                elif i is not None:
                    out.pop(i)
                    names.pop(i)
                continue
            fresh = {k: v for k, v in p.items() if k != "_replace"}
            if not compose and p.get("_replace"):      # a composed delete-then-add: the new entry only
                if i is not None:
                    out[i] = _merge({}, fresh)
                else:
                    out.append(_merge({}, fresh))
                    names.append(p["name"])
            elif i is not None and not (compose and out[i].get("_delete")):
                out[i] = _merge(out[i], p, compose)
            elif i is not None:                   # deleted, then given again: replace the preset's entry
                out[i] = {**copy.deepcopy(p), "_replace": True}
            else:
                out.append(copy.deepcopy(p) if compose else _merge({}, fresh))
                names.append(p["name"])
        return out
    return copy.deepcopy(patch)


def _is_replace(v: Any) -> bool:
    return isinstance(v, dict) and set(v) == {"_replace"}


def _edits_attachment(patch: Any) -> bool:
    if isinstance(patch, dict):
        return bool({"attachment", "_patch_sequence"} & patch.keys()) or any(
            _edits_attachment(value) for value in patch.values()
        )
    return isinstance(patch, list) and any(_edits_attachment(value) for value in patch)


def compose_patches(*patches: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """One patch equal to applying the patches in order, including their deletions."""
    from vlsr.chip_names import normalize_hardware

    steps = [normalize_hardware(dict(patch)) for patch in patches if patch]
    if any(_edits_attachment(step) for step in steps):
        # Whether to drop endpoint evidence depends on the attachment at each step.
        return {"_patch_sequence": steps}

    out: Dict[str, Any] = {}
    for step in steps:
        out = _merge(out, step, compose=True)
    return out


def load_hw(ref: Union[str, Path, Mapping[str, Any]], overrides: Optional[Mapping[str, Any]] = None,
            patch: Union[None, Mapping[str, Any], Sequence[Mapping[str, Any]]] = None,
            *, retain_declaration: bool = False) -> HardwareSpec:
    """Load a preset/YAML (or an already-parsed dict), apply ``patch`` (a dict, or a list of
    dicts applied in order) then ``overrides``."""
    return _compile_hardware(_hardware_definition(ref, patch), overrides, retain_declaration=retain_declaration)


def _hardware_definition(ref, patch=None):
    from vlsr.chip_names import normalize_hardware
    from vlsr.design import _hardware, _read_mapping

    if isinstance(ref, Mapping):
        d = _hardware(dict(ref), Path.cwd())
    else:
        path = resolve_hardware_path(ref).resolve()
        d = _hardware(_read_mapping(path, check_finite=False), path.parent, frozenset({path}))
    for p in ([patch] if isinstance(patch, Mapping) else list(patch or [])):
        p = normalize_hardware(dict(p))
        if d.get("format") in ("vlsr.rates/1", "vlsr.fabric/1"):
            from vlsr.rate_evidence import merge_rate_patch, resolve_documents

            d = merge_rate_patch(d, resolve_documents(p, Path.cwd()), _merge)
        else:
            d = _merge(d, p)
    return d


def _compile_hardware(d, overrides, *, retain_declaration=False):
    if d.get("format") == "vlsr.fabric/1" and overrides:
        from vlsr.evaluate import apply_fabric_overrides

        return apply_fabric_overrides(d, overrides, retain_declaration=retain_declaration)
    hw = hardware_from_dict(d)
    if retain_declaration and d.get("format") == "vlsr.fabric/1":
        hw = dataclasses.replace(hw, meta={**hw.meta, "fabric_declaration": d})
    if overrides:
        hw = apply_overrides(hw, overrides)
    return hw


# ======================================================================================
# Workloads: op-table JSON
# ======================================================================================

def workload_to_dict(wl: Workload) -> Dict[str, Any]:
    if wl.expert_program:
        raise ValueError("workload.build.expert_routing: use the model and routing config to reproduce dynamic calls")
    tensors = wl.tensors()

    def access_dict(access):
        previous = tensors.setdefault(access.tensor.name, access.tensor)
        if previous != access.tensor:
            raise ValueError(f"tensor {access.tensor.name!r} declared twice with different specs")
        d = {"tensor": access.tensor.name, "read_bytes": access.read_bytes, "write_bytes": access.write_bytes}
        if access.operand_bytes is not None:
            d["operand_bytes"] = access.operand_bytes
        return d

    ops = []
    for op in wl.ops:
        d = {f.name: getattr(op, f.name) for f in dataclasses.fields(op)
             if f.name not in ("accesses", "vector_extra_accesses")}
        d["accesses"] = [access_dict(a) for a in op.accesses]
        if op.vector_extra_accesses:
            d["vector_extra_accesses"] = [access_dict(a) for a in op.vector_extra_accesses]
        for key in ("vector_conversions", "vector_implementation", "vector_storage_lowered", "vector_rms_norm",
                    "matrix_emulated_format"):
            if not d[key]:
                del d[key]
        if op.softmax_reduction is not None:
            d["softmax_reduction"] = dataclasses.asdict(op.softmax_reduction)
            if op.softmax_reduction.queries_per_head is None:
                d["softmax_reduction"].pop("queries_per_head")
        else:
            del d["softmax_reduction"]
        for k in ("deps", "stack_roles", "stack_group_roles"):
            d[k] = list(d[k])
        if op.vector_dependency:
            d["vector_dependency"] = list(op.vector_dependency)
        else:
            del d["vector_dependency"]
        if op.vector_schedule is None:
            del d["vector_schedule"], d["vector_accesses"]
        else:
            d["vector_accesses"] = [{key: value for key, value in dataclasses.asdict(access).items()
                                     if key not in ("value_stride_bytes", "packed_fmt", "group_offsets_bytes") or value is not None}
                                    for access in op.vector_accesses]
        if op.rotary_table is None:
            del d["rotary_table"]
        else:
            d["rotary_table"] = dataclasses.asdict(op.rotary_table)
        if op.ordered_spans:
            d["ordered_spans"] = [dataclasses.asdict(span) for span in op.ordered_spans]
        else:
            del d["ordered_spans"]
        ops.append(d)
    return {"format": WORKLOAD_FORMAT, "name": wl.name, "phase": wl.phase, "batch": wl.batch,
            "seq_len": wl.seq_len, "tokens_per_step": wl.tokens_per_step, "meta": dict(wl.meta),
            "tensors": [{key: value for key, value in dataclasses.asdict(t).items()
                         if (key != "address_index" or value)
                         and (key != "rotary_position_range" or value is not None)} for t in tensors.values()], "ops": ops}


def workload_from_dict(d: Mapping[str, Any]) -> Workload:
    if "ops" not in d or "tensors" not in d:
        raise ValueError("op-table JSON needs 'tensors' and 'ops' (see vlsr.run.workload_to_dict)")
    tfields = {f.name for f in dataclasses.fields(Tensor)}
    tensors: Dict[str, Tensor] = {}
    for t in d["tensors"]:
        unknown = set(t) - tfields
        if unknown:
            raise ValueError(f"tensor {t.get('name')!r}: unknown fields {sorted(unknown)}")
        tensors[t["name"]] = Tensor(**t)

    def accesses(rows, op_name):
        out = []
        for row in rows:
            if row["tensor"] not in tensors:
                raise ValueError(f"op {op_name!r} accesses undeclared tensor {row['tensor']!r}")
            ob = row.get("operand_bytes")
            out.append(Access(tensors[row["tensor"]], float(row.get("read_bytes", 0.0)),
                              float(row.get("write_bytes", 0.0)), None if ob is None else float(ob)))
        return tuple(out)

    ofields = {f.name for f in dataclasses.fields(Op)}
    ops = []
    for o in d["ops"]:
        o = dict(o)
        unknown = set(o) - ofields
        if unknown:
            raise ValueError(f"op {o.get('name')!r}: unknown fields {sorted(unknown)}")
        for key in ("accesses", "vector_extra_accesses"):
            if key in o:
                o[key] = accesses(o[key], o["name"])
        if "deps" in o:
            o["deps"] = tuple(o["deps"])
        if "ordered_spans" in o:
            o["ordered_spans"] = ordered_spans(o["ordered_spans"])
        if "vector_dependency" in o:
            chain = o["vector_dependency"]
            if not isinstance(chain, list) or not all(isinstance(cls, str) for cls in chain):
                raise ValueError(f"op {o['name']!r}: vector_dependency must be a list of vector classes")
            o["vector_dependency"] = tuple(chain)
        if o.get("softmax_reduction") is not None:
            reduction = o["softmax_reduction"]
            if not isinstance(reduction, dict) or set(reduction) - {f.name for f in dataclasses.fields(SoftmaxReduction)}:
                raise ValueError(f"op {o['name']!r}: invalid softmax_reduction fields")
            o["softmax_reduction"] = SoftmaxReduction(**reduction)
        if "rotary_table" in o:
            table = o["rotary_table"]
            if (not isinstance(table, dict) or set(table) != {f.name for f in dataclasses.fields(RotaryTable)}
                or not isinstance(table["heads"], (tuple, list))):
                raise ValueError(f"op {o['name']!r}.rotary_table has invalid fields")
            o["rotary_table"] = RotaryTable(**{**table, "heads": tuple(table["heads"])})
        if "vector_accesses" in o:
            from vlsr.ir import VectorAccess

            field = f"op {o.get('name')!r}.vector_accesses"
            views = o["vector_accesses"]
            if not isinstance(views, list) or any(not isinstance(a, dict)
                or not {"index", "direction", "projection"} <= set(a)
                or set(a) - {field.name for field in dataclasses.fields(VectorAccess)} for a in views):
                raise ValueError(f"{field} needs a list of records containing index, direction and projection")
            o["vector_accesses"] = tuple(VectorAccess(**access) for access in views)
        op = Op(**o)
        if op.vector_schedule is not None:
            bindings = {(access.index, access.direction): access for access in op.vector_accesses}
            path = f"op {op.name!r}.vector_accesses"
            if any(type(size) is not int or size <= 0 for size in (op.m, op.n, op.count)):
                raise ValueError(f"{path} needs positive integer m, n and count extents")
            for index, access in enumerate(op.accesses):
                for direction, size in (("read", access.read_bytes), ("write", access.write_bytes)):
                    if not size:
                        continue
                    binding = bindings.pop((index, direction), None)
                    if binding is None:
                        raise ValueError(f"{path} is missing the {direction} projection for access {index}")
                    projection = () if binding.projection == "scalar" else binding.projection
                    points = math.prod(getattr(op, axis) for axis in projection) * op.count
                    packed = binding.values_per_index * FORMAT_BITS[access.tensor.fmt] / 8
                    expected = points * packed
                    if size != expected:
                        raise ValueError(f"{path} {direction} {index} projects {expected:g} B but declares {size:g} B")
                    end = max(start + length for start, length in binding.byte_ranges(points, packed))
                    if end > access.tensor.bytes:
                        raise ValueError(f"{path} {direction} {index} of {access.tensor.name!r} ends at {end:g} B "
                                         f"beyond its {access.tensor.bytes:g} B extent")
            if bindings:
                raise ValueError(f"{path} names an absent directional access")
        ops.append(op)
    wl = Workload(name=d["name"], phase=d["phase"], batch=int(d["batch"]), seq_len=int(d["seq_len"]),
                  tokens_per_step=int(d["tokens_per_step"]), ops=ops, meta=dict(d.get("meta", {})))
    wl.fusion_group_kinds()
    return wl


def save_workload(wl: Workload, path: Union[str, Path]) -> None:
    Path(path).write_text(json.dumps(workload_to_dict(wl), indent=1))


def is_op_table(ref: Union[str, Path]) -> bool:
    p = Path(str(ref))
    if not (p.is_file() and p.suffix == ".json"):
        return False
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError:
        return False
    return isinstance(d, dict) and "ops" in d and "tensors" in d


# ======================================================================================
# Scenarios and model workloads
# ======================================================================================

def make_scenario(phase: str, batch: int, seq_len: int,
                  precision: Optional[Mapping[str, str]] = None, parallelism: Optional[Mapping[str, int]] = None,
                  optimizer: Optional[str] = None) -> Scenario:
    """A Scenario; phase, batch and seq_len have no defaults. Unstated precision fields stay None
    ("take it from the model"), resolved and recorded by the workload builders."""
    return Scenario(phase=phase, batch=int(batch), seq_len=int(seq_len), precision=Precision(**dict(precision or {})),
                    parallelism=Parallelism(**{k: int(v) for k, v in dict(parallelism or {}).items()}),
                    optimizer=optimizer)


def expand_scenarios(spec: Mapping[str, Any]) -> List[Scenario]:
    """One scenario dict with list-valued batch/seq_len -> the cartesian product. phase, batch and
    seq_len must be stated (no default scenario)."""
    missing = [k for k in ("phase", "batch", "seq_len") if k not in spec]
    if missing:
        raise ValueError(f"scenario {dict(spec)} must state {missing} (there is no default scenario)")
    batches, seqs = spec["batch"], spec["seq_len"]
    batches = batches if isinstance(batches, (list, tuple)) else [batches]
    seqs = seqs if isinstance(seqs, (list, tuple)) else [seqs]
    return [make_scenario(spec["phase"], b, s, spec.get("precision"), spec.get("parallelism"),
                          spec.get("optimizer")) for b in batches for s in seqs]


def scenario_dict(sc: Scenario) -> Dict[str, Any]:
    return dataclasses.asdict(sc)


# BuildOptions fields with their own CLI flag; any other field goes through --build KEY=VALUE.
BUILD_FLAGS = {"gdn_chunk_size": "--gdn-chunk-size N", "muon_ns_iterations": "--muon-ns-iterations N",
               "attention_impl": "--attention-impl skip_masked|dense_masked"}


def build_options(stated: Optional[Mapping[str, Any]] = None, *, base_dir: Optional[Path] = None) -> Any:
    """``workloads.builders.BuildOptions`` from a ``build:`` mapping (CLI flags or experiment YAML).
    Unknown keys raise; ``expert_probs`` may be a JSON/YAML file path ({layer: [P(expert)]})."""
    from workloads.builders import BuildOptions

    stated = dict(stated or {})
    names = sorted(f.name for f in dataclasses.fields(BuildOptions))
    unknown = sorted(set(stated) - set(names))
    if unknown:
        raise ValueError(f"unknown build option(s) {unknown}; workloads.builders.BuildOptions has {names}")
    from workloads.expert_routing import FIELD, PROBS, layer_map

    def read_routing(path, field):
        from vlsr.design import _read_mapping

        if not isinstance(path, (str, Path)) or not str(path):
            raise ValueError(f"{field}: expected a file path")
        try:
            return _read_mapping((base_dir or Path.cwd()) / path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{field}: {exc}") from None

    if isinstance(stated.get("expert_probs"), (str, Path)):
        contents = read_routing(stated["expert_probs"], PROBS)
        stated["expert_probs"] = layer_map(contents, PROBS, legacy=True)
    for key, field in (("expert_probs", PROBS), ("expert_routing", FIELD)):
        if key in stated and stated[key] is None:
            raise ValueError(f"{field}: omit the field or provide routing data")
    routing = stated.get("expert_routing")
    if isinstance(routing, Mapping) and "file" in routing:
        if {"layers", "default"} & routing.keys():
            raise ValueError(f"{FIELD}.file: choose a file or inline layers/default")
        contents = read_routing(routing["file"], f"{FIELD}.file")
        if unknown := sorted(set(contents) - {"layers", "default"}, key=str):
            raise ValueError(f"{FIELD}.file.{unknown[0]}: expected layers and/or default")
        stated["expert_routing"] = {**{k: v for k, v in routing.items() if k != "file"}, **contents}
    return BuildOptions(**stated)


def build_hint(message: str) -> str:
    """The builder's 'needs BuildOptions.<field>' error, plus how to pass that field."""
    fields = list(dict.fromkeys(re.findall(r"BuildOptions\.(\w+)", message)))
    if not fields:
        return message
    how = [f"{BUILD_FLAGS.get(f, f'--build {f}=VALUE')} on vlsr run / calibrate / sweep, or "
           f"build: {{{f}: VALUE}} in the experiment YAML" for f in fields]
    return f"{message}. Pass {'; '.join(how)}"


def _stated_build(build: Mapping[str, Any]) -> Dict[str, Any]:
    """JSON-able record of the stated build options (measured routing summarized)."""
    return {k: (v if k != "expert_probs" or isinstance(v, (str, Path)) or v is None else "measured (given inline)")
            for k, v in dict(build).items()}


def _fixed_precision(table):
    """Check declared precision policies against the formats used for their IR roles."""
    roles = {"weight": "weights", "embedding_table": "weights", "activation": "activations",
             "kv_cache": "kv_cache", "recurrent_state": "state"}
    formats = {role: set() for role in _INFERENCE_FORMATS}
    if table.phase in ("train", "train_fwd", "train_bwd", "optimizer"):
        roles.update(dict.fromkeys(("master_weight", "gradient", "optimizer_state"), "optimizer"))
        formats["optimizer"] = set()
    for tensor in table.tensors().values():
        if tensor.cls in roles:
            formats[roles[tensor.cls]].add(tensor.fmt)
    matmuls = [op for op in table.ops if op.kind == "matmul"]
    # An optimizer-only table's vector ops use optimizer precision and its
    # activation-class buffers are scratch for the update.
    vectors = [op for op in table.ops if op.kind == "vector"] if table.phase != "optimizer" else []
    formats["compute"] = {op.compute_fmt for op in matmuls or vectors}
    if table.phase == "optimizer":
        formats["activations"].clear()
    # Projection compute can differ from attention and vector compute. The model's
    # compute policy describes GEMMs with weight operands when those are present.
    projection_formats = {
        op.compute_fmt for op in matmuls
        if any(roles.get(a.tensor.cls) == "weights" and (a.read_bytes or a.operand_bytes)
               for a in op.accesses)
    }
    metadata = table.meta.get("precision", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("operation table meta.precision must be a mapping")
    for role, choices in formats.items():
        value = metadata.get(role)
        value = value.get("value") if isinstance(value, Mapping) else value
        if isinstance(value, str) and value in FORMAT_BITS:
            actual = projection_formats if role == "compute" and projection_formats else choices
            # Auxiliary tensors can legitimately use other formats, and metadata
            # can state a policy for a role this table does not exercise.
            if actual and value not in actual:
                raise ValueError(f"operation table meta.precision.{role}={value!r} disagrees with the operation "
                                 f"table's {', '.join(sorted(actual))} for that role")
            formats[role] = {value}
    return formats


def _declared_ref(ref: Union[str, Path], root: Path, kind: str, *,
                  named: Optional[Union[str, Path]] = None) -> str:
    path = root / Path(ref).expanduser()
    if path.exists():
        return str(path)
    if named is not None:
        return str(named)
    raise FileNotFoundError(f"{kind} file {str(ref)!r} does not exist at {path}")


def _resolve_runtime_files(options: Dict[str, Any], root: Path) -> None:
    stack = options.get("stack")
    if isinstance(stack, str):
        from vlsr.stacks import list_stacks

        options["stack"] = _declared_ref(stack, root, "software stack", named=stack if stack in list_stacks() else None)
    link_activity = options.get("link_activity")
    if isinstance(link_activity, str):
        options["link_activity"] = _declared_ref(
            link_activity, root, "link activity", named="derived" if link_activity == "derived" else None)
    link_miller = options.get("link_miller")
    if isinstance(link_miller, str):
        options["link_miller"] = _declared_ref(
            link_miller, root, "link Miller factor", named="derived" if link_miller == "derived" else None)


class ModelSource:
    """A model reference resolved once (config loaded once), built per scenario with the stated
    ``build`` options (``workloads.builders.BuildOptions`` fields; op-table models take none)."""

    def __init__(self, ref: str, revision: Optional[str] = None, build: Optional[Mapping[str, Any]] = None,
                 *, base_dir: Optional[Path] = None) -> None:
        self.ref = str(ref)
        self.base_dir = base_dir
        self.revision = revision
        self.build = dict(build or {})
        self._options: Any = None
        self.fixed: Optional[Workload] = None
        self.fixed_precision: Dict[str, set] = {}
        self.cfg = None
        self.widened: Tuple[str, ...] = ()       # released formats the chip does not multiply (vlsr.released_formats)
        self._read_hub_reference()
        if base_dir is not None:
            from workloads.hf import is_hub_repo_id

            self.ref = _declared_ref(self.ref, base_dir, "model", named=self.ref if is_hub_repo_id(self.ref) else None)
        path = self.local_path
        if is_op_table(path):
            for key in ("expert_probs", "expert_routing"):
                if key in self.build:
                    raise ValueError(f"workload.build.{key}: use a model configuration to build expert routing")
            self.fixed = workload_from_dict(json.loads(path.read_text()))
            self.fixed_precision = _fixed_precision(self.fixed)
            self.fixed.meta.setdefault("source", {"op_table": str(path.resolve())})

    def _read_hub_reference(self) -> None:
        """Split a Hub link or ``org/repo@revision`` into the repository id and the revision it names."""
        from workloads.hub import HubReferenceError, looks_like_url, parse_hub_reference

        url = looks_like_url(self.ref)
        if not url and ("@" not in self.ref or self.local_path.exists()):
            return
        try:
            repo_id, revision = parse_hub_reference(self.ref)
        except HubReferenceError:
            if url:
                raise
            return          # a file name with an @ in it, reported as missing
        if revision is not None and self.revision not in (None, revision):
            raise HubReferenceError(f"{self.ref} already names a revision, and workload.revision names another")
        self.ref, self.revision = repo_id, self.revision or revision

    @property
    def local_path(self) -> Path:
        path = Path(self.ref).expanduser()
        return self.base_dir / path if self.base_dir is not None else path

    @property
    def is_fixed(self) -> bool:
        return self.fixed is not None

    def model_config(self, *, training=False):
        """Resolve and cache the model config, including its pinned revision."""
        if self.fixed is not None:
            raise ValueError("an operation table has no model config")
        if self.cfg is None:
            from vlsr.split_step import current
            from workloads.hf import HubCacheMiss, load_config

            training = training and current() is None      # that check knows one head width; each family's parser checks its own

            try:
                self.cfg = load_config(self.ref, revision=self.revision, base_dir=self.base_dir,
                                       routed=self.build.get("expert_routing") is not None, training=training)
            except HubCacheMiss as e:
                raise HubCacheMiss(f"workload.model {self.ref!r} (workload.revision "
                                   f"{self.revision or 'main'!r}) cannot be read offline: {e}") from None
        return self.cfg

    def workload(self, scenario: Optional[Scenario], *, training_local_group=None) -> Workload:
        from vlsr.fixed_plan import product_decision

        key = ("model workload", self.local_path, self.revision, repr(self.build), scenario, training_local_group, *self.widened)
        return product_decision(key, lambda: self._build_workload(scenario, training_local_group), immutable=True)

    def _build_workload(self, scenario, training_local_group):
        if self.fixed is not None:
            return self.fixed
        try:
            from workloads.builders import build_workload
        except ImportError as e:
            raise EvaluationError(
                f"--model {self.ref!r} needs workloads.hf.load_config and workloads.builders.build_workload "
                f"({e}); pass an op-table JSON instead") from e
        cfg = self.model_config()
        if self._options is None:
            self._options = build_options(self.build, base_dir=self.base_dir)
        from vlsr.split_step import current

        edit = current()                    # one rank of a split, or released formats: only where vlsr.split_step asked
        try:
            wl = (build_workload(cfg, scenario, self._options, _training_local_group=training_local_group) if edit is None else
                  edit.make(cfg, scenario, self._options, training_local_group))
        except ValueError as e:
            if "BuildOptions." in str(e):
                raise EvaluationError(build_hint(str(e))) from e
            raise
        wl.meta["build_options_stated"] = _stated_build(self.build)
        wl.meta.setdefault("scenario", scenario_dict(scenario))
        if "parallelism" not in wl.meta:
            wl.meta["parallelism"] = dataclasses.asdict(scenario.parallelism)
        from vlsr.ideas import edited

        return edited(wl)                   # the step as an idea changes it: only inside vlsr.ideas.compare


# ======================================================================================
# Run / sweep
# ======================================================================================

def provenance_block(hws: Mapping[str, HardwareSpec], config: Any = None) -> Dict[str, Any]:
    return {"git": git_info(), "tools": tool_versions(),
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "hardware_sources": {k: hardware_sources(v) for k, v in hws.items()}, "config": config}


def _selected_mapper_ops(wl, n):
    seen: Dict[Any, int] = {}
    for i, op in enumerate(wl.ops):
        if op.kind != "matmul" or not (op.m and op.n and op.k):
            continue
        key = (op.m, op.n, op.k, op.count, op.compute_fmt)
        if key not in seen or op.flops > wl.ops[seen[key]].flops:
            seen[key] = i
    return sorted(seen.values(), key=lambda i: -wl.ops[i].flops)[:int(n)]


def _mapping_observer(chosen, observations):
    selected = set(chosen)

    def observe(index, unit, op, result, used_mapper, fallback):
        if index in selected:
            observations[index] = (unit, op, result, used_mapper, fallback)

    return observe


def _compute_only(result):
    return result.compute_cycles if result.includes_memory_time else result.cycles


def _comparison_ratios(row, reference, mapper):
    if any(row[f"{name}_status"] == "fallback" for name in (reference, mapper)):
        row["status"] = "fallback"
        return
    if row[f"{reference}_used_mapper"] == row[f"{mapper}_used_mapper"]:
        row["status"] = "same mapper"
        return
    c0, c1 = (row[f"{name}_compute_cycles"] for name in (reference, mapper))
    if not c0 or c1 is None:
        row["status"] = "compute-only cycles unavailable"
        return
    w0, w1 = (row[f"{name}_cycles_with_memory"] for name in (reference, mapper))
    row.update(status="compared", cycle_ratio=c1 / c0,
               cycle_ratio_with_memory=w1 / w0 if w0 and w1 is not None else None)


def _evaluated_mapper_rows(hw, wl, mapper, chosen, options, primary=None):
    """Use the selected per-op mappings and their evaluated kernel ledger."""
    from vlsr.evaluate import HZ_PER_GHZ

    if primary is not None:
        report, observations = primary
    else:
        observations = {}
        observe = _mapping_observer(chosen, observations)
        opts = dict(options, provenance=False, assumption_sensitivity=False, _mapping_observer=observe)
        if mapper is not None:
            opts["mapper"] = mapper
        try:
            report, _ = run_point(hw, wl, opts)
        except TimeoutError:
            raise  # A host hang guard stopped a tool: no row can be published.
        except (EvaluationError, OSError, ValueError) as exc:
            return None, {index: {"error": f"{type(exc).__name__}: {exc}"} for index in chosen}

    kernels = {name: kernel for kernel in report.ops for name in (kernel.ops or [kernel.name])}
    rows = {}
    for index in chosen:
        if index not in observations:
            rows[index] = {"error": "no mapping selected by the evaluator for this operation"}
            continue
        unit, op, result, used_mapper, fallback = observations[index]
        kernel = kernels[op.name]
        fused = kernel.kind == "fused"
        native_group = fused and bool(kernel.tile_plans)
        rows[index] = {
            "unit": unit.name,
            "fmt": op.compute_fmt,
            "used_mapper": used_mapper,
            "status": "fallback" if fallback else "native" if kernel.tile_plans else "mapped",
            "fallback_reason": fallback,
            "cycles": result.cycles,
            "compute_cycles": _compute_only(result),
            "cycles_with_memory": None if fused else kernel.time_s * kernel.clock_factor * unit.freq_ghz * HZ_PER_GHZ,
            "utilization": None if native_group else result.utilization,
            "traffic_scope": "mapper member" if fused else "evaluated kernel",
            "bytes_by_level": ({level: sum(traffic.bytes for traffic in tensors.values())
                                for level, tensors in result.accesses.items()} if fused else kernel.bytes_by_level),
        }
        if not report.feasible:
            rows[index]["model_scope"] = "rejected model"
    return report, rows


def _mapper_arm(report: Optional[Report]) -> Dict[str, Any]:
    if report is None:
        return {"feasible": None, "infeasibility_reasons": []}
    return {"feasible": report.feasible, "infeasibility_reasons": list(report.infeasibility_reasons)}


def verify_mapper(hw: HardwareSpec, wl: Workload, mapper: str, n: int, reference: Optional[str] = "analytic",
                  options: Optional[Mapping[str, Any]] = None, cache: Optional[Dict[Any, Any]] = None,
                  *, _primary=None) -> Dict[str, Any]:
    """Compare evaluated mappings for the ``n`` largest distinct matmul shapes.

    A reference of ``None`` uses the configured mapper. Both arms use the full
    workload and the same evaluation options. Ratios use candidate/reference
    compute-only cycles or, for unfused kernels, evaluated duration in cycles
    at each arm's effective clock. A fused row shows the mapper member traffic.
    Rejected arms retain diagnostic measurements and are excluded from ratios.

    Unavailable mappers and evaluation errors are recorded in the check. The
    legacy ``cache`` parameter is accepted for compatibility.
    """
    from vlsr.mappers import is_available

    opts = dict(options or {})
    opts.pop("marginal", None)
    if reference is None and isinstance(opts.get("mapper"), str):
        reference = opts["mapper"]
    ref_name = reference or "configured"
    arms = {"reference": _mapper_arm(_primary[0] if _primary is not None else None), "candidate": _mapper_arm(None)}
    out: Dict[str, Any] = {"mapper": mapper, "reference": ref_name, "requested": int(n), "arms": arms, "shapes": []}
    for name in (mapper, reference):
        if name is not None and not is_available(name):
            out["status"] = f"{name} is not installed here: no spot-check"
            return out
    if mapper == reference:
        out["status"] = f"both sides use {mapper}: no spot-check"
        return out
    chosen = _selected_mapper_ops(wl, n)

    if chosen:
        ref_report, reference_rows = _evaluated_mapper_rows(hw, wl, reference, chosen, opts, primary=_primary)
        candidate_report, mapper_rows = _evaluated_mapper_rows(hw, wl, mapper, chosen, opts)
        arms.update(reference=_mapper_arm(ref_report), candidate=_mapper_arm(candidate_report))
        infeasible = any(arm["feasible"] is False for arm in arms.values())
        for index in chosen:
            op = wl.ops[index]
            r0, r1 = reference_rows[index], mapper_rows[index]
            row = {"op": op.name, "shape": [op.count, op.m, op.n, op.k]}
            out["shapes"].append(row)
            for name, side in ((ref_name, r0), (mapper, r1)):
                row.update({f"{name}_{key}": value for key, value in side.items()
                            if key not in ("unit", "fmt") and (key != "fallback_reason" or value is not None)})
            if infeasible:
                row["status"] = "infeasible"
            errors = [f"{name}: {side['error']}" for name, side in ((ref_name, r0), (mapper, r1))
                      if "error" in side]
            if errors:
                row["error"] = "; ".join(errors)
                continue
            row.update(unit=r1["unit"], fmt=r1["fmt"])
            if not infeasible:
                _comparison_ratios(row, ref_name, mapper)
    out["basis"] = ("cycle_ratio: selected compute-only cycles; cycle_ratio_with_memory: evaluated unfused "
                    "kernel duration in cycles at its effective clock; bytes_by_level: evaluated kernel "
                    "traffic (per-operation mapper traffic for fused kernels)")
    return _finish_mapper_check(out)


def _finish_mapper_check(out: Dict[str, Any]) -> Dict[str, Any]:
    shapes = out["shapes"]
    compared = [row for row in shapes if row.get("status") == "compared"]
    ratios = [row["cycle_ratio"] for row in compared if row.get("cycle_ratio")]
    if ratios:
        out["geomean_cycle_ratio"] = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        out["max_abs_log_ratio"] = max(abs(math.log(x)) for x in ratios)
    out["status"] = (f"checked {len(compared)} shapes" if len(compared) == len(shapes)
                     else f"checked {len(compared)} of {len(shapes)} selected shapes")
    return out


def run_point(hw: HardwareSpec, wl: Workload, options: Optional[Mapping[str, Any]] = None,
              sens: Union[None, bool, Mapping[str, Any]] = None, *,
              cache_sensitivity=False) -> Tuple[Report, Optional[Dict[str, Any]]]:
    opts = dict(options or {})
    opts.pop("allow_mixed_terms", None)          # a sweep / Pareto setting, not an evaluate() option
    la = opts.get("link_activity")
    if isinstance(la, str):
        from vlsr.default_assumptions import use_default
        from vlsr.derivations import link_activity as _la

        table = _la.table_from_json(_la.JSON_PATH if la == "derived" else Path(la))
        activity = _la.activity_map(wl, table)
        if la == "derived":
            basis = ("Software bit-transition probes provide a nominal value for this tensor class and format. "
                     "A matching payload, packing and line-code trace is needed to qualify transfer to this workload.")
            activity = {tensor.name: use_default(f"workload.link_activity.{tensor.cls}.{tensor.fmt}",
                                                 activity[tensor.name], "fraction", basis,
                                                 relative_sensitivity=True, bounds=(0, 1), conditional=True)
                        for tensor in wl.tensors().values() if tensor.name in activity}
        opts["link_activity"] = activity
    lm = opts.get("link_miller")
    if isinstance(lm, str):
        # opt-in: each tensor's measured energy Miller factor by class, format and lane arrangement
        # (vlsr/derivations/link_coupling.py); unmeasured ones stay at the link's own factor
        from vlsr.derivations import link_coupling as _lc

        opts["link_miller"] = _lc.miller_map(wl, _lc.table_from_json(_lc.JSON_PATH if lm == "derived" else Path(lm)))
    from vlsr.mappers.input_evidence import check as check_mapping_inputs, input_policy

    from vlsr.mappers.program_search import price_program
    from vlsr.mappers.schedule_search import options_of

    mapper_opts = opts.get("mapper_options") or {}
    mapping_input_policy = input_policy(mapper_opts)
    schedule_search, _ = options_of(mapper_opts)

    from vlsr.lookup_tables import charge, off_chip, served, without_reads

    def evaluate_selected(evaluator):
        def price(workload):
            report = price_program(evaluator, hw, workload, opts, schedule_search)
            if mapping_input_policy:
                check_mapping_inputs(hw, workload, report, mapping_input_policy)
            return report
        return served(price, hw, wl, opts)

    settings = None
    if "marginal" in opts:
        from vlsr.marginal import analyze, marginal_options

        settings = marginal_options(opts.pop("marginal"))
    if settings is not None or (cache_sensitivity and any(level.kind == "cache" for level in hw.memory)):
        from vlsr.fixed_plan import capture_plan

        captures = {}

        def capture(hardware, workload, **options):
            report, plan = capture_plan(hardware, workload, **options)
            captures[id(report)] = plan
            return report

        rep, reads = evaluate_selected(capture)
        plan = captures[id(rep)]
        if settings is not None:
            from vlsr.marginal_steps import sweep_purchases

            rep.marginal_value = analyze(plan, rep, settings,
                                         purchases=lambda config: sweep_purchases(plan, rep, config))
        if cache_sensitivity and rep.hardware_cache:
            from vlsr.cache_traffic import add_cache_sensitivity

            add_cache_sensitivity(plan, rep)
    else:
        rep, reads = evaluate_selected(evaluate)
    if reads:
        rep = charge(rep, reads, hw)
        wl = without_reads(off_chip(wl, "host")[0])            # the step the chip ran, for the sensitivities below
    s = None
    if sens:
        opts.pop("_mapping_observer", None)
        sp = dict(sens) if isinstance(sens, Mapping) else {}
        from vlsr.fixed_plan import isolated_diagnostic

        s = isolated_diagnostic(sensitivity, hw, wl, params=sp.get("params"),
                                **({"rel": float(sp["rel"])} if "rel" in sp else {}), **opts)
    return rep, s


def check_primary_mapper(mapper, field="options.mapper"):
    """Timeloop is an independent verification backend."""
    values = mapper.values() if isinstance(mapper, Mapping) else (mapper,)
    if "timeloop" in values:
        raise ValueError(f"{field}: Timeloop is reserved for independent mapper verification")


def _run_verified_point(hw, wl, options, sens, verify):
    primary = (options or {}).get("mapper")
    if primary is None or isinstance(primary, Mapping):
        by_unit = primary or {}
        for unit in hw.compute:
            selected = by_unit.get(unit.name) or by_unit.get("*") or unit.mapper or hw.meta.get("mapper")
            check_primary_mapper(selected, f"compute unit {unit.name!r}")
    if verify is None:
        report, sensitivity_result = run_point(hw, wl, options, sens)
        return report, sensitivity_result, None
    mapper, count = verify
    observations = {}
    observer = _mapping_observer(_selected_mapper_ops(wl, count), observations)
    opts = dict(options or {}, _mapping_observer=observer)
    report, sensitivity_result = run_point(hw, wl, opts, sens)
    from vlsr.fixed_plan import isolated_diagnostic

    check = isolated_diagnostic(verify_mapper, hw, wl, mapper, count, reference=None, options=options,
                                _primary=(report, observations))
    return report, sensitivity_result, check


def _priced_run_point(declaration, overrides, wl, options, sens, verify):
    from vlsr.design_cost import cost_coverage, cost_proxy
    from vlsr.fixed_plan import product_hardware, product_repricing

    hw = product_hardware(None, lambda: _compile_hardware(declaration, overrides))
    pricing = product_repricing()
    report, sensitivity_result, mapper_check = _run_verified_point(
        hw, wl, options, None if pricing else sens, None if pricing else verify)
    installed_cost = cost_proxy(hw, report.tokens_per_s if report.feasible else None,
                                token_kind="prompt" if report.phase == "prefill" else "output")
    return {"results": report.summary(), "report_obj": report, "sensitivity": sensitivity_result,
            "mapper_check": mapper_check, "cost_proxy": installed_cost, **cost_coverage({"": hw})}


def run(hw_ref: Union[str, Path], model: str, scenarios: Sequence[Scenario],
        overrides: Optional[Mapping[str, Any]] = None, options: Optional[Mapping[str, Any]] = None,
        sens: Union[None, bool, Mapping[str, Any]] = None, revision: Optional[str] = None,
        verify: Optional[Tuple[str, int]] = None, build: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """`vlsr run`: one hardware, one model, several scenarios. Returns the JSON-able result.
    ``build``: workloads.builders.BuildOptions fields for an HF/config model."""
    from vlsr.default_assumptions import price_defaults
    from vlsr.lookup_bound import answered, lines as lookup_bound_lines
    from vlsr.marginal import marginal_options

    check_primary_mapper((options or {}).get("mapper"))
    declaration = _hardware_definition(hw_ref)
    hw = _compile_hardware(declaration, overrides)
    point_options = dict(options or {})
    marginal = marginal_options(point_options.pop("marginal", False))
    src = ModelSource(model, revision, build)
    if src.is_fixed and build:
        raise ValueError(f"--model {model!r} is an op-table JSON (a fixed workload): build options {sorted(build)} "
                         f"do not apply; rebuild the table with them")
    results = []
    reports = []
    for sc in ([None] if src.is_fixed else scenarios):
        try:
            chosen, widened = for_chip(src, sc, hw)
            wl = serving_source(chosen, sc, hw).workload(sc)
            (priced, plan), bounded = answered(lambda: price_defaults(
                _priced_run_point, declaration, overrides, wl, point_options, sens, verify, with_plan=True),
                rate=lambda found: found[0]["report_obj"].tokens_per_s)
            rep = priced["report_obj"]
            rep.warnings.extend(lookup_bound_lines(bounded))
            if widened:
                rep.warnings.append(widened)
            if marginal is not None:
                if plan.evaluations:
                    from vlsr.marginal import analyze
                    from vlsr.marginal_steps import sweep_purchases

                    evaluation = plan.evaluations[0]
                    rep.marginal_value = analyze(evaluation, rep, marginal,
                                                 purchases=lambda config: sweep_purchases(evaluation, rep, config))
                else:
                    expert, _ = run_point(hw, wl, {**point_options, "marginal": marginal})
                    rep.marginal_value = expert.marginal_value
        except (EvaluationError, ValueError) as e:      # e.g. the model does not fit: record, keep going
            from vlsr.mappers.base import CapacityError
            if isinstance(e, CapacityError) and sc is not None and not overrides:
                from vlsr.memory_advice import explain
                explain(e, src.ref, str(hw_ref), phase=sc.phase, batch=sc.batch, context=sc.seq_len,
                        precision={role: getattr(sc.precision, role) for role in ("weights", "activations", "kv_cache", "compute")})
            reports.append(None)
            results.append({"scenario": scenario_dict(sc) if sc else None, "error": f"{type(e).__name__}: {e}"})
            continue
        reports.append(rep)
        from vlsr.running_chips import running
        res = {"scenario": scenario_dict(sc) if sc else None, "report": rep.to_dict(),
               # The report's j_per_token covers the whole server a preset describes. This is the chips that run the step, as every printed headline is.
               "running_chips": running({**rep.summary(), "system_power_w": rep.system_power_w}),
               "sensitivity": priced["sensitivity"], "cost_proxy": priced["cost_proxy"],
               "cost_missing": priced["cost_missing"], "cost_unpublished": priced["cost_unpublished"]}
        if priced["mapper_check"] is not None:
            res["mapper_check"] = priced["mapper_check"]
        if priced.get("default_assumptions"):
            res["default_assumptions"] = priced["default_assumptions"]
        if "evidence_status" in priced["results"]:
            res["evidence_status"] = priced["results"]["evidence_status"]
        results.append(res)
    from vlsr.hardware_provenance import described_hardware

    for item, report in zip(results, reports):
        if report is not None:
            item["hardware_description"] = described_hardware(hw, report)
    out = {"kind": "vlsr.run/1", "hardware": hw.name, "hardware_ref": str(hw_ref), "model": model,
           "overrides": dict(overrides or {}), "options": dict(options or {}), "build": _stated_build(build or {}),
           "provenance": provenance_block({hw.name: hw}), "results": results}
    out["_reports"] = reports            # stripped before writing
    return out


def _hw_entries(items: Sequence[Any]) -> List[Dict[str, Any]]:
    out = []
    for it in items:
        if isinstance(it, str):
            it = {"ref": it}
        it = dict(it)
        it.setdefault("label", Path(str(it["ref"])).stem)
        out.append(it)
    labels = [x["label"] for x in out]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate hardware labels {labels}; give each a distinct label:")
    return out


def _model_entries(items: Sequence[Any]) -> List[Dict[str, Any]]:
    out = []
    for it in items:
        if isinstance(it, str):
            it = {"ref": it}
        it = dict(it)
        it.setdefault("label", it["ref"])
        out.append(it)
    return out


def sweep(experiment: Union[str, Path, Mapping[str, Any]], output_dir: Optional[Union[str, Path]] = None,
          write: bool = True, progress=None,
          verify: Optional[Tuple[str, int]] = None,
          build: Optional[Mapping[str, Any]] = None) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Run an experiment. Returns (result dict, path written or None).

    Matmuls use the declared compute mapper or the analytical fallback unless
    the experiment's ``options`` name one, the same for every design.
    ``verify_mapper: {mapper: timeloop, n: 3}`` (or ``verify=``) adds a per-shape spot-check of
    the sweep's matmul mapper against that mapper to each record.
    Local input paths are relative to the experiment file's directory. Prefix an
    ambiguous model file path with ``./`` to distinguish it from an HF repo ID.
    Build options: the experiment's ``build:`` block, then a model entry's own ``build:``, then
    ``build=`` (the CLI flags) override key by key."""
    if isinstance(experiment, Mapping):
        cfg = dict(experiment)
        base_dir = Path.cwd()
    else:
        cfg = load_mapping_file(experiment)
        base_dir = Path(experiment).resolve().parent

    name = cfg.get("name") or (Path(str(experiment)).stem if not isinstance(experiment, Mapping) else "experiment")
    hw_items = _hw_entries(cfg.get("hardware") or [])
    models = _model_entries(cfg.get("models") or [])
    if not hw_items or not models:
        raise ValueError("experiment needs at least one hardware and one model")
    options = dict(cfg.get("options") or {})
    check_primary_mapper(options.get("mapper"))
    _resolve_runtime_files(options, base_dir)
    build_cfg = dict(cfg.get("build") or {})

    def model_build(m: Mapping[str, Any]) -> Dict[str, Any]:
        declared = {**build_cfg, **dict(m.get("build") or {})}
        routing = declared.get("expert_probs")
        if isinstance(routing, (str, Path)) and "expert_probs" not in (build or {}):
            declared["expert_probs"] = _declared_ref(routing, base_dir, "expert probabilities")
        return {**declared, **dict(build or {})}

    sources = {m["label"]: ModelSource(m["ref"], m.get("revision"), model_build(m), base_dir=base_dir) for m in models}
    scen_specs = cfg.get("scenarios") or []
    if not scen_specs and not all(src.is_fixed for src in sources.values()):
        raise ValueError("experiment needs scenarios: (phase, batch, seq_len) for its HF/config models")
    scenarios = [s for spec in scen_specs for s in expand_scenarios(spec)]
    grid = cfg.get("sweep") or {}
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])] or [{}]
    defaults_applied = {}
    if "launch_mode" not in options:  # a property of the experiment, applied to every design
        options["launch_mode"] = defaults_applied["launch_mode"] = "eager"
    vcfg = cfg.get("verify_mapper") or {}
    if verify is not None:            # ... with an optional per-shape spot-check against e.g. Timeloop
        vcfg = {"mapper": verify[0], "n": int(verify[1])}
    verification = (vcfg["mapper"], int(vcfg.get("n", 1))) if vcfg else None
    sens = cfg.get("sensitivity") or None
    store = cfg.get("store", "summary")

    hws: Dict[str, HardwareSpec] = {}
    presets = {alias: path for path in HW_DIR.glob("*.yaml")
               for alias in (path.stem, path.name, path.with_suffix(".yml").name)}
    hardware_refs = {}
    for h in hw_items:
        ref = str(h["ref"])
        hardware_ref = _declared_ref(ref, base_dir, "hardware", named=presets.get(ref))
        hardware_refs[h["label"]] = hardware_ref
        hws[h["label"]] = load_hw(hardware_ref, overrides=h.get("overrides"), patch=h.get("patch"),
                                  retain_declaration=bool(options.get("marginal")))
    records: List[Dict[str, Any]] = []
    for h in hw_items:
        base = hws[h["label"]]
        for combo in combos:
            try:
                if combo and "fabric" in base.meta:
                    # Sweep the declared inputs. Recompile capacity, ports and geometry together.
                    hw = load_hw(hardware_refs[h["label"]], patch=h.get("patch"),
                                 overrides={**(h.get("overrides") or {}), **combo},
                                 retain_declaration=bool(options.get("marginal")))
                else:
                    hw = apply_overrides(base, combo) if combo else base
                hw_err = None
            except (KeyError, ValueError) as e:
                hw, hw_err = None, f"override does not apply: {e}"
            for m in models:
                src = sources[m["label"]]
                for sc in ([None] if src.is_fixed else scenarios):
                    rec: Dict[str, Any] = {"hardware": h["label"], "hardware_name": base.name, "model": m["label"],
                                           "scenario": scenario_dict(sc) if sc else None, "overrides": combo}
                    try:
                        if hw_err:
                            raise EvaluationError(hw_err)
                        wl = serving_source(for_chip(src, sc, hw)[0], sc, hw).workload(sc)
                        rep, s, check = _run_verified_point(hw, wl, dict(options, provenance=False),
                                                            sens, verification)
                        rec["summary"] = rep.summary()
                        if "rate_inputs" in hw.meta:
                            from vlsr.hardware_provenance import evidence_for

                            rec["input_evidence"] = evidence_for(hw, rep)
                        if "fabric" in hw.meta:
                            rec["fabric"] = hw.meta["fabric"]
                        if store == "full":
                            rec["report"] = rep.to_dict()
                        if s is not None:
                            rec["sensitivity"] = s
                        if hasattr(rep, "marginal_value"):
                            rec["marginal_value"] = rep.marginal_value
                        rec["workload_meta"] = dict(wl.meta)
                        if check is not None:
                            rec["mapper_check"] = check
                    except (EvaluationError, ValueError, FileNotFoundError) as e:   # a KeyError is a bug: raise
                        rec["error"] = f"{type(e).__name__}: {e}"
                    records.append(rec)
                    if progress:
                        progress(rec)
    out = {"kind": "vlsr.sweep/1", "name": name, "experiment": cfg, "options": options,
           "build": {m["label"]: _stated_build(model_build(m)) for m in models if not sources[m["label"]].is_fixed},
           "defaults_applied": defaults_applied, "verify_mapper": vcfg or None,
           "provenance": provenance_block(hws, config=cfg), "records": records}
    # designs in one sweep must carry the same cost terms. allow_mixed_terms records distinct coverages
    out["mixed_terms"] = check_terms(records, bool(cfg.get("allow_mixed_terms") or options.get("allow_mixed_terms")))
    path = None
    if write:
        od = Path(output_dir or cfg.get("output_dir") or "results")
        if not od.is_absolute() and not isinstance(experiment, Mapping) and output_dir is None and cfg.get("output_dir"):
            od = base_dir / od
        od.mkdir(parents=True, exist_ok=True)
        path = od / f"{name}.json"
        from vlsr import strict_json

        path.write_text(strict_json.dumps(out, indent=1))
    return out, path


# ======================================================================================
# Pareto over sweep records
# ======================================================================================

# Direction of each metric a Pareto front may use (no other metric is accepted).
MAXIMIZE = ("tokens_per_s", "tokens_per_j", "throttle_factor")
MINIMIZE = ("j_per_token", "step_time_s", "power_w", "power_density_w_mm2")


def _metric(rec: Mapping[str, Any], key: str) -> float:
    s = rec.get("summary") or {}
    v = s.get(key)
    if not isinstance(v, (int, float)):
        raise ValueError(f"record {rec.get('hardware')}/{rec.get('model')} has no metric {key!r}")
    return float(v)


def term_signature(rec: Mapping[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    """What a record's cost terms cover (Report.term_coverage; the boolean terms for older records)."""
    s = rec.get("summary") or {}
    cov = s.get("term_coverage")
    if cov:
        return tuple(sorted((k, tuple(v)) for k, v in cov.items()))
    return tuple(sorted((s.get("terms") or {}).items()))


def check_terms(records: Iterable[Mapping[str, Any]], allow_mixed_terms: bool = False) -> Optional[List[Dict[str, Any]]]:
    """Refuse records whose cost terms cover different things. Returns the distinct coverages when mixed and allowed."""
    sigs = {term_signature(r) for r in records if "error" not in r and r.get("summary")}
    if len(sigs) <= 1:
        return None
    if not allow_mixed_terms:
        raise ValueError("records cover different cost terms and cannot be compared: "
                         + "; ".join(str(dict(sg)) for sg in sorted(sigs, key=str))
                         + ". State the same terms for every design (or exclude them alike with exclude_terms), "
                           "or pass allow_mixed_terms")
    return [dict(sg) for sg in sorted(sigs, key=str)]


def pareto_front(records: Iterable[Mapping[str, Any]], objectives: Sequence[str] = ("tokens_per_s", "tokens_per_j"),
                 constraints: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
                 require_feasible: bool = True, allow_mixed_terms: bool = False) -> Dict[str, Any]:
    """Non-dominated records among those meeting ``constraints`` (``{metric: (min, max)}``),
    maximizing MAXIMIZE metrics and minimizing MINIMIZE metrics. Records whose cost terms
    (Report.terms: static power, launch overhead, latency, staging, thermal) differ are not
    comparable: that raises unless ``allow_mixed_terms`` (then the result says so loudly).
    Infeasible (thermally rejected) and failed points are counted, not kept."""
    for o in objectives:
        if o not in MAXIMIZE + MINIMIZE:
            raise ValueError(f"objective {o!r} has no known direction; use one of {MAXIMIZE + MINIMIZE}")
    sign = {o: (1.0 if o in MAXIMIZE else -1.0) for o in objectives}
    constraints = dict(constraints or {})
    kept, n_err, n_infeasible, n_unverified, n_constraint = [], 0, 0, 0, 0
    for r in records:
        if "error" in r:
            n_err += 1
            continue
        summary = r.get("summary") or {}
        if summary.get("feasible") is not False and "unverified" in (
                summary.get("feasibility_status"), summary.get("precision_status")):
            n_unverified += 1
            continue
        if require_feasible and not summary.get("feasible", True):
            n_infeasible += 1
            continue
        ok = True
        for k, (lo, hi) in constraints.items():
            v = _metric(r, k)
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                ok = False
        if not ok:
            n_constraint += 1
            continue
        kept.append(r)
    mixed_list = check_terms(kept, allow_mixed_terms)
    mixed = mixed_list is not None
    vals = [[sign[o] * _metric(r, o) for o in objectives] for r in kept]
    front = []
    for i, vi in enumerate(vals):
        dominated = any(all(vj[k] >= vi[k] for k in range(len(objectives))) and
                        any(vj[k] > vi[k] for k in range(len(objectives))) for j, vj in enumerate(vals) if j != i)
        if not dominated:
            front.append(kept[i])
    return {"objectives": {o: ("max" if sign[o] > 0 else "min") for o in objectives},
            "constraints": {k: list(v) for k, v in constraints.items()},
            "n_total": n_err + n_infeasible + n_unverified + n_constraint + len(kept), "n_errors": n_err,
            "n_infeasible": n_infeasible, "n_constraint_violations": n_constraint, "n_candidates": len(kept),
            **({"n_unverified": n_unverified} if n_unverified else {}),
            "mixed_terms": mixed_list, "front": front}


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


import sys as _sys


class _CallableModule(_sys.modules[__name__].__class__):
    """``vlsr.run`` is both this module (the ``vlsr run`` command) and the Python entry point
    :func:`vlsr.api.run`: importing the module must not shadow the function on the package."""

    def __call__(self, *args, **kwargs):
        from vlsr.api import run as _run

        return _run(*args, **kwargs)


_sys.modules[__name__].__class__ = _CallableModule

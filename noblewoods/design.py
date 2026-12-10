"""Load, inspect and evaluate a technology-backed system and workload."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import json
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping
import warnings

import yaml

from noblewoods.evaluate import DEFAULT_INCLUDE_LATENCY
from noblewoods.fabric import FORMAT, _keys, catalog, explain_fabric
from noblewoods.ir import FORMAT_BITS, Parallelism
from noblewoods.mappers.base import ATTENTION_SPLIT_CHOICES
from noblewoods.mappers.native_plan_cache import native_plan_scope
from noblewoods.presets import HW_DIR
from noblewoods.run import (ModelSource, _INFERENCE_FORMATS, _merge, _resolve_runtime_files, check_primary_mapper,
                             load_hw, make_scenario, run_point)
from noblewoods.timing_hardware import FORMAT as TIMING_FORMAT, explain_timing_hardware, timing_results


PRECISION = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}
_PARALLELISM = ("tp", "dp", "pp", "ep", "microbatches")


def system_paths() -> dict[str, Path]:
    """Installed fabric configurations available by name, including exploratory examples."""
    return {path.stem: path for path in sorted(HW_DIR.glob("fabric_*.yaml"))}


def _catalog_systems() -> dict:
    references = {}
    examples = {}
    for name, path in system_paths().items():
        config = _read_mapping(path)
        classification = config.get("classification", "reference")
        if classification == "exploratory":
            examples[name] = config
        elif classification == "reference":
            references[name] = config
        else:
            raise ValueError(f"{path}: unknown catalog classification {classification!r}")
    return {"reference_systems": references, "exploratory_examples": examples}


def references() -> list[str]:
    return list(_catalog_systems()["reference_systems"])


class _DesignLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        supplied = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                repeated = key in supplied
                supplied.add(key)
            except TypeError:
                raise yaml.constructor.ConstructorError("while reading a mapping", node.start_mark,
                                                        "mapping key must be scalar", key_node.start_mark) from None
            if repeated:
                raise yaml.constructor.ConstructorError("while reading a mapping", node.start_mark,
                                                        f"duplicate key {key!r}", key_node.start_mark)
        return super().construct_mapping(node, deep=deep)


def _check_finite_numbers(value: Any, path: str, active: frozenset[int] = frozenset()) -> None:
    if isinstance(value, Real) and not isinstance(value, Integral) and not isfinite(value):
        raise ValueError(f"{path}: number must be finite, got {value}")
    if not isinstance(value, (Mapping, list, tuple)):
        return
    if id(value) in active:
        raise ValueError(f"{path}: circular reference")
    active = active | {id(value)}
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_finite_numbers(key, f"{path} key", active)
            _check_finite_numbers(item, f"{path}.{key}", active)
    else:
        for index, item in enumerate(value):
            _check_finite_numbers(item, f"{path}[{index}]", active)


def _json_mapping(text: str) -> Any:
    def unique_keys(pairs):
        mapping = {}
        for key, value in pairs:
            if key in mapping:
                raise ValueError(f"duplicate key {key!r}")
            mapping[key] = value
        return mapping

    return json.loads(text, object_pairs_hook=unique_keys)


def _read_mapping(path: Path) -> dict:
    try:
        source = path.read_text(encoding="utf-8")
        data = _json_mapping(source) if path.suffix.lower() == ".json" else yaml.load(source, Loader=_DesignLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f"{path}:{mark.line + 1}:{mark.column + 1}" if mark is not None else str(path)
        problem = getattr(exc, "problem", None) or "invalid YAML"
        raise ValueError(f"{location}: {problem}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    _check_finite_numbers(data, str(path))
    return data


@lru_cache
def _design_defaults() -> dict:
    return _read_mapping(HW_DIR.parent / "fabric" / "design_defaults.yaml")


def reference_catalog() -> dict:
    from noblewoods.logic import exponential_issue_profiles, logic_profiles

    tech = catalog()
    return {
        **_catalog_systems(),
        "memory": tech["memory"],
        "attachments": tech["attachments"],
        "dram_timing": _read_mapping(HW_DIR.parent / "memory" / "dram_timing.yaml"),
        "logic": logic_profiles(),
        "exponential_issue": exponential_issue_profiles(),
        "workload_defaults": _design_defaults(),
    }


def _hardware(hardware: Any, root: Path, active: frozenset[Path] = frozenset()) -> dict:
    if isinstance(hardware, str):
        path = system_paths().get(hardware, root / hardware)
        if not path.is_file():
            raise ValueError(f"unknown hardware reference {hardware!r}; see noblewoods design --list")
        path = path.resolve()
        if path in active:
            raise ValueError(f"cyclic hardware extends involving {path}")
        raw = _read_mapping(path)
        return _hardware(raw, path.parent, active | {path})
    if not isinstance(hardware, dict):
        raise ValueError("hardware must be a reference name or a system mapping")
    raw = dict(hardware)
    if "extends" in raw:
        base = _hardware(raw.pop("extends"), root, active)
        raw = _merge(base, raw)
    if raw.get("format") not in (FORMAT, TIMING_FORMAT):
        raise ValueError(f"use a listed hardware reference or set hardware.format: {FORMAT} or {TIMING_FORMAT}")
    return raw


def _read_design(config: str | Path | Mapping[str, Any]) -> tuple[dict, Path]:
    if isinstance(config, Mapping):
        _check_finite_numbers(config, "configuration")
        return dict(config), Path.cwd()
    path = Path(config).resolve()
    return _read_mapping(path), path.parent


def _hardware_config(data, root):
    if data.get("format") in (FORMAT, TIMING_FORMAT) or "extends" in data:
        hardware = {key: val for key, val in data.items() if key not in {"workload", "placement", "options", "cost", "slo"}}
    else:
        _keys(data, ["hardware"], ["workload", "placement", "options", "cost", "slo"])
        hardware = data["hardware"]
    return _hardware(hardware, root)


def inspect_config(config: str | Path | Mapping[str, Any]) -> dict:
    data, root = _read_design(config)
    if "pools" not in data:
        from noblewoods.design_cost import cost_proxy

        raw = _hardware_config(data, root)
        if raw.get("format") == TIMING_FORMAT:
            return {**explain_timing_hardware(load_hw(raw)), "cost_proxy": None}
        return {**explain_fabric(raw), "cost_proxy": cost_proxy(load_hw(raw), None, options=data.get("cost"))}
    from types import SimpleNamespace
    from noblewoods.serving import _compile_transfers, _named_rows, _parse_pools

    pools = _parse_pools(data["pools"], root)
    stages = {}
    if data.get("stages"):
        for name, row in _named_rows(data["stages"], "stages").items():
            if row.get("pool") not in pools:
                raise ValueError(f"stages.{name} names an unknown pool")
            stages[name] = SimpleNamespace(pool=row["pool"])
    _, paths = _compile_transfers(data.get("transfers", []), data.get("links", {}), stages, pools)
    inspection = {}
    for name, pool in pools.items():
        hw = pool.hardware
        if "timing" in hw.meta:
            inspection[name] = explain_timing_hardware(hw)
        else:
            inspection[name] = {"fabric": hw.meta["fabric"],
                                "memory": [asdict(level) for level in hw.memory],
                                "links": {label: asdict(link) for label, link in hw.links.items()}}
    return {"kind": "serving_graph", "pools": inspection, "links": {
        name: {**{key: val for key, val in row.items() if key not in {"pools", "endpoints"}},
               "pools": sorted(row["pools"]), "endpoints": {key: asdict(val) for key, val in row["endpoints"].items()}}
        for name, row in paths.items()}}


def _mapping(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return value


def _positive_integer(value, field, *, zero_allowed=False):
    minimum = 0 if zero_allowed else 1
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be {'a non-negative' if zero_allowed else 'a positive'} integer")
    return value


def _input_file(cfg, key, root):
    if key not in cfg:
        return None
    if not isinstance(cfg[key], str) or not cfg[key]:
        raise ValueError(f"{key} must be a file name")
    return root / cfg[key]


def _source(cfg, root):
    if not isinstance(cfg["model"], str) or not cfg["model"]:
        raise ValueError("workload.model must be a model ID or a model config path")
    build = dict(_mapping(cfg.get("build", {}), "workload.build"))
    if "decode_tokens" in build:
        raise ValueError("workload.build.decode_tokens is reserved for multi-token verification. "
                         "Use schedule.requests.decode_tokens for ordinary generation.")
    routing = build.get("expert_probs")
    if isinstance(routing, str):
        file = root / routing
        _read_mapping(file)
        build["expert_probs"] = str(file)
    revision = cfg.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision):
        raise ValueError("workload.revision must be a commit or revision string")
    return ModelSource(cfg["model"], revision=revision, build=build, base_dir=root)


def _runtime_options(value, root):
    options = {"mapper": "accelforge", "floor_boundary": {}, "include_latency": DEFAULT_INCLUDE_LATENCY,
               **_mapping(value, "options")}
    options["reserve_shared_ports"] = True
    if options["mapper"] is None:
        options["mapper"] = "accelforge"
    if options["floor_boundary"] is None:
        options["floor_boundary"] = {}
    mapper = options["mapper"]
    check_primary_mapper(mapper)
    if isinstance(mapper, Mapping):
        options["mapper"] = dict(mapper)
        if options["mapper"].get("*") is None:
            options["mapper"]["*"] = "accelforge"
    if type(options["include_latency"]) is not bool:
        raise ValueError("options.include_latency must be true or false")
    excluded = options.get("exclude_terms", [])
    if not isinstance(excluded, (list, tuple)) or any(not isinstance(term, str) for term in excluded):
        raise ValueError("options.exclude_terms must list cost terms")
    options["exclude_terms"] = list(dict.fromkeys((*excluded, "launch", "min_kernel", "kernel_fixed")))
    if "mapper_options" in options:
        _mapping(options["mapper_options"], "options.mapper_options")
        split = options["mapper_options"].get("attention_split", "auto")
        if type(split) is not str or split not in ATTENTION_SPLIT_CHOICES:
            hint = " (YAML reads an unquoted off or no as false)" if type(split) is bool else ""
            raise ValueError(f"options.mapper_options.attention_split must be one of "
                             f"{', '.join(ATTENTION_SPLIT_CHOICES)}, not {split!r}{hint}")
    _resolve_runtime_files(options, root)
    return options


def _scenario(cfg, *, defaults=None, speculative=False):
    base = {**(defaults or {}), **cfg}
    phase = base.get("phase", "decode")
    if phase not in ("decode", "prefill"):
        raise ValueError("workload.phase must be decode or prefill")
    defaults = _design_defaults()
    batch = _positive_integer(base.get("batch", defaults["batch"]), "workload.batch")
    context = _positive_integer(base.get("context", defaults["context"][phase]), "workload.context",
                                zero_allowed=speculative)
    parallelism = _mapping(base.get("parallelism", {}), "workload.parallelism")
    if set(parallelism) - set(_PARALLELISM):
        raise ValueError(f"workload.parallelism fields are {', '.join(_PARALLELISM)}")
    for key, value in parallelism.items():
        _positive_integer(value, f"workload.parallelism.{key}")
    precision = _mapping(base.get("precision", {}), "workload.precision")
    if set(precision) - set(_INFERENCE_FORMATS):
        raise ValueError(f"workload.precision fields are {', '.join(_INFERENCE_FORMATS)}")
    for role, fmt in precision.items():
        if fmt is not None and (not isinstance(fmt, str) or fmt not in FORMAT_BITS):
            raise ValueError(f"unknown workload.precision.{role} format {fmt!r}; choose from {', '.join(FORMAT_BITS)}")
    return make_scenario(phase, batch, context, {**PRECISION, **precision}, parallelism)


def _fixed_shape(table):
    mesh = asdict(Parallelism(**{
        key: _positive_integer(value, f"operation table meta.parallelism.{key}")
        for key, value in _mapping(table.meta.get("parallelism", {}), "operation table meta.parallelism").items()
        if key in _PARALLELISM
    }))
    if table.meta.get("chips", mesh["tp"] * mesh["pp"] * mesh["dp"]) != mesh["tp"] * mesh["pp"] * mesh["dp"]:
        raise ValueError("operation table meta.chips: provide a matching meta.parallelism rank layout")
    return {"phase": table.phase, "batch": table.batch * mesh["dp"], "context": table.seq_len,
            "parallelism": mesh}


def _scenario_for_source(src, cfg, *, defaults=None, speculative=False):
    if not src.is_fixed:
        return _scenario(cfg, defaults=defaults, speculative=speculative)
    table = src.fixed
    effective = _fixed_shape(table)
    stated = {**(defaults or {}), **cfg}
    precision = _mapping(stated.get("precision", {}), "workload.precision")
    parallelism = _mapping(stated.get("parallelism", {}), "workload.parallelism")
    # Validate the stated shape and formats before substituting the table's own values.
    _scenario({**effective, **stated, "parallelism": {**effective["parallelism"], **parallelism}})
    for key in ("phase", "batch", "context"):
        if key in stated and stated[key] != effective[key]:
            raise ValueError(f"workload.{key}={stated[key]!r} disagrees with the operation table's {effective[key]!r}")
    for field, value in parallelism.items():
        if value != effective["parallelism"][field]:
            raise ValueError(f"workload.parallelism.{field}={value!r} disagrees with the operation table's "
                             f"{effective['parallelism'][field]!r}")
    formats = src.fixed_precision
    for role, value in precision.items():
        # A declaration for an unused role has no effect, for example KV precision on a projection-only table.
        choices = formats[role]
        if value is not None and choices and choices != {value}:
            raise ValueError(f"workload.precision.{role}={value!r} disagrees with the operation table's "
                             f"{', '.join(sorted(choices))}; use a model configuration to change precision")
    if src.build or src.revision:
        raise ValueError("build and revision require a model configuration")
    return make_scenario(effective["phase"], effective["batch"], effective["context"],
                         {role: next(iter(choices)) for role, choices in formats.items() if len(choices) == 1},
                         effective["parallelism"])


def _workload(src, scenario):
    if src.is_fixed:
        fixed = _fixed_shape(src.fixed)
        for key, value in (("phase", scenario.phase), ("batch", scenario.batch),
                           ("context", scenario.seq_len), ("parallelism", asdict(scenario.parallelism))):
            if value != fixed[key]:
                raise ValueError(f"a fixed operation table requires {key} {fixed[key]!r}, got {value!r}; "
                                 "use a model configuration for varying request shapes")
    else:
        context_limit = src.model_config().max_position_embeddings
        if context_limit and scenario.seq_len > context_limit:
            raise ValueError(f"workload.context requests {scenario.seq_len} tokens, "
                             f"but {src.ref!r} supports {context_limit}")
    try:
        return src.workload(scenario)
    except ValueError as exc:
        if "BuildOptions." in str(exc):
            problem = str(exc).split(". Pass ", 1)[0]
            raise ValueError(problem.replace("BuildOptions.", "workload.build.")) from exc
        raise


def _summary(src, scenario, ranks, report=None):
    if report is None or src.is_fixed:
        detail = {}
    else:
        details = report.provenance.get("workload_meta", {})
        detail = {name: entry["value"] for name, entry in details.get("precision", {}).items()
                  if entry["value"] is not None}
    return {
        "model": src.ref,
        "revision": (src.model_config().provenance.get("revision") if not src.is_fixed else None),
        "phase": report.phase if report is not None else scenario.phase,
        "batch": report.batch_system if report is not None else scenario.batch,
        "context": report.seq_len if report is not None else scenario.seq_len,
        "precision": detail or {key: value for key, value in asdict(scenario.precision).items() if value is not None},
        "parallelism": asdict(scenario.parallelism),
        "active_ranks": report.chips if report is not None else scenario.parallelism.chips,
        **({"sampling": details["sampling"]} if report is not None and not src.is_fixed and "sampling" in details else {}),
        "installed_ranks": ranks,
        "expert_routing": ("supplied routing probabilities; uniform in unspecified layers"
                           if src.build.get("expert_probs") is not None else "uniform where applicable"),
    }


def _mapping_constraints(report):
    native, attention, projections, vectors = 0, 0, 0, 0
    online_attention = int()
    split_attention = int()
    fallback = defaultdict(int)
    by_bank = defaultdict(int)
    binding = defaultdict(int)
    fallback_messages = []
    for kernel in report.ops:
        for op, reason in kernel.mapping_fallbacks.items():
            fallback[reason] += 1
            fallback_messages.append(f"{op}: analytical fallback ({reason})")
        for op, reason in kernel.vector_mapping_fallbacks.items():
            fallback_messages.append(f"{op}: {reason}")
        if not kernel.tile_plans:
            continue
        native += len(kernel.native_gemms)
        for plan in kernel.tile_plans.values():
            by_bank[plan.active_banks] += len(kernel.native_gemms)
            if plan.attention_schedule is not None:
                attention += 1
                online_attention += int(plan.attention_schedule.algorithm == "online")
                split_attention += int(plan.attention_schedule.algorithm == "split_kv")
            elif kernel.kind == "fused":
                projections += 1
        if kernel.kind == "fused":
            vectors += len(kernel.ops) - len(kernel.native_gemms)
        binding[kernel.bound_by] += 1
    if not native and not attention and not fallback_messages:
        return None
    return {
        "native_gemms": native,
        "native_attention_groups": attention,
        "native_online_attention_groups": online_attention,
        "native_split_attention_groups": split_attention,
        "attention_split": (report.options.get("mapper_options") or {}).get("attention_split", "auto"),
        "native_projection_groups": projections,
        "native_fused_vector_ops": vectors,
        "analytic_gemms_by_reason": dict(sorted(fallback.items())),
        "fallback_messages": fallback_messages,
        "gemms_by_active_banks": dict(sorted(by_bank.items())),
        "native_kernels_by_binding": dict(sorted(binding.items())),
        **({"projection_gemv_activity": report.provenance["projection_gemv_activity"]}
           if "projection_gemv_activity" in report.provenance else {}),
        **({"accelforge": report.provenance["accelforge"]} if native or attention else {}),
    }


def _constraints(report):
    residency = defaultdict(lambda: defaultdict(float))
    transient = defaultdict(lambda: defaultdict(float))
    roles = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    expert_shards = defaultdict(set)
    stages = report.provenance.get("workload_meta", {}).get("pipeline_stages", [])
    model_roles = {call["stage"] for call in stages}
    for tensor in report.residency:
        if tensor.is_transient:
            transient[tensor.level][tensor.cls] += tensor.bytes
            continue
        residency[tensor.level][tensor.cls] += tensor.charged_bytes
        role = tensor.tensor.partition(".")[0]
        if role in model_roles:
            roles[role][tensor.level][tensor.cls] += tensor.charged_bytes
        name, separator, expert = tensor.tensor.rpartition("#expert=")
        if separator:
            expert_shards[tensor.level].add((name.split(".moe.", 1)[0], expert))
    paths = defaultdict(lambda: defaultdict(float))
    for op in report.ops:
        for name, parts in op.collective_by_link.items():
            for key, value in parts.items():
                paths[name][key] += value
    capacities = {}
    mapping = _mapping_constraints(report)
    for level in report.levels:
        staging = level.reserved_staging_bytes
        scratch = level.reserved_scratch_bytes
        capacities[level.name] = {"used": level.used_bytes, "reserved_staging": staging,
                                  "reserved_scratch": scratch, "required": level.used_bytes + staging + scratch,
                                  "total": level.capacity_bytes}
        if level.busiest_reticle_bytes is not None:
            capacities[level.name].update(busiest_reticle=level.busiest_reticle_bytes,
                                          reticle_total=level.reticle_capacity_bytes)
        peer_residence = report.options.get("pool_reserved_bytes")
        if peer_residence is not None:
            peer = peer_residence.get(level.name, 0.0)
            capacities[level.name].update(pool_reserved=peer,
                                          pool_required=capacities[level.name]["required"] + peer)
    return {
        "feasible": report.feasible,
        "warnings": report.warnings,
        "infeasibility_reasons": report.infeasibility_reasons,
        "critical_path_seconds": dict(sorted(report.time_by_component.items(), key=lambda kv: -kv[1])),
        "capacity_bytes": capacities,
        "resident_bytes_by_class": {name: dict(classes) for name, classes in residency.items()},
        "transient_tensor_bytes_by_class": {name: dict(classes) for name, classes in transient.items()},
        "resident_bytes_by_role": {role: {tier: dict(classes) for tier, classes in levels.items()}
                                   for role, levels in roles.items()},
        "expert_layer_assignments_by_tier": {name: len(values) for name, values in expert_shards.items()},
        "bytes_moved_by_tier": {level.name: level.bytes_moved for level in report.levels},
        "dram_timing": report.dram_timing,
        "energy_j_per_rank": report.energy_by_component,
        "collective_path_per_rank": {name: dict(parts) for name, parts in paths.items()},
        "path_costs": report.path_costs,
        "memory_completion": report.memory_completion,
        "thermal": report.thermal_detail,
        "clock_limited_by": report.clock_limited_by,
        **({"physical_floor": report.physical_floor} if report.physical_floor is not None else {}),
        **({"mapping": mapping} if mapping else {}),
    }


_WORKLOAD_KEYS = ("model", "revision", "build", "phase", "context", "batch", "precision", "parallelism")


def _host_process_warning(record) -> bool:
    """A warning from the worker-pool library about its own processes, not the design."""
    try:
        import joblib
    except ImportError:
        return False
    return Path(record.filename).resolve().is_relative_to(Path(joblib.__file__).resolve().parent)


def evaluate_config(config: str | Path | Mapping[str, Any], *, detail: bool = False,
                    mapper_options: Mapping[str, Any] | None = None) -> dict:
    """Load one YAML or mapping and evaluate a single model call or serving graph.

    ``mapper_options`` overrides entries of ``options.mapper_options`` before the
    usual input validation, so a command-line setting is checked and reported
    exactly as the same YAML entry would be.
    """
    with native_plan_scope(), warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        data, root = _read_design(config)
        if mapper_options:
            options = data.get("options", {})
            _mapping(options, "options")
            declared = _mapping(options.get("mapper_options", {}), "options.mapper_options")
            data = {**data, "options": {**options, "mapper_options": {**declared, **mapper_options}}}
        if "pools" in data:
            from noblewoods.serving import evaluate_serving_config

            result = evaluate_serving_config(data, root, detail=detail)
        else:
            result = _evaluate_config(data, root, detail)
    # The options this run used: the configuration's entries with any
    # command-line overrides applied, as written (defaults come from the code).
    result["options"] = deepcopy(data.get("options", {}))
    result["option_overrides"] = {"mapper_options": dict(mapper_options)} if mapper_options else {}
    result["diagnostics"] = list(dict.fromkeys(str(record.message) for record in records
                                               if not _host_process_warning(record)))
    return result


def _single_call_latency(summary, phase, slo):
    step = summary["step_time_s"]
    tpot = step if phase == "decode" else None
    eligible = summary["feasible"]
    if slo is not None:
        _mapping(slo, "slo")
        _keys(slo, [], ["ttft_s", "tpot_s"])
        for key, value in slo.items():
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"slo.{key} must be positive seconds")
        if "tpot_s" in slo and tpot is None:
            raise ValueError("TPOT needs a decode stage; combine prompt and generation in a serving graph")
        eligible &= step <= slo.get("ttft_s", float("inf"))
        if tpot is not None:
            eligible &= tpot <= slo.get("tpot_s", float("inf"))
    rate = summary.get("tokens_per_s")
    return {
        "ttft_s": step if summary["feasible"] else None,
        "tpot_s": tpot if summary["feasible"] else None,
        "slo_tokens_per_s": (rate if eligible else float()) if slo is not None else None,
        "slo": slo,
        "scope": "One isolated model call, including any routed stages. Decode starts with cached context.",
    }


def _comparison_scope(hw, phase, options):
    return {
        "denominator": "prompt tokens processed per system step" if phase == "prefill"
                       else "output tokens committed per system step",
        "energy_boundary": "Model-priced dynamic and idle energy of the active ranks for the full evaluated step.",
        "power_thermal_policy": {
            "thermal": options.get("thermal_policy", hw.thermal.policy),
            "thermal_model": hw.thermal.model, "power_limit_w_per_rank": hw.package.power_limit_w,
        },
    }


def _evaluate_config(data, root, detail):
    hw = load_hw(_hardware_config(data, root))
    cfg = data.get("workload")
    if not isinstance(cfg, dict):
        raise ValueError("add workload with a model or stages. Use --inspect to check the hardware alone.")
    options = _runtime_options(data.get("options", {}), root)
    forbidden = {"chips", "allowed_classes", "pin", "placement"} & options.keys()
    if forbidden:
        raise ValueError(f"set placement and parallelism in their YAML fields instead of options.{', options.'.join(sorted(forbidden))}")
    placement = data.get("placement")
    if placement is not None and (not isinstance(placement, list) or any(not isinstance(rule, dict) for rule in placement)):
        raise ValueError("placement must be a list of rule mappings")
    if "model" not in cfg:
        raise ValueError("workload.model is required; provide a model ID or a model config path")
    _keys(cfg, ["model"], set(_WORKLOAD_KEYS) - {"model"})
    source = _source(cfg, root)
    scenario = _scenario_for_source(source, cfg)
    from noblewoods.routed_pipeline import applies, evaluate_routed_pipeline

    if applies(hw, scenario):
        result = evaluate_routed_pipeline(hw, source, scenario, options, placement, detail=detail)
        from noblewoods.design_cost import cost_proxy

        result["latency"] = _single_call_latency(result["results"], scenario.phase, data.get("slo"))
        result["comparison_scope"] = _comparison_scope(hw, scenario.phase, options)
        result["results"]["token_kind"] = "prompt" if scenario.phase == "prefill" else "output"
        result["cost_proxy"] = cost_proxy(hw, result["results"]["tokens_per_s"]
                                          if result["results"]["feasible"] else None, options=data.get("cost"),
                                          token_kind=result["results"]["token_kind"])
        return result
    report, _ = run_point(hw, _workload(source, scenario),
                          options if placement is None else {**options, "placement": placement})
    workload = _summary(source, scenario, hw.system.chips, report)
    summary = {**report.summary(), "metrics_scope": "estimated" if report.feasible else "nominal counterfactual",
               "token_kind": "prompt" if report.phase == "prefill" else "output"}
    from noblewoods.design_cost import cost_proxy

    latency = _single_call_latency(summary, report.phase, data.get("slo"))
    constraints = _constraints(report)
    details = report.to_dict() if detail else None
    if "timing" in hw.meta:
        timing_results(summary)
        constraints["energy_j_per_rank"] = None
        if detail:
            timing_results(details)
        cost = None
    else:
        cost = cost_proxy(hw, report.tokens_per_s if report.feasible else None, options=data.get("cost"),
                                     token_kind=summary["token_kind"])
    return {"hardware": hw.meta["fabric"], "kind": "inference", "results": summary, "workload": workload,
            "constraints": constraints, "latency": latency,
            "comparison_scope": _comparison_scope(hw, report.phase, options), "cost_proxy": cost,
            **({"report": details} if detail else {})}

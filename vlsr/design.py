"""Load, inspect and evaluate a technology-backed system and workload."""

from __future__ import annotations

from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import asdict, fields, replace
from functools import lru_cache
from math import isfinite
from numbers import Integral, Real
from pathlib import Path, PosixPath, WindowsPath
from typing import Any, Literal, Mapping, Optional
import warnings

import yaml

from vlsr.config_json import load_json
from vlsr.config_yaml import parse_yaml
from vlsr.default_assumptions import collect_defaults, disclose_defaults, use_default
from vlsr.evaluate import DEFAULT_INCLUDE_LATENCY
from vlsr.fabric import _keys, catalog
from vlsr.fixed_plan import product_pricing
from vlsr.ir import FORMAT_BITS, CallShape, Parallelism
from vlsr.mappers.base import ATTENTION_SPLIT_CHOICES, CapacityError
from vlsr.mappers.native_plan_cache import native_plan_scope
from vlsr.presets import HW_DIR
from vlsr.run import (ModelSource, _INFERENCE_FORMATS, _merge, _resolve_runtime_files, check_primary_mapper,
                             make_scenario, run_point)
from vlsr.hardware_provenance import described_hardware
from vlsr.rate_schema import FORMAT as RATE_FORMAT
from vlsr.safe_yaml import UniqueKeyLoader, load as load_checked


PRECISION = {"weights": "int8", "activations": "int8", "kv_cache": "bf16", "compute": "int8"}
_PARALLELISM = ("tp", "dp", "pp", "ep", "microbatches")
_TRAINING_PHASES = ("train", "train_fwd", "train_bwd", "optimizer")
# Fusion kind of the linear-attention recurrent decode ops (workloads.builders). A hardware preset lists it in
# fusion.patterns when its kernel library (a GPU's) or its compiler (an accelerator's, presets/fabric/execution.yaml)
# runs the whole recurrent-state decode update as one kernel; decode is then built with
# BuildOptions.gdn_fused_decode (state read once, written once) when one head tile fits the local SRAM.
RECURRENT_DECODE_FUSION = "gdn_recurrent"


def system_paths() -> dict[str, Path]:
    """Installed fabric configurations available by name, including exploratory examples."""
    return {path.stem: path for path in sorted(HW_DIR.glob("fabric_*.yaml"))}


def _rate_paths():
    return {path.stem: path for path in sorted((*HW_DIR.glob("*.yaml"), *HW_DIR.glob("real/*.yaml")))
            if not path.stem.startswith("fabric_")}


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


class _DesignLoader(UniqueKeyLoader):
    """How a design file is read: safe types only, unique keys, and errors that name the line."""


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


def _read_mapping(path: Path, *, check_finite=True) -> dict:
    try:
        source = path.read_text(encoding="utf-8")
        data = load_json(source) if path.suffix.lower() == ".json" else load_checked(source, _DesignLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f"{path}:{mark.line + 1}:{mark.column + 1}" if mark is not None else str(path)
        problem = getattr(exc, "problem", None) or "invalid YAML"
        raise ValueError(f"{location}: {problem}") from exc
    except RecursionError:
        raise ValueError(f"{path}: nested too deeply") from None
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    if check_finite or "format" in data:
        _check_finite_numbers(data, str(path))
    return data


@lru_cache
def _design_defaults() -> dict:
    return _read_mapping(HW_DIR.parent / "fabric" / "design_defaults.yaml")


def reference_catalog() -> dict:
    from vlsr.backends.openroad import matrix_catalog
    from vlsr.backends.openroad_vector import vector_catalog
    from vlsr.dram_timing import dram_timing_catalog
    from vlsr.expert_study import study_catalog, study_memory
    from vlsr.hardware_provenance import catalog_evidence, preset_evidence
    from vlsr.logic import logic_profiles, logic_profile_inputs
    from vlsr.process_nodes import process_catalog

    tech = catalog()
    presets = {name: _read_mapping(path) for name, path in _rate_paths().items()}
    evidence = catalog_evidence(("memory", tech["memory"]), ("attachments", tech["attachments"]),
                                ("logic", logic_profile_inputs()))
    for name, preset in presets.items():
        evidence["fields"].update({f"rate_presets.{name}.{path}": entry
                                   for path, entry in preset_evidence(preset).items()})
    return {
        **_catalog_systems(),
        "rate_presets": {name: {"name": preset["name"], "scope": "Check available fields before evaluation."}
                         for name, preset in presets.items()},
        "memory": {**tech["memory"], **{name: study_memory(name) for name in study_catalog()["memory"]}},
        "attachments": tech["attachments"],
        "dram_timing": deepcopy(dram_timing_catalog()),
        "logic": logic_profiles(),
        "matrix": matrix_catalog(), "vector": vector_catalog(),
        "process_nodes": process_catalog(),
        "input_evidence": evidence,
        "workload_defaults": _design_defaults(),
    }


def _floorplan_scalars(raw):
    scalars = {}
    for section, key in (("dies", "controller_length_mm"), ("tiers", "length_mm")):
        for item in raw.get(section, ()) or ():
            if isinstance(item, dict) and key in item and "name" in item:
                scalars[f"{section}.{item['name']}.{key}"] = item[key]
    for name, row in (("carrier_link", raw.get("carrier_link")), *((f"system.{name}", row)
                        for name, row in (raw.get("system") or {}).items())):
        if isinstance(row, dict):
            for key in ("length_mm", "reach_mm"):
                if key in row:
                    scalars[f"{name}.{key}"] = row[key]
    return scalars


def _validate_fabric_sections(raw):
    """Check containers before inheritance and provenance walk them."""
    for name in ("logic", "system", "carrier_link"):
        if name in raw and (name != "carrier_link" or raw[name] is not None) and not isinstance(raw[name], Mapping):
            raise ValueError(f"hardware.{name}: expected a mapping")
    for name in ("dies", "tiers"):
        if name in raw:
            if not isinstance(raw[name], list):
                raise ValueError(f"hardware.{name}: expected a list of named mappings")
            for index, item in enumerate(raw[name]):
                if not isinstance(item, Mapping):
                    raise ValueError(f"hardware.{name}[{index}]: expected a named mapping")
    system = raw.get("system") or {}
    for name in ("within", "between", "wafer_stitch"):
        if name in system and system[name] is not None and not isinstance(system[name], Mapping):
            raise ValueError(f"hardware.system.{name}: expected a mapping")


def _hardware(hardware: Any, root: Path, active: frozenset[Path] = frozenset(), *, catalog_reference=False) -> dict:
    if isinstance(hardware, str):
        path = system_paths().get(hardware) or _rate_paths().get(hardware) or root / hardware
        if not path.is_file():
            raise ValueError(f"unknown hardware reference {hardware!r}; see vlsr design --list")
        path = path.resolve()
        if path in active:
            raise ValueError(f"cyclic hardware extends involving {path}")
        raw = _read_mapping(path)
        return _hardware(raw, path.parent, active | {path}, catalog_reference=hardware in system_paths())
    if not isinstance(hardware, dict):
        raise ValueError("hardware must be a reference name or a system mapping")
    raw = dict(hardware)
    if isinstance(raw.get("thermal"), dict) and "characterization" in raw["thermal"]:
        from vlsr.thermal_characterization import resolve_paths

        raw["thermal"] = resolve_paths(raw["thermal"], root)
    if isinstance(raw.get("cooling"), dict) and "thermal_stack" in raw["cooling"]:
        stack_file = raw["cooling"]["thermal_stack"]
        if not isinstance(stack_file, str) or not stack_file:
            raise ValueError("hardware.cooling.thermal_stack: give a nonempty file path")
        raw["cooling"] = {**raw["cooling"], "thermal_stack": str((root / stack_file).resolve())}
    from vlsr.rate_evidence import merge_rate_patch, resolve_documents

    from vlsr.spec import resolve_technology_path

    raw = resolve_technology_path(raw, root)
    if "_catalog_floorplan_lengths" in raw:
        raise ValueError("hardware._catalog_floorplan_lengths: provenance comes from the declared catalog reference")
    declared_floorplan = raw.pop("floorplan", ...)
    if isinstance(declared_floorplan, str):
        declared_floorplan = _read_mapping(root / declared_floorplan)
    elif isinstance(declared_floorplan, dict) and "file" in declared_floorplan:
        from vlsr.floorplan import FIELD, mapping

        mapping(declared_floorplan, FIELD, ("file",), ("bus",))
        file = declared_floorplan["file"]
        if not isinstance(file, str) or not file:
            raise ValueError(f"{FIELD}.file: give a placement file path")
        plan = _read_mapping(root / file)
        if "bus" in declared_floorplan:
            plan["bus"] = declared_floorplan["bus"]
        declared_floorplan = plan
    if raw.get("format") in (RATE_FORMAT, "vlsr.fabric/1"):
        raw = resolve_documents(raw, root)
    if raw.get("format") == "vlsr.fabric/1" or "extends" in raw:
        _validate_fabric_sections(raw)
    scalars = {}
    from vlsr.chip_names import normalize_hardware

    if declared_floorplan is not ...:
        declared_floorplan = normalize_hardware({"floorplan": declared_floorplan})["floorplan"]
    raw = normalize_hardware(raw)
    if "extends" in raw:
        base = _hardware(raw.pop("extends"), root, active)
        clocks = raw.get("clock_domains")
        if isinstance(clocks, dict) and clocks.get("mode") == "shared" and isinstance(base.get("clock_domains"), dict):
            # A shared clock replaces inherited domain membership.
            base["clock_domains"] = {key: value for key, value in base["clock_domains"].items() if key != "domains"}
        scalars = base.pop("_catalog_floorplan_lengths", {})
        if scalars:
            scalars = {key: value for key, value in scalars.items() if key not in _floorplan_scalars(raw)}
        if base.get("format") in (RATE_FORMAT, "vlsr.fabric/1"):
            raw = merge_rate_patch(base, resolve_documents(raw, root), _merge, floorplan=declared_floorplan)
        else:
            raw = _merge(base, raw)
    if declared_floorplan is not ...:
        raw["floorplan"] = declared_floorplan
    if catalog_reference:
        scalars.update(_floorplan_scalars(raw))
    if scalars:
        raw["_catalog_floorplan_lengths"] = scalars
    if "floorplan" in raw and raw.get("format") != "vlsr.fabric/1":
        raise ValueError("hardware.floorplan requires vlsr.fabric/1 hardware")
    return raw


def _read_design(config: str | Path | Mapping[str, Any], *, config_dir: Path | None = None) -> tuple[dict, Path]:
    if isinstance(config, Mapping):
        _check_finite_numbers(config, "configuration")
        return dict(config), Path.cwd() if config_dir is None else Path(config_dir).resolve()
    path = Path(config).resolve()
    return _read_mapping(path), path.parent


def _hardware_config(data, root):
    if "format" in data or "extends" in data or "compute" in data:
        hardware = {key: val for key, val in data.items() if key not in {"workload", "placement", "options", "cost", "slo"}}
    else:
        _keys(data, ["hardware"], ["workload", "placement", "options", "cost", "slo", "asserted"])
        hardware = data["hardware"]
    resolved = _hardware(hardware, root)
    if "hardware" in data and "asserted" in data:
        from vlsr.asserted import declarations

        resolved["asserted"] = {**declarations(resolved.get("asserted", {})), **declarations(data["asserted"])}
    return resolved


def _installed_power_coverage(declaration, results, constraints):
    from vlsr.hardware_coverage import installed_power_coverage

    if not results.get("unpublished_inputs") or not any(
        results.get("metric_coverage", {}).get(metric) for metric in ("idle_power", "die_power", "power_density")
    ):
        return {}
    preset = _rate_paths().get(declaration.get("name"))
    if preset is None:
        return {}
    installed = _hardware(str(preset), preset.parent)
    if declaration != installed:
        return {}
    return installed_power_coverage(results, constraints, installed.get("unpublished", {}))


def inspect_config(config: str | Path | Mapping[str, Any], *, config_dir: Path | None = None) -> dict:
    from vlsr import package_technology, techpack

    with techpack.use(techpack.pack_for_config(config, config_dir)), \
            package_technology.active(package_technology.for_config(config)):
        return _inspect_config(config, config_dir=config_dir)


def _inspect_config(config: str | Path | Mapping[str, Any], *, config_dir: Path | None = None) -> dict:
    from vlsr.dispatch import resolve_control

    data, root = _read_design(config, config_dir=config_dir)
    options = _mapping(data.get("options", {}), "options")
    if "control" in options:
        _mapping(options["control"], "options.control")
    if "pools" not in data:
        from vlsr.design_cost import cost_coverage, cost_proxy

        raw = _hardware_config(data, root)
        hw = _load_design_hardware(raw)
        if "control" in options:
            resolve_control(options["control"], hw, options.get("launch_mode", "eager"))
        return {**_inspect_hardware(hw), "cost_proxy": cost_proxy(hw, None, options=data.get("cost")),
                **cost_coverage({"": hw})}
    from types import SimpleNamespace
    from vlsr.serving import _compile_transfers, _named_rows, _parse_pools, _placements, _resolve_pool_controls

    pools = _parse_pools(data["pools"], root, assertions=data.get("asserted", {}))
    _resolve_pool_controls(pools, options)
    stages = {}
    if data.get("stages"):
        for name, row in _named_rows(data["stages"], "stages").items():
            if row.get("pool") not in pools:
                raise ValueError(f"stages.{name} names an unknown pool")
            placement = _placements(row.get("placement", ()), f"stages.{name}")
            stages[name] = SimpleNamespace(pool=row["pool"], placement=placement)
    _, paths = _compile_transfers(data.get("transfers", []), data.get("links", {}), stages, pools,
                                 asserted=data.get("asserted"))
    inspection = {name: _inspect_hardware(pool.hardware) for name, pool in pools.items()}
    from vlsr.serving_shards import chip_rate, installed_bundle

    links = {}
    for name, path in paths.items():
        row = {key: value for key, value in path.items() if key not in {"pools", "endpoints", "chip_links"}}
        row["pools"] = sorted(path["pools"])
        endpoints = {key: adapter.to_dict() for key, adapter in path["endpoints"].items()}
        if "chip_links" in path:
            row.update(installed_bundle(path))
            row["adapter_templates"] = endpoints
            for key in ("effective_bandwidth_bytes_per_s", "energy_pj_per_bit", "transceiver"):
                row.pop(key, None)
            row["chip_links"] = [
                {**{key: val for key, val in hop.items() if key not in {"pools", "endpoints"}},
                 "chip": chip, "effective_bandwidth_bytes_per_s": chip_rate(hop),
                 "endpoints": {key: adapter.to_dict() for key, adapter in hop["endpoints"].items()}}
                for chip, hop in enumerate(path["chip_links"])]
        else:
            row["endpoints"] = endpoints
        links[name] = row
    return {"kind": "serving_graph", "pools": inspection, "links": links}


def _inspect_hardware(hw):
    from vlsr.clock_domains import report_domains

    clocks = report_domains(hw)
    fabric = described_hardware(hw)
    if fabric:
        fabric = {**fabric, "memory": dict(fabric.get("memory", {}))}
        for level in hw.memory:
            if not level.dram_timing or level.name not in fabric["memory"]:
                continue
            row = fabric["memory"][level.name]
            if row.get("dram_timing"):
                provenance = {key: level.dram_timing[key] for key in (
                    "device_record", "timing_record_provenance") if key in level.dram_timing}
                fabric["memory"][level.name] = {**row, "dram_timing": {**row["dram_timing"], **provenance}}
    serialized = hw.to_dict()
    return {"fabric": fabric, **{key: serialized[key] for key in ("compute", "memory", "links")},
            **({"clock_domains": clocks} if clocks else {})}


def _load_design_hardware(raw, *, serving=False, pool=None):
    from vlsr.range_defaults import nominal_hardware
    from vlsr.spec import hardware_from_dict

    return nominal_hardware(hardware_from_dict(raw, serving=serving, pool=pool))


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
    if cfg.get("format") is not None:
        if build.get("format_recipe") not in (None, cfg["format"]):
            raise ValueError("workload.format and workload.build.format_recipe disagree; state one")
        build["format_recipe"] = cfg["format"]
    if "decode_tokens" in build:
        raise ValueError("workload.build.decode_tokens is reserved for multi-token verification. "
                         "Use schedule.requests.decode_tokens for ordinary generation.")
    revision = cfg.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision):
        raise ValueError("workload.revision must be a commit or revision string")
    try:
        return ModelSource(cfg["model"], revision=revision, build=build, base_dir=root)
    except FileNotFoundError as exc:
        raise ValueError(f"workload.model: {exc}") from exc


def default_contraction_mapper() -> str:
    """The contraction mapper a run uses when the configuration names none: AccelForge where it is installed
    (Python 3.12+), otherwise the analytic mapper."""
    from vlsr.mappers.base import is_available

    return "accelforge" if is_available("accelforge") else "analytic"


def _default_mapper():
    """The default mapper, with a warning that lands in the result's diagnostics when AccelForge is missing, since
    mapped contraction times can then differ from a 3.12+ run."""
    name = default_contraction_mapper()
    if name != "accelforge":
        import warnings

        warnings.warn("AccelForge is not installed (it needs Python 3.12+): contractions use the analytic mapper",
                      RuntimeWarning, stacklevel=3)
    return name


def missing_mapper_note(stated: Optional[str] = None) -> Optional[str]:
    """Said beside every result that the fallback mapper planned without being asked to: the difference is not small."""
    if stated or default_contraction_mapper() == "accelforge":
        return None
    return ('AccelForge is not installed, so the simpler analytic mapper planned the arrays. On nw45_vlsr_realistic (Qwen3-8B, 16 users) it gives 167 tokens/s where '
            'AccelForge gives 231. Install it with: pip install -e ".[ui,mapping]" from a checkout (Python 3.12+, pip 25.3+)')


def mapper_option_names() -> set:
    """Every key options.mapper_options takes."""
    from vlsr.mappers.timeloop import TimeloopOptions

    return {"coverage", "constraints", "attention_split", "reuse_traffic", "fallback", "timeloop_search_budget_file",
            "input_policy", "schedule_search", "schedule_trials", "coverage_receipt", "ffm_template_limit",
            *(f"timeloop_{field.name}" for field in fields(TimeloopOptions))}


def _runtime_options(value, root):
    options = {"mapper": None, "floor_boundary": {}, "include_latency": DEFAULT_INCLUDE_LATENCY,
               **_mapping(value, "options")}
    from vlsr.range_inputs import range_exclusion_names

    if "control" in options and not isinstance(options["control"], dict):
        raise ValueError("options.control: expected a mapping")

    range_names, catalog_names = range_exclusion_names(options.pop("estimate_range", True), root)
    options["reserve_shared_ports"] = True
    options["_physical_timing"] = True
    if options["mapper"] is None:
        options["mapper"] = _default_mapper()
    if options["floor_boundary"] is None:
        options["floor_boundary"] = {}
    mapper = options["mapper"]
    check_primary_mapper(mapper)
    if isinstance(mapper, Mapping):
        options["mapper"] = dict(mapper)
        if options["mapper"].get("*") is None:
            options["mapper"]["*"] = _default_mapper()
    if type(options["include_latency"]) is not bool:
        raise ValueError("options.include_latency must be true or false")
    excluded = options.get("exclude_terms", [])
    if not isinstance(excluded, (list, tuple)) or any(not isinstance(term, str) for term in excluded):
        raise ValueError("options.exclude_terms must list cost terms")
    options["_dispatch_enabled"] = "launch" not in excluded
    options["exclude_terms"] = list(dict.fromkeys(
        term for term in excluded if term not in range_names
        and not any(term.startswith(f"{name}.") for name in catalog_names)))
    options["_default_exclude_terms"] = ("launch", "min_kernel", "kernel_fixed")
    options["mapper_options"] = {"coverage": "contractions",
                                 **_mapping(options.get("mapper_options", {}), "options.mapper_options")}
    from vlsr.mapping_control import MappingControlError, parse_mapping_rules
    from vlsr.mappers.input_evidence import input_policy
    from vlsr.mappers.schedule_search import options_of

    known = mapper_option_names()
    input_policy(options["mapper_options"])
    options_of(options["mapper_options"])
    for key in options["mapper_options"]:
        if key not in known:
            raise MappingControlError(f"options.mapper_options.{key} is an unknown field")
    if "coverage_receipt" in options["mapper_options"] and type(options["mapper_options"]["coverage_receipt"]) is not bool:
        raise MappingControlError("options.mapper_options.coverage_receipt must be a boolean")
    if "reuse_traffic" in options["mapper_options"] and type(options["mapper_options"]["reuse_traffic"]) is not bool:
        raise MappingControlError("options.mapper_options.reuse_traffic must be a boolean")
    if "fallback" in options["mapper_options"] and not isinstance(options["mapper_options"]["fallback"], str):
        raise MappingControlError("options.mapper_options.fallback must name a mapper")
    coverage = options["mapper_options"]["coverage"]
    if coverage not in ("contractions", "all"):
        raise MappingControlError("options.mapper_options.coverage must be contractions or all")
    if "constraints" in options["mapper_options"]:
        options["mapper_options"]["constraints"] = [
            rule for _, rule, _, _ in parse_mapping_rules(options["mapper_options"]["constraints"])]
    split = options["mapper_options"].get("attention_split", "auto")
    if type(split) is not str or split not in ATTENTION_SPLIT_CHOICES:
        hint = " (YAML reads an unquoted off or no as false)" if type(split) is bool else ""
        raise MappingControlError(f"options.mapper_options.attention_split must be one of "
                                  f"{', '.join(ATTENTION_SPLIT_CHOICES)}, not {split!r}{hint}")
    _resolve_runtime_files(options, root)
    return options


def _scenario(cfg, *, defaults=None, speculative=False, allow_training=False, fixed=False):
    base = {**(defaults or {}), **cfg}
    phase = base.get("phase", "decode")
    training = allow_training and phase in _TRAINING_PHASES
    if not training and phase not in ("decode", "prefill"):
        if allow_training:
            raise ValueError("workload.phase must be decode, prefill, train, train_fwd, train_bwd, or optimizer")
        raise ValueError("workload.phase must be decode or prefill")
    optimizer = base.get("optimizer")
    if training and not fixed and optimizer not in ("adamw", "muon", "sgdm", "lion"):
        raise ValueError("workload.optimizer must be adamw, muon, sgdm or lion for training")
    if "optimizer" in base and (not training or fixed):
        raise ValueError("workload.optimizer requires a training model configuration")
    defaults = _design_defaults()
    shape_limit = "A different workload changes the operation table and requires a separate mapped plan."
    batch_value = base["batch"] if "batch" in base else use_default(
        "workload.batch", defaults["batch"], "sequences", defaults["source"], limitation=shape_limit)
    batch = _positive_integer(batch_value, "workload.batch")
    if training and "context" not in base:
        raise ValueError("workload.context is required for training (tokens per sequence)")
    call = None
    if "call" in base:
        if training:
            raise ValueError("workload.call requires an inference workload")
        if "context" in base:
            raise ValueError("workload.call conflicts with workload.context")
        shape = _mapping(base["call"], "workload.call")
        if shape.keys() != {"cached_prefix", "query_tokens", "emit_logits"}:
            raise ValueError("workload.call needs cached_prefix, query_tokens and emit_logits")
        call = CallShape(**shape)
        context = call.position_stop
    else:
        context_value = base["context"] if "context" in base else use_default(
            f"workload.context.{phase}", defaults["context"][phase], "tokens", defaults["context"]["source"],
            limitation=shape_limit)
        context = _positive_integer(context_value, "workload.context", zero_allowed=speculative)
    parallelism = _mapping(base.get("parallelism", {}), "workload.parallelism")
    if set(parallelism) - set(_PARALLELISM):
        raise ValueError(f"workload.parallelism fields are {', '.join(_PARALLELISM)}")
    for key, value in parallelism.items():
        _positive_integer(value, f"workload.parallelism.{key}")
    mesh = {**asdict(Parallelism()), **parallelism}
    if (mesh["tp"] * mesh["dp"]) % mesh["ep"]:
        raise ValueError("workload.parallelism.ep must divide workload.parallelism.tp × dp")
    precision = _mapping(base.get("precision", {}), "workload.precision")
    formats = (*_INFERENCE_FORMATS, "optimizer") if training else _INFERENCE_FORMATS
    if set(precision) - set(formats):
        raise ValueError(f"workload.precision fields are {', '.join(formats)}")
    for role, fmt in precision.items():
        if fmt is not None and (not isinstance(fmt, str) or fmt not in FORMAT_BITS):
            raise ValueError(f"unknown workload.precision.{role} format {fmt!r}; choose from {', '.join(FORMAT_BITS)}")
    if training and phase != "train" and parallelism.get("pp", Parallelism.pp) != Parallelism.pp:
        raise ValueError("workload.parallelism.pp must be 1 for training; a pipeline training schedule is required")
    if training and parallelism.get("pp", Parallelism.pp) == Parallelism.pp:
        dp = parallelism.get("dp", Parallelism.dp)
        microbatches = parallelism.get("microbatches", Parallelism.microbatches)
        if batch % dp:
            raise ValueError("workload.batch must be divisible by workload.parallelism.dp")
        if (batch // dp) % microbatches:
            raise ValueError("workload.parallelism.microbatches must divide the sequences per data-parallel rank")
    # A named format sets every role (workloads/format_recipes.py; "checkpoint": the model's own). Without one a design starts from PRECISION.
    named = base.get("format") or (base.get("build") or {}).get("format_recipe")
    result = make_scenario(phase, batch, context, precision if training or named else {**PRECISION, **precision},
                         parallelism, optimizer)
    return replace(result, call=call) if call is not None else result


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


def _scenario_for_source(src, cfg, *, defaults=None, speculative=False, allow_training=False):
    if not src.is_fixed:
        return _scenario(cfg, defaults=defaults, speculative=speculative, allow_training=allow_training)
    table = src.fixed
    if "call" in cfg:
        raise ValueError("workload.call needs a model configuration")
    if allow_training and (table.phase in _TRAINING_PHASES or cfg.get("phase") in _TRAINING_PHASES):
        raise ValueError("workload.model: training requires a generated model graph; operation tables use inference phases")
    effective = _fixed_shape(table)
    stated = {**(defaults or {}), **cfg}
    precision = _mapping(stated.get("precision", {}), "workload.precision")
    parallelism = _mapping(stated.get("parallelism", {}), "workload.parallelism")
    # Validate the stated shape and formats before substituting the table's own values.
    _scenario({**effective, **stated, "parallelism": {**effective["parallelism"], **parallelism}},
              allow_training=allow_training, fixed=True)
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


def _source_and_scenario(key, cfg, root, *, hardware=None, **options):
    from vlsr.fixed_plan import product_input, product_replays_diagnostics

    def resolve():
        source = _source(cfg, root)
        scenario = _scenario_for_source(source, cfg, **options)
        if (hardware is not None and "vector_weight_fmt" not in source.build and not source.is_fixed
                and any(unit.vector_instructions for unit in hardware.compute)):
            model = source.model_config(training=scenario.phase in _TRAINING_PHASES)
            if model.weight_dtype == "fp16":
                # Store inferred FP16 gains in the characterized 16-bit format at deployment.
                source.build["vector_weight_fmt"] = "bf16"
        if hardware is not None and scenario.phase == "decode" and not source.is_fixed and "sampling_implementation" not in source.build:
            from vlsr.gpu_sampler import launches_kernels

            if launches_kernels(hardware):          # a serving stack's one-pass sampler, not a tree of launches (docs/GPU_SAMPLER.md)
                source.build["sampling_implementation"] = "gumbel_max"
        routed = [unit for unit in (hardware.compute if hardware is not None else ()) if unit.vector_instructions]
        # The Gumbel-max sampler's log lowering (workloads/sampling.py) exists only in inference builds; training
        # builders refuse unknown build options (vlsr/training_design.py).
        if (routed and not source.is_fixed and "log_by_recipe" not in source.build
                and scenario.phase not in _TRAINING_PHASES
                and source.build.get("sampling_implementation") == "gumbel_max"
                and not any(op in unit.vector_instructions for unit in routed for op in ("log", "log2"))):
            source.build["log_by_recipe"] = True
        if (hardware is not None and scenario.phase == "decode" and not source.is_fixed
                and "gdn_fused_decode" not in source.build
                and RECURRENT_DECODE_FUSION in (hardware.fusion.patterns or ())):
            # The hardware's kernel library runs the recurrent-state decode update as one kernel (state read once,
            # written once): build that lowering. Decided by the hardware's fusion declaration, not the model.
            source.build["gdn_fused_decode"] = True
            if "recurrent_tile_capacity_bytes" not in source.build and hardware.memory:
                # The tile must fit in the innermost memory level of one compute engine.
                local = hardware.memory[0]
                regions = 1 if local.scope == "per_unit" else (local.addressable_regions or 1)
                source.build["recurrent_tile_capacity_bytes"] = float(local.capacity_bytes) / regions
        return source, scenario

    source, scenario = product_input(key, resolve)
    if not source.is_fixed and product_replays_diagnostics():
        # Full reports reproduce model metadata diagnostics. The built workload
        # and validated scenario are still the captured ones.
        source = copy(source)
        source.cfg = None
        # Reload here, where the captured run first read the config, so the replay's diagnostics keep their order.
        source.model_config(training=scenario.phase in _TRAINING_PHASES)
    return source, scenario


def _workload(src, scenario, *, training_local_group=None):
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
            field = "workload.call" if scenario.call is not None else "workload.context"
            raise ValueError(f"{field} requests {scenario.seq_len} tokens, "
                             f"but {src.ref!r} supports {context_limit}")
    try:
        return (src.workload(scenario, training_local_group=training_local_group) if training_local_group is not None
                else src.workload(scenario))
    except ValueError as exc:
        if "BuildOptions." in str(exc):
            problem = str(exc).split(". Pass ", 1)[0]
            raise ValueError(problem.replace("BuildOptions.", "workload.build.")) from exc
        raise


def _model_source(src):
    """Where the model config came from: Hub repository and commit, and the hash of the config.json read."""
    prov = src.model_config().provenance
    out = {key: prov[key] for key in ("repo_id", "revision", "config_file_sha256") if prov.get(key) is not None}
    out["copy"] = ("local copy with _source.json" if prov.get("sidecar") else
                   "Hugging Face Hub" if prov.get("repo_id") else "local file without a recorded repository")
    return out


def _loop_summary(src, report):
    """Summarize declared accesses at the shared weights' resident levels."""
    import re

    loop = src.model_config().loop
    if loop is None or report is None:
        return None
    meta = report.provenance.get("workload_meta", {}).get("weights", {})
    lanes = report.expert_residency_by_lane or (report.residency,)
    out = {"layers": [loop.start, loop.end], "passes": loop.passes, "weights_shared_across_passes": True}
    totals = {}
    for lane in lanes:
        for record in lane:
            if record.cls != "weight" or not (layer := re.match(r"L(\d+)\.", record.tensor)):
                continue
            if not loop.start <= int(layer.group(1)) < loop.end:
                continue
            bank = record.tensor.partition("#expert=")[0]
            kind = "experts" if meta.get(bank, {}).get("expert") else "dense"
            homes, reads, traffic = totals.setdefault(kind, ({}, {}, {}))
            for by_level, amount in ((homes, record.bytes), (reads, record.read_bytes), (traffic, record.traffic_bytes)):
                by_level[record.level] = by_level.get(record.level, float()) + amount
    for kind, (homes, reads, traffic) in totals.items():
        homes, reads, traffic = ({level: amount / len(lanes) for level, amount in by_level.items()}
                                 for by_level in (homes, reads, traffic))
        out[kind] = {"bytes_per_rank": sum(homes.values()), "bytes_by_level": homes,
                     "read_bytes_per_step": sum(reads.values()), "read_bytes_by_level": reads,
                     "traffic_bytes_per_step": sum(traffic.values()), "traffic_bytes_by_level": traffic}
    return out


def _summary(src, scenario, ranks, report=None):
    details = report.provenance.get("workload_meta", {}) if report is not None and not src.is_fixed else {}
    loop = None if src.is_fixed else _loop_summary(src, report)
    detail = {name: entry["value"] for name, entry in details.get("precision", {}).items()
              if entry["value"] is not None}
    return {
        "model": src.ref,
        "revision": (src.model_config().provenance.get("revision") if not src.is_fixed else None),
        **({"model_source": _model_source(src)} if not src.is_fixed else {}),
        **({"loop": loop} if loop is not None else {}),
        "phase": report.phase if report is not None else scenario.phase,
        "batch": report.batch_system if report is not None else scenario.batch,
        "context": report.seq_len if report is not None else scenario.seq_len,
        "precision": detail or {key: value for key, value in asdict(scenario.precision).items() if value is not None},
        "parallelism": asdict(scenario.parallelism),
        **({"optimizer": scenario.optimizer} if scenario.optimizer is not None else {}),
        "active_ranks": report.chips if report is not None else scenario.parallelism.chips,
        **({"sampling": details["sampling"]} if "sampling" in details else {}),
        **({"call": details["call"]} if "call" in details else {}),
        **({"scored_positions_per_sequence": details["scored_positions_per_sequence"]}
           if "scored_positions_per_sequence" in details else {}),
        "installed_ranks": ranks,
        "expert_routing": (details.get("build_options", {}).get("expert_routing") or
                           ("supplied routing probabilities (inclusion marginals); uniform in unspecified layers"
                            if details.get("build_options", {}).get("expert_probs") else "uniform where applicable")),
        **({"expert_routing_layers": details["expert_routing_layers"]}
           if "expert_routing_layers" in details else {}),
    }


def _capacity_disclosure(source, scenario, hw, report, options, vocabularies, local_group):
    """Describe the resolved model and check any declared vocabulary alternatives."""
    model = source.model_config()
    dimensions = {"vocab_size": model.vocab_size, "score_vocab_size": model.score_vocab_size,
                  "hidden_size": model.hidden_size, "num_layers": model.num_layers,
                  "tie_word_embeddings": model.tie_word_embeddings,
                  "intermediate_sizes": sorted({layer.mlp.intermediate for layer in model.layers
                                                if layer.mlp is not None})}
    for label, attr in (("attention_heads", "n_heads"), ("kv_heads", "n_kv_heads"), ("head_sizes", "head_dim")):
        dimensions[label] = sorted({getattr(layer.mixer, attr) for layer in model.layers
                                    if hasattr(layer.mixer, attr)})
    on_die = {level.name: {"resident_bytes": level.used_bytes,
                           "reserved_bytes": level.reserved_staging_bytes + level.reserved_scratch_bytes,
                           "available_bytes": level.capacity_bytes}
              for level in report.levels if level.location == "on_die"}
    scope = {"on_die_per_rank": on_die, "vocabulary_probes": []}
    for vocab in vocabularies:
        if vocab <= model.vocab_size:
            continue
        probe = copy(source)
        probe.cfg = replace(model, vocab_size=vocab)
        ir = probe._build_workload(scenario, local_group)
        try:
            trial, _ = run_point(hw, ir, {**options, "assumption_sensitivity": False, "provenance": False})
        except CapacityError as error:
            scope["vocabulary_probes"].append({
                "vocab_size": vocab, "status": "refused for capacity", "tensor": error.tensor,
                "required_resident_bytes": error.required_resident_bytes,
                "eligible_tiers": {tier: on_die[tier]["available_bytes"] for tier in error.eligible_tiers if tier in on_die},
                "reason": str(error),
            })
        else:
            scope["vocabulary_probes"].append({
                "vocab_size": vocab, "status": "fits" if trial.feasible else "infeasible",
            })
    return dimensions, scope


def _mapping_constraints(report):
    native, attention, projections, vectors = 0, 0, 0, 0
    online_attention = int()
    split_attention = int()
    fallback = defaultdict(int)
    by_bank = defaultdict(int)
    binding = defaultdict(int)
    fallback_messages = []
    decisions = report.provenance.get("mapping_decisions", {})
    coverage = report.provenance.get("operation_coverage", {})
    by_mode = defaultdict(int)
    for row in coverage.values():
        by_mode[row["mode"]] += 1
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
    inputs = report.provenance.get("mapping_inputs")
    if not any((native, attention, fallback_messages, decisions, coverage, inputs)):
        return None
    return {
        "native_gemms": native,
        "native_attention_groups": attention,
        "native_online_attention_groups": online_attention,
        "native_split_attention_groups": split_attention,
        "attention_split": (report.options.get("mapper_options") or {}).get("attention_split", "auto"),
        "native_projection_groups": projections,
        "native_fused_vector_ops": vectors,
        **({"decisions": decisions} if decisions else {}),
        **({"input_evidence": inputs} if inputs else {}),
        **({"schedule_search": report.provenance["mapping_search"]}
           if "mapping_search" in report.provenance else {}),
        **({"operation_coverage": coverage, "coverage_by_mode": dict(sorted(by_mode.items()))} if coverage else {}),
        "analytic_gemms_by_reason": dict(sorted(fallback.items())),
        "fallback_messages": fallback_messages,
        "gemms_by_active_banks": dict(sorted(by_bank.items())),
        "native_kernels_by_binding": dict(sorted(binding.items())),
        **({"projection_gemv_activity": report.provenance["projection_gemv_activity"]}
           if "projection_gemv_activity" in report.provenance else {}),
        **({"accelforge": report.provenance["accelforge"]} if native or attention else {}),
    }


def _constraints(report, *, include_expert_routing=False):
    from vlsr.thermal import sram_temperature_status

    evaluated = {}
    if report.power_limit_w is not None and not report.metric_coverage.get("board_power"):
        evaluated["package.power_limit_w"] = {"limit_w_per_rank": report.power_limit_w}
    thermal = report.thermal_detail
    if report.thermal_checked and thermal.get("model") == "w_per_mm2" and thermal.get("max_w_per_mm2") is not None:
        evaluated["thermal.max_w_per_mm2"] = {
            "limit_w_per_mm2": thermal["max_w_per_mm2"], "die_power_density_w_mm2": thermal["w_per_mm2"],
        }

    residency = defaultdict(lambda: defaultdict(float))
    transient = defaultdict(lambda: defaultdict(float))
    roles = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    expert_shards = defaultdict(set)
    kv_pages = defaultdict(lambda: {"allocated_bytes": 0.0, "read_bytes": 0.0, "write_bytes": 0.0})
    page_names = set()
    stages = report.provenance.get("workload_meta", {}).get("pipeline_stages", [])
    model_roles = {call["stage"] for call in stages}
    for tensor in report.residency:
        if tensor.is_transient:
            transient[tensor.level][tensor.cls] += tensor.bytes
            continue
        residency[tensor.level][tensor.cls] += tensor.charged_bytes
        if tensor.kv_page_range is not None:
            kv_pages[tensor.level]["allocated_bytes"] += tensor.charged_bytes
            page_names.add(tensor.tensor)
        role = tensor.tensor.partition(".")[0]
        if role in model_roles:
            roles[role][tensor.level][tensor.cls] += tensor.charged_bytes
        if tensor.expert_shard is not None:
            expert_shards[tensor.level].add(tensor.expert_shard)
    from vlsr.hardware_coverage import nullable_sum

    if report.expert_routing:
        expert_shards.clear()
        for layer in report.expert_routing["layers"].values():
            for rank in layer["rank_layout"]:
                for expert, banks in rank["expert_tiers"].items():
                    for tier in set(banks.values()):
                        expert_shards[tier].add((layer["physical_layer"], expert))
    paths = defaultdict(lambda: defaultdict(float))
    network_schedules = {}
    for op in report.ops:
        for tier, traffic in op.mapped_traffic.items() if page_names else ():
            for name, entry in traffic.items():
                tensor = entry.staging_source[0] if entry.staging_source else name
                if tensor in page_names:
                    kv_pages[tier]["read_bytes"] += entry.read_bytes
                    kv_pages[tier]["write_bytes"] += entry.write_bytes
        schedule = op.models.get("collective", {}).get("schedule")
        if schedule is not None:
            network_schedules[op.name] = schedule
        for name, parts in op.collective_by_link.items():
            for key, value in parts.items():
                if not key.startswith("range_"):
                    paths[name][key] = nullable_sum(paths[name][key], value)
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
    miller_sizing = {name: row["miller_sizing"] for name, row in report.options.get("link_activity", {}).items()
                     if "miller_sizing" in row}
    return {
        **({"default_assumptions": report.default_assumptions} if report.default_assumptions else {}),
        **({"link_miller_sizing": miller_sizing} if miller_sizing else {}),
        **({"asserted": report.asserted} if report.asserted else {}),
        "feasible": report.feasible,
        **sram_temperature_status((report.thermal_detail,)),
        **report.expert_status(),
        "warnings": report.warnings,
        "infeasibility_reasons": report.infeasibility_reasons,
        "critical_path_seconds": dict(sorted(report.time_by_component.items(), key=lambda kv: -kv[1])),
        "capacity_bytes": capacities,
        **({"addressed_sram": report.provenance["addressed_sram"]} if "addressed_sram" in report.provenance else {}),
        **({"addressed_dram": report.provenance["addressed_dram"]} if "addressed_dram" in report.provenance else {}),
        "resident_bytes_by_class": {name: dict(classes) for name, classes in residency.items()},
        "transient_tensor_bytes_by_class": {name: dict(classes) for name, classes in transient.items()},
        "resident_bytes_by_role": {role: {tier: dict(classes) for tier, classes in levels.items()}
                                   for role, levels in roles.items()},
        "expert_layer_assignments_by_tier": {name: len(values) for name, values in expert_shards.items()},
        "bytes_moved_by_tier": {level.name: level.bytes_moved for level in report.levels},
        **({"kv_pages_by_tier": dict(kv_pages)} if kv_pages else {}),
        "dram_timing": report.dram_timing,
        "energy_j_per_rank": None if report.metric_coverage.get("step_energy") else report.energy_by_component,
        **({"metric_coverage": report.metric_coverage} if report.metric_coverage else {}),
        "collective_path_per_rank": {name: dict(parts) for name, parts in paths.items()},
        **({"collective_schedules": network_schedules} if network_schedules else {}),
        "path_costs": report.path_costs,
        "memory_completion": report.memory_completion,
        **({"hardware_cache": report.hardware_cache} if report.hardware_cache else {}),
        "thermal": report.thermal_detail,
        **report.unchecked_constraints(),
        **({"evaluated_limits": evaluated} if evaluated else {}),
        "clock_limited_by": report.clock_limited_by,
        **({"clock_domains": report.clock_domains} if report.clock_domains else {}),
        **({"bandwidth_paths": report.clock_bandwidth_paths} if report.clock_bandwidth_paths else {}),
        **({"physical_floor": report.physical_floor} if report.physical_floor is not None else {}),
        **({"expert_routing": report.expert_routing} if include_expert_routing and report.expert_routing else {}),
        **({"expert_routing_layers": report.provenance["workload_meta"]["expert_routing_layers"]}
           if include_expert_routing and "expert_routing_layers" in report.provenance.get("workload_meta", {}) else {}),
        **({"mapping": mapping} if mapping else {}),
    }


_WORKLOAD_KEYS = ("model", "revision", "build", "phase", "context", "batch", "precision", "format", "parallelism", "call", "optimizer",
                  "pipeline", "capacity_vocabulary_probes")


def _host_process_warning(record) -> bool:
    """A warning from the worker-pool library about its own processes, not the design, or a ResourceWarning: the
    interpreter's garbage collection of an unclosed object (e.g. Python 3.14's "Implicitly cleaning up
    <HTTPError 404>" after a Hub lookup), whose timing depends on the process, not the design."""
    if issubclass(record.category, ResourceWarning):
        return True
    try:
        import joblib
    except ImportError:
        return False
    return Path(record.filename).resolve().is_relative_to(Path(joblib.__file__).resolve().parent)


class _PrivateDesignMapping(dict):
    """A freshly parsed declaration owned by an internal evaluator caller."""


def evaluate_config(config: str | Path | Mapping[str, Any], *, detail: bool | Literal["operation_times"] = False,
                    mapper_options: Mapping[str, Any] | None = None, marginal: bool = False,
                    config_dir: Path | None = None) -> dict:
    """Load one YAML or mapping and evaluate a single model call or serving graph.

    ``mapper_options`` overrides entries of ``options.mapper_options`` before the
    usual input validation, so a command-line setting is checked and reported
    exactly as the same YAML entry would be. For an in-memory mapping,
    ``config_dir`` is the directory that declares its file references.
    """
    from vlsr.backends import native_registrations as native_backends
    from vlsr.cache_traffic import window_outcome_scope
    from vlsr.fixed_plan import product_active
    from vlsr.mappers import native_registrations as native_mappers
    from vlsr.memory_pricing import compiled_declaration_routes

    plain_overrides = mapper_options is None or (type(mapper_options) is dict and all(
        type(key) is str and type(value) in (type(None), str, bool, int, float)
        for key, value in mapper_options.items()
    ))
    owned = (type(config) in (str, PosixPath, WindowsPath, _PrivateDesignMapping) and plain_overrides
             and not product_active() and native_backends() and native_mappers())
    from vlsr import package_technology, techpack

    pack = techpack.pack_for_config(config, config_dir)
    with window_outcome_scope(), compiled_declaration_routes(owned), techpack.use(pack), \
            package_technology.active(package_technology.for_config(config)):
        def evaluate_once():
            return _evaluate_config_in_scope(config, detail=detail, mapper_options=mapper_options, marginal=marginal,
                                             config_dir=config_dir)

        if product_active():
            result = evaluate_once()
        else:
            from vlsr.lookup_bound import answered, lines as lookup_bound_lines

            result, bounded = answered(evaluate_once, lambda found: found.get("kind") == "partial",
                                       lambda found: (found.get("results") or {}).get("tokens_per_s"))
            if bounded and isinstance(result.get("results"), dict):
                result["results"]["bounded_inputs"] = bounded
                result["results"]["warnings"] = [*(result["results"].get("warnings") or ()), *lookup_bound_lines(bounded)]
    if pack is not None and pack.name != techpack.DEFAULT and isinstance(result, dict):
        # Only a non-default pack is reported, so default results stay byte-identical.
        result["techpack"] = pack.summary()
    return result


def _evaluate_config_in_scope(config, *, detail, mapper_options, marginal, config_dir) -> dict:
    with native_plan_scope(), warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        data, root = _read_design(config, config_dir=config_dir)
        options = _mapping(data.get("options", {}), "options")
        excluded = options.get("exclude_terms", [])
        if not isinstance(excluded, (list, tuple)) or any(not isinstance(term, str) for term in excluded):
            raise ValueError("options.exclude_terms must list cost terms")
        if mapper_options:
            declared = _mapping(options.get("mapper_options", {}), "options.mapper_options")
            data = {**data, "options": {**options, "mapper_options": {**declared, **mapper_options}}}
        from vlsr.estimate_range import capture_estimate, estimate_range
        from vlsr.asserted import serving_link_declarations, serving_sensitivities
        from vlsr.clock_domains import isolate_mapped_reports
        from vlsr.fixed_plan import product_active
        from vlsr.marginal import marginal_options

        if marginal:
            options = _mapping(data.get("options", {}), "options")
            stated = options.get("marginal", True)
            data = {**data, "options": {**options, "marginal": True if stated is False else stated}}
        options = data.get("options", {})
        settings = marginal_options(options["marginal"]) if "marginal" in options else None
        plain = {**data, "options": {k: v for k, v in options.items() if k != "marginal"}} if "marginal" in options else data
        link_assertions = "pools" in plain and bool(serving_link_declarations(plain.get("asserted", {})))
        captured = None
        if product_active():
            result = _evaluate_design(plain, root, detail)
        else:
            with collect_defaults() as assumptions:
                result, captured = capture_estimate(_evaluate_design, plain, root, detail,
                                                    retain_links=link_assertions, retain_defaults=True)
            if result["kind"] == "partial":
                captured = None
            else:
                plan = captured[0]
                if settings is not None:
                    from vlsr.marginal import analyze
                    from vlsr.marginal_steps import product_purchases

                    result["marginal_value"] = analyze(
                        plan, result, settings, purchases=lambda opts: product_purchases(plan, result, opts))
                disclose_defaults(result, plan, assumptions)
                if link_assertions and captured is not None:
                    with isolate_mapped_reports():
                        result["results"]["asserted"] = serving_sensitivities(plan, result)
    # The options this run used: the configuration's entries with any
    # command-line overrides applied, as written (defaults come from the code).
    result["options"] = deepcopy(data.get("options", {}))
    # Which contraction mapper this result used: stated in options.mapper, else the installed default.
    stated = (data.get("options") or {}).get("mapper")
    if isinstance(stated, Mapping):
        stated = {**stated, "*": stated.get("*") or default_contraction_mapper()}
    result["contraction_mapper"] = deepcopy(stated) if stated else default_contraction_mapper()
    result["option_overrides"] = {"mapper_options": dict(mapper_options)} if mapper_options else {}
    result["diagnostics"] = list(dict.fromkeys(str(record.message) for record in records
                                               if not _host_process_warning(record)))
    from vlsr.split_step import current as _step_edit
    if captured is not None and _step_edit() is None and (options.get("estimate_range") is not False or any(
            entry.term.target["kind"] == "controller_scenarios" for entry in captured[1])):
        with native_plan_scope():
            estimate = estimate_range(result, *captured)
        result["estimate_range"] = estimate
        if result["kind"] == "training" and (bounds := estimate.get("controller_elapsed_s")) is not None:
            result["results"]["step_time_range_s"] = bounds
    return result


_SIZING_PASSES = 4


def _evaluate_design(data, root, detail):
    """Map the workload on crossings at their datapath upper bound, size each consumer crossing
    from the mapped operand traffic, and evaluate on the sized crossings."""
    from vlsr.clock_domains import (clock_mode, collect_mapped_reports, crossing_sizing, demands_keep_upper_bound,
                                          mapped_crossing_demands, mapped_crossing_traffic, mapped_sizing_active,
                                          merge_demands)
    from vlsr.evaluate import crossing_sizing_probe
    from vlsr.fixed_plan import product_decision

    if mapped_sizing_active():
        return _evaluate_mapped(data, root, detail)

    def evaluated(demands):
        # Sizing reads only the probe's crossing observations; its report is discarded.
        with collect_mapped_reports() as (reports, _, lowered), mapped_crossing_traffic(demands), \
                crossing_sizing_probe():
            _evaluate_mapped(data, root, detail)
        return reports, lowered

    def size_crossings():
        hardware = data.get("hardware")
        clocks = hardware.get("clock_domains") if isinstance(hardware, dict) else None
        if ("pools" not in data and isinstance(clocks, dict) and clocks.get("mode") == "shared"
                and clock_mode(_hardware_config(data, root)) == "shared"):
            # Shared-clock hardware installs no crossings. The final evaluation still captures the plan.
            return {}, 2
        if "pools" not in data and not _load_design_hardware(_hardware_config(data, root)).meta.get("_clock_bridges"):
            # Neither does hardware whose units state no clock domains (every rate preset): no kernel can move a word
            # through a crossing, so the probe would find no demand and the published evaluation is pass two.
            return {}, 2
        reports, _ = evaluated({})
        demands, passes = mapped_crossing_demands(reports), 2
        # The published evaluation can serve as pass two when no demand can
        # lower an installed crossing. The probe would have no deficit to find.
        while passes < _SIZING_PASSES and not demands_keep_upper_bound(demands):
            reports, lowered = evaluated(demands)
            if crossing_sizing(reports, lowered)["fixed_point"]:
                break
            # Lanes only grow from here, up to the upper bound, so the sizing settles.
            demands = merge_demands(demands, mapped_crossing_demands(reports))
            passes += 1
        return demands, passes

    sized, passes = product_decision(("mapped crossing traffic", None), size_crossings, immutable=True)
    with collect_mapped_reports() as (reports, _, lowered), mapped_crossing_traffic(sized):
        result = _evaluate_mapped(data, root, detail)
    # A replay reuses the captured sizing and its record.
    record = product_decision(("crossing sizing", None),
                              lambda: crossing_sizing(reports, lowered, passes=passes), immutable=True)
    constraints = result.get("constraints") or {}
    # Layer-pipeline stages and serving stages each publish their own clock domains.
    stages = (*constraints.get("stage_constraints", ()), *(result.get("stages") or ()))
    for domains in (constraints.get("clock_domains"), *((stage.get("constraints") or {}).get("clock_domains")
                                                        for stage in stages)):
        if domains and "mapped_crossings" in domains:
            domains["crossing_sizing"] = deepcopy(record)
    if not record["fixed_point"]:
        _publish_unsettled_sizing(result, record)
    return result


def _publish_unsettled_sizing(result, record):
    """State that the published die's crossings did not settle: the last evaluation needs lanes
    beyond those installed, so the crossing sizing is unverified, with the crossings named."""
    reason = (f"crossing sizing did not reach a fixed point after {record['passes']} passes: "
              f"{', '.join(record['exceeding'])}")
    metrics = result.get("results")
    if not isinstance(metrics, dict):
        return
    metrics["crossing_sizing_status"] = reason
    if metrics.get("feasibility_status") != "infeasible" and metrics.get("feasible") is not False:
        metrics["feasibility_status"] = "unverified"
    metrics["unverified_reasons"] = list(dict.fromkeys([*metrics.get("unverified_reasons", ()), reason]))


def _evaluate_mapped(data, root, detail):
    from vlsr.fixed_plan import product_repricing

    detail = detail and not product_repricing()
    if "pools" in data and isinstance(data.get("schedule"), dict) and data["schedule"].get("policy") == "training":
        from vlsr.training_design import evaluate_training_stage

        return evaluate_training_stage(data, root, bool(detail))
    if "pools" in data:
        from vlsr.clock_domains import MODEL_INFERENCE, run_time_traffic
        from vlsr.serving import evaluate_serving_config

        # A serving pool's die is installed before the requests it admits exist, so its
        # crossings serve every request shape the schedule can present.
        with run_time_traffic(MODEL_INFERENCE):
            return evaluate_serving_config(data, root, detail=bool(detail))
    return _evaluate_config(data, root, detail)


def _screen_service(estimate, lower, margin, threshold):
    if estimate + (margin or 0.0) <= threshold:
        return True
    return False if lower is None or lower > threshold else None


def _scores_prefill_positions(source, scenario):
    return (scenario.call is None and scenario.phase == "prefill" and scenario.seq_len > 1
            and source.build.get("prefill_logits") == "all")


def _single_call_latency(summary, phase, slo, call=None, *, all_prefill_scores=False):
    if phase == "train":
        if slo is not None:
            raise ValueError("slo: TTFT and TPOT require an inference workload")
        return {}
    pipeline = summary.get("pipeline", {})
    step = summary["step_time_s"]
    timing_unavailable = bool((summary.get("memory_completion") or {}).get("unpublished"))
    if all_prefill_scores or (call is not None and (call.query_tokens > 1 or not call.emit_logits)):
        if slo is not None:
            if all_prefill_scores:
                raise ValueError("slo TTFT and TPOT require autoregressive output; workload.build.prefill_logits: all "
                                 "scores supplied prompt positions together")
            if call.query_tokens > 1:
                raise ValueError("slo TTFT and TPOT require autoregressive output; workload.call.query_tokens "
                                 "describes queries supplied together")
            raise ValueError("slo requires workload.call.emit_logits: true")
        return {"call_seconds": step if summary["feasible"] and not timing_unavailable else None,
                "ttft_s": None, "tpot_s": None, "slo_tokens_per_s": None, "slo": None,
                "scope": ("One invocation scoring supplied queries." if all_prefill_scores or call.emit_logits else
                          "One model call with head and sampling omitted.")}
    ttft = pipeline.get("completion_latency_s", step)
    tpot = step if phase == "decode" else None
    eligible = bool(summary["feasible"])
    unverified = timing_unavailable or bool(summary.get("sram_temperature_failures")) or summary["feasible"] is None or (
        eligible and summary.get("precision_status") == "unverified")
    margin = summary.get("slo_service_margin_s")
    if slo is not None:
        _mapping(slo, "slo")
        _keys(slo, [], ["ttft_s", "tpot_s"])
        for key, value in slo.items():
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"slo.{key} must be positive seconds")
        if "tpot_s" in slo and phase != "decode":
            raise ValueError("TPOT needs a decode stage; combine prompt and generation in a serving graph")
        threshold = min(slo.get("ttft_s", float("inf")), slo.get("tpot_s", float("inf")))
        if eligible and not unverified:
            if "first_microbatch_s" in pipeline:
                eligible = ttft <= slo.get("ttft_s", float("inf")) and step <= slo.get("tpot_s", float("inf"))
                if eligible and pipeline["completion_status"] != "complete":
                    eligible = None
            elif ttft < step:
                screens = [_screen_service(ttft, None, margin, slo.get("ttft_s", float("inf"))),
                           _screen_service(step, summary.get("step_time_lower_bound_s"), margin,
                                           slo.get("tpot_s", float("inf")))]
                eligible = False if False in screens else None if None in screens else True
            else:
                eligible = _screen_service(step, summary.get("step_time_lower_bound_s"), margin, threshold)
            unverified = eligible is None
    rate = summary.get("tokens_per_s")
    if "feasibility_status" in summary:
        status = {"feasibility_status": summary["feasibility_status"],
                  **({"precision_status": summary["precision_status"]} if "precision_status" in summary else {}),
                  "slo_service_margin_s": margin,
                  "slo_eligible": None if unverified else eligible}
    else:
        status = {}
    modeled_latency = not timing_unavailable and (
        summary["feasible"] or ("first_microbatch_s" in pipeline and summary.get("nominal_tokens_per_s") is not None))
    latency = {
        **({"metrics_scope": summary["metrics_scope"]} if summary.get("metrics_scope") in
           ("nominal counterfactual", "unqualified thermal schedule", "unqualified SRAM temperature") else {}),
        "ttft_s": ttft if modeled_latency else None,
        "tpot_s": tpot if modeled_latency else None,
        "slo_tokens_per_s": (rate if eligible else float()) if slo is not None and not unverified else None,
        "slo": slo,
        **status,
        "scope": "One isolated model call, including any routed stages. Decode starts with cached context.",
    }
    if "first_microbatch_s" in pipeline:
        latency.update(slo_eligible=None if unverified else eligible,
                       timing_status="unavailable" if timing_unavailable else pipeline["completion_status"],
                       counterfactual_service=({"ttft_s": ttft, "tpot_s": tpot}
                                               if not timing_unavailable and summary["feasible"] is False else None),
                       first_microbatch_s=pipeline["first_microbatch_s"] if modeled_latency else None,
                       ttft_basis="last microbatch in the finite batch",
                       scope="One finite batch. Decode starts with cached context and the next batch waits for sampling.")
    return latency


def _comparison_scope(hw, phase, options, token_kind=None, *, joint=False, installed_idle=False):
    return {
        "denominator": "training tokens processed per optimizer step" if token_kind == "training" else
                       "supplied query positions per system step" if token_kind == "query" else
                       "prompt tokens processed per system step" if phase == "prefill"
                       else "output tokens committed per system step",
        "energy_boundary": ("Active-rank compute and memory, routed network energy and installed device and "
                            "network idle for the evaluated step."
                            if installed_idle and hw.system.collective_hierarchy.get("levels") else
                            "Model-priced dynamic energy of active ranks and idle energy of powered installed ranks "
                            "for the full evaluated step." if installed_idle else
                            "Active-rank computation and memory, routed network dynamic energy and installed network "
                            "idle for the evaluated step." if hw.system.collective_hierarchy.get("levels") else
                            "Model-priced dynamic and idle energy of the active ranks plus external switch charges "
                            "for the full evaluated step." if joint else
                            "Model-priced dynamic and idle energy of the active ranks for the full evaluated step."),
        "power_thermal_policy": {
            "thermal": options.get("thermal_policy", hw.thermal.policy),
            "thermal_model": hw.thermal.model, "power_limit_w_per_rank": hw.package.power_limit_w,
        },
    }


def _evaluate_config(data, root, detail, *, require_memory_completion=False, attention_execution=None):
    from contextlib import ExitStack

    with ExitStack() as traffic:
        return _evaluate_model_config(data, root, detail, traffic, require_memory_completion=require_memory_completion,
                                      attention_execution=attention_execution)


def _formats_of_chip(hw, cfg):
    """The default formats, on a chip whose matrix units have no int8 (Gaudi 3, Trainium2): 8-bit floating point where it
    has that, else bf16. Only formats the workload leaves out change, and only on a chip that could not run the default."""
    from vlsr.evaluate import MATRIX_KINDS, _multiplies_in

    units = [unit for unit in hw.compute if unit.kind in MATRIX_KINDS]
    stated = cfg.get("precision") or {}
    default = PRECISION["compute"]
    named = cfg.get("format") or (cfg.get("build") or {}).get("format_recipe")      # states every role by itself
    if (named or not units or cfg.get("phase") in _TRAINING_PHASES or not isinstance(stated, dict) or stated.get("compute")
            or any(_multiplies_in(unit, default) or default in (unit.emulates or {}) for unit in units)):
        return cfg, None
    fmt = next((f for f in ("fp8_e4m3", "bf16") if any(_multiplies_in(unit, f) for unit in units)), None)
    if fmt is None:
        return cfg, None
    chosen = {role: fmt for role in ("weights", "activations", "compute") if role not in stated}
    return ({**cfg, "precision": {**chosen, **stated}},
            f"{hw.name} multiplies in no {default}, the default format: {', '.join(chosen)} are {fmt} here")


def _evaluate_model_config(data, root, detail, traffic, *, require_memory_completion, attention_execution):
    from vlsr.fixed_plan import product_decision, product_hardware, product_pricing, product_replays_diagnostics, product_repricing

    declaration = product_decision(("hardware declaration", None), lambda: _hardware_config(data, root))
    hw = product_hardware(None, lambda: _load_design_hardware(declaration))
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
    stated_cfg, (cfg, format_note) = cfg, _formats_of_chip(hw, cfg)
    source, scenario = _source_and_scenario("single call source", cfg, root, hardware=hw, allow_training=True)
    if source.is_fixed:                 # an operation table brings its own formats
        cfg, format_note = stated_cfg, None
    training = scenario.phase in _TRAINING_PHASES
    if not training and not source.is_fixed:
        from vlsr.clock_domains import MODEL_INFERENCE, run_time_traffic

        # A die that serves a model admits whatever batch and context its requests bring, so the stated
        # call is one operating point of the traffic its crossings carry. An operation table and a
        # training step state all the traffic the die carries.
        traffic.enter_context(run_time_traffic(MODEL_INFERENCE))
    probe_field = "workload.capacity_vocabulary_probes"
    vocabularies = cfg.get("capacity_vocabulary_probes", [])
    if not isinstance(vocabularies, list):
        raise ValueError(f"{probe_field} must list positive vocabulary sizes")
    vocabularies = tuple(_positive_integer(value, probe_field) for value in vocabularies)
    if len(set(vocabularies)) != len(vocabularies):
        raise ValueError(f"{probe_field} must list distinct vocabulary sizes")
    if vocabularies and source.is_fixed:
        raise ValueError(f"{probe_field} requires a generated model")
    if training and "slo" in data:
        raise ValueError("slo requires an inference workload; training reports step duration")
    token_kind = "prompt" if scenario.phase == "prefill" else "output"
    all_prefill_scores = _scores_prefill_positions(source, scenario)
    if all_prefill_scores or (scenario.call is not None and (scenario.call.query_tokens > 1 or not scenario.call.emit_logits)):
        token_kind = "query"
    from vlsr.layer_pipeline import pipeline_spec
    from vlsr.routed_pipeline import applies, evaluate_routed_pipeline

    if "pipeline" in cfg and cfg["pipeline"] is None:
        raise ValueError("workload.pipeline must be a mapping")
    if training:
        token_kind = "training"
    pipeline = pipeline_spec(cfg["pipeline"], scenario) if "pipeline" in cfg else None
    if pipeline is not None or (applies(hw, scenario) and source.build.get("expert_routing") is None):
        if training and scenario.parallelism.pp == Parallelism.pp:
            raise ValueError("workload.parallelism requires a routed training schedule on this topology")
        if vocabularies:
            raise ValueError(f"{probe_field} requires a single-call workload without routed stages")
        result = evaluate_routed_pipeline(hw, source, scenario, options, placement, detail=bool(detail),
                                          pipeline=pipeline)
        from vlsr.design_cost import cost_proxy

        result["latency"] = _single_call_latency(result["results"], scenario.phase, data.get("slo"), scenario.call,
                                                 all_prefill_scores=all_prefill_scores)
        result["comparison_scope"] = _comparison_scope(
            hw, scenario.phase, options, token_kind,
            installed_idle=all("installed_idle" in stage["constraints"].get("thermal", {})
                               for stage in result["constraints"]["stage_constraints"]))
        result["results"]["token_kind"] = token_kind
        result["hardware"] = {**described_hardware(hw), **result["hardware"]}
        result["cost_proxy"] = cost_proxy(hw, result["results"]["tokens_per_s"]
                                          if result["results"]["feasible"] else None, options=data.get("cost"),
                                          token_kind=result["results"]["token_kind"])
        return result
    local_group = None
    if training:
        from vlsr.training_design import validate_training_workload, training_local_ring

        validate_training_workload(source, scenario)
        local_group = training_local_ring(hw, scenario)
    ir = product_decision("single call workload",
                          lambda: _workload(source, scenario, training_local_group=local_group), immutable=True)
    if attention_execution == "materialized_operators":
        # The worksheet prices device operators. An inference launch assertion is a separate scope.
        excluded = dict.fromkeys((*options["exclude_terms"], "launch", "min_kernel", "kernel_fixed"))
        options = {**options, "exclude_terms": list(excluded), "_dispatch_enabled": False}
        ir = replace(ir, ops=[replace(op, fusion_group=None, fusion_kind=None)
                              if op.fusion_kind in {"attn", "attention"} else op for op in ir.ops])
    run_options = options if placement is None else {**options, "placement": placement}
    from vlsr.mappers.base import MemoryCharacterizationError

    if not training and any(path.endswith(".indexed_consumer_intake") or ".staging_buffer_bytes." in path
                            for path in hw.meta.get("unpublished_inputs", {})):
        run_options = {**run_options, "_allow_partial_indexed": True}
    try:
        report, _ = run_point(hw, ir, run_options,
                              cache_sensitivity=not (product_repricing() or product_replays_diagnostics()))
    except MemoryCharacterizationError as error:
        if require_memory_completion or not hasattr(error, "gathers"):
            raise
        from vlsr.design_cost import cost_coverage, cost_proxy
        from vlsr.unpublished import LINK_DIE_FRACTION

        hardware = described_hardware(hw)
        attribution = hardware["unpublished_inputs"].get(LINK_DIE_FRACTION, {})
        metric_coverage = {}
        if attribution.get("status") == "unavailable" and run_options.get("link_die_fraction") is None:
            metric_coverage = {"die_power": [LINK_DIE_FRACTION], "power_density": [LINK_DIE_FRACTION]}
        summary = {"feasible": None, "feasibility_status": "unverified",
                   "tokens_per_s": None, "step_time_s": None, "metrics_scope": "partial",
                   "chip_energy_j": None, "system_energy_j": None, "power_w": None, "system_power_w": None,
                   "token_kind": token_kind, "memory_completion": error.memory_completion,
                   "unpublished_inputs": hardware["unpublished_inputs"]}
        residency = {path: hardware["unpublished_inputs"][path] for path in error.missing_staging}
        board = error.board_power_constraint
        if board:
            summary["board_power_constraint"] = board
        return {"kind": "partial", "results": summary, "hardware": hardware,
                "workload": {"phase": scenario.phase},
                "constraints": {"memory_completion": error.memory_completion,
                                "indexed_gathers": error.gathers, "resident_bytes": error.resident_bytes,
                                **({"unpublished_staging_reservations": residency} if residency else {}),
                                **({"board_power_constraint": board} if board else {}),
                                "unpriced_operations": error.unpriced_operations,
                                **({"metric_coverage": metric_coverage} if metric_coverage else {})},
                "latency": _single_call_latency(summary, scenario.phase, data.get("slo"), scenario.call,
                                                all_prefill_scores=all_prefill_scores),
                "cost_proxy": cost_proxy(hw, None, options=data.get("cost"), token_kind=token_kind),
                **cost_coverage({"": hw})}
    if product_pricing():
        results = {"step_time_s": report.step_time_s, "tokens_per_step_system": report.tokens_per_step,
                   "tokens_per_s": report.tokens_per_s, "feasible": report.feasible}
        if training:
            return {"kind": "training", "results": results, "workload": {"phase": report.phase},
                    "constraints": {"physical_floor": report.physical_floor}, "latency": None, "schedule": {}}
        return {"kind": "inference", "results": results, "workload": {"phase": report.phase},
                "constraints": {"physical_floor": report.physical_floor},
                "latency": _single_call_latency(results, report.phase, None, scenario.call,
                                                all_prefill_scores=all_prefill_scores)}
    workload = _summary(source, scenario, hw.system.chips, report)
    if training:
        token_kind = "training"
    if report.thermal_detail.get("sram_temperature_failures"):
        scope = "unqualified SRAM temperature"
    elif report.thermal_detail.get("status", "").startswith("counterfactual"):
        scope = "nominal counterfactual"
    elif report.expert_routing is not None:
        scope = {None: "unverified", True: "estimated", False: "infeasible modeled schedule"}[report.feasible]
        if report.feasible is True and report.tokens_per_s is None:
            scope = "conditional routing estimate"
    else:
        scope = "estimated" if report.feasible else "nominal counterfactual"
    if hw.system.collective_hierarchy.get("levels") and not report.thermal_detail.get("sram_temperature_failures"):
        scope = ("conditional package-network estimate" if report.feasible else
                 "unverified package-network estimate" if report.feasible is None else "nominal counterfactual")
    summary = {**report.summary(), "metrics_scope": scope,
               "token_kind": token_kind}
    if format_note:
        summary["warnings"] = [*(summary.get("warnings") or ()), format_note]
    if (note := missing_mapper_note((data.get("options") or {}).get("mapper"))):
        summary["warnings"] = [*(summary.get("warnings") or ()), note]
    from vlsr.design_cost import cost_coverage, cost_proxy

    latency = None if training else _single_call_latency(summary, report.phase, data.get("slo"), scenario.call,
                                   all_prefill_scores=all_prefill_scores)
    constraints = _constraints(report, include_expert_routing=True)
    if power_coverage := _installed_power_coverage(declaration, summary, constraints):
        summary["power_coverage"] = constraints["power_coverage"] = power_coverage
    if hw.meta.get("fabric", {}).get("attachments"):
        directional = defaultdict(lambda: defaultdict(float))
        for op in report.ops:
            for link, amounts in op.bytes_by_link.items():
                for direction, amount in amounts.items():
                    directional[link][direction] += amount
        constraints["link_bytes_per_rank"] = {link: dict(counts) for link, counts in directional.items()}
    details = None
    if detail == "operation_times":
        details = {"ops": [{"name": op.name, "time_s": op.time_s} for op in report.ops]}
    elif detail:
        details = report.to_dict()
        addressed = {tier for op in report.ops for tier in op.addressed_request_order}
        if addressed:
            details["addressed_controller_devices"] = {level.name: level.dram_timing for level in hw.memory
                                                       if level.name in addressed}
    if report.expert_routing is None and report.feasible and (
            report.metric_coverage.get("step_energy") or report.unchecked_constraints() or
            (report.memory_completion or {}).get("unpublished")):
        summary["metrics_scope"] = "nominal timing at stated service ceilings"
    if report.feasible is None or summary.get("precision_status") == "unverified":
        cost = None
    else:
        cost = cost_proxy(hw, report.tokens_per_s if report.feasible and scope != "nominal counterfactual" else None, options=data.get("cost"),
                          token_kind=summary["token_kind"])
    scope = _comparison_scope(hw, report.phase, options, token_kind, joint=report.expert_routing is not None,
                              installed_idle="installed_idle" in report.thermal_detail)
    schedule = {}
    if training:
        from vlsr.training_design import training_schedule

        training_report = training_schedule(report, scenario, ir, attention_execution=attention_execution)
        fabric = described_hardware(hw)
        proxies = bool(fabric.get("proxy_inputs") or any(tier.get("proxy_inputs") for tier in fabric["memory"].values()))
        timing_status = (report.memory_completion or {}).get("status", "unavailable")
        if require_memory_completion and timing_status != "complete":
            missing = ", ".join((report.memory_completion or {}).get("missing", ()))
            reason = f" ({missing})" if missing else ""
            raise ValueError(f"schedule.require_memory_completion: memory completion is {timing_status}{reason}")
        unresolved = [f"memory.{name}.device_command_phase" for name, tier in fabric["memory"].items()
                      if tier.get("memory_interface", {}).get("qualification") == "unresolved"]
        for name, tier in fabric["memory"].items():
            if tier.get("controller_scenarios"):
                unresolved.append(f"memory.{name}.controller_scenarios")
            if tier.get("dq_geometry", {}).get("qualification") == "unresolved":
                unresolved.append(f"memory.{name}.dq_geometry")
            if tier.get("timed_route") and tier.get("dram_timing", {}).get("simulator_scheduler", {}).get(
                    "qualification") == "unresolved":
                unresolved.append(f"memory.{name}.dram_scheduler")
        training_report["hardware_evidence"] = {
            "status": "exploratory" if proxies or unresolved or timing_status != "complete" else summary["metrics_scope"],
            "proxy_inputs": proxies, "memory_completion": timing_status,
            **({"unqualified": unresolved} if unresolved else {}),
        }
        if report.feasible and training_report["hardware_evidence"]["status"] == "exploratory":
            summary["metrics_scope"] = "exploratory device estimate"
        schedule = {"schedule": training_report}
        scope["denominator"] = ("training tokens corresponding to each parameter update" if report.phase == "optimizer"
                                else "training tokens processed across active ranks per evaluated phase or step")
    if training or vocabularies:
        dimensions, capacity_scope = product_decision(
            "workload capacity disclosure",
            lambda: _capacity_disclosure(source, scenario, hw, report, run_options, vocabularies, local_group))
        workload.update(dimensions)
        constraints["capacity_scope"] = capacity_scope
    return {"hardware": described_hardware(hw, report), "kind": "training" if training else "inference", "results": summary, "workload": workload,
            "constraints": constraints, "latency": latency,
            "fixed_operation_time": report.fixed_operation_time,
            **({"software_control": report.software_control} if report.software_control else {}),
            "comparison_scope": scope, "cost_proxy": cost, **cost_coverage({"": hw}),
            **schedule, **({"report": details} if detail else {})}

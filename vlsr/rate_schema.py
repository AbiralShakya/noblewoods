"""Input validation for the rate-level hardware format."""

from collections.abc import Mapping
from dataclasses import fields
from functools import lru_cache
from math import isclose, isfinite
from numbers import Real
from pathlib import PurePath
import re
from types import UnionType
from urllib.parse import urlsplit
from typing import Literal, Union, get_args, get_origin, get_type_hints

from vlsr.spec import (ComputeUnit, FusionSpec, Interconnect, LinkModel, MemoryLevel, PackageSpec,
                             SystemSpec, ThermalSpec, _PREFIX, parse_bandwidth, parse_bytes)


FORMAT = "vlsr.rates/1"
_ABSOLUTE_ZERO_C = -273.15  # Celsius is defined as kelvin minus 273.15.
MEMORY_FIELDS = {"attachment", "data_io_bits", "device_io_bits", "lane_rate_gbps", "dram_timing_overrides",
                 "path_complete", "device_capacity", "dq_geometry", "controller_scenarios", "wide_io_standby"}
_BYTE_FIELDS = {"capacity", "device_capacity", "access_granularity_bytes", "activation_page_bytes", "channel_interleave_bytes",
                "random_row_max_bytes", "staging_buffer_bytes"}
_BANDWIDTH_FIELDS = {"bandwidth", "link_bandwidth", "operand_ingress_bytes_per_s", "read_ceiling_bytes_per_s",
                     "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s", "endpoint_bytes_per_s"}
_RATE_UNITS = {"macs_per_s": "MAC", "vector_ops_per_s": "op", "flops_per_s": "FLOP"}
_POSITIVE_FIELDS = {
    "capacity", "capacity_bytes", "bandwidth", "bandwidth_bytes_per_s", "link_bandwidth",
    "link_bandwidth_bytes_per_s", "access_granularity_bytes", "activation_page_bytes",
    "channel_interleave_bytes", "staging_buffer_bytes", "random_row_max_bytes", "operand_ingress_bytes_per_s",
    "indexed_read_issue_ns",
    "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s",
    "lanes", "lane_rate_gbps", "wires_per_bit", "vdd", "transfer_clock_ghz", "transfer_stripes",
    "rate_ceiling_ghz", "power_limited_freq_ghz", "weight_load_rows_per_cycle",
    "power_limit_w", "board_power_rating_w", "max_w_per_mm2", "links_per_chip", "tiers", "endpoint_bytes_per_s",
}
_NONNEGATIVE_FIELDS = {
    "fixed_pj_per_bit", "switching_pj_per_toggle", "weight_load_pj_per_pe", "stationary_write_energy_pj",
    "accumulator_add_energy_pj",
    "static_power_w", "static_power_w_per_c", "lane_area_um2", "lane_pitch_um", "launch_overhead_us",
    "min_kernel_us", "kernel_ramp_us", "random_row_ns", "request_latency_ns", "write_latency_ns", "area_mm2", "idle_w_per_port",
}
_field_types = lru_cache(maxsize=None)(get_type_hints)


def mapping(value, path):
    if not isinstance(value, Mapping) or any(not isinstance(key, str) or not key for key in value):
        raise ValueError(f"{path}: expected a mapping with nonempty string keys")
    return dict(value)


def text(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: expected a nonempty string")
    return value.strip()


def citation(value, path):
    if isinstance(value, Mapping):
        value = mapping(value, path)
        if set(value) != {"document", "location"}:
            raise ValueError(f"{path}: give document and location")
        document = text(value["document"], path + ".document")
        if PurePath(document).is_absolute():
            document = PurePath(document).name
        return f"{document}, {text(value['location'], path + '.location')}"
    value = text(value, path)
    try:
        url = urlsplit(value)
        if url.scheme in {"https", "http"} and url.hostname and not any(char.isspace() for char in value):
            return value
    except ValueError:
        pass
    raise ValueError(f"{path}: give a URL or a mapping with document and location")


def _shape(value, path, required, optional=()):
    row = mapping(value, path)
    for key in sorted(row.keys() - set(required) - set(optional)):
        raise ValueError(f"{path}.{key}: unknown field")
    for key in sorted(set(required) - row.keys()):
        raise ValueError(f"{path}.{key}: required")
    return row


def _number(value, path, *, positive=False, integer=False):
    try:
        finite = isfinite(value) if isinstance(value, Real) else False
    except OverflowError:
        finite = False
    if (isinstance(value, bool) or not isinstance(value, int if integer else Real)
            or not finite or (positive and value <= 0)):
        kind = "integer" if integer else "number"
        raise ValueError(f"{path}: expected a {'positive ' if positive else 'finite '}{kind}")


def _fraction(value, path):
    _number(value, path)
    if not 0 <= value <= 1:
        raise ValueError(f"{path}: expected a fraction in [0, 1]")
    return value


def _type_hint(value, hint, path):
    origin, args = get_origin(hint), get_args(hint)
    if origin in (Union, UnionType):
        if value is None and type(None) in args:
            return
        choices = [choice for choice in args if choice is not type(None)]
        for choice in choices[:-1]:
            try:
                _type_hint(value, choice, path)
                return
            except ValueError:
                pass
        return _type_hint(value, choices[-1], path)
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{path}: choose {', '.join(args)}")
    elif origin is dict:
        for key, item in mapping(value, path).items():
            _type_hint(item, args[1], f"{path}.{key}")
    elif origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected a sequence")
        if len(args) != 2 or args[1] is not Ellipsis:
            if len(value) != len(args):
                raise ValueError(f"{path}: expected {len(args)} entries")
            hints = args
        else:
            hints = (args[0],) * len(value)
        for index, (item, subtype) in enumerate(zip(value, hints)):
            _type_hint(item, subtype, f"{path}[{index}]")
    elif hint in (float, int):
        _number(value, path, integer=hint is int)
    elif origin is Mapping:
        mapping(value, path)
    elif hint in (str, bool) and type(value) is not hint:
        raise ValueError(f"{path}: expected {hint.__name__}")


def _unit(value, parser, path):
    try:
        if isinstance(value, bool):
            raise ValueError("Boolean values are invalid")
        value = parser(value) if isinstance(value, str) else value
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    _number(value, path)
    return value


def _rate_unit(value, numerator, path):
    if isinstance(value, str):
        match = re.fullmatch(r"\s*([0-9.eE+-]+)\s*([kMGTP]?)" + numerator + r"/s\s*", value)
        if not match:
            raise ValueError(f"{path}: use a numeric rate or units such as 32G{numerator}/s")
        try:
            value = float(match[1]) * _PREFIX[match[2]]
        except ValueError as exc:
            raise ValueError(f"{path}: invalid rate") from exc
    _number(value, path, positive=True)
    return value


def _numeric_inputs(value, name="", *, units=False):
    if isinstance(value, Real) and not isinstance(value, bool):
        yield name, value
    elif units and isinstance(value, str) and re.fullmatch(
            r"\s*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*"
            r"(?:[kKMGTPE]?i?(?:B|b|bits?|MAC|op|FLOP)(?:/s)?)?\s*", value):
        yield name, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if key not in {"source", "assertion", "assumptions", "limitations", "sources", "evidence"}:
                yield from _numeric_inputs(item, f"{name}.{key}" if name else key, units=units)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _numeric_inputs(item, f"{name}.{index}", units=units)


def normalized_fields(record, path):
    """Parse the unit-bearing fields identically for authored rows and overlays."""
    out = dict(record)
    for name, value in record.items():
        field_path = f"{path}.{name}"
        if value is not None and name in _BANDWIDTH_FIELDS | _BYTE_FIELDS:
            parser = parse_bandwidth if name in _BANDWIDTH_FIELDS else parse_bytes
            if name == "staging_buffer_bytes":
                out[name] = {key: _unit(item, parser, f"{field_path}.{key}")
                             for key, item in mapping(value, field_path).items()}
            else:
                out[name] = _unit(value, parser, field_path)
        elif value is not None and name in _RATE_UNITS:
            if name == "flops_per_s":
                out[name] = _rate_unit(value, _RATE_UNITS[name], field_path)
            else:
                out[name] = {key: _rate_unit(item, _RATE_UNITS[name], f"{field_path}.{key}")
                             for key, item in mapping(value, field_path).items()}
    return out


def _evidence(record, path, inherited):
    from vlsr.rate_evidence import field_evidence

    source = record.get("source", inherited)
    if "source" in record:
        source = citation(source, f"{path}.source")
    assumptions = mapping(record.get("assumptions", {}), f"{path}.assumptions")
    if "assertion" in record:
        assertion = record.pop("assertion")
        if "source" in record:
            raise ValueError(f"{path}.assertion: use either an assertion or a publication for this block")
        assumptions.setdefault("*", text(assertion, f"{path}.assertion"))
        source = None
    for name, reason in assumptions.items():
        text(reason, f"{path}.assumptions.{name}")
    table = mapping(record.get("evidence", {}), f"{path}.evidence")
    for name, value in table.items():
        location = f"{path}.evidence.{name}"
        entry = mapping(value, location)
        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in {"published", "asserted", "derived", "default_assumption"}:
            raise ValueError(f"{location}.kind: choose published, asserted, derived or default_assumption")
        required = {
            "published": ("source",), "asserted": ("reason",), "derived": ("source", "inputs"),
            "default_assumption": ("basis", "source_class"),
        }
        optional = (("scope", "alternatives") if kind == "default_assumption"
                    else ("scope", "estimate") if kind == "derived" else ("scope",))
        if name == "random_access_efficiency":
            optional += ("row_bytes",)
        _shape(entry, location, ("kind", *required[kind]), optional)
        if "row_bytes" in entry:
            _number(entry["row_bytes"], f"{location}.row_bytes", positive=True, integer=True)
        if "scope" in entry:
            text(entry["scope"], f"{location}.scope")
        if "estimate" in entry and entry["estimate"] is not True:
            raise ValueError(f"{location}.estimate: mark an engineering estimate with true or omit it")
        if kind == "default_assumption":
            text(entry["basis"], f"{location}.basis")
            if "alternatives" in entry:
                trials = mapping(entry["alternatives"], f"{location}.alternatives")
                if not trials:
                    raise ValueError(f"{location}.alternatives: give at least one named perturbation")
                for label, edits in trials.items():
                    text(label, f"{location}.alternatives")
                    edits = mapping(edits, f"{location}.alternatives.{label}")
                    if not edits or any(not isinstance(key, str) or key.count(".") < 2 for key in edits):
                        raise ValueError(f"{location}.alternatives.{label}: give dotted hardware fields")
            if entry["source_class"] not in ("standard_range", "local_characterization", "design_budget"):
                raise ValueError(f"{location}.source_class: choose standard_range, local_characterization "
                                 "or design_budget")
            table[name] = entry
            continue
        field = "reason" if kind == "asserted" else "source"
        if field == "source":
            entry[field] = citation(entry.get(field), f"{location}.source")
        else:
            text(entry.get(field), f"{location}.reason")
        table[name] = entry
        if kind == "derived":
            inputs = entry.get("inputs")
            if not isinstance(inputs, list) or not inputs:
                raise ValueError(f"{location}.inputs: list the calculation's inputs")
            for index, item in enumerate(inputs):
                text(item, f"{location}.inputs[{index}]")
    effective = {**record, "source": source, "assumptions": assumptions, "evidence": table}
    for name, value in _numeric_inputs(record):
        _number(value, f"{path}.{name}")
        evidence = field_evidence(effective, name)
        parent, remaining = record, name.split(".")
        while evidence is None and len(remaining) > 1 and isinstance(parent.get(remaining[0]), Mapping):
            parent = parent[remaining.pop(0)]
            evidence = field_evidence(parent, ".".join(remaining))
        if evidence is None:
            raise ValueError(f"{path}.{name}: give a source or an assumptions entry with a reason")
    if source:
        record["source"] = source
    if assumptions:
        record["assumptions"] = assumptions
    if table:
        record["evidence"] = table


def _record(value, path, cls, inherited, *, required=(), extra=(), separate=()):
    record = mapping(value, path)
    allowed = set(extra) | {"assertion", "evidence"} | {field.name for field in fields(cls)}
    for name in sorted(record.keys() - allowed):
        raise ValueError(f"{path}.{name}: unknown field")
    for name in required:
        if record.get(name) is None:
            raise ValueError(f"{path}.{name}: required")
    record = normalized_fields(record, path)
    hints = _field_types(cls)
    for name, value in record.items():
        if name in hints and name not in separate and name != "source":
            _type_hint(value, hints[name], f"{path}.{name}")
    for name, value in _numeric_inputs(record):
        root = name.split(".")[0]
        if root in _POSITIVE_FIELDS:
            _number(value, f"{path}.{name}", positive=True)
        if (root.startswith(("energy_pj", "leakage_w", "write_energy", "activation_energy", "latency_"))
                or root in _NONNEGATIVE_FIELDS) and value < 0:
            raise ValueError(f"{path}.{name}: expected a nonnegative value")
        if root in {"ambient_c", "die_temp_c", "static_power_ref_c", "tj_max_c"} and value < _ABSOLUTE_ZERO_C:
            raise ValueError(f"{path}.{name}: temperature cannot be below absolute zero")
        if root in {"read_host_share", "static_on_die_fraction", "activity"} and not 0 <= value <= 1:
            raise ValueError(f"{path}.{name}: expected a fraction in [0, 1]")
    if record.get("efficiency") and any(not 0 < x <= 1 for x in record["efficiency"].values()):
        name = next(key for key, value in record["efficiency"].items() if not 0 < value <= 1)
        raise ValueError(f"{path}.efficiency.{name}: expected a fraction in (0, 1]")
    parent = {key: item for key, item in record.items() if key not in separate}
    _evidence(parent, path, inherited)
    return {**{key: record[key] for key in separate if key in record}, **parent}


def _named(value, section, fn):
    path = f"hardware.{section}"
    if not isinstance(value, list) or not value:
        raise ValueError(f"{path}: expected a nonempty list of named records")
    names = set()
    out = []
    for index, item in enumerate(value):
        item = mapping(item, f"{path}[{index}]")
        text(item.get("name"), f"{path}[{index}].name")
        name = item["name"]
        if name in names:
            raise ValueError(f"{path}.{name}: duplicate name")
        names.add(name)
        out.append(fn(item, f"{path}.{name}"))
    return out


def _pipeline(record, path, *, router):
    required = ("clock_ghz", "source", "cycles") if router else (
        "clock_ghz", "source", "request_cycles", "response_cycles")
    row = _shape(record, path, required, () if router else (
        "clock_domain", "memory_side_links", "request_bytes", "clock_crossing"))
    text(row["source"], f"{path}.source")
    _number(row["clock_ghz"], f"{path}.clock_ghz", positive=True)
    for key in ("cycles",) if router else ("request_cycles", "response_cycles"):
        _number(row[key], f"{path}.{key}", positive=router, integer=True)
        if row[key] < 0:
            raise ValueError(f"{path}.{key}: expected a nonnegative whole cycle count")
    if "clock_domain" in row and row["clock_domain"] not in ("logic", "memory"):
        raise ValueError(f"{path}.clock_domain: choose logic or memory")
    for key in ("memory_side_links", "request_bytes"):
        if key in row:
            _number(row[key], f"{path}.{key}", positive=key == "request_bytes", integer=True)
            if row[key] < 0:
                raise ValueError(f"{path}.{key}: expected a nonnegative link count")
    if "clock_crossing" in row:
        path += ".clock_crossing"
        crossing = _shape(row["clock_crossing"], path, ("host_clock_ghz", "receiving_cycles", "source"))
        _number(crossing["host_clock_ghz"], f"{path}.host_clock_ghz", positive=True)
        _number(crossing["receiving_cycles"], f"{path}.receiving_cycles", positive=True, integer=True)
        text(crossing["source"], f"{path}.source")


def validate_link_energy(row, path):
    for key in ("fixed_pj_per_bit", "switching_pj_per_toggle", "energy_pj_per_bit", "activity"):
        value = row.get(key)
        if value is not None:
            _number(value, f"{path}.{key}")
            if value < 0 or (key == "activity" and value > 1):
                raise ValueError(f"{path}.{key}: expected a nonnegative coefficient or valid toggle fraction")
    fixed = row.get("fixed_pj_per_bit")
    switching = row.get("switching_pj_per_toggle")
    if fixed is not None or switching is not None:
        for key in ("fixed_pj_per_bit", "switching_pj_per_toggle", "activity", "energy_pj_per_bit"):
            if row.get(key) is None:
                raise ValueError(f"{path}.{key}: required for split active link energy")
        if not isclose(fixed + row["activity"] * switching, row["energy_pj_per_bit"]):
            raise ValueError(f"{path}.fixed_pj_per_bit: split with {path}.switching_pj_per_toggle at "
                             f"{path}.activity disagrees with {path}.energy_pj_per_bit")
    if row.get("energy_pj_per_bit") is not None and row.get("activity") is None:
        raise ValueError(f"{path}.activity: state the toggle fraction of the declared bit energy")


def _link(value, path, source):
    row = _record(value, path, LinkModel, source, extra={"derive"})
    for key in ("name", "derived_from"):
        if key in row:
            raise ValueError(f"{path}.{key}: supplied by the compiler")
    if "router_pipeline" in row and row["router_pipeline"] is not None:
        _pipeline(row["router_pipeline"], f"{path}.router_pipeline", router=True)
    validate_link_energy(row, path)
    if "derive" in row:
        from silicon.links import validate_link_inputs

        validate_link_inputs(row["derive"], f"{path}.derive")
    elif "kind" not in row:
        raise ValueError(f"{path}.kind: required")
    if row.get("lanes") and row.get("lane_rate_gbps") and row.get("wires_per_bit") is None:
        raise ValueError(f"{path}.wires_per_bit: required for lane payload rate")
    return row


def _compute(item, path, source):
    record = _record(item, path, ComputeUnit, source, required=("kind",), extra={"characterization"})
    _number(record.get("count", ComputeUnit.count), f"{path}.count", positive=True, integer=True)
    kind = record["kind"]
    for index, role in enumerate(record.get("executes", ())):
        if role not in ("matmul", "vector", "gather"):
            raise ValueError(f"{path}.executes[{index}]: choose matmul, vector or gather")
    for index, pair in enumerate(record.get("vf_curve", ())):
        for axis, value in enumerate(pair):
            _number(value, f"{path}.vf_curve[{index}][{axis}]", positive=True)
        if index and pair[0] <= record["vf_curve"][index - 1][0]:
            raise ValueError(f"{path}.vf_curve[{index}][0]: frequencies must increase")
    for fmt, value in record.get("emulates", {}).items():
        em_path = f"{path}.emulates.{fmt}"
        em = _shape(value, em_path, ("via", "passes"), ("vector_ops_per_mac",))
        if not isinstance(em["via"], str) or em["via"] not in record.get("macs_per_pe_per_cycle", {}):
            raise ValueError(f"{em_path}.via: name a supported compute format")
        _number(em["passes"], f"{em_path}.passes", positive=True, integer=True)
        for key, number in mapping(em.get("vector_ops_per_mac", {}), f"{em_path}.vector_ops_per_mac").items():
            _number(number, f"{em_path}.vector_ops_per_mac.{key}", positive=True)
    direct = {"macs_per_s", "vector_ops_per_s", "flops_per_s"} & record.keys()
    if direct:
        incompatible = {"count", "freq_ghz", "rate_ceiling_ghz", "shape", "vf_curve", "power_limited_freq_ghz",
                        "macs_per_pe_per_cycle", "vector_rates", "flops_per_cycle", "gemm_tiling", "mapper", "emulates"}
        if incompatible & record.keys():
            raise ValueError(f"{path}.{min(incompatible & record.keys())}: direct rates are aggregate and clock-independent")
        expected = {"macs_per_s"} if kind == "matrix" else {"vector_ops_per_s", "flops_per_s"}
        if kind in {"systolic", "tensor_core"} or not direct <= expected:
            raise ValueError(f"{path}.kind: direct MAC rates use matrix; direct vector rates use vector or scalar")
        for field in direct:
            value = record[field]
            if not value:
                raise ValueError(f"{path}.{field}: give positive rates")
            for label, rate in value.items() if isinstance(value, dict) else (("", value),):
                _number(rate, f"{path}.{field}" + (f".{label}" if label else ""), positive=True)
        return record
    if kind == "matrix":
        raise ValueError(f"{path}.macs_per_s: required for a clock-independent matrix unit")
    if "hard_rate_ceiling" in record:
        raise ValueError(f"{path}.hard_rate_ceiling: use rate_ceiling_ghz for clocked units")
    _number(record.get("freq_ghz"), f"{path}.freq_ghz", positive=True)
    if kind in {"systolic", "tensor_core"}:
        shape = record.get("shape")
        axes = ("rows", "columns") if kind == "systolic" else ("m", "n", "k")
        if not shape or len(shape) != len(axes) or any(n < 1 for n in shape):
            raise ValueError(f"{path}.shape: give positive {kind} tile dimensions")
        if not record.get("macs_per_pe_per_cycle") and "characterization" not in record:
            raise ValueError(f"{path}.macs_per_pe_per_cycle: give a positive rate per number format")
    elif not record.get("vector_rates") and not record.get("flops_per_cycle") and "characterization" not in record:
        raise ValueError(f"{path}.vector_rates: give positive operation rates or flops_per_cycle")
    if "flops_per_cycle" in record:
        _number(record["flops_per_cycle"], f"{path}.flops_per_cycle", positive=True)
    for key in ("macs_per_pe_per_cycle", "vector_rates"):
        for fmt, rate in record.get(key, {}).items():
            _number(rate, f"{path}.{key}.{fmt}", positive=True)
    return record


def _memory(item, path, source):
    record = _record(item, path, MemoryLevel, source, required=("attachment", "technology"),
                     extra=MEMORY_FIELDS | {"capacity", "bandwidth"})
    if record.get("indexed_read_issue_ns") is not None:
        from vlsr.rate_evidence import field_evidence

        field = "indexed_read_issue_ns"
        evidence = field_evidence(record, field)
        basis = evidence.get("reason") or evidence.get("source") or evidence.get("basis")
        if isinstance(basis, Mapping):
            basis = f"{basis['document']}, {basis['location']}"
        record.setdefault("assumptions", {})[field] = basis
    for key, canonical in (("capacity", "capacity_bytes"), ("bandwidth", "bandwidth_bytes_per_s")):
        if key in record and canonical in record:
            raise ValueError(f"{path}.{key}: give one spelling for {canonical}")
        field = key if key in record else canonical
        _number(record.get(field), f"{path}.{field}", positive=True)
    text(record["technology"], f"{path}.technology")
    text(record["attachment"], f"{path}.attachment")
    if "dram_timing" in record:
        raise ValueError(f"{path}.dram_timing: supply the pin organization and dram_timing_overrides")
    for field in ("data_io_bits", "device_io_bits", "lane_rate_gbps"):
        if field in record:
            _number(record[field], f"{path}.{field}", positive=True, integer=field.endswith("_bits"))
    if "controller_scenarios" in record:
        from vlsr.controller_range import validate_scenarios

        validate_scenarios(record["controller_scenarios"], f"{path}.controller_scenarios")
    if "dq_geometry" in record:
        field = f"{path}.dq_geometry"
        geometry = _shape(record["dq_geometry"], field, ("selected_bits", "alternatives_bits", "basis"), ())
        text(geometry["basis"], f"{field}.basis")
        alternatives = geometry["alternatives_bits"]
        if not isinstance(alternatives, list) or len(alternatives) < 2:
            raise ValueError(f"{field}.alternatives_bits: declare at least two widths")
        for width in [geometry["selected_bits"], *alternatives]:
            _number(width, field, positive=True, integer=True)
        if len(set(alternatives)) != len(alternatives) or geometry["selected_bits"] not in alternatives:
            raise ValueError(f"{field}: give distinct widths and select a declared alternative")
    if "dram_timing_overrides" in record:
        overrides = mapping(record["dram_timing_overrides"], f"{path}.dram_timing_overrides")
        from vlsr.dram_timing import validate_timing_overrides

        validate_timing_overrides(record["technology"], overrides, f"{path}.dram_timing_overrides")
    if record.get("controller_pipeline") is not None:
        _pipeline(record["controller_pipeline"], f"{path}.controller_pipeline", router=False)
    if "device_capacity" in record:
        _number(record["device_capacity"], f"{path}.device_capacity", positive=True)
    for field in ("device_capacity", "access_granularity_bytes", "channel_interleave_bytes", "activation_page_bytes"):
        if field in record and record[field] is not None:
            _number(record[field], f"{path}.{field}", positive=True)
            if not float(record[field]).is_integer():
                raise ValueError(f"{path}.{field}: expected a positive whole byte count")
    for names in ("link", "request_path"):
        value = record.get(names)
        if value is not None and (value == "" or (not isinstance(value, str) and any(not item.strip() for item in value))):
            raise ValueError(f"{path}.{names}: name each declared physical link")
    reads, writes = record.get("stream_efficiency_read"), record.get("stream_efficiency_write")
    if (reads is None) != (writes is None):
        missing = "stream_efficiency_read" if reads is None else "stream_efficiency_write"
        raise ValueError(f"{path}.{missing}: give both directional streaming fractions")
    if "path_complete" in record and type(record["path_complete"]) is not bool:
        raise ValueError(f"{path}.path_complete: expected a Boolean")
    if record.get("scope") == "per_unit" and not record.get("owner"):
        raise ValueError(f"{path}.owner: name the compute unit that owns this per_unit tier")
    for name in ("stream_efficiency", "stream_efficiency_read", "stream_efficiency_write",
                 "random_access_efficiency"):
        if record.get(name) is not None and not 0 < record[name] <= 1:
            raise ValueError(f"{path}.{name}: expected a fraction in (0, 1]")
    return record


def validate_installed_cost(value):
    path = "hardware.package.installed_cost"
    cost = _shape(value, path, ("usd", "source", "scope"), ("basis",))
    if "basis" in cost and cost["basis"] not in ("per_system", "per_rank"):
        raise ValueError(f"{path}.basis: expected per_system or per_rank")
    _number(cost["usd"], f"{path}.usd", positive=True)
    cost["source"] = citation(cost["source"], f"{path}.source")
    text(cost["scope"], f"{path}.scope")
    return cost


def validate_rate_input(data):
    """Validate authored records before coercion by the shared hardware builder."""
    from vlsr.chip_names import normalize_hardware

    data = normalize_hardware(mapping(data, "hardware"))
    if data.get("format") != FORMAT:
        raise ValueError(f"hardware.format: expected {FORMAT}")
    allowed = {"format", "name", "tech", "source", "limitations", "sources", "compute", "memory", "links",
               "package", "thermal", "system", "fusion", "meta"}
    for name in sorted(data.keys() - allowed):
        raise ValueError(f"hardware.{name}: unknown field")
    text(data.get("name"), "hardware.name")
    limitations = data.get("limitations")
    if not isinstance(limitations, list) or not limitations:
        raise ValueError("hardware.limitations: list the limits of the model and evidence")
    for index, value in enumerate(limitations):
        text(value, f"hardware.limitations[{index}]")
    if "tech" in data:
        text(data["tech"], "hardware.tech")
    for name, value in mapping(data.get("sources", {}), "hardware.sources").items():
        citation(value, f"hardware.sources.{name}")
    source = citation(data["source"], "hardware.source") if "source" in data else None
    out = {**data,
           "compute": _named(data.get("compute"), "compute", lambda item, path: _compute(item, path, source)),
           "memory": _named(data.get("memory"), "memory", lambda item, path: _memory(item, path, source))}
    out["links"] = {name: _link(record, f"hardware.links.{name}", source)
                    for name, record in mapping(data.get("links", {}), "hardware.links").items()}
    from vlsr.network_levels import DECLARATION_FIELDS

    network_fields = (*DECLARATION_FIELDS, "packages", "chips_per_package", "network_host")
    for name, cls, extra, separate in (
            ("package", PackageSpec, {"installed_cost"}, ("installed_cost",)),
            ("thermal", ThermalSpec, (), ()),
            ("system", SystemSpec, network_fields, ("interconnect", *network_fields)), ("fusion", FusionSpec, (), ())):
        if name in data:
            out[name] = _record(data[name], f"hardware.{name}", cls, source, extra=extra, separate=separate)
    if "collective_hierarchy" in out.get("system", {}):
        raise ValueError("hardware.system.collective_hierarchy: declare physical hierarchy in a fabric installation")
    if "interconnect" in out.get("system", {}):
        out["system"]["interconnect"] = _record(
            out["system"]["interconnect"], "hardware.system.interconnect", Interconnect,
            out["system"].get("source", source), extra={"link_bandwidth"})
    if "fusion" in out:
        for name, value in out["fusion"].get("overlap", {}).items():
            path = f"hardware.fusion.overlap.{name}"
            if type(value) is bool or value == "tiled":
                continue
            if not isinstance(value, (list, tuple)) or not value:
                raise ValueError(f"{path}: expected a Boolean, \"tiled\" or a sequence of threshold rules")
            for index, item in enumerate(value):
                _type_hint(item, tuple[int | None, bool], f"{path}[{index}]")
                if item[0] is not None:
                    _number(item[0], f"{path}[{index}][0]", positive=True, integer=True)
    if "chips" in out.get("system", {}):
        _number(out["system"]["chips"], "hardware.system.chips", positive=True, integer=True)
    fraction = out.get("package", {}).get("static_on_die_fraction")
    if fraction is not None and not 0 <= fraction <= 1:
        raise ValueError("hardware.package.static_on_die_fraction: expected a fraction in [0, 1]")
    if "installed_cost" in out.get("package", {}):
        out["package"]["installed_cost"] = validate_installed_cost(out["package"]["installed_cost"])
    if "meta" in data:
        meta = _shape(data["meta"], "hardware.meta", (), (
            "chips_per_package", "residency", "thermal_attribution", "mapper", "backends",
            "source", "assertion", "assumptions", "evidence"))
        if "mapper" in meta:
            text(meta["mapper"], "hardware.meta.mapper")
        if "backends" in meta:
            for slot, name in _shape(meta["backends"], "hardware.meta.backends", (),
                                     ("memory", "vector", "collective", "thermal")).items():
                text(name, f"hardware.meta.backends.{slot}")
        if "chips_per_package" in meta:
            _number(meta["chips_per_package"], "hardware.meta.chips_per_package", positive=True, integer=True)
        if "residency" in meta:
            residency = _shape(meta["residency"], "hardware.meta.residency", (), ("allowed_classes", "scratch"))
            allowed_classes = mapping(residency.get("allowed_classes", {}), "hardware.meta.residency.allowed_classes")
            names = {row["name"] for row in out["memory"]}
            for name, classes in allowed_classes.items():
                path = f"hardware.meta.residency.allowed_classes.{name}"
                if name not in names or not isinstance(classes, list) or any(
                        not isinstance(cls, str) or not cls for cls in classes):
                    raise ValueError(f"{path}: name a memory tier and list its resident classes")
            if "scratch" in residency and residency["scratch"] != "tiled_sram":
                raise ValueError("hardware.meta.residency.scratch: choose tiled_sram or omit the field")
        if "thermal_attribution" in meta:
            attribution_path = "hardware.meta.thermal_attribution"
            attribution = _shape(meta["thermal_attribution"], attribution_path, (),
                                 ("link_die_fraction", "power_keys", "package_static_residual", "source", "assumptions"))
            if "link_die_fraction" in attribution:
                _fraction(attribution["link_die_fraction"], f"{attribution_path}.link_die_fraction")
            if "package_static_residual" in attribution:
                path = f"{attribution_path}.package_static_residual"
                residual = _shape(attribution["package_static_residual"], path, ("source", "destinations"))
                residual["source"] = citation(residual["source"], f"{path}.source")
                attribution["package_static_residual"] = residual
            meta["thermal_attribution"] = attribution
        _evidence(meta, "hardware.meta", source)
        out["meta"] = meta
    return out

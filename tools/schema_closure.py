"""Trace installed hardware inputs and check generated DRAM circuit binding.

Run with python -m tools.schema_closure --output DIRECTORY.
Eligibility comes from installed structure. A report distinguishes missing inputs
from known model gaps and from authored fields whose consumers are unclassified.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import MISSING, asdict, dataclass, fields
import json
import math
from pathlib import Path
import subprocess

from noblewoods import design, rate_schema
from noblewoods.asserted import Assertions, _ALIASES
from noblewoods.ethernet import CLIENT_TIMING_GAPS, profile as ethernet_profile
from noblewoods.fabric import catalog
from noblewoods.logic import logic_profile_inputs
from noblewoods.mappers.base import FLOPS_PER_ELEMENT_OP
from noblewoods.spec import (
    ComputeUnit, FusionSpec, Interconnect, LinkModel, MemoryLevel, PackageSpec, SystemSpec, ThermalSpec,
    hardware_from_dict,
)

from tools.schema_dram_provider import bind_complete_requirements, installed_evidence


@dataclass(frozen=True)
class Input:
    path: str
    state: str
    provider: str = ""
    detail: str = ""


@dataclass(frozen=True)
class Branch:
    inputs: tuple[Input, ...]

    @property
    def complete(self):
        return all(item.state == "satisfied" for item in self.inputs)


@dataclass(frozen=True)
class Requirement:
    consumer: str
    guard: str
    reason: str
    alternatives: tuple[Branch, ...]
    required: bool = True


def lookup(record, path):
    return value_at(record, path, None)


def authored(record, path):
    return value_at(record, path, MISSING) is not MISSING


def value_at(record, path, default):
    while isinstance(record, dict):
        if path in record:
            return record[path]
        key, _, path = path.partition(".")
        if not path or key not in record:
            break
        record = record[key]
    return default


def nonempty(value):
    return value not in (None, "", [], {}, ())


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def integer(value):
    return type(value) is int and value > 0


def cycles(value):
    return type(value) is int and value >= 0


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def fraction(value):
    return positive(value) and value <= 1


def quantity(parser):
    def valid(value):
        return not isinstance(value, bool) and positive(parser(value))
    return valid


def named(value):
    if isinstance(value, list):
        return {str(row.get("name") or f"[{index}]"): row for index, row in enumerate(value) if isinstance(row, dict)}
    if isinstance(value, dict):
        return {name: row for name, row in value.items() if isinstance(row, dict)}
    return {}


def leaves(value, path=""):
    if path.split(".")[-1] in {"assumptions", "source", "meta", "_catalog_floorplan_lengths"}:
        return
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from leaves(child, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        for name, child in named(value).items():
            yield from leaves(child, f"{path}.{name}")
    elif path:
        yield path


class Graph:
    def __init__(self, raw):
        self.raw = dict(raw)
        self.requirements = []
        self.classified = set()
        self.notes = []
        self.asserted = {}
        self.unpublished_inputs = {}
        self.static_disclosure_coverage = True
        self.inactive_arithmetic = []

    def get(self, path):
        return lookup(self.raw, path)

    def input(self, path, valid=nonempty, default=MISSING, source="schema default"):
        self.classified.add(path)
        value = self.get(path)
        if value is None:
            if not authored(self.raw, path) and default is not MISSING and default is not None:
                return Input(path, "satisfied", source)
            return Input(path, "missing")
        try:
            if valid(value):
                if path in self.asserted:
                    declaration, receipt = self.asserted[path]
                    return Input(path, "satisfied", declaration, f"{receipt['source']} | {receipt['scope']}")
                return Input(path, "satisfied", "authored or resolved reference")
        except (TypeError, ValueError, OverflowError):
            pass
        return Input(path, "invalid", detail="input fails the consumer's shape or range check")

    def require(self, consumer, guard, reason, *branches, required=True):
        self.requirements.append(Requirement(consumer, guard, reason, tuple(
            Branch(branch if isinstance(branch, tuple) else (branch,)) for branch in branches), required))

    def optional(self, consumer, base, names):
        for key in names:
            if key.rsplit(".", 1)[-1] in {"source", "assumptions"}:
                continue
            path = f"{base}.{key}" if base else key
            if path not in self.classified:
                self.require(consumer, "declared optional input", "schema accepts this tuning input",
                             self.input(path, lambda _: True), required=False)

    def record(self, consumer, base, cls, *, exclude=()):
        for field in fields(cls):
            if field.name in {"name", "source", "assumptions", *exclude}:
                continue
            path = f"{base}.{field.name}"
            if path in self.classified:
                continue
            default = field.default
            if default is MISSING and field.default_factory is not MISSING:
                default = field.default_factory()
            hint = rate_schema._field_types(cls)[field.name]
            def valid(value, hint=hint, path=path):
                if path.rsplit(".", 1)[-1] in rate_schema._BYTE_FIELDS | rate_schema._BANDWIDTH_FIELDS:
                    parser = rate_schema.parse_bytes if path.rsplit(".", 1)[-1] in rate_schema._BYTE_FIELDS else rate_schema.parse_bandwidth
                    return quantity(parser)(value)
                rate_schema._type_hint(value, hint, path)
                return True
            self.require(consumer, "declared record or schema default", "schema accepts this input",
                         self.input(path, valid, default), required=False)

    def gap(self, consumer, guard, path, reason, status="unchecked"):
        self.notes.append(dict(path=path, status=status, consumer=consumer, guard=guard, reason=reason))

    def unpublished_disclosure(self, path):
        target = path
        parent, _, field = path.rpartition(".")
        if (parent.startswith("memory.") and parent.endswith(".controller_pipeline")
                and field in {"clock_ghz", "request_cycles", "response_cycles", "source"}):
            target = parent
        record = self.unpublished_inputs.get(target)
        if record and record["status"] == "unavailable":
            return target, record
        return None

    def rows(self):
        for requirement in self.requirements:
            selected = any(branch.complete for branch in requirement.alternatives)
            viable = [branch for branch in requirement.alternatives
                      if all(item.state in {"satisfied", "missing"} for item in branch.inputs)]
            possible_provider = any(all(item.state in {"satisfied", "unchecked"} for item in branch.inputs)
                                    for branch in requirement.alternatives)
            common = set.intersection(*(set(item.path for item in branch.inputs) for branch in viable)) if viable else set()
            disclosures = {}
            covered = set()
            idle = requirement.guard in {
                "installed idle draw", "no aggregate board idle supplied"
            }
            if self.unpublished_inputs:
                for path in {item.path for branch in viable for item in branch.inputs if item.state == "missing"}:
                    disclosure = self.unpublished_disclosure(path)
                    if disclosure is None:
                        continue
                    target, record = disclosure
                    disclosures[path] = f"unpublished.{target}: {disclosure_detail(record)}"
                    # Mixed and idle requirements retain their physical disposition.
                    if not idle and self.static_disclosure_coverage and "row_bytes" not in record:
                        covered.add(path)
            disclosed_branch = next(
                (branch for branch in viable
                 if all(item.state == "satisfied" or item.path in covered for item in branch.inputs)),
                None,
            ) if not selected else None
            if requirement.required and not selected and not possible_provider and len(viable) > 1 and not common:
                missing = sorted({item.path for branch in viable for item in branch.inputs if item.state == "missing"})
                if missing:
                    status = "optional_alternative" if disclosed_branch else "missing_required"
                    detail = "blocked alternative group; no individual input is mandatory"
                    if disclosed_branch:
                        evidence = dict.fromkeys(disclosures[item.path] for item in disclosed_branch.inputs
                                                 if item.state == "missing")
                        detail = " | ".join(evidence)
                    else:
                        evidence = dict.fromkeys(disclosures[path] for path in missing
                                                 if path in disclosures and path not in covered)
                        detail = " | ".join((detail, *evidence))
                    yield dict(path="@any_of:" + "|".join(missing), status=status,
                               consumer=requirement.consumer, guard=requirement.guard, reason=requirement.reason,
                               provider="", detail=detail)
            for branch in requirement.alternatives:
                for item in branch.inputs:
                    status = item.state
                    detail = item.detail
                    if status == "missing":
                        detail = disclosures.get(item.path) or detail
                        if not requirement.required or selected or disclosed_branch or branch not in viable:
                            status = "optional_alternative"
                        elif possible_provider:
                            status = "unchecked"
                        else:
                            status = "missing_required" if item.path in common else "optional_alternative"
                    yield dict(path=item.path, status=status, consumer=requirement.consumer,
                               guard=requirement.guard, reason=requirement.reason, provider=item.provider,
                               detail=detail)
        yield from self.notes
        for path in sorted(set(leaves(self.raw))):
            if not any(path == key or path.startswith(key + ".") for key in self.classified):
                yield dict(path=path, status="unclassified", consumer="", guard="authored input",
                           reason="no consumer edge is classified for this input")


def provider(path, source, complete=True):
    return Input(path, "satisfied" if complete else "unchecked", source)


def record_input(graph, consumer, guard, base, names, *, validators=None):
    validators = validators or {}
    for key in names:
        graph.require(consumer, guard, f"{key} is consumed by {consumer}",
                      graph.input(f"{base}.{key}" if base else key, validators.get(key, nonempty)))


def pipeline(graph, path, guard, *, router=False, alternative=None):
    consumer = "memory_completion._route" if router else "memory_completion._controller"
    members = ("clock_ghz", "cycles", "source") if router else ("clock_ghz", "request_cycles", "response_cycles", "source")
    validators = {"clock_ghz": positive, "source": lambda value: isinstance(value, str) and bool(value.strip()),
                  "cycles": integer, "request_cycles": cycles, "response_cycles": cycles}
    if authored(graph.raw, path) and not isinstance(graph.get(path), dict):
        graph.classified.add(path)
        graph.gap(consumer, guard, path, "pipeline must be a mapping", "invalid")
        return
    inputs = tuple(graph.input(f"{path}.{field}", validators[field]) for field in members)
    alternatives = (inputs,) if alternative is None else (inputs, alternative)
    graph.require(consumer, guard, "ordered request, response and clock stages", *alternatives)
    if graph.get(f"{path}.clock_crossing") is not None:
        record_input(graph, consumer, "declared clock crossing", f"{path}.clock_crossing",
                     ("host_clock_ghz", "receiving_cycles", "source"),
                     validators={"host_clock_ghz": positive, "receiving_cycles": integer})
    graph.optional(consumer, path, ("clock_domain", "memory_side_links", "request_bytes"))


def compute(graph, path, row, *, legacy=False):
    evidence_path = f"{path}.evidence"
    if "evidence" in row:
        for field in leaves(row["evidence"], evidence_path):
            graph.classified.add(field)
            graph.gap("rate_schema._evidence", "declared compute evidence", field,
                      "source metadata for the compute declaration", "source_metadata")
    record_input(graph, "rate_schema._compute", "installed compute unit", path, ("kind",))
    kind = row.get("kind")
    matrix = kind in {"matrix", "systolic", "tensor_core"}
    clocked = kind in {"systolic", "tensor_core"} or "freq_ghz" in row
    direct = any(key in row for key in ("macs_per_s", "vector_ops_per_s", "flops_per_s"))
    if clocked or (kind in {"vector", "scalar"} and not direct):
        record_input(graph, "rate_schema._compute", "clocked execution", path, ("freq_ghz",),
                     validators={"freq_ghz": positive})
    if kind in {"systolic", "tensor_core"}:
        axes = 2 if kind == "systolic" else 3
        record_input(graph, "rate_schema._compute", "clocked matrix unit", path, ("shape",),
                     validators={"shape": lambda value: isinstance(value, (tuple, list))
                                 and len(value) == axes and all(map(integer, value))})
    rate = ("macs_per_s" if kind == "matrix" else "macs_per_pe_per_cycle") if matrix else (
        "vector_ops_per_s" if direct else "vector_rates")
    flop_rate = f"{path}.{'flops_per_s' if direct else 'flops_per_cycle'}"
    flop_energy = f"{path}.energy_pj_per_flop"
    executes = row.get("executes")
    cycle_rate = row.get("flops_per_cycle", ComputeUnit.flops_per_cycle)
    indexed_only = (
        legacy and kind in {"scalar", "vector"}
        and isinstance(executes, (list, tuple)) and tuple(executes) == ("gather",)
        and cycle_rate == 0 and nonnegative(cycle_rate)
        and not direct and row.get("energy_pj_per_flop") is None
        and not {"vector_rates", "energy_pj_per_vector_op", "characterization"}.intersection(row)
    )
    routes = [graph.input(f"{path}.{rate}")]
    if indexed_only:
        graph.classified.add(flop_rate)
        routes.append(Input(flop_rate, "optional_alternative"))
    elif not matrix:
        routes.append(graph.input(flop_rate, positive))
    graph.require("rate_schema._compute", "installed execution unit", "usable throughput by precision or operation",
                  *routes, required=not indexed_only)
    energy = "energy_pj_per_mac" if matrix else "energy_pj_per_vector_op"
    labels = set()
    if isinstance(row.get(rate), dict):
        labels.update(row[rate])
    if isinstance(row.get(energy), dict):
        labels.update(row[energy])
    if labels:
        for label in sorted(labels):
            operation, separator, _ = label.partition(":")
            throughput = [graph.input(f"{path}.{rate}.{label}", positive)]
            switching = [graph.input(f"{path}.{energy}.{label}", nonnegative)]
            if not matrix and separator:
                throughput.append(graph.input(f"{path}.{rate}.{operation}", positive))
                switching.append(graph.input(f"{path}.{energy}.{operation}", nonnegative))
            if not matrix and operation in FLOPS_PER_ELEMENT_OP:
                switching.append(graph.input(f"{path}.energy_pj_per_flop", nonnegative))
            graph.require("rate_schema._compute", "reachable precision or operation", "per-operation throughput",
                          *throughput)
            graph.require("evaluate.compute_energy", "reachable precision or operation", "per-operation switching energy",
                          *switching)
    elif not matrix:
        graph.require("evaluate.compute_energy", "aggregate FLOP service",
                      "energy_pj_per_flop is consumed by evaluate.compute_energy",
                      graph.input(flop_energy), required=not indexed_only)
    if indexed_only:
        # Keep both input identities visible without supplying an arithmetic coefficient.
        rate_group = f"@any_of:{flop_rate}|{path}.{rate}"
        reason = "the declared indexed reader serves gather operations that have no FLOPs or vector operations"
        graph.gap("rate_schema._compute", "installed execution unit", rate_group, reason, "optional_alternative")
        reason = "pure indexed gather moves bytes and executes zero FLOPs and zero vector operations"
        graph.inactive_arithmetic.extend((
            (rate_group, "arithmetic throughput", cycle_rate, "FLOP/cycle", reason),
            (flop_energy, "total arithmetic energy per pure gather", 0, "J", reason),
        ))
    if row.get("dataflow") == "weight_stationary":
        record_input(graph, "mappers.analytic", "weight-stationary matrix", path, ("fold_pipelining",))
        for label in sorted(labels):
            record_input(graph, "mappers.analytic", "stationary weight traffic", f"{path}.weight_load_pj_per_pe", (label,))
    if row.get("dataflow") in {"weight_stationary", "output_stationary", "input_stationary"}:
        for label in sorted(labels):
            record_input(graph, "mappers.analytic", "partial-sum traffic", f"{path}.accumulator_fmt", (label,))
    for label, emulation in named(row.get("emulates")).items():
        record_input(graph, "rate_schema._compute", "declared precision emulation", f"{path}.emulates.{label}",
                     ("via", "passes"), validators={"passes": integer,
                         "via": lambda value: value in (row.get("macs_per_pe_per_cycle") or {})})
        graph.optional("rate_schema._compute", f"{path}.emulates.{label}", ("vector_ops_per_mac",))
    for key, names in {
        "gemm_tiling": ("sms", "smem_per_sm_bytes", "smem_reserved_per_cta_bytes", "regs_per_sm",
                        "max_threads_per_sm", "max_ctas_per_sm", "l2_bytes_per_clk", "mem_latency_cycles"),
        "work_group": ("units", "accumulator_bytes"),
    }.items():
        if row.get(key) is not None:
            record_input(graph, "mappers.analytic", f"declared {key} geometry", f"{path}.{key}", names)
    graph.record("spec.ComputeUnit", path, ComputeUnit, exclude={"leakage_w", "characterization"})


DRAM_PREFIXES = ("hbm", "gddr", "ddr", "lpddr", "sedram", "dram", "bonded_dram")


def is_dram(technology):
    return isinstance(technology, str) and technology.lower().startswith(DRAM_PREFIXES)


def memory(graph, path, row, *, further, rates=False, physical_technology=None, outer=None, energy=None):
    guard = "installed memory tier"
    consumer = "rate_schema._memory"
    graph.require(consumer, guard, "installed capacity", graph.input(f"{path}.capacity", quantity(rate_schema.parse_bytes)),
                  graph.input(f"{path}.capacity_bytes", positive))
    graph.require(consumer, guard, "installed rated throughput",
                  graph.input(f"{path}.bandwidth", quantity(rate_schema.parse_bandwidth)),
                  graph.input(f"{path}.bandwidth_bytes_per_s", positive))
    for left, right in (("capacity", "capacity_bytes"), ("bandwidth", "bandwidth_bytes_per_s")):
        if left in row and right in row:
            graph.gap(consumer, guard, f"{path}.{left}", f"duplicate spelling of {right}", "invalid")
    if physical_technology is None:
        record_input(graph, consumer, guard, path, ("technology", "attachment") if rates else ("technology",))
    if further:
        record_input(graph, "spec.validate", "tier behind nearest memory", path, ("staged_through",),
                     validators={"staged_through": lambda value: isinstance(value, (list, tuple))})
    for name in ("link", "request_path", "staged_through"):
        value = row.get(name)
        targets = graph.get("memory") if name == "staged_through" else graph.get("links")
        if name == "staged_through" and targets is None:
            targets = graph.get("tiers")
        for target in (value,) if isinstance(value, str) else value if isinstance(value, (list, tuple)) else ():
            if target not in named(targets) and not path.startswith("tiers."):
                graph.gap("spec.validate", f"declared {name}", f"{path}.{name}",
                          f"unresolved reference {target}", "invalid")
    if row.get("scope") == "per_unit" and rates:
        record_input(graph, consumer, "per-unit rated memory", path, ("owner",))
    if row.get("link"):
        record_input(graph, "evaluate.memory_energy", "attached memory link", path, ("io_included",),
                     validators={"io_included": lambda value: type(value) is bool})
    if row.get("drives_link") and row.get("link"):
        links = row["link"]
        first = links if isinstance(links, str) else links[0]
        record_input(graph, "evaluate.read_host_share", "memory drives device-side channel",
                     f"links.{first}", ("read_host_share",))
    technology = physical_technology or row.get("technology")
    pin_guard = any(key in row for key in (
        "data_io_bits", "device_io_bits", "lane_rate_gbps", "dram_timing_overrides", "device_capacity", "initial_row_state"))
    dram = is_dram(technology) or pin_guard
    pin = None
    if pin_guard:
        pin_fields = tuple(graph.input(f"{path}.{key}", integer if key.endswith("_bits") else positive)
                           for key in ("data_io_bits", "device_io_bits", "lane_rate_gbps"))
        graph.require("rate_hardware._derive_memory", "installed DRAM with pin timing path",
                      "pin organization for physical burst and command timing", pin_fields)
        pin = all(item.state == "satisfied" for item in pin_fields)
        if pin:
            try:
                from noblewoods.dram_timing import validate_timing_overrides
                validate_timing_overrides(technology, row.get("dram_timing_overrides") or {},
                                          f"{path}.dram_timing_overrides")
            except (ValueError, TypeError, KeyError) as error:
                graph.gap("dram_timing", "installed DRAM timing", f"{path}.dram_timing_overrides", str(error), "invalid")
        graph.require("memory_completion._device", "first DRAM transaction", "device initial row policy",
                      graph.input(f"{path}.initial_row_state", lambda value: value in ("precharged", "hit", "conflict"),
                                  default="precharged"))
        graph.gap("memory_completion._device", "installed DRAM", f"{path}.device_array_timing",
                  "device timing provenance and implementation are not qualified by pin geometry alone")
    if dram or row.get("controller_pipeline") is not None or (outer and authored(graph.raw, f"{outer}.controller_pipeline")):
        controller_path = outer if outer and authored(graph.raw, f"{outer}.controller_pipeline") else path
        pipeline(graph, f"{controller_path}.controller_pipeline", "installed DRAM controller or declared pipeline")
        if dram:
            graph.gap("memory_completion._controller", "installed DRAM", f"{path}.controller_physical_implementation",
                      "controller timing estimate or absent declaration does not establish installed physical implementation")
        if dram and (row.get("link") or (outer and pin_guard)):
            graph.gap("memory_completion._controller", "installed DRAM attachment", f"{path}.phy_endpoint_and_device_route",
                      "physical endpoint, device route and pin alignment require qualification")
    timing = () if not pin else (provider(f"{path}.@dram_timing", "dram_timing pin organization"),)
    # Staged DRAM still needs an authored gathering granule. Its DQ burst is a separate transaction boundary.
    burst = timing if not row.get("staged_through") else ()
    graph.require("memory_completion._device", guard, "first read data latency",
                  graph.input(f"{path}.latency_ns"), *timing)
    graph.require("memory_completion._device", guard, "first write acceptance latency",
                  graph.input(f"{path}.write_latency_ns"), *timing)
    graph.require("mappers.memory", guard, "indexed transfer rounds to a whole granule",
                  graph.input(f"{path}.access_granularity_bytes", quantity(rate_schema.parse_bytes)), *burst)
    directional = tuple(graph.input(f"{path}.stream_efficiency_{direction}", fraction) for direction in ("read", "write"))
    graph.require("rate_schema._memory", "either directional fraction authored", "both directions must be specified",
                  directional, required=any(key is not None for key in (
                      row.get("stream_efficiency_read"), row.get("stream_efficiency_write"))))
    graph.require("evaluate.memory_service", guard, "sustained streaming service",
                  graph.input(f"{path}.stream_efficiency", fraction), directional, *timing)
    graph.require("evaluate.memory_service", "indexed access to installed tier", "random access service",
                  graph.input(f"{path}.random_access_efficiency", fraction),
                  graph.input(f"{path}.indexed_read_issue_ns", positive), *burst)
    read_energy = graph.input(f"{path}.energy_pj_per_bit")
    switching = (energy,) if energy is not None else ()
    graph.require("evaluate.memory_energy", guard, "incremental read energy", read_energy, *switching)
    graph.require("evaluate.memory_energy", guard, "incremental write energy or read coefficient fallback",
                  graph.input(f"{path}.write_energy_pj_per_bit"), read_energy, *switching)
    if pin_guard or "channel_interleave_bytes" in row:
        graph.require("memory_completion._device", "DRAM channel striping and random access",
                      "select the physical interleave and burst service",
                      graph.input(f"{path}.channel_interleave_bytes", quantity(rate_schema.parse_bytes)), *timing)
    for direction in ("read", "write", "shared"):
        graph.require("network_levels.effective_endpoint; mappers.base", "installed memory tier",
                      "optional on-die intake ceiling independent of installed device bandwidth",
                      graph.input(f"{path}.{direction}_ceiling_bytes_per_s", quantity(rate_schema.parse_bandwidth)),
                      required=False)
    graph.record("spec.MemoryLevel", path, MemoryLevel, exclude={"leakage_w", "controller_pipeline", "dram_timing"})
    graph.optional(consumer, path, ("evidence", "device_capacity", "dram_timing_overrides", "path_complete",
                                    "dq_geometry", "controller_scenarios"))


def link(graph, path, row, idle_paths, *, ports=None):
    guard = "installed physical link"
    if "derive" in row:
        record_input(graph, "spec._derive_link", guard, path, ("derive",))
        graph.gap("spec._derive_link", guard, f"{path}.physical_characterization",
                  "derived physical link requires its characterized geometry and technology")
    else:
        record_input(graph, "rate_schema._link", guard, path, ("kind",))
        graph.require("rate_schema.validate_link_energy", guard, "switching energy at the characterized toggle activity",
                      (graph.input(f"{path}.energy_pj_per_bit"), graph.input(f"{path}.activity", fraction)),
                      (graph.input(f"{path}.fixed_pj_per_bit"), graph.input(f"{path}.switching_pj_per_toggle"),
                       graph.input(f"{path}.activity", fraction)))
        graph.require("memory_completion._route", guard, "physical transport or routed clock stages",
                      graph.input(f"{path}.latency_ns"), graph.input(f"{path}.router_pipeline", lambda value: False)
                      if not isinstance(row.get("router_pipeline"), dict) else
                      tuple(graph.input(f"{path}.router_pipeline.{key}") for key in ("clock_ghz", "cycles", "source")))
    if row.get("router_pipeline") is not None:
        pipeline(graph, f"{path}.router_pipeline", "declared routed link", router=True)
    if row.get("ethernet"):
        graph.require("spec.LinkModel.bandwidth_bytes_per_s", guard, "IEEE payload-rate provider",
                      graph.input(f"{path}.ethernet", lambda mode: ethernet_profile(mode) is not None))
    if not row.get("ethernet") and (row.get("lanes") or row.get("lane_rate_gbps")):
        record_input(graph, "spec.LinkModel.bandwidth_bytes_per_s", "physical lane count or rate", path,
                     ("lanes", "lane_rate_gbps", "wires_per_bit"),
                     validators={"lanes": integer, "lane_rate_gbps": positive, "wires_per_bit": positive})
    if row.get("timing_unknown"):
        for gap in row["timing_unknown"]:
            graph.gap("memory_completion._route", guard, f"{path}.{gap}", "outside the characterized timing boundary")
    if idle_paths is not None:
        idle = (graph.input(f"{path}.leakage_w_per_lane"),)
        if row.get("leakage_w_per_lane") != 0:
            idle += (graph.input(f"{path}.lanes", integer),)
            if ports:
                idle += (graph.input(ports, integer),)
        idle_paths.extend(idle)
    graph.record("spec.LinkModel", path, LinkModel, exclude={"leakage_w_per_lane", "router_pipeline", "derive"})


def ethernet(graph, path, mode, *, rated_client=True, measurement_path=None, link_name=None):
    try:
        ethernet_profile(mode)
    except (TypeError, ValueError, KeyError) as error:
        graph.gap("ethernet.profile", "Ethernet mode selected", f"{path}.ethernet", str(error), "unsupported")
        return
    guard = "installed Ethernet client"
    measurement = measurement_path or f"{path}.endpoint_characterization"
    direct = f"links.{link_name}" if link_name else path
    resolved = set()
    for key, valid, reason in (
        ("endpoint_bytes_per_s", positive, "optional intake ceiling on payload throughput"),
        ("actual_endpoint_latency_ns", nonnegative, "measured physical endpoint latency"),
        ("client_dma_latency_ns", nonnegative, "client DMA startup"),
        ("client_tail_latency_ns", nonnegative, "client completion tail"),
        ("energy_pj_per_bit", nonnegative, "client incremental switching energy"),
        ("leakage_w_per_lane", nonnegative, "installed endpoint idle per lane"),
    ):
        value = f"{measurement}.{key}"
        entry = graph.get(value)
        if entry is not None and (not isinstance(entry, dict) or set(entry) != {"value", "source", "scope"}):
            graph.require("link_characterization", guard, reason, graph.input(value, lambda _: False))
            continue
        scoped = (graph.input(value + ".value", valid), graph.input(value + ".source"),
                  graph.input(value + ".scope"))
        if key == "energy_pj_per_bit":
            activity = f"{measurement}.activity"
            scoped += (graph.input(activity + ".value", fraction), graph.input(activity + ".source"),
                       graph.input(activity + ".scope"))
        choices = [scoped]
        direct_input = graph.input(f"{direct}.{key}", valid)
        if link_name and direct_input.state == "missing":
            asserted = f"asserted.links.{link_name}.{key}"
            if graph.get(asserted) is not None:
                choices.append(provider(asserted, "declared compiled link assertion", complete=False))
        if rated_client or direct_input.state != "missing":
            if key == "energy_pj_per_bit":
                choices.extend(((direct_input, graph.input(f"{direct}.activity", fraction)),
                                (graph.input(f"{direct}.fixed_pj_per_bit", nonnegative),
                                 graph.input(f"{direct}.switching_pj_per_toggle", nonnegative),
                                 graph.input(f"{direct}.activity", fraction))))
            else:
                choices.append(direct_input)
        if all(item.state == "satisfied" for item in scoped) or direct_input.state == "satisfied":
            resolved.add(key)
        if entry is not None:
            if direct_input.state == "satisfied" and f"{direct}.{key}" in graph.asserted:
                graph.gap("link_characterization", guard, f"{direct}.{key}",
                          "assertion conflicts with endpoint_characterization", "invalid")
            graph.require("link_characterization", guard, "validate the authored scoped measurement", scoped)
        graph.require("link_characterization", guard, reason, *choices,
                      required=key != "endpoint_bytes_per_s")
    graph.optional("link_characterization", measurement, ("endpoint_area_mm2",))
    stage_inputs = {
        "mac_client_framing_and_tail_completion": {"client_tail_latency_ns"},
        "mac_client_dma_and_intake": {"client_dma_latency_ns", "endpoint_bytes_per_s"},
    }
    for gap, description in CLIENT_TIMING_GAPS.items():
        if stage_inputs.get(gap, set()) <= resolved:
            continue
        graph.gap("ethernet.CLIENT_TIMING_GAPS", guard, f"{path}.{gap}", description)


def rated_network(graph, idle):
    path = "system.interconnect"
    row = graph.get(path) or {}
    if not isinstance(row, dict):
        graph.gap("spec.Interconnect", "declared interconnect", path, "expected a mapping", "invalid")
        return None
    if row.get("topology") or row.get("ethernet") or row.get("link") or (graph.get("system.chips") or 1) > 1:
        record_input(graph, "spec.Interconnect", "installed network", path, ("topology", "links_per_chip"),
                     validators={"links_per_chip": integer})
        linked = row.get("link")
        graph.classified.add(f"{path}.link")
        for key, alias, validator in (
            ("link_bandwidth_bytes_per_s", "link_bandwidth", quantity(rate_schema.parse_bandwidth)),
            ("energy_pj_per_bit", None, nonempty), ("latency_us", None, nonempty),
        ):
            choices = [graph.input(f"{path}.{alias or key}", validator)]
            if alias:
                choices.append(graph.input(f"{path}.{key}", positive))
            if linked and linked in named(graph.get("links")):
                linked_path = f"links.{linked}"
                linked_row = named(graph.get("links"))[linked]
                if key == "link_bandwidth_bytes_per_s":
                    choices.append(graph.input(f"{linked_path}.ethernet",
                                               lambda mode: ethernet_profile(mode) is not None)
                                   if linked_row.get("ethernet") else tuple(
                                       graph.input(f"{linked_path}.{field}", positive)
                                       for field in ("lanes", "lane_rate_gbps", "wires_per_bit")))
                elif key == "energy_pj_per_bit":
                    activity = graph.input(f"{linked_path}.activity", fraction)
                    choices.extend(((graph.input(f"{linked_path}.energy_pj_per_bit", nonnegative), activity),
                                    (graph.input(f"{linked_path}.fixed_pj_per_bit", nonnegative),
                                     graph.input(f"{linked_path}.switching_pj_per_toggle", nonnegative), activity)))
                else:
                    choices.append(graph.input(f"{linked_path}.latency_ns", nonnegative))
            graph.require("spec.Interconnect", "installed network", f"one-direction link {key}", *choices)
        if linked and linked not in named(graph.get("links")):
            graph.gap("spec.Interconnect", "declared physical link", f"{path}.link", f"unknown link {linked}", "invalid")
        if row.get("topology") in {"torus2d", "torus3d", "mesh2d"}:
            record_input(graph, "spec.Interconnect", "geometric topology", path, ("dims",))
        linked_row = named(graph.get("links")).get(linked, {})
        ethernet_mode = linked_row.get("ethernet") or row.get("ethernet")
        if ethernet_mode:
            ethernet(graph, path, ethernet_mode, link_name=linked if linked_row.get("ethernet") else None)
        if not linked:
            idle.append(graph.input(f"{path}.idle_w_per_port"))
            if row.get("idle_w_per_port") != 0:
                idle.append(graph.input(f"{path}.links_per_chip", integer))
        graph.optional("spec.system_from_raw", path, ("link_bandwidth",))
    graph.record("spec.Interconnect", path, Interconnect, exclude={"idle_w_per_port"})
    graph.record("spec.SystemSpec", "system", SystemSpec, exclude={"interconnect"})
    return row.get("link")


def power(graph, idle, *, fabric=False):
    thermal = graph.get("thermal") or {}
    if not isinstance(thermal, dict):
        graph.gap("fabric._thermal_settings", "thermal settings declared", "thermal", "expected a mapping", "invalid")
        thermal = {}
    limit = "power_limit_w" if fabric else "package.power_limit_w"
    graph.require("evaluate.power_limit", "sustained operation", "enforced power limit uses a sustained supply ceiling",
                  graph.input(limit, positive), required=False)
    if graph.get(limit) is not None:
        graph.gap("evaluate.power_limit", "enforced limit declared", "@board_power_constraint",
                  "verify evaluated sustained board draw, independently of the power-limit declaration")
        graph.require("evaluate.power_limit", "enforced limit declared", "choose step-average or kernel enforcement",
                      graph.input("power_limit_scope" if fabric else "package.power_limit_scope",
                                  lambda scope: scope in {"step", "kernel"}, default="step"), required=False)
    if graph.get(limit) is None:
        graph.gap("evaluate.power_limit", "sustained operation", limit, "power ceiling is unchecked")
    if not fabric:
        aggregate = graph.input("package.static_power_w", lambda value: type(value) in (int, float) and value >= 0)
        components = tuple(dict.fromkeys(idle))
        alternatives = (components,) if components else ()
        graph.require("hardware_coverage.coverage", "installed idle draw",
                      "aggregate board idle or complete component idle", aggregate, *alternatives)
        if aggregate.state == "missing":
            for item in components:
                graph.require("hardware_coverage.coverage", "no aggregate board idle supplied",
                              "installed component idle contribution", item)
        if graph.get("package.static_power_w"):
            remote = any(row.get("location") in {"off_package", "package_25d", "stacked_3d"}
                         for row in named(graph.get("memory")).values())
            if remote or graph.get("system.interconnect.topology"):
                record_input(graph, "hardware_coverage.unresolved_static_fraction", "aggregate idle includes remote loads",
                             "package", ("static_on_die_fraction",),
                             validators={"static_on_die_fraction": lambda value: type(value) in (int, float) and 0 <= value <= 1})
        if graph.get("package.static_power_w_per_c") or graph.get("package.static_power_ref_c") is not None:
            record_input(graph, "hardware_coverage.coverage", "declared leakage temperature slope or reference",
                         "package", ("static_power_w", "static_power_w_per_c", "static_power_ref_c"))
            branches = [graph.input("package.die_temp_c")]
            if thermal.get("model") == "hotspot" or thermal.get("characterization"):
                branches.append(provider("thermal.@junction_solution", "HotSpot or characterized thermal reference"))
            graph.require("evaluate.static_power", "temperature-dependent leakage",
                          "evaluate leakage at measured or solved temperature", *branches)
        record_input(graph, "hardware_coverage.coverage", "power density disclosure", "package",
                     ("area_mm2",), validators={"area_mm2": positive})
        graph.record("spec.PackageSpec", "package", PackageSpec,
                     exclude={"thermal_stack", "cooler"} if thermal.get("model") == "hotspot" else ())
        graph.require("rate_hardware.rate_description", "installed rated package",
                      "documented nameplate rating for board-level description",
                      graph.input("package.board_power_rating_w", positive),
                      graph.input("board_power_rating_w", positive), required=False)
        graph.optional("rate_hardware", "package", ("installed_cost",))
    model = thermal.get("model")
    if model == "w_per_mm2" or thermal.get("max_w_per_mm2") is not None:
        record_input(graph, "fabric._thermal_settings", "declared density screening", "thermal",
                     ("max_w_per_mm2",), validators={"max_w_per_mm2": positive})
    if model == "hotspot" or any(thermal.get(key) for key in ("tj_max_c", "transient", "characterization")):
        guard = "junction thermal model or limit selected"
        record_input(graph, "fabric._thermal_settings", guard, "thermal", ("tj_max_c",))
        graph.require("backend.hotspot", guard, "environment temperature",
                      graph.input("thermal.ambient_c"), provider("thermal.@ambient_default", "HotSpot backend ambient default"))
        if not fabric:
            record_input(graph, "backend.hotspot", guard, "package", ("thermal_stack", "cooler"))
        else:
            graph.require("fabric._compile_fabric", guard, "assembled geometry determines the layer stack",
                          provider("cooling.@generated_stack", "fabric die and tier geometry"))
            graph.require("fabric._compile_fabric", guard, "cooler or wafer-zone boundary",
                          graph.input("cooling.cooler"), graph.input("cooling.wafer_zones"), required=False)
        graph.gap("thermal qualification", guard, "thermal.@solution",
                  "operating temperature, qualified stack and throttle result require physical evaluation")
    elif model not in (None, "w_per_mm2"):
        graph.gap("fabric._thermal_settings", "declared thermal model", "thermal.model",
                  f"unsupported model {model!r}", "unsupported")
    elif model is None and thermal.get("max_w_per_mm2") is None:
        graph.gap("thermal qualification", "installed hardware", "thermal.model", "thermal limit is unchecked")
    graph.record("spec.ThermalSpec", "thermal", ThermalSpec)


def clock_domains(graph):
    from noblewoods.clock_domains import representable_clock

    graph.optional("clock_domains.clock_mode", "clock_domains", ("mode", "crossing"))
    if graph.get("clock_domains.mode") == "shared":
        return
    for name in named(graph.get("clock_domains.domains")):
        path = f"clock_domains.domains.{name}"
        guard = "declared clock domain"
        record_input(graph, "clock_domains._select", guard, path, ("members",),
                     validators={"members": lambda value: isinstance(value, list) and bool(value)
                                 and all(isinstance(item, str) and item for item in value)
                                 and len(set(value)) == len(value)})
        graph.require("clock_domains._select", guard, "explicit rate or lowest installed member ceiling",
                      graph.input(f"{path}.clock_ghz", representable_clock),
                      provider(f"{path}.@resource_ceiling", "compiled clockable resources", complete=False))
        graph.gap("clock_domains._select", guard, f"{path}.@resource_binding",
                  "check compiled member identities, cross-domain uniqueness and rate ceilings")


def wafer_cooling(graph):
    path = "cooling.wafer_zones"
    if not authored(graph.raw, path):
        return
    zones = graph.get(path)
    graph.classified.discard(path)
    guard = "declared wafer cooling zones"
    consumer = "thermal_wafer.compile_zones"
    if not isinstance(zones, list) or not zones:
        graph.require(consumer, guard, "nonempty list of cooling zones", graph.input(path, lambda _: False))
        return
    for name in normalize(graph, path):
        zone = f"{path}.{name}"
        record_input(graph, consumer, guard, zone,
                     ("name", "rows", "inlet_c", "area_resistance_k_mm2_per_w", "source"),
                     validators={"rows": lambda rows: isinstance(rows, list) and bool(rows)
                                 and all(type(row) is int and row >= 0 for row in rows)
                                 and len(rows) == len(set(rows)),
                                 "inlet_c": lambda value: type(value) in (int, float)
                                 and math.isfinite(value) and value > -273.15,
                                 "area_resistance_k_mm2_per_w": positive})
        graph.require("thermal_wafer.WaferThermal", guard, "junction rise from spreading or installed banks",
                      graph.input(f"{zone}.local_rise_bound_k_per_w", nonnegative),
                      graph.input(f"{zone}.source_tiles_per_reticle", lambda value: value in ("compute_banks", "striped_banks")),
                      required=False)
    graph.require("fabric._compile_fabric", guard, "zones require a wafer cooler", graph.input("cooling.cooler"))
    graph.gap(consumer, guard, f"{path}.@reticle_coverage",
              "verify zone coverage and compute bank binding against the installed stitch grid")


def dram_circuit(graph, name, *, generated=False):
    path = f"asserted.memory.{name}.dram_circuit"
    guard = "installed DRAM circuit consumes active, standby and refresh states"
    graph.classified.add(path)

    def circuit_input(field, validator=nonempty):
        if generated:
            return Input(field, "missing")
        return graph.input(field, validator)

    def record(consumer, base, fields):
        for field in fields:
            graph.require(consumer, guard, f"{field} is consumed by {consumer}",
                          circuit_input(f"{base}.{field}"))

    record("dram_energy.install_array_energy", path, ("source", "scope"))
    value = path + ".value"
    graph.require("dram_energy.core_energy", guard, "physical refresh and activation-switching evidence",
                  tuple(circuit_input(f"{value}.{field}", lambda item: isinstance(item, dict) and bool(item))
                        for field in ("read", "write", "act_pre", "refresh")))
    record("dram_energy._standby", value + ".standby", ("reference_c", "samples"))
    for direction in ("read", "write"):
        record("dram_energy._circuit", value + "." + direction, ("data_per_dq_bit", "peripheral_per_burst"))
    record("dram_energy._circuit", value + ".act_pre",
           ("cell_per_bit", "bitline_per_bit", "wordline_per_page", "peripheral_per_page"))
    return provider(path, "DRAM array circuit and resolved timing", complete=False)


def bind_routed_compute(graph, path, unit):
    from noblewoods.routed_compute import bind

    record_input(graph, "routed_compute.bind", "selected routed capture", path, ("characterization",))
    declaration = unit["characterization"]
    try:
        installed, _, _, evidence = bind({key: value for key, value in unit.items() if key != "characterization"},
                                        declaration, graph.get("tech"), graph.get("package.static_power_w"))
    except (TypeError, ValueError, KeyError) as error:
        graph.gap("routed_compute.bind", "selected routed capture", f"{path}.characterization", str(error), "invalid")
        return None
    unit.update(installed)
    for field, receipt in evidence.items():
        graph.asserted[f"{path}.{field}"] = f"{path}.characterization", {
            "source": receipt["source"], "scope": receipt["manifest"]["scope"]}
    return provider(f"{path}.@powered_idle", evidence["powered_idle_w"]["source"])


def rated(graph, raw):
    units = named(raw.get("compute"))
    tiers = named(raw.get("memory"))
    all_links = named(raw.get("links"))
    record_input(graph, "spec._hardware_from_rates", "rate or bare hardware root", "",
                 ("name", "compute", "memory"))
    graph.classified.difference_update({"compute", "memory"})
    if "links" in raw and not all_links:
        graph.classified.add("links")
    idle = []
    for name, unit in units.items():
        path = f"compute.{name}"
        graph.classified.add(f"{path}.name")
        routed_idle = bind_routed_compute(graph, path, unit) if "characterization" in unit else None
        compute(graph, path, graph.get(path), legacy=raw.get("format") != rate_schema.FORMAT)
        idle.append(graph.input(f"{path}.leakage_w", nonnegative))
        if routed_idle is not None:
            idle.append(routed_idle)
    installed_links = set()
    for index, (name, tier) in enumerate(tiers.items()):
        path = f"memory.{name}"
        graph.classified.add(f"{path}.name")
        circuit = dram_circuit(graph, name) if authored(graph.raw, f"asserted.memory.{name}.dram_circuit") else None
        memory(graph, path, tier, further=index > 0, rates=raw.get("format") == rate_schema.FORMAT, energy=circuit)
        idle.append(circuit or graph.input(f"{path}.leakage_w", nonnegative))
        names = tier.get("link")
        if isinstance(names, str):
            installed_links.add(names)
        elif isinstance(names, (list, tuple)):
            installed_links.update(name for name in names if isinstance(name, str))
    endpoint = rated_network(graph, idle)
    for name, row in all_links.items():
        active = name in installed_links or name == endpoint
        link(graph, f"links.{name}", row, idle if active else None,
             ports="system.interconnect.links_per_chip" if name == endpoint else None)
    power(graph, idle)
    graph.record("spec.FusionSpec", "fusion", FusionSpec)
    graph.optional("spec._hardware_from_rates", "", ("format", "tech", "source", "board_power_rating_w"))


def table(value):
    return value if isinstance(value, dict) else {}


def normalize(graph, path):
    value = graph.get(path)
    if value is None:
        return {}
    parent, _, key = path.rpartition(".")
    target = graph.get(parent) if parent else graph.raw
    rows = named(value)
    if not isinstance(value, (list, dict)) or len(rows) != len(value):
        graph.gap("named schema records", "declared record array", path,
                  "expected named mappings without duplicates", "invalid")
    if isinstance(target, dict):
        target[key] = rows
    for name, row in rows.items():
        if isinstance(value, list):
            record_input(graph, "named schema records", "declared record", f"{path}.{name}", ("name",))
        if not isinstance(name, str) or "." in name:
            graph.gap("named schema records", "declared record", f"{path}.{name}",
                      "name cannot be represented as a schema path", "invalid")
    return rows


def fabric_attachment(graph, path, row, attachments, *, thermal=False):
    selected = row.get("attachment")
    medium = table(attachments.get(selected)) if isinstance(selected, str) else {}
    if selected and not medium:
        graph.gap("fabric._sku", "declared attachment", f"{path}.attachment",
                  "no matching attachment catalog or declaration", "unsupported")
    if medium and medium.get("geometry") != "local":
        graph.require("fabric.attachment_length", "nonlocal physical attachment",
                      "physical route length from layout or specified length",
                      graph.input(f"{path}.length_mm"),
                      *(provider(f"{path}.@catalog_length", f"catalog.attachments.{selected}.reference_route_mm")
                        for key in ("reference_route_mm",) if medium.get(key) is not None),
                      *(provider(f"{path}.@floorplan", "floorplan attachment placement", False)
                        for _ in (0,) if graph.get("floorplan") is not None))
        graph.gap("fabric._link", "nonlocal attachment", f"{path}.@wire",
                  "routed geometry, receive/transmit PHY supply, and link service require characterized binding")
    ethernet_config = medium.get("ethernet")
    ethernet_mode = ethernet_config.get("phy") if isinstance(ethernet_config, dict) else ethernet_config
    if ethernet_mode:
        network_name = {"system.between": "fabric_between", "system.within": "fabric_within"}.get(path)
        ethernet(graph, path, ethernet_mode, rated_client=False, link_name=network_name)
    if thermal:
        graph.gap("fabric._link", "installed active network", f"{path}.@idle",
                  "installed endpoint and switch idle are distinct loads tied to selected attachment and port inventory")
    graph.optional("fabric attachment", path, (
        "reach_mm", "endpoint_energy_split", "switch_forwarding", "price_energy", "transfer_clock_ghz",
        "shared_directions", "interposer_pitch_um",
    ))


def fabric_network(graph, attachments):
    system = table(graph.get("system"))
    record_input(graph, "fabric._compile_fabric", "installed system", "system", ("packages", "chips_per_package"),
                 validators={"packages": integer, "chips_per_package": integer})
    layered = "network_levels" in system
    for field, multiplicity, alternative in (
        ("within", "chips_per_package", system.get("wafer_stitch")), ("between", "packages", None),
    ):
        row = table(system.get(field))
        if field in system or (not layered and alternative is None and positive(system.get(multiplicity))
                               and system[multiplicity] > 1):
            path = f"system.{field}"
            record_input(graph, "fabric._network_fields", "installed physical network", path,
                         ("attachment", "host", "lanes", "lane_gbps", "links_per_chip", "topology"),
                         validators={"lanes": integer, "lane_gbps": positive, "links_per_chip": integer})
            fabric_attachment(graph, path, row, attachments, thermal=True)
    if layered:
        levels = normalize(graph, "system.network_levels")
        if not levels:
            graph.gap("network_levels.validate_levels", "named hierarchy", "system.network_levels",
                      "a named hierarchy requires at least one level", "invalid")
        for name, row in levels.items():
            path = f"system.network_levels.{name}"
            record_input(graph, "network_levels.validate_levels", "named hierarchy", path,
                         ("group_size", "topology", "attachment", "host", "lanes", "lane_gbps",
                          "links_per_chip", "length_mm"))
            if row.get("topology") in ("switch", "switched", "fat_tree") or "switch" in row:
                record_input(graph, "network_levels.parse_switch", "switched topology", path + ".switch",
                             ("radix", "forwarding_gbps", "latency_ns", "energy_pj_per_bit",
                              "idle_w", "buffer_bytes", "source"))
            fabric_attachment(graph, path, row, attachments, thermal=True)
        path = "system.network_endpoint"
        record_input(graph, "network_levels.endpoint_profile", "named hierarchy", path,
                     ("buffer_bytes", "reduction_format", "source", "buffer_tier"))
        endpoint = table(graph.get(path))
        tier_name = endpoint.get("buffer_tier")
        tier = named(graph.get("tiers")).get(tier_name, {}) if isinstance(tier_name, str) else {}
        graph.optional("network_levels.effective_endpoint", path, ("io_gbps", "io_pj_per_bit"))
        if tier:
            if tier.get("attachment") != "on_die" or (
                    tier.get("kind") != "cache" and
                    table(catalog()["memory"].get(tier.get("technology"))).get("backend") != "openram"):
                graph.gap("network_levels.endpoint_storage", "named hierarchy", f"{path}.buffer_tier",
                          "client storage must be installed shared on-die SRAM", "invalid")
            storage = f"tiers.{tier_name}"
            if "rates" in tier and tier.get("kind") != "cache":
                for aliases in (("capacity", "capacity_bytes"), ("bandwidth", "bandwidth_bytes_per_s"),
                                ("energy_pj_per_bit",)):
                    graph.require("network_levels.effective_endpoint", "installed client SRAM",
                                  "capacity, throughput and read energy remain necessary with explicit intake caps",
                                  *(graph.input(f"{storage}.rates.{field}") for field in aliases))
            else:
                for field in ("capacity", "bandwidth", "energy_pj_per_bit"):
                    graph.gap("network_levels.effective_endpoint", "installed client SRAM", f"{storage}.@{field}",
                              "verify the selected SRAM array or cache characterization")
        elif tier_name is not None:
            graph.gap("network_levels.endpoint_storage", "named hierarchy", f"{path}.buffer_tier",
                      "the selected client buffer has no installed tier", "invalid")
        authored_add = tuple(graph.input(f"{path}.{key}", valid) for key, valid in
                             (("add_gops", positive), ("add_pj", nonnegative)))
        alternatives = [authored_add]
        label = f"add:{endpoint.get('reduction_format')}"
        for name, unit in named(graph.get("logic.compute")).items():
            if (unit.get("kind") in {"vector", "scalar"}
                    and (not unit.get("executes") or "vector" in unit["executes"])
                    and (label in table(unit.get("vector_rates")) or label in table(unit.get("vector_ops_per_s")))):
                prefix = f"logic.compute.{name}"
                energy = graph.input(f"{prefix}.energy_pj_per_vector_op.{label}", nonnegative)
                rate = graph.input(f"{prefix}.vector_ops_per_s.{label}", positive)
                clocked = (graph.input(f"{prefix}.vector_rates.{label}", positive),
                           graph.input(f"{prefix}.freq_ghz", positive), energy)
                alternatives.extend(((rate, energy), clocked))
        if label in graph.generated_ops:
            alternatives.append(provider(f"logic.@vector.{label}.throughput",
                                         "typed installed catalog vector add", complete=False))
        graph.require("network_levels.effective_endpoint", "named hierarchy", "client reduction service", *alternatives)
        for name, attachment in named(system.get("network_attachments")).items():
            path = f"system.network_attachments.{name}"
            if "derive" in attachment:
                graph.gap("network_levels.derived_profile", "derived installed attachment", f"{path}.derive",
                          "verify the technology, geometry and characterized endpoint binding")
            else:
                record_input(graph, "network_levels.attachment_profiles", "declared attachment", path,
                             ("reach_mm", "line_gbps_per_lane", "line_gbps_per_mm", "flight_mm_per_ns",
                              "data_bits", "line_bits", "endpoint_latency_ns", "endpoint_pj_per_line_bit",
                              "endpoint_idle_w_per_lane", "source"))
    if "wafer_stitch" in system:
        record_input(graph, "wafer.stitch_grid", "wafer-stitch route", "system.wafer_stitch",
                     ("rows", "columns", "lanes_per_direction", "length_mm", "source"))
        graph.gap("fabric._compile_fabric", "wafer-stitch route", "system.wafer_stitch.@routing",
                  "reticle inventory, ports, wafer zones and route geometry need physical validation")


def generated_operations(graph, logic):
    from inspect import signature
    from noblewoods.backends.openroad_vector import vector_bank
    from noblewoods.logic import logic_profile

    formats = logic.get("formats", signature(logic_profile).parameters["formats"].default)
    if not isinstance(formats, (list, tuple)) or not all(isinstance(fmt, str) for fmt in formats):
        graph.gap("logic.logic_profile", "generated matrix precision", "logic.formats",
                  "expected a list of format names", "invalid")
        formats = ()
    for fmt in formats:
        for metric in ("throughput", "switching_energy"):
            graph.gap("logic.logic_profile", "installed matrix precision", f"logic.@matrix.{fmt}.{metric}",
                      "bind selected routed matrix tile, timing and operation density")
    try:
        bank, source = vector_bank(*(logic.get(field) for field in (
            "vector_lanes", "vector_dividers", "vector_pipeline_registers", "vector_arithmetic")))
    except (TypeError, ValueError, KeyError) as error:
        graph.gap("logic.logic_profile", "selected vector geometry", "logic.@vector_bank", str(error), "unsupported")
        return set()
    operations = {**bank.get("instructions", {}), **bank.get("recipes", {})}
    for op, entry in sorted(operations.items()):
        graph.require("logic.logic_profile", "installed vector operation", "characterized vector operation",
                      provider(f"logic.@vector.{op}.catalog_entry", source))
        for metric in ("throughput", "switching_energy"):
            graph.gap("logic.logic_profile", "installed vector operation", f"logic.@vector.{op}.{metric}",
                      "apply physical clock, bank count and process binding to the catalog operation")
    return set(operations)


def fabric(graph, raw):
    from noblewoods.cache_tier import CacheGeometry
    from noblewoods.fabric_path_timing import timing_profiles

    catalogs = catalog()
    attachments = {**catalogs["attachments"], **table(graph.get("system.network_attachments"))}
    record_input(graph, "fabric._compile_fabric", "fabric root", "", ("format", "name", "source", "dies", "tiers"))
    graph.classified.difference_update({"dies", "tiers"})
    profiles = logic_profile_inputs()
    logic = table(graph.get("logic"))
    profile = logic.get("profile")
    selected_profile = isinstance(profile, str) and profile != "geometry" and profile in profiles
    raw_compute = graph.get("logic.compute")
    graph.require("fabric._compile_fabric", "installed logic", "rated compute or catalog logic profile",
                  graph.input("logic.profile", lambda _: selected_profile),
                  graph.input("logic.compute", lambda value: bool(named(value))))
    graph.classified.discard("logic.compute")
    graph.generated_ops = set()
    if selected_profile:
        graph.require("logic.logic_profile", "catalog backend selected", "architecture organization and sourced geometry",
                      provider("logic.@profile", f"fabric/logic.yaml profiles.{profile}"))
        graph.gap("logic.logic_profile", "catalog backend selected", "logic.@implementation",
                  "precision/op rates, ingress, energy, leakage and area bind to selected characterized implementation")
        graph.generated_ops = generated_operations(graph, logic)
    if raw_compute is not None:
        for name, unit in normalize(graph, "logic.compute").items():
            compute(graph, f"logic.compute.{name}", unit)
    graph.optional("logic.logic_profile", "logic", (
        "array_count", "compute_area_budget_mm2", "formats", "matrix_rows", "matrix_tile_rows", "matrix_tile_columns",
        "matrix_tile_latency", "matrix_output_delay", "mac_pipeline_stages", "vector_lanes", "vector_dividers",
        "vector_pipeline_registers", "vector_arithmetic", "unlisted_fast_state_bytes",
    ))
    dies = named(graph.get("dies"))
    for name, die in dies.items():
        path = f"dies.{name}"
        record_input(graph, "fabric._validate_dies", "installed die", path, ("role", "node", "area_mm2"),
                     validators={"area_mm2": positive, "role": lambda value: value in ("logic", "io")})
        graph.optional("fabric._validate_dies", path, ("count", "edge_fraction", "bond_fraction", "controller_length_mm"))
    if "carrier_link" in raw or any(die.get("role") == "io" for die in dies.values()):
        path = "carrier_link"
        record_input(graph, "fabric._validate_dies", "I/O carrier", path, ("host", "attachment", "window_mm2"))
        fabric_attachment(graph, path, table(graph.get(path)), attachments)
        graph.optional("fabric._add_delivery", path, ("esd", "data_fraction"))
    for name, row in named(graph.get("tiers")).items():
        path = f"tiers.{name}"
        record_input(graph, "fabric._level", "installed memory tier", path, ("host",),
                     validators={"host": lambda value: isinstance(value, str) and value in dies})
        if row.get("kind") == "cache":
            record_input(graph, "fabric._cache_level", "installed hardware cache", path, ("kind", "size"),
                         validators={"size": quantity(rate_schema.parse_bytes)})
            cache_path = path + ".cache"
            record_input(graph, "cache_tier.geometry", "installed hardware cache", cache_path,
                         tuple(field.name for field in fields(CacheGeometry) if field.default is MISSING),
                         validators={key: integer for key in ("ways", "banks", "slices")})
            graph.optional("cache_tier.geometry", cache_path,
                           tuple(field.name for field in fields(CacheGeometry) if field.default is not MISSING))
            array_path = path + ".arrays"
            record_input(graph, "cache_tier.characterize", "installed cache arrays", array_path,
                         ("clock_ghz", "address_bits", "data_word_bits", "tag_word_bits"))
            record_input(graph, "cache_tier.characterize", "cache control even when array parent is missing",
                         array_path + ".control",
                         ("area_mm2", "leakage_w", "energy_pj_per_request", "latency_ns", "source"))
            graph.optional("fabric._cache_level", path, ("scope", "wafer_reticle"))
            continue
        record_input(graph, "fabric._level", "installed memory tier", path, ("technology", "attachment"))
        selected = row.get("technology")
        sku = table(catalogs["memory"].get(selected)) if isinstance(selected, str) else {}
        backend = sku.get("backend")
        if selected and not sku:
            graph.gap("fabric._sku", "declared technology", f"{path}.technology", "no matching installed catalog SKU",
                      "unsupported")
        medium = table(attachments.get(row.get("attachment"))) if isinstance(row.get("attachment"), str) else {}
        if sku and medium and row["attachment"] not in sku.get("attachments", ()) and row["attachment"] not in table(
                graph.get("system.network_attachments")):
            graph.gap("fabric._level", "installed memory attachment", f"{path}.attachment",
                      "catalog SKU does not support the selected attachment", "invalid")
        fabric_attachment(graph, path, row, attachments)
        if backend == "openram" and "rates" not in row:
            graph.require("fabric._sram", "generated SRAM", "installed memory capacity",
                          graph.input(f"{path}.size", quantity(rate_schema.parse_bytes)),
                          *(provider(f"{path}.@catalog_capacity", f"catalog.memory.{selected}.capacity")
                            for _ in (0,) if sku.get("capacity") is not None))
            for field in ("regions", "active_banks_per_region"):
                graph.require("fabric._sram", "generated SRAM", "active physical array organization",
                              graph.input(f"{path}.{field}", integer, sku.get(field), f"catalog.memory.{selected}.{field}"))
            graph.gap("fabric._sram", "generated SRAM", f"{path}.@array",
                      "capacity, geometry, characterized R/W service, energy and leakage bind to OpenRAM")
        elif "rates" in row or sku.get("requires_rates"):
            rates = table(row.get("rates"))
            memory(graph, f"{path}.rates", rates, further=False, physical_technology=sku.get("technology"), outer=path)
            record_input(graph, "mixed_hardware.rate_memory", "rated device", f"{path}.rates", ("area_mm2",),
                         validators={"area_mm2": positive})
            if medium.get("geometry") != "local":
                record_input(graph, "mixed_hardware.rate_memory", "external rated device", f"{path}.rates",
                             ("io_included",), validators={"io_included": lambda value: type(value) is bool})
        elif backend:
            path_org = f"catalog.memory.{selected}.organization"
            organization = table(sku.get("organization"))
            graph.require("fabric._dram", "catalog DRAM device", "installed capacity, channels and pin rate",
                          tuple(Input(f"{path_org}.{key}", "satisfied" if positive(organization.get(key)) else "missing",
                                      "fabric/catalog.yaml") for key in (
                              "component_density_gib", "components_per_instance", "channels_per_instance",
                              "dq_bits_per_channel", "pin_rate_gbps")))
            dram_circuit(graph, name, generated=True)
            graph.gap("fabric._dram", "generated DRAM device", f"{path}.@device",
                      "array delay, activation and standby evidence depend on the selected device and timing scope")
        if ("rates" not in row and not sku.get("requires_rates")
                and (backend not in (None, "openram") or "controller_pipeline" in row)):
            timing = graph.get("timing_pipeline")
            supported = isinstance(timing, str) and timing in timing_profiles()["router"]["cycles"]
            pipeline(graph, f"{path}.controller_pipeline", "installed generated DRAM controller",
                     alternative=provider(f"{path}.@controller_profile", f"fabric/path_timing.yaml {timing}")
                     if supported else None)
            graph.gap("memory_completion._controller", "installed generated DRAM controller", f"{path}.@phy",
                      "check physical host PHY launch, device capture, command track, write and read data paths")
        graph.optional("fabric._tier_fields", path, (
            "instances", "regions", "active_banks_per_region", "classes", "auto_classes", "holds",
            "staged_through", "staging_buffer_bytes", "channel_interleave_bytes", "dram_timing_overrides",
            "initial_row_state", "write_latency_ns", "stack_dice", "node", "indexed_read_schedule", "request_path",
        ))
        if "hbm3_phy_timing" in row:
            graph.gap("fabric._level", "HBM3 PHY timing declared", f"{path}.hbm3_phy_timing",
                      "cross-check reference, command/data geometry and timing evidence")
    fabric_network(graph, attachments)
    power(graph, [], fabric=True)
    wafer_cooling(graph)
    if "power_delivery" in raw:
        record_input(graph, "power_delivery.compile_delivery", "declared PDN", "power_delivery",
                     ("die", "grid", "pad_kind", "pad_pitch_um", "pad_spacing_sites", "max_dc_drop_fraction", "source"))
        if authored(raw, "power_delivery.first_droop"):
            record_input(graph, "power_delivery.compile_delivery", "declared first droop", "power_delivery.first_droop",
                         ("current_step_a", "droop_budget_v", "source"))
        graph.optional("power_delivery.compile_delivery", "power_delivery", ("grid_temperature_c",))
    if graph.get("cooling.thermal_stack") is not None:
        graph.gap("fabric._compile_fabric", "declared archived stack", "cooling.thermal_stack",
                  "fabric designs generate the stack from geometry", "unsupported")
    graph.optional("fabric._compile_fabric", "", ("classification", "timing_pipeline", "fusion_patterns", "power_limit_scope"))
    graph.optional("fabric._compile_fabric", "cooling", ("cooler",))


FAMILIES = {
    "nvidia": "NVIDIA", "google": "TPU",
    "amd": "AMD-Intel-AWS", "intel": "AMD-Intel-AWS", "aws": "AMD-Intel-AWS",
    "cerebras": "Cerebras-Groq-Tenstorrent", "groq": "Cerebras-Groq-Tenstorrent",
    "tenstorrent": "Cerebras-Groq-Tenstorrent", "fabric": "hypothetical",
}
PRIORITY = {
    status: index for index, status in enumerate((
        "invalid", "unsupported", "missing_required", "unchecked", "unclassified",
        "satisfied", "optional_alternative", "source_metadata",
    ))
}


def apply_assertions(graph, generated, circuits):
    if "asserted" not in graph.raw:
        return
    try:
        assertions = Assertions(graph.raw)
        if generated:
            links = {f"fabric_{side}": {} for side in ("within", "between")
                     if graph.get(f"system.{side}.attachment") in {
                         key for key, row in catalog()["attachments"].items() if row.get("ethernet")}}
            overlay = assertions.overlay({"links": links}, only={"links"}, only_fields={
                "energy_pj_per_bit", "activity", "leakage_w_per_lane", "endpoint_bytes_per_s"})
            if any(overlay["links"].values()):
                graph.raw["links"] = {key: row for key, row in overlay["links"].items() if row}
        else:
            graph.raw = assertions.overlay(graph.raw, evidence=True)
    except (TypeError, ValueError, KeyError) as error:
        graph.gap("asserted.Assertions", "asserted inputs declared", "asserted", str(error), "invalid")
        return
    for name, record in assertions.entries.items():
        path = f"asserted.{name}"
        if not name.endswith(".dram_circuit"):
            graph.classified.add(path)
        if name.endswith(".dram_circuit") and {f"{path}.source", f"{path}.scope"} <= circuits.keys():
            # The existing generated circuit edges carry this installed declaration.
            continue
        receipt = assertions.receipts.get(name)
        if not receipt:
            graph.gap("asserted.Assertions", "scoped assertion declared", path,
                      "declaration is valid; compiled consumer binding remains unchecked")
            continue
        target = receipt["field"]
        graph.asserted[target] = path, receipt
        parent, _, field = target.rpartition(".")
        if field in _ALIASES:
            graph.asserted[f"{parent}.{_ALIASES[field]}"] = path, receipt
        graph.require("asserted.Assertions.overlay", "scoped assertion consumed", "resolved value, source and scope",
                      provider(path, receipt["source"] + " | " + receipt["scope"]))


def disclosure_detail(record):
    detail = f"{record['status']}: {record['classification']} | source {record['source']} | scope {record['scope']}"
    if "row_bytes" in record:
        detail += f" | row_bytes {record['row_bytes']}"
    return detail


def classify_unpublished(graph):
    if "unpublished" not in graph.raw:
        return
    consumer = "spec.hardware_from_dict"
    guard = "vendor disclosure declared"
    try:
        # Compilation checks the declaration against authored and derived values,
        # including target aliases and any scoped assertion.
        hardware = hardware_from_dict(graph.raw)
    except (FileNotFoundError, TypeError, ValueError, KeyError) as error:
        graph.gap(consumer, guard, "unpublished", str(error), "invalid")
        return
    declarations = graph.raw["unpublished"]
    records = hardware.meta.get("unpublished_inputs", {})
    graph.static_disclosure_coverage = not any("row_bytes" in record for record in records.values())
    for target, declaration in declarations.items():
        for field in declaration:
            path = f"unpublished.{target}.{field}"
            graph.classified.add(path)
            graph.gap(consumer, guard, path, "source metadata for the vendor disclosure", "source_metadata")
    graph.unpublished_inputs = records
    for target, record in graph.unpublished_inputs.items():
        graph.gap(consumer, guard, f"unpublished.{target}", disclosure_detail(record), "source_metadata")


def trace(raw, *, generated=False):
    from copy import deepcopy

    graph = Graph(deepcopy(raw))
    classify_unpublished(graph)
    circuits = {}
    if generated:
        try:
            circuits = installed_evidence(raw)
        except (TypeError, ValueError, KeyError) as error:
            graph.gap("dram_energy.install_array_energy", "generated circuit binding",
                      "asserted", str(error), "invalid")
    apply_assertions(graph, generated, circuits)
    for path in ("dies", "tiers") if generated else ("compute", "memory", "links"):
        normalize(graph, path)
    if generated:
        fabric(graph, graph.raw)
        bind_complete_requirements(graph, circuits, circuits.keys())
    else:
        rated(graph, graph.raw)
    if authored(graph.raw, "clock_domains"):
        clock_domains(graph)
    return graph


def report(graph):
    all_rows = {}
    for row in graph.rows():
        all_rows.setdefault(row["path"], []).append(row)
    rows = []
    for path, evidence in sorted(all_rows.items()):
        status = min((row["status"] for row in evidence), key=PRIORITY.__getitem__)
        rows.append({"path": path, "status": status, "evidence": evidence})
    return rows


def write_tsv(path, fields_to_write, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(fields_to_write)
        writer.writerows(rows)


def inactive_arithmetic_rows(preset, graph):
    for field, quantity, value, unit, reason in graph.inactive_arithmetic:
        yield preset, field, "not_applicable", quantity, value, unit, reason


def prior_scope(path, generated):
    section, _, rest = path.removeprefix("fabric.").partition(".")
    name, _, field = rest.partition(".")
    if section == "links" and generated and (name == "carrier_bond" or name.endswith("_attachment")):
        identity = "carrier_link" if name == "carrier_bond" else f"tiers.{name.removesuffix('_attachment')}.attachment"
        return "compiled_attachment_unchecked", f"{identity} emits this link; compiled {field} lacks exact static equivalence"
    if section == "links" and generated and name in {"fabric_within", "fabric_between"}:
        return "compiled_network_unchecked", f"system.{name.removeprefix('fabric_')} emits this link; inspect installed {field}"
    if section == "memory" and generated:
        return "compiled_memory_unchecked", f"tiers.{name} emits this memory level; compiled {field} lacks exact static equivalence"
    if section == "memory" and field in {"controller_pipeline", "data_path"}:
        return "compiled_memory_unchecked", f"memory.{name} runtime timing coverage differs from static authored fields"
    if path.startswith("workload.support."):
        return "workload_selection_unchecked", "selected workload operation and precision require mapper validation"
    if path in {"hardware.thermal", "thermal_constraint", "board_power_constraint", "package.static_power_w"}:
        return "aggregate_limit_unchecked", "prior aggregate qualification requires evaluated installed-power or thermal accounting"
    if section == "compute" and field.startswith("energy_pj_per_mac."):
        return "workload_selection_unchecked", "prior workload selected a precision beyond statically advertised operations"
    return "unclassified_prior", "no verified mapping to a concrete graph input"


def comparison(presets, baseline, base):
    prior_status = {"missing": "missing_required", "unchecked": "unchecked", "invalid": "invalid"}
    findings = {"missing_required", "unchecked", "invalid", "unsupported", "unclassified"}
    with baseline.open(encoding="utf-8", newline="") as source:
        prior_rows = list(csv.DictReader(source, delimiter="\t"))
    if not prior_rows or any(row.get("base") != base for row in prior_rows):
        raise ValueError("baseline findings must declare the pinned preset commit on every row")
    prior = {(row["preset"], row["input_path"], row["status"], row["reason"]) for row in prior_rows}
    current = {(name, row["path"]): row["status"]
               for name, record in presets.items() for row in record["rows"]}
    matched = set()
    for name, old_path, old_status, old_reason in sorted(prior):
        if name not in presets:
            yield name, old_path, old_status, "", "", "outside_pinned_presets", "prior scope differs"
            continue
        candidates = [old_path]
        generated = presets[name]["generated"]
        if old_path == "board_power_constraint":
            if "declared power limit" in old_reason.lower():
                candidates.append("@board_power_constraint")
        if old_path == "thermal_constraint":
            candidates.extend(("thermal.@solution", "thermal.max_w_per_mm2"))
        if old_path.startswith("links.") and ".timing_unknown." in old_path:
            candidates.append(old_path.replace(".timing_unknown.", "."))
        if generated:
            for side in ("between", "within"):
                prefix = f"links.fabric_{side}."
                if old_path.startswith(prefix):
                    field = old_path.removeprefix(prefix).removeprefix("timing_unknown.")
                    if field in CLIENT_TIMING_GAPS:
                        candidates.append(f"system.{side}.{field}")
            section, _, remainder = old_path.removeprefix("fabric.").partition(".")
            tier, _, field = remainder.partition(".")
            if section == "memory":
                if field.startswith("dram_circuit."):
                    candidates.append(f"asserted.memory.{tier}.dram_circuit.value.{field.removeprefix('dram_circuit.')}")
                candidates.extend((f"tiers.{tier}.rates.{field}", f"tiers.{tier}.{field}"))
        new_path = next((path for path in candidates if (name, path) in current), "")
        new_status = current.get((name, new_path), "")
        if old_status == "blocked":
            disposition, detail = "runtime_blocked", "legacy runtime check was blocked; static scan cannot verify it"
        elif new_path:
            matched.add((name, new_path))
            if prior_status.get(old_status) == new_status:
                disposition, detail = "same_status", "direct field or explicit schema alias"
            else:
                disposition, detail = "status_difference", "inspect the current requirement and prior finding"
        else:
            disposition, detail = prior_scope(old_path, generated)
        yield name, old_path, old_status, new_path, new_status, disposition, f"{detail} | prior: {old_reason}"
    for (name, path), status in sorted(current.items()):
        if status in findings and (name, path) not in matched:
            yield name, "", "", path, status, "current_only", "no directly corresponding prior finding"


def scan(output, base, baseline=None):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", base, revision], check=True)
    subprocess.run(["git", "diff", "--quiet", base, "--", "noblewoods"], check=True)
    output.mkdir(parents=True, exist_ok=True)
    presets = {}
    inactive_arithmetic = []
    for generated, paths in ((False, design._rate_paths()), (True, design.system_paths())):
        for name, path in paths.items():
            raw = design._read_mapping(path, check_finite=False)
            error = None
            try:
                resolved = design._hardware(name, path.parent)
            except (FileNotFoundError, TypeError, ValueError, KeyError) as exc:
                resolved, error = raw, str(exc)
            graph = trace(resolved, generated=generated)
            inactive_arithmetic.extend(inactive_arithmetic_rows(name, graph))
            if error:
                graph.gap("design._hardware", "hardware reference resolution", "@references", error)
            presets[name] = dict(family=FAMILIES[name.split("_")[0]], generated=generated,
                                 source=path.relative_to(design.HW_DIR.parent.parent.parent).as_posix(),
                                 rows=report(graph), requirements=[asdict(edge) for edge in graph.requirements])
    summary = []
    for family in dict.fromkeys(FAMILIES.values()):
        records = {name: item for name, item in presets.items() if item["family"] == family}
        rows = [(name, row["path"], row["status"],
                 " | ".join(dict.fromkeys(item["consumer"] for item in row["evidence"] if item["consumer"])),
                 " | ".join(dict.fromkeys(item["reason"] for item in row["evidence"] if item["status"] == row["status"])))
                for name, item in records.items() for row in item["rows"]]
        write_tsv(output / f"{family}.tsv", ("preset", "input_path", "status", "consumers", "reasons"), rows)
        counts = {status: sum(row[2] == status for row in rows) for status in PRIORITY}
        summary.append(dict(family=family, presets=len(records), **counts))
    write_tsv(output / "summary.tsv", ("family", "presets", *PRIORITY),
              [(item["family"], item["presets"], *(item[status] for status in PRIORITY)) for item in summary])
    write_tsv(output / "inactive_arithmetic.tsv",
              ("preset", "input_path", "disposition", "quantity", "value", "unit", "reason"),
              sorted(inactive_arithmetic))
    with (output / "closure.json").open("w", encoding="utf-8") as result:
        json.dump(dict(schema=1, base=base, revision=revision, summary=summary, presets=presets), result,
                  separators=(",", ":"), sort_keys=True, allow_nan=False)
        result.write("\n")
    if baseline:
        write_tsv(output / "comparison.tsv",
                  ("preset", "prior_path", "prior_status", "input_path", "status", "disposition", "reason"),
                  comparison(presets, baseline, base))
    return presets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--baseline", required=True, type=Path, help="prior findings TSV bound to --base")
    args = parser.parse_args()
    scan(args.output, args.base, args.baseline)


if __name__ == "__main__":
    main()

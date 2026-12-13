"""Resolve operation selectors against the workload's actual execution scope."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import permutations
import re

from noblewoods.chip_names import rename_fields
from noblewoods.mappers import EvaluationError
from noblewoods.ir import Phase
from typing import get_args


class MappingControlError(EvaluationError):
    """A malformed or physically infeasible user mapping declaration."""


@dataclass(frozen=True)
class MappingConstraint:
    fields: tuple
    unit: str | None
    rank: int | None
    pool: str | None
    array: int | None
    dataflow: str | None
    tile: tuple
    order: tuple
    workspace: str | None = None
    register_bypass_operands: tuple = ()

    @property
    def native(self):
        return bool(self.dataflow or self.tile or self.order or self.array is not None
                    or self.workspace or self.register_bypass_operands)

    def accepts_order(self, candidate):
        return all(tuple(axis for axis in candidate if axis in clause) == clause for clause in self.order)

    def requested(self):
        fields = {"unit": self.unit, "dataflow": self.dataflow, "tile": dict(self.tile),
                  "loop_order_constraints": self.order, "rank": self.rank, "pool": self.pool,
                  "array": None if self.array is None else f"array/{self.array}", "workspace": self.workspace,
                  "register_bypass_operands": self.register_bypass_operands}
        return {field: value for field, value in fields.items() if value is not None and value != () and value != {}}

    def dimension_sources(self, dimensions):
        pinned = self.requested().keys() | {f"tile.{axis}" for axis, _ in self.tile}
        result = {name: "user-pinned" if name in pinned else "searched" for name in sorted(dimensions)}
        if "loop_order" in result and self.order:
            axes = {name.removeprefix("tile.") for name in dimensions if name.startswith("tile.")}
            result["loop_order"] = ("user-pinned" if any(set(clause) == axes for clause in self.order)
                                    else "searched within constraints")
        return result

    def error(self, reason):
        return MappingControlError(f"{', '.join(self.fields)}: {reason}")


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise MappingControlError(f"{field} must be a nonempty string")
    return value


def _id_ranges(value, field):
    if value is None:
        return ()
    if isinstance(value, str):
        ranges = []
        for member in value.split(","):
            match = re.fullmatch(r"\s*([0-9]+)(?:\s*-\s*([0-9]+))?\s*", member)
            if match is None:
                raise MappingControlError(f"{field} must list nonnegative IDs or inclusive ranges")
            start, end = int(match[1]), int(match[2] or match[1])
            if start > end:
                raise MappingControlError(f"{field} range {member!r} has its endpoints reversed")
            ranges.append((start, end))
        return tuple(ranges)
    ids = [value] if type(value) is int else value
    if not isinstance(ids, (list, tuple)) or not ids or any(type(n) is not int or n < 0 for n in ids):
        raise MappingControlError(f"{field} must list nonnegative IDs")
    return tuple((n, n) for n in ids)


def _contains(ranges, value):
    return not ranges or (value is not None and any(start <= value <= end for start, end in ranges))


def _validate_glob(pattern, field):
    i = 0
    while (i := pattern.find("[", i)) >= 0:
        start = i + 1
        if start < len(pattern) and pattern[start] == "!":
            start += 1
        if start < len(pattern) and pattern[start] == "]":
            start += 1
        i = pattern.find("]", start)
        if i < 0:
            raise MappingControlError(f"{field} has an unclosed glob character class")
        i += 1


def parse_mapping_rules(raw):
    field = "options.mapper_options.constraints"
    if not isinstance(raw, (list, tuple)):
        raise MappingControlError(f"{field} must be a list of rules")
    rules = []
    for i, rule in enumerate(raw):
        path = f"{field}[{i}]"
        if not isinstance(rule, dict):
            raise MappingControlError(f"{path} must be a rule mapping")
        if not all(isinstance(key, str) for key in rule):
            raise MappingControlError(f"{path} fields must be strings")
        try:
            rule = rename_fields(rule, path, rank="chip")
        except ValueError as exc:
            raise MappingControlError(str(exc)) from None
        unknown = set(rule) - {"op", "layers", "experts", "phase", "pool", "chip", "unit", "array", "dataflow",
                               "tile", "loop_order", "workspace", "register_bypass_operands", "optional"}
        if unknown:
            raise MappingControlError(f"{path}.{min(unknown)} is an unknown field")
        for key in ("op", "phase", "pool", "unit", "array", "dataflow", "workspace"):
            if key in rule:
                _name(rule[key], f"{path}.{key}")
        if "op" in rule:
            _validate_glob(rule["op"], f"{path}.op")
        if "array" in rule:
            prefix, _, slot = rule["array"].partition("/")
            if prefix != "array" or not slot.isascii() or not slot.isdecimal():
                raise MappingControlError(f"{path}.array must be an array/N slot")
        if "chip" in rule and (type(rule["chip"]) is not int or rule["chip"] < 0):
            raise MappingControlError(f"{path}.chip must be a nonnegative integer")
        if "register_bypass_operands" in rule:
            bypass = rule["register_bypass_operands"]
            if (not isinstance(bypass, (list, tuple)) or not bypass
                or any(role not in ("A", "B", "Z") for role in bypass) or len(set(bypass)) != len(bypass)):
                raise MappingControlError(f"{path}.register_bypass_operands must name distinct A, B or Z roles")
        tile = rule.get("tile", {})
        if not isinstance(tile, dict) or ("tile" in rule and not tile):
            raise MappingControlError(f"{path}.tile must be a mapping of loop ranks to positive integers")
        for axis, size in tile.items():
            if axis not in ("m", "n", "k") or type(size) is not int or size < 1:
                raise MappingControlError(f"{path}.tile.{axis} must be a positive integer on m, n or k")
        order = rule.get("loop_order", [])
        if (not isinstance(order, (list, tuple)) or ("loop_order" in rule and not order)
                or any(axis not in ("m", "n", "k") for axis in order) or len(set(order)) != len(order)):
            raise MappingControlError(f"{path}.loop_order must list distinct ranks from m, n and k, outermost first")
        for key in ("layers", "experts"):
            if key in rule and rule[key] is None:
                raise MappingControlError(f"{path}.{key} must name one or more IDs")
        for key, allowed in (("phase", get_args(Phase)),
                             ("dataflow", ("weight_stationary", "input_stationary", "output_stationary"))):
            if key in rule and rule[key] not in allowed:
                raise MappingControlError(f"{path}.{key} must be one of {', '.join(allowed)}")
        if type(rule.get("optional", False)) is not bool:
            raise MappingControlError(f"{path}.optional must be a boolean")
        if not set(rule) & {"chip", "pool", "unit", "array", "dataflow", "tile", "loop_order",
                            "workspace", "register_bypass_operands"}:
            raise MappingControlError(f"{path} must declare an execution scope or mapping restriction")
        rules.append((path, rule, _id_ranges(rule.get("layers"), f"{path}.layers"),
                      _id_ranges(rule.get("experts"), f"{path}.experts")))
    return rules


def matching_operations(workload, rule, layers, expert_ids):
    experts = workload.meta.get("operation_experts", {})
    origins = workload.operation_origins
    pattern = rule.get("op", "*")
    return [op for op in workload.ops if (fnmatchcase(op.name, pattern)
                                         or op.name in origins and fnmatchcase(origins[op.name], pattern))
            and _contains(layers, op.layer)
            and _contains(expert_ids, experts.get(op.name))
            and ("phase" not in rule or op.phase == rule["phase"])]


def validate_scheduled_rules(rules, calls):
    """Validate the union of executable calls before making branch-local subsets."""
    def matches(workload, rule, layers, expert_ids):
        return matching_operations(workload, rule, layers, expert_ids) or any(
            _contains(layers, site.layer) and _contains(expert_ids, expert)
            and fnmatchcase(site.expert_name(expert, kind), rule.get("op", "*"))
            for site in workload.expert_program
            if rule.get("phase", workload.phase) == workload.phase
            for expert in range(site.spec.n_experts) for kind in ("gate_up", "act", "down")
        )

    for field, rule, layers, expert_ids in rules:
        if not rule.get("optional", False) and not any(
            rule.get("pool", pool) == pool and matches(workload, rule, layers, expert_ids)
            for pool, workload in calls
        ):
            raise MappingControlError(f"{field} matches no operations in the scheduled calls")
    return tuple((field, {**rule, "optional": True}, layers, experts) for field, rule, layers, experts in rules)


def pipeline_mapping_rules(stages, options):
    """Scope operation rules to the stages that contain their selectors."""
    raw = (options.get("mapper_options") or {}).get("constraints")
    rules = options.get("_mapping_rules")
    if rules is None:
        if raw is None:
            return None
        rules = parse_mapping_rules(raw)
    pool = options.get("_mapping_pool")
    stage_rules = [[] for _ in stages]
    for entry in rules:
        field, rule, layers, experts = entry
        if pool is not None and rule.get("pool", pool) != pool:
            continue
        matches = [i for i, stage in enumerate(stages) if matching_operations(stage, rule, layers, experts)]
        if not matches and not rule.get("optional"):
            raise MappingControlError(f"{field} matches no operations in the routed stages")
        for i in matches:
            stage_rules[i].append(entry)
    return stage_rules


def resolve_mapping_rules(workload, hw, rules, *, ranks, pool=None, rank_slots=None):
    selected = {}
    units = {unit.name for unit in hw.compute}
    tiers = {level.name for level in hw.memory}
    for field, rule, layers, expert_ids in rules:
        if pool is not None and rule.get("pool", pool) != pool:
            continue
        if rule.get("phase", workload.phase) != workload.phase and pool is not None:
            continue
        matches = matching_operations(workload, rule, layers, expert_ids)
        if not matches and not rule.get("optional", False):
            raise MappingControlError(f"{field} matches no operations with explicit layer, phase and expert metadata")
        if not matches:
            continue
        if "unit" in rule and rule["unit"] not in units:
            raise MappingControlError(f"{field}.unit names an uninstalled compute unit {rule['unit']!r}")
        if "workspace" in rule and rule["workspace"] not in tiers:
            raise MappingControlError(f"{field}.workspace names an uninstalled memory level {rule['workspace']!r}")
        if "pool" in rule and pool is None:
            raise MappingControlError(f"{field}.pool needs a named serving pool")
        if "chip" in rule:
            if rank_slots is not None:
                if rule["chip"] not in rank_slots:
                    raise MappingControlError(f"{field}.chip {rule['chip']} is outside the selected chip scope")
            elif rule["chip"] >= ranks:
                raise MappingControlError(f"{field}.chip is outside the selected chip scope")
        for op in matches:
            if op.kind == "collective":
                raise MappingControlError(f"{field}: {op.name!r} runs on the scheduled collective network")
            if op.kind != "matmul" and {"workspace", "register_bypass_operands"} & rule.keys():
                raise MappingControlError(f"{field}: workspace and register_bypass_operands apply to matrix panels")
            assignment = {
                "rank": rule.get("chip"), "pool": rule.get("pool"),
                "unit": rule.get("unit"), "array": int(rule["array"][6:]) if "array" in rule else None,
                "dataflow": rule.get("dataflow"), "tile": tuple(sorted(rule.get("tile", {}).items())),
                "order": (tuple(rule["loop_order"]),) if "loop_order" in rule else (),
                "workspace": rule.get("workspace"),
                "register_bypass_operands": tuple(sorted(rule.get("register_bypass_operands", ()))),
            }
            previous = selected.get(op.name)
            if previous:
                for key, value in assignment.items():
                    old = getattr(previous, key)
                    if key == "order":
                        assignment[key] = (*old, *value)
                        continue
                    if key == "tile":
                        sizes, incoming = dict(old), dict(value)
                        if any(sizes[axis] != incoming[axis] for axis in sizes.keys() & incoming.keys()):
                            raise MappingControlError(f"{field}.tile conflicts with {', '.join(previous.fields)} for {op.name!r}")
                        assignment[key] = tuple(sorted({**sizes, **incoming}.items()))
                        continue
                    if (old is not None and old != ()) and (value is not None and value != ()) and old != value:
                        raise MappingControlError(f"{field}: {key} conflicts with {', '.join(previous.fields)} for {op.name!r}")
                    assignment[key] = old if value is None or value == () else value
            constraint = MappingConstraint((*previous.fields, field) if previous else (field,), **assignment)
            axes = ("m", "n") if op.kind == "vector" else ("m", "n", "k")
            if constraint.order and not any(constraint.accepts_order(order) for order in permutations(axes)):
                raise constraint.error(f"{op.name!r} has incompatible loop-order constraints")
            selected[op.name] = constraint
    return selected


def compile_expert_mapping(workload, hw, rules, pool=None, *, fmt_fallback=None, unit_for=None):
    """Bind global experts to the existing router's EP ownership table."""
    from dataclasses import replace
    from noblewoods.evaluate import _executes, select_unit
    from noblewoods.mappers.systolic import modes

    ep = workload.meta["parallelism"]["ep"]
    for field, rule, _, _ in rules:
        if "pool" in rule and pool is None:
            raise MappingControlError(f"{field}.pool needs a named serving pool")
    rules = [entry for entry in rules if entry[1].get("pool", pool) == pool]
    site_rules, installed = {}, {}
    matched = set()
    sites = []
    for site in workload.expert_program:
        forced = {}
        scoped = []
        for field, rule, layers, expert_ids in rules:
            if not _contains(layers, site.layer) or rule.get("phase", workload.phase) != workload.phase:
                continue
            experts = tuple(expert for expert in range(site.spec.n_experts) if _contains(expert_ids, expert)
                            and any(fnmatchcase(site.expert_name(expert, kind), rule.get("op", "*"))
                                    for kind in ("gate_up", "act", "down")))
            if not experts:
                continue
            if any(stop >= site.spec.n_experts for _, stop in expert_ids):
                raise MappingControlError(f"{field}.experts includes an ID outside {site.application!r}")
            if "unit" in rule and rule["unit"] not in {unit.name for unit in hw.compute}:
                raise MappingControlError(f"{field}.unit names an uninstalled compute unit {rule['unit']!r}")
            matched.add(field)
            if "chip" in rule:
                rank = rule["chip"]
                lane, shard = divmod(rank, site.expert_tp)
                if lane >= ep or shard:
                    raise MappingControlError(f"{field}.chip must name the first physical shard of an EP lane "
                                          "in the first replica group")
                for expert in experts:
                    if expert in forced and forced[expert] != lane:
                        raise MappingControlError(f"{field}.chip conflicts with the owner of expert {expert}")
                    forced[expert] = lane
            # Rank is already executed through dispatch. Apply compute and
            # panel restrictions to each active local copy of this expert.
            runtime_rule = {key: value for key, value in rule.items() if key != "chip"}
            runtime_rule["optional"] = True
            scoped.append((field, runtime_rule, layers, tuple((expert, expert) for expert in experts)))
        if not scoped:
            sites.append(site)
            continue
        lanes = [[expert for expert, target in sorted(forced.items()) if target == lane] for lane in range(ep)]
        if any(len(lane) > site.experts_per_rank for lane in lanes):
            raise MappingControlError(f"{scoped[0][0]}.chip overfills the allocated expert shard slots in {site.application!r}")
        unplaced = []
        for lane, owned in enumerate(lanes):
            for expert in site.owned_experts(lane):
                if expert in forced:
                    continue
                if len(owned) == site.experts_per_rank:
                    unplaced.append(expert)
                else:
                    owned.append(expert)
        displaced = iter(unplaced)
        for owned in lanes:
            owned.extend(next(displaced) for _ in range(site.experts_per_rank - len(owned)))
        layout = tuple(tuple(sorted(owned)) for owned in lanes)
        compute_keys = {"unit", "array", "tile", "dataflow", "loop_order", "workspace", "register_bypass_operands"}
        compute_rules = [entry for entry in scoped if entry[1].keys() & compute_keys]
        placed = replace(site, layout=layout, individual=bool(compute_rules))
        sites.append(placed)
        if compute_rules:
            site_rules[site.application] = compute_rules
        probe_site = replace(placed, individual=True)
        for lane, owned in enumerate(layout):
            identities = {}
            ops = probe_site.operations("experts", (1,) * len(owned), 0, lane=lane, identities=identities)
            probe = replace(workload, ops=ops, meta={**workload.meta, "operation_experts": identities})
            declared = resolve_mapping_rules(probe, hw, scoped, ranks=ep, pool=pool)
            targets = installed.setdefault((site.application, lane), {})
            for op in ops:
                if op.name not in declared:
                    continue
                constraint = declared[op.name]
                if constraint.unit and op.kind not in _executes(hw.unit(constraint.unit)):
                    raise constraint.error(f"unit {constraint.unit!r} cannot execute {op.kind} operation {op.name!r}")
                try:
                    unit, _, _ = select_unit(hw, op, fmt_fallback or {},
                                             {op.kind: constraint.unit} if constraint.unit else unit_for or {})
                except EvaluationError as exc:
                    raise constraint.error(str(exc)) from exc
                if constraint.array is not None and (
                    op.kind != "matmul" or unit.kind != "systolic" or constraint.array >= unit.count
                ):
                    raise constraint.error(f"{op.name!r}: array/{constraint.array} is not installed on {unit.name!r}")
                if constraint.dataflow is not None and (
                    op.kind != "matmul" or unit.kind != "systolic" or constraint.dataflow not in modes(unit)
                ):
                    raise constraint.error(f"{op.name!r}: {unit.name!r} does not declare dataflow {constraint.dataflow}")
                if op.kind == "matmul":
                    from noblewoods.mappers.systolic import accepts_bypass, accumulator_workspace, panel_orders

                    if not panel_orders(constraint):
                        raise constraint.error(f"{op.name!r}: the array panel requires k inside the independent output loops")
                    possible = (constraint.dataflow,) if constraint.dataflow else modes(unit)
                    if not any(accepts_bypass(mode, constraint) for mode in possible):
                        raise constraint.error(f"{op.name!r}: no declared mode implements register_bypass_operands")
                    if constraint.workspace:
                        workspace = next(level for level in hw.memory if level.name == constraint.workspace)
                        if not accumulator_workspace(hw, workspace):
                            raise constraint.error(f"{op.name!r}: workspace must be compute-local accumulator SRAM")
                extents = {"m": site.source_tokens * site.expert_tp * ep, "n": op.n, "k": op.k}
                for axis, tile in constraint.tile:
                    if tile > extents[axis]:
                        raise constraint.error(f"{op.name!r}: tile.{axis} exceeds the reachable iteration extent")
                targets[op.name] = {"decision": "user-pinned", "outcome": "not executed",
                                    "units": [unit.name], "fields": constraint.fields,
                                    "ep_lane": lane, "expert": identities[op.name],
                                    **constraint.requested()}
    dense = []
    for field, rule, _, ids in rules:
        if ids and field not in matched and not rule.get("optional", False):
            raise MappingControlError(f"{field}.experts matches no routed expert operations")
    for entry in rules:
        field, rule, levels, ids = entry
        if not ids and (field not in matched or matching_operations(workload, rule, levels, ids)):
            dense.append(entry)
    return replace(workload, expert_program=tuple(sites)), site_rules, tuple(dense), installed


def _coverage_capability_limit(op, kernel, hardware):
    from noblewoods.evaluate import _executes
    from noblewoods.mappers.base import class_value

    units = [unit for unit in (hardware.unit(name) for name in kernel.units) if op.kind in _executes(unit)]
    if units and all(unit.direct_rate for unit in units):
        return f"{', '.join(unit.name for unit in units)} supplies rates without a clocked native loop target"
    if op.kind == "matmul" and units and all(unit.kind == "tensor_core" for unit in units):
        return "the tensor-core declaration supplies peak fragment service without a native array operand schedule"
    if op.kind == "vector" and len(units) > 1:
        issue = [frozenset(cls for cls, count in op.vector_ops.items() if count and
                           class_value(unit.vector_rates, cls, op.compute_fmt)) for unit in units]
        classes = {cls for cls, count in op.vector_ops.items() if count}
        if classes and set().union(*issue) == classes and not any(ops == classes for ops in issue):
            return "the operation needs element classes from separate units and lacks a declared operand handoff"
    return None


def operation_coverage(workload, kernels, *, selected=None, coverage=None, hardware=None):
    """Record the selected physical path for every operation instance."""
    policy = coverage
    coverage = {}
    ops = {op.name: op for op in workload.ops if selected is None or op.name in selected}
    for kernel in kernels:
        for name in kernel.ops or (kernel.name,):
            op = ops.get(name)
            if op is None:
                continue
            row = {"kind": op.kind, "kernel": kernel.name, "units": kernel.units, "instances": op.count}
            if kernel.kind == "fused" and (kernel.name in kernel.tile_plans
                or len(kernel.units) == 1 and set(kernel.ops) == set(kernel.vector_search_members)):
                row.update(mode="joined", group=kernel.name)
            elif name in kernel.native_gemms or name in kernel.vector_search_members:
                row["mode"] = "searched"
            elif op.kind in ("collective", "gather"):
                row["mode"] = "typed transfer"
                row["reason"] = ("scheduled inter-rank communication" if op.kind == "collective" else
                                 "data-dependent source addresses")
            elif "stack" in kernel.models:
                row.update(mode="software stack", reason=kernel.models["stack"]["model"])
            else:
                reason = kernel.vector_mapping_fallbacks.get(name) or kernel.mapping_fallbacks.get(name)
                row.update(mode="analytical fallback", reason=reason or "the selected mapper supplies analytical service")
            if policy is not None:
                if op.vector_schedule or op.rotary_table or op.softmax_reduction:
                    row["eligibility"] = "declared vector schedule"
                    if policy == "contractions" and row["mode"] == "analytical fallback":
                        row["reason"] = "standalone search disabled by coverage=contractions"
                elif op.kind == "matmul":
                    row["eligibility"] = "matrix contraction"
                elif op.kind in ("collective", "gather"):
                    row["eligibility"] = "declared communication or indexed transfer"
                else:
                    row["eligibility"] = "requires an operation lowering"
                if row["mode"] == "analytical fallback" and row["eligibility"] in (
                    "declared vector schedule", "matrix contraction"
                ):
                    if policy == "contractions" and op.kind == "vector":
                        row["fallback_scope"] = "coverage policy"
                    else:
                        limit = _coverage_capability_limit(op, kernel, hardware) if hardware else None
                        row["fallback_scope"] = "hardware capability" if limit else "operation lowering"
                        if limit:
                            row["capability_limit"] = limit
            coverage[name] = row
    return coverage

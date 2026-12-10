"""Native loop-tree plans for dense GEMMs on banked weight-stationary arrays."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import metadata
import json
import math

from noblewoods.ir import Op
from noblewoods.mappers.base import (
    ATTENTION_SPLIT_CHOICES, BufferLifetime, CapacityError, EvaluationError, LevelTraffic, MappingResult,
    NativeAction, Panel, TilePlan, class_value, ideal_matrix_cycles, level_capacity, link_path, make_mapper, register_mapper, wave_peak_sum,
)
from noblewoods.mappers.timeloop import _Binding, bind_operands, may_hold, partial_sum_bits
from noblewoods.spec import ComputeUnit, HardwareSpec, MemoryLevel


ACCELFORGE_COMMIT = "67189abac43f7545203b198950a4090445b2638b"
ACCELFORGE_URL = "https://github.com/Accelergy-Project/accelforge"
ACCELFORGE_VERSION = "1.0.567"
_PROJECTIONS = {"A": "mk", "B": "kn", "Z": "mn"}
# The native loop tree counts actions. The evaluator prices its hardware.
_UNPRICED_COMPONENT = dict(area=float(), leak_power=float())
_UNPRICED_ACTION = dict(energy=float(), throughput=math.inf, latency=float())


def accelforge_available():
    try:
        dist = metadata.distribution("accelforge")
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        return False
    return (
        dist.version == ACCELFORGE_VERSION
        and origin.get("url", "").removesuffix(".git") == ACCELFORGE_URL
        and origin.get("vcs_info", {}).get("commit_id") == ACCELFORGE_COMMIT
    )


def _local_sram(level):
    # Workspace must be co-located with the compute bank. Routed memory
    # remains available as a tensor home or through its declared staging path.
    return (level.technology == "sram" and level.location == "on_die"
            and not link_path(level) and not level.staged_through)


def _bound_operands(op):
    """Recognize an explicit, dense contraction with distinct tensor operands."""
    if not all(type(n) is int and n > 0 for n in (op.m, op.n, op.k, op.count)):
        return None
    if op.flops != 2 * op.m * op.n * op.k * op.count:
        return None
    binding = bind_operands(op)
    if (any(len(values) != 1 for values in binding.roles.values()) or binding.passthrough
            or binding.z_initial_reads or binding.moved_elsewhere):
        return None
    operands = {role: values[0][0] for role, values in binding.roles.items()}
    if len(set(operands.values())) != len(_PROJECTIONS):
        return None
    for role, projection in _PROJECTIONS.items():
        bits = binding.bits[role]
        elements = op.count * math.prod(getattr(op, rank) for rank in projection)
        if not float(bits).is_integer() or binding.roles[role][0][1] * 8 != elements * bits:
            return None
    return binding, operands


def _memory(name, capacity_bits, widths=None):
    from accelforge.frontend import arch

    return arch.Memory(
        name=name, size=capacity_bits, bits_per_value=widths or {},
        actions=[dict(name=verb, bits_per_action=1, **_UNPRICED_ACTION) for verb in ("read", "write")],
        **_UNPRICED_COMPONENT,
    )


def _loop(rank, size):
    from accelforge.frontend import mapping

    return mapping.Temporal(rank_variable=rank, tile_shape=size)


def _store(component, operands):
    from accelforge.frontend import mapping

    return mapping.Storage(component=component, tensors=list(operands))


@dataclass(frozen=True)
class _Tree:
    # Hash the typed architecture, projections and loops so identical tiles
    # can share native counts even when they bind to different tensor names.
    digest: str
    spec: object = field(compare=False, repr=False)


@dataclass(frozen=True)
class _GemmTile:
    m: int
    n: int
    k: int
    rows: int
    columns: int
    widths: tuple
    psum_bits: int
    homes: tuple
    workspace: int
    cache_input: bool

    @property
    def spec(self):
        return _native_tile(self.m, self.n, self.k, self.rows, self.columns, dict(self.widths), self.psum_bits,
                            self.homes, self.workspace, self.cache_input)


class _NativeMappingRejected(EvaluationError):
    """AccelForge rejected this loop tree's mapping constraints."""


def _native_mapping_workers():
    from joblib import parallel_config

    # The native model maps independent jobs and restores submission order.
    # Share their symbolic inputs in-process instead of copying them into
    # persistent worker processes. Keep any backend explicitly set by a caller.
    return parallel_config(prefer="threads")


@lru_cache
def _run_tree(tree):
    from accelforge.model.main import InvalidMappingError

    with _native_mapping_workers():
        try:
            result = tree.spec.evaluate_mapping()
        except InvalidMappingError as exc:
            if str(exc).startswith("The mapping uses "):
                raise CapacityError(str(exc)) from exc
            raise _NativeMappingRejected(f"AccelForge rejected the GEMM loop tree: {exc}") from exc
        if any(amount > 1 for amount in result.resource_usage().values()):
            raise CapacityError("AccelForge loop tree exceeds its capacity or spatial fanout")
        return result.actions(per_einsum=True, per_tensor=True)


def _native_tile_actions(m, n, k, rows, columns, widths, psum_bits, home_components, workspace, cache_input):
    # Look up the geometry before allocating the native loop tree.
    homes = tuple((name, capacity, tuple(operands)) for name, (capacity, operands) in home_components.items())
    return _run_tree(_GemmTile(m, n, k, rows, columns, tuple(widths.items()), psum_bits, homes, workspace, cache_input))


def _native_tile(m, n, k, rows, columns, widths, psum_bits, homes, workspace, cache_input):
    from accelforge.frontend import arch, mapping
    from accelforge.frontend.spec import Spec
    from accelforge.frontend.workload import Workload
    memories, loops = [], []
    for component, capacity, operands in homes:
        memories.append(_memory(component, 8 * capacity))
        loops.append(_store(component, operands))

    if workspace:
        memories.append(_memory("Workspace", 8 * workspace, {"Z": psum_bits}))
    if cache_input:
        loops.append(_store("Workspace", ["A"]))
    loops.append(_loop("n", min(columns, n)))
    if k > rows:
        loops.append(_store("Workspace", ["Z"]))
    loops += [
        _loop("k", min(rows, k)),
        mapping.Spatial(component="Array", name="Rows", rank_variable="k", tile_shape=1),
        mapping.Spatial(component="Array", name="Cols", rank_variable="n", tile_shape=1),
        _store("Register", ["B"]),
        _loop("m", 1),
        mapping.Compute(einsum="Gemm", component="Mac"),
    ]
    arch_nodes = [
        *memories,
        arch.Container(name="Array", spatial=[dict(name="Rows", fanout=rows), dict(name="Cols", fanout=columns)]),
        _memory("Register", widths["B"]),
        arch.Compute(name="Mac", actions=[dict(name="compute", **_UNPRICED_ACTION)],
                     **_UNPRICED_COMPONENT),
    ]
    einsum = dict(name="Gemm", tensor_accesses=[
        dict(name=role, projection=list(projection), output=role == "Z")
        for role, projection in _PROJECTIONS.items()
    ])
    spec = Spec(
        arch=arch.Arch(nodes=arch_nodes), mapping=mapping.Mapping(nodes=loops),
        workload=Workload(bits_per_value=widths, einsums=[einsum], iteration_space_shape={
            rank: f"0 <= {rank} < {size}" for rank, size in {"m": m, "n": n, "k": k}.items()
        }),
    )
    spec.config.component_models = []
    spec.config.use_installed_component_models = False
    return spec


def _tile_sizes(extent, tile):
    whole, edge = divmod(extent, tile)
    sizes = [(tile, whole)]
    if edge:
        sizes.append((edge, 1))
    return sizes


def _largest_fitting_extent(limit, fits):
    low, high = 0, limit
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low


@dataclass
class _Gemm:
    op: Op
    unit: ComputeUnit
    hw: HardwareSpec
    homes: dict[str, MemoryLevel]
    binding: _Binding
    operands: dict[str, str]
    rows: int
    columns: int
    psum: int

    def lifetimes(self, tile_rows, tile_cols, level, budget, cache_input):
        granule = budget.granule_bytes

        def reserve(bits):
            return math.ceil(bits / (8 * granule)) * granule

        live = []
        if cache_input:
            input_bits = tile_rows * self.op.k * int(self.binding.bits["A"])
            live.append(BufferLifetime(level.name, "A", reserve(input_bits), "output panel"))
        if self.op.k > self.rows:
            accum_bits = tile_rows * min(tile_cols, self.columns) * self.psum
            live.append(BufferLifetime(level.name, "Z", reserve(accum_bits), "column fold through final reduction"))
        return tuple(live)

    def build(self, tile_rows, tile_cols, level, budget, cache_input):
        op, unit = self.op, self.unit
        widths = {role: int(bits) for role, bits in self.binding.bits.items()}
        home_components = {}
        component_levels = {}
        for index, home in reversed(list(enumerate(self.hw.memory))):
            roles = tuple(role for role, name in self.operands.items() if self.homes[name] == home)
            if roles:
                component = f"Home{index}"
                home_components[component] = (level_capacity(self.hw, home), roles)
                component_levels[component] = home.name

        live = ()
        reserved = {}
        workspace = 0
        if level is not None:
            workspace = budget.bytes_per_bank
            live = self.lifetimes(tile_rows, tile_cols, level, budget, cache_input)
            live_bytes = sum(buffer.bytes_per_bank for buffer in live)
            if live_bytes > workspace:
                raise CapacityError(f"{level.name} needs {live_bytes:g} B per bank; only {workspace:g} B free")
            reserved[level.name] = live_bytes * budget.bank_slots
            component_levels["Workspace"] = level.name

        actions = defaultdict(float)
        panel_demands = []
        panel_count, loads = 0, 0
        input_bytes = 0.0
        fill = sum(unit.shape) - 2
        load = math.ceil(self.rows / (unit.weight_load_rows_per_cycle or 1))
        for m, m_repeats in _tile_sizes(op.m, tile_rows):
            for n, n_repeats in _tile_sizes(op.n, tile_cols):
                native = _native_tile_actions(m, n, op.k, self.rows, self.columns, widths, self.psum,
                                              home_components, workspace, cache_input)
                panels = op.count * m_repeats * n_repeats
                column_folds = math.ceil(n / self.columns)
                reduction_folds = math.ceil(op.k / self.rows)
                panel_folds = column_folds * reduction_folds
                panel_count += panels
                loads += panels * panel_folds
                if unit.fold_pipelining == "none":
                    cycles = panel_folds * (m + load + fill)
                elif unit.fold_pipelining == "double_buffered":
                    cycles = panel_folds * max(m + fill, load)
                else:
                    # Drain each output fold before reclaiming its workspace.
                    cycles = column_folds * (reduction_folds * max(m, load) + fill)

                # The closest native read of each operand delivers it to the
                # array. The stationary register's own reads are internal MAC use.
                ingress = sum(
                    bits / 8 for (_, component, role, verb), bits in native.items()
                    if verb == "read" and (
                        (role == "A" and component == "Workspace" and cache_input)
                        or (role in ("A", "B") and component in home_components and
                            not (role == "A" and cache_input))
                    )
                )
                input_bytes += ingress * panels
                panel_traffic, boundary = {}, {}
                for (_, component, role, verb), count in native.items():
                    if count:
                        actions[(component, role, verb)] += float(count) * panels
                        if component in component_levels:
                            tier = component_levels[component]
                            ledgers = (panel_traffic, boundary) if component in home_components else (panel_traffic,)
                            for ledger in ledgers:
                                traffic = ledger.setdefault(tier, {}).setdefault(role, LevelTraffic())
                                if verb == "read":
                                    traffic.read_bytes += float(count) / 8
                                elif verb == "write":
                                    traffic.write_bytes += float(count) / 8
                resident_reads = {role: item.read_bytes for tensors in boundary.values()
                                  for role, item in tensors.items() if item.read_bytes}
                panel_demands.append(Panel(m, n, panels, cycles, ingress, panel_traffic, resident_reads,
                                           boundary_by_member={0: boundary}, entry_roles=("A", "B"),
                                           issued_macs=m * n * op.k, arithmetic_entry_roles=("A", "B"),
                                           array_input_roles=("A", "B")))

        panel_demands.sort(key=lambda panel: (panel.array_cycles, panel.ingress_bytes), reverse=True)
        cycles = wave_peak_sum(((p.array_cycles, p.repetitions) for p in panel_demands), unit.count)
        bank_input_bytes = wave_peak_sum(((p.ingress_bytes, p.repetitions) for p in panel_demands), unit.count)
        ideal = ideal_matrix_cycles(op, unit)
        cycles = max(cycles, ideal)
        accesses = {}
        for (component, role, verb), count in actions.items():
            if component not in component_levels:
                continue
            name = self.operands[role]
            traffic = accesses.setdefault(component_levels[component], {}).setdefault(name, LevelTraffic())
            if verb == "read":
                traffic.read_bytes += count / 8
            elif verb == "write":
                traffic.write_bytes += count / 8
        tile = {"m": tile_rows, "n": tile_cols, "k": min(self.rows, op.k)}
        grid = {"g": op.count, "m": math.ceil(op.m / tile_rows), "n": math.ceil(op.n / tile_cols)}
        native_actions = tuple(
            NativeAction(component_levels.get(component, component),
                         "resident" if component in home_components else component.lower(),
                         None if role == "None" else role, verb, count,
                         "bits" if component != "Mac" else "operations")
            for (component, role, verb), count in sorted(actions.items())
        )
        local_weights = any(a.tensor.name == self.operands["B"] and a.tensor.cls in {"weight", "embedding_table"}
                            for a in op.accesses)
        plan = TilePlan(
            tile=tile, grid=grid, operands=self.operands, native_actions=native_actions,
            lifetimes=live, panels=tuple(panel_demands), reserved_bytes=reserved,
            active_banks=min(unit.count, panel_count),
            waves=math.ceil(panel_count / unit.count), ingress_bytes=input_bytes,
            ingress_wave_bytes=bank_input_bytes, stationary_loads=loads,
            native_stationary_values=actions.get(("Register", "B", "write"), 0.0) / widths["B"],
            shared_input_roles=("A",) if op.count == 1 and tile_rows == op.m else (),
            bank_local_input_roles=("B",) if local_weights else (),
        )
        return MappingResult(cycles, ideal / cycles, cycles - ideal, accesses, plan=plan,
                             model=f"AccelForge {ACCELFORGE_VERSION} native weight-stationary tiles")


class AccelForgeMapper:
    name = "accelforge"

    def __init__(self, attention_split="auto", **options):
        if attention_split not in ATTENTION_SPLIT_CHOICES:
            raise EvaluationError(f"mapper option attention_split must be one of "
                                  f"{', '.join(ATTENTION_SPLIT_CHOICES)}, not {attention_split!r}")
        # ``disabled`` removes split-KV schedules from the attention search; ``auto``
        # prices them beside full-row and bank-local online attention.
        self.attention_split = attention_split
        self.fallback = make_mapper("analytic", **options)

    def map(self, op, unit, hw, home_levels):
        # The evaluator supplies capacity and prices native candidates.
        return replace(self.fallback.map(op, unit, hw, home_levels), mapper_name=self.fallback.name)

    def group_kind(self, ops, units):
        from noblewoods.mappers.attention import bind_attention
        from noblewoods.mappers.projections import bind_projection

        matrix = [unit for op, unit in zip(ops, units) if op.kind == "matmul"]
        if not matrix:
            return None, "the group has no matrix contraction"
        first = matrix[0]
        if (any(unit != first for unit in matrix) or first.kind != "systolic"
                or first.dataflow not in ("weight_stationary", "native")
                or not first.fold_pipelining or len(first.shape) != 2):
            return None, "joined contractions require one weight-stationary systolic unit"
        formats = {op.compute_fmt for op in ops if op.kind == "matmul"}
        if len(formats) != 1:
            return None, "joined contractions need a shared stationary-register format"
        fmt = next(iter(formats))
        rate = first.macs_per_pe_per_cycle.get(fmt)
        if not rate or not float(first.shape[1] * rate).is_integer():
            return None, "joined contractions need integral active columns"
        for op, unit in zip(ops, units):
            if op.kind == "vector" and unit.kind not in ("vector", "scalar"):
                return None, "joined element operations need a vector or scalar unit"

        if bind_attention(ops) is not None:
            norm, vector = next((op, unit) for op, unit in zip(ops, units) if op.softmax_reduction is not None)
            work_fmt = norm.softmax_reduction.working_fmt or norm.compute_fmt
            if all(class_value(vector.vector_rates, cls, work_fmt) for cls in norm.vector_ops):
                return "attention", None
            return None, "the complete key reduction requires rates on one vector unit"
        if bind_projection(ops) is not None:
            return "projection", None
        if any(op.softmax_reduction is not None for op in ops):
            return None, "the attention operands, key domain or reduction lack a supported joined representation"
        return None, "the fused members lack a supported typed projection or attention dependency"

    def supports_group(self, ops, units):
        kind, _ = self.group_kind(ops, units)
        return kind is not None

    def internal_group_values(self, ops, kind):
        if kind == "attention":
            return {a.tensor.name for op in ops if op.softmax_reduction is not None for a in op.accesses}
        from noblewoods.mappers.projections import bind_projection

        binding = bind_projection(ops)
        return {binding.names["Z"]} if binding.epilogue and not binding.bias else set()

    def plan_group(self, ops, units, hw, homes, local, budgets, kind=None):
        from noblewoods.mappers.attention import build_attention
        from noblewoods.mappers.projections import build_projection

        if kind is None:
            kind, reason = self.group_kind(ops, units)
            if kind is None:
                return None, reason
        try:
            if kind == "attention":
                matrix = next(unit for op, unit in zip(ops, units) if op.kind == "matmul")
                return build_attention(ops, matrix, hw, homes, local, budgets[local.name])
            return build_projection(ops, units, hw, homes, local, budgets)
        except _NativeMappingRejected as exc:
            return None, f"the native evaluator declined the joined schedule ({exc})"

    def group_candidates(self, ops, units, hw, homes, local, budgets, kind):
        from noblewoods.mappers.attention import attention_candidates
        from noblewoods.mappers.projections import projection_candidates

        try:
            if kind == "attention":
                matrix = next(unit for op, unit in zip(ops, units) if op.kind == "matmul")
                return attention_candidates(ops, matrix, hw, homes, local, budgets[local.name], budgets=budgets,
                                            split_kv=self.attention_split == "auto")
            return projection_candidates(ops, units, hw, homes, local, budgets)
        except _NativeMappingRejected as exc:
            return (), f"the native evaluator declined the joined schedule ({exc})"

    def plan_candidates(self, op, unit, hw, homes, budgets):
        if op.kind != "matmul":
            return (), None
        if unit.kind != "systolic" or unit.dataflow not in ("weight_stationary", "native"):
            return (), "requires a weight-stationary systolic unit"
        operands = _bound_operands(op)
        if operands is None:
            return (), "requires a dense GEMM with two input reads and one distinct result write"
        binding, names = operands
        if not unit.fold_pipelining or len(unit.shape) != 2:
            raise EvaluationError(f"{unit.name} needs a systolic shape and fold_pipelining")
        rows, physical_cols = unit.shape
        columns = physical_cols * unit.macs_per_pe_per_cycle[op.compute_fmt]
        if columns < 1 or not float(columns).is_integer():
            return (), "requires integral active array columns at the compute format"
        columns = int(columns)
        needs_acc = op.k > rows
        psum = 0
        if needs_acc:
            width = partial_sum_bits(unit, op.compute_fmt, binding.bits["Z"], None)
            if not float(width).is_integer():
                return (), "requires a whole-bit accumulator format"
            psum = max(int(width), int(binding.bits["Z"]))

        output_index = hw.memory.index(homes[names["Z"]])
        input_index = hw.memory.index(homes[names["A"]])
        places = [(None, False)] if not needs_acc else []
        for index, level in enumerate(hw.memory):
            if level.name not in budgets or not _local_sram(level):
                continue
            can_accumulate = index <= output_index and may_hold(level, "Z")
            can_reuse_input = op.n > columns and index < input_index and may_hold(level, "A")
            if needs_acc and can_accumulate:
                places.append((level, False))
            if can_reuse_input and (not needs_acc or can_accumulate):
                places.append((level, True))
        if not places:
            raise CapacityError(f"{op.name}: partial sums need a compute-local SRAM tier that holds accumulators")

        gemm = _Gemm(op, unit, hw, homes, binding, names, rows, columns, psum)
        candidates = []
        capacity_errors = []
        native_rejection = None
        n_folds = math.ceil(op.n / columns)
        fold_cols = min(op.n, columns)
        base_widths = {fold_cols, min(op.n, columns * math.ceil(n_folds / unit.count)), op.n}
        for level, cache_input in places:
            budget = budgets[level.name] if level is not None else None

            def live_bytes(m, n):
                return sum(buffer.bytes_per_bank for buffer in gemm.lifetimes(m, n, level, budget, cache_input))

            panel_widths = base_widths.copy()
            if budget is not None and not cache_input:
                minimum = live_bytes(1, 1)
                if minimum > budget.bytes_per_bank:
                    capacity_errors.append(f"{level.name} needs {minimum:g} B per bank for one partial sum; "
                                           f"only {budget.bytes_per_bank:g} B free")
                    continue
                # A smaller column fold can make more output rows fit, or make
                # the accumulator feasible when even one full row is too large.
                for target_rows in sorted({1, min(op.m, rows), op.m}):
                    max_cols = _largest_fitting_extent(
                        fold_cols, lambda n: live_bytes(target_rows, n) <= budget.bytes_per_bank,
                    )
                    if max_cols:
                        panel_widths.add(max_cols)

            for panel_cols in sorted(panel_widths):
                if cache_input and panel_cols <= columns:
                    continue
                max_rows = op.m if budget is None else _largest_fitting_extent(
                    op.m, lambda m: live_bytes(m, panel_cols) <= budget.bytes_per_bank,
                )
                if not max_rows:
                    continue
                for panel_rows in sorted({min(max_rows, rows), max_rows}):
                    try:
                        candidates.append(gemm.build(panel_rows, panel_cols, level, budget, cache_input))
                    except (CapacityError, _NativeMappingRejected) as exc:
                        if native_rejection is None:
                            native_rejection = (panel_rows, panel_cols, exc)
        if candidates:
            return candidates, None
        if native_rejection is not None:
            panel_rows, panel_cols, exc = native_rejection
            raise EvaluationError(f"{op.name}: bounded AccelForge panel search found no accepted native plan "
                                  f"({panel_rows}×{panel_cols} panel: {exc})") from exc
        raise CapacityError(f"{op.name}: no AccelForge tile fits alongside resident, staging and scratch storage "
                            f"({', '.join(capacity_errors)})")


register_mapper("accelforge", AccelForgeMapper, available=accelforge_available)

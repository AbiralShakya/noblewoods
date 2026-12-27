"""Native loop-tree plans for dense GEMMs on banked weight-stationary arrays."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import metadata
import json
import math

from vlsr.ir import Op
from vlsr.mappers import sum_home, sum_readback
from vlsr.weight_arrival import load_cycles
from vlsr.mappers.base import (
    ATTENTION_SPLIT_CHOICES, BufferLifetime, CapacityError, EvaluationError, LevelTraffic, MappingResult,
    NativeAction, Panel, TilePlan, class_value, ideal_matrix_cycles, level_capacity, link_path, make_mapper, register_mapper, wave_peak_sum,
)
from vlsr.mappers.timeloop import _Binding, bind_operands, may_hold, partial_sum_bits
from vlsr.spec import ComputeUnit, HardwareSpec, MemoryLevel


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


def _local_sram(hw, level):
    # Workspace must be co-located with the compute bank. Routed memory
    # remains available as a tensor home or through its declared staging path.
    gap = hw.meta.get("fabric", {}).get("memory", {}).get(level.name, {}).get("sram_gap")
    path = link_path(level)
    return (level.kind != "cache" and level.technology == "sram" and level.location == "on_die"
            and (not path or path == (gap,)) and not level.staged_through)


def _bound_operands(op, *, seed_output=False):
    """Recognize an explicit, dense contraction with distinct tensor operands."""
    if not all(type(n) is int and n > 0 for n in (op.m, op.n, op.k, op.count)):
        return None
    if op.flops != 2 * op.m * op.n * op.k * op.count:
        return None
    binding = bind_operands(op)
    if (any(len(values) != 1 for values in binding.roles.values()) or binding.passthrough
            or binding.moved_elsewhere):
        return None
    operands = {role: values[0][0] for role, values in binding.roles.items()}
    if len(set(operands.values())) != len(_PROJECTIONS):
        return None
    if binding.z_initial_reads and (not seed_output or
                                   binding.z_initial_reads != dict(binding.roles["Z"])):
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


# Unpriced tile action counts depend only on the tile geometry. Thermal repricing and clock
# trials request the same few hundred tiles in the same order, which a 128-entry LRU evicts
# before reuse; hold enough geometries to cover a whole design evaluation.
_NATIVE_TILE_CACHE = 4096


@lru_cache(maxsize=_NATIVE_TILE_CACHE)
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


def _cache_stream(op, hardware, operands, tile_rows, tile_cols, rows, cols, cached_input, seed_output=False):
    """Ordered native panels over row-major operand allocations."""
    if not any(level.kind == "cache" for level in hardware.memory):
        return ()
    from vlsr.cache_stream import Repeat, scan_bits as scan
    from vlsr.ir import FORMAT_BITS

    tensors = {access.tensor.name: access.tensor for access in op.accesses}
    a, b, z = (operands[role] for role in ("A", "B", "Z"))
    widths = tuple(FORMAT_BITS[tensors[name].fmt] for name in (a, b, z))
    if not all(width.is_integer() for width in widths):
        # Block-scaled formats need independent scale-plane layout and traffic.
        return ()
    a_width, b_width, z_width = map(int, widths)
    row_stride = op.k * a_width
    b_stride = op.n * b_width
    z_stride = op.n * z_width
    a_extent = op.m * row_stride
    b_extent = op.k * b_stride
    z_extent = op.m * z_stride
    if any(tensors[name].bytes * 8 < extent * op.count for name, extent in
           ((a, a_extent), (b, b_extent), (z, z_extent))):
        # The mapper cannot invent instance sharing from a smaller allocation.
        return ()

    def runs(size, tile):
        whole, tail = divmod(size, tile)
        return ([(0, tile, whole)] if whole else []) + ([(whole * tile, tail, 1)] if tail else [])

    # Issue order is instance, row panel, column panel, column fold,
    # reduction fold, then the row inside the current operand panel.
    panels = []
    for row_start, panel_rows, row_panels in runs(op.m, tile_rows):
        column_panels = []
        for col_start, panel_cols, col_panels in runs(op.n, tile_cols):
            column_folds = []
            for fold_start, fold_width, folds in runs(panel_cols, cols):
                reductions = []
                for k_start, k_width, k_folds in runs(op.k, rows):
                    b_row = scan(
                        b, (col_start + fold_start) * b_width + k_start * b_stride,
                        (b_extent, 0, tile_cols * b_width, cols * b_width, rows * b_stride, b_stride),
                        fold_width * b_width)
                    reduction = (Repeat(k_width, (b_row,)),)
                    if not cached_input:
                        a_row = scan(a, row_start * row_stride + k_start * a_width,
                                     (a_extent, tile_rows * row_stride, 0, 0, rows * a_width, row_stride),
                                     k_width * a_width)
                        reduction += (Repeat(panel_rows, (a_row,)),)
                    reductions.append(Repeat(k_folds, reduction))
                z_row = scan(z, row_start * z_stride + (col_start + fold_start) * z_width,
                             (z_extent, tile_rows * z_stride, tile_cols * z_width, cols * z_width, z_stride),
                             fold_width * z_width, write=True)
                seed = (Repeat(panel_rows, (replace(z_row, write=False),)),) if seed_output else ()
                column_folds.append(Repeat(folds, (*seed, *reductions, Repeat(panel_rows, (z_row,)))))
            input_panel = ()
            if cached_input:
                input_panel = (scan(a, row_start * row_stride, (a_extent, tile_rows * row_stride),
                                    panel_rows * row_stride),)
            column_panels.append(Repeat(col_panels, (*input_panel, *column_folds)))
        panels.append(Repeat(row_panels, tuple(column_panels)))
    return (Repeat(op.count, tuple(panels)),)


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

    def lifetimes(self, tile_rows, tile_cols, level, budget, cache_input, accumulator_folds=1):
        granule = budget.granule_bytes

        def reserve(bits):
            return math.ceil(bits / (8 * granule)) * granule

        live = []
        if cache_input:
            input_bits = tile_rows * self.op.k * int(self.binding.bits["A"])
            live.append(BufferLifetime(level.name, "A", reserve(input_bits), "output panel"))
        if self.op.k > self.rows or self.binding.z_initial_reads:
            accum_bits = tile_rows * min(tile_cols, accumulator_folds * self.columns) * self.psum
            live.append(BufferLifetime(level.name, "Z", reserve(accum_bits), "column fold through final reduction"
                                       + (" (double-buffered: the next column fold accumulates while this one drains)"
                                          if accumulator_folds > 1 else "")))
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
        # Pipelined folds keep issuing across column folds (Gemmini's execute controller issues consecutive
        # matmuls without draining) when the accumulator holds two column folds, so one drains while the next
        # accumulates; with one column fold of accumulator the fold must drain before its workspace is reused.
        overlapped = unit.fold_pipelining == "pipelined"
        if level is not None:
            workspace = budget.bytes_per_bank
            live = self.lifetimes(tile_rows, tile_cols, level, budget, cache_input)
            if overlapped and tile_cols > self.columns and any(buffer.operand == "Z" for buffer in live):
                double = self.lifetimes(tile_rows, tile_cols, level, budget, cache_input, accumulator_folds=2)
                if sum(buffer.bytes_per_bank for buffer in double) <= workspace:
                    live = double
                else:
                    overlapped = False
            live_bytes = sum(buffer.bytes_per_bank for buffer in live)
            if live_bytes > workspace:
                raise CapacityError(f"{level.name} needs {live_bytes:g} B per bank; only {workspace:g} B free")
            reserved[level.name] = live_bytes * budget.bank_slots
            component_levels["Workspace"] = level.name

        actions = defaultdict(float)
        seed_actions = defaultdict(float)
        seed_output = bool(self.binding.z_initial_reads)
        z_home = next(component for component, (_, roles) in home_components.items() if "Z" in roles)
        panel_demands = []
        edges_by_panel = {}
        panel_count, loads = 0, 0
        input_bytes = 0.0
        fill = unit.fill_drain_cycles(op.compute_fmt)
        load = load_cycles(unit, self.rows, op.compute_fmt)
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
                elif overlapped:
                    # Folds issue back to back; the pipeline fills and drains once per panel.
                    cycles = panel_folds * max(m, load) + fill
                else:
                    # Drain each output fold before reclaiming its single-fold workspace.
                    cycles = column_folds * (reduction_folds * max(m, load) + fill)

                edges = (1 if overlapped else column_folds) if unit.fold_pipelining == "pipelined" else panel_folds
                edges_by_panel[m, n] = edges * fill, edges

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
                if seed_output:
                    size = m * n * widths["Z"]
                    seed_actions[z_home, "read"] += size * panels
                    for ledger in (panel_traffic, boundary):
                        output = ledger.setdefault(component_levels[z_home], {}).setdefault("Z", LevelTraffic())
                        output.read_bytes += size / 8
                    accumulator = panel_traffic.setdefault(level.name, {}).setdefault("Z", LevelTraffic())
                    accumulator.read_bytes += size / 8
                    accumulator.write_bytes += size / 8
                    for verb in ("read", "write"):
                        seed_actions["Workspace", verb] += size * panels
                resident_reads = {role: item.read_bytes for tensors in boundary.values()
                                  for role, item in tensors.items() if item.read_bytes}
                panel_demands.append(Panel(m, n, panels, cycles, ingress, panel_traffic, resident_reads,
                                           boundary_by_member={0: boundary},
                                           entry_roles=("A", "B", "Z") if seed_output else ("A", "B"),
                                           issued_macs=m * n * op.k,
                                           arithmetic_entry_roles=("A", "B", "Z") if seed_output else ("A", "B"),
                                           array_input_roles=("A", "B")))

        panel_demands.sort(key=lambda panel: (panel.array_cycles, panel.ingress_bytes), reverse=True)
        cycles = wave_peak_sum(((p.array_cycles, p.repetitions) for p in panel_demands), unit.count)
        bank_input_bytes = wave_peak_sum(((p.ingress_bytes, p.repetitions) for p in panel_demands), unit.count)
        ideal = ideal_matrix_cycles(op, unit)
        cycles = max(cycles, ideal)
        reduction_folds = math.ceil(op.k / self.rows)
        way = sum_home.path(self.hw, level)
        way_bits = (sum(float(count) for (component, role, _), count in actions.items() if component == "Workspace" and role == "Z")
                    + sum(count for (component, _), count in seed_actions.items() if component == "Workspace")) if way else 0.0
        if way and way.bytes_per_clock:
            cycles = max(cycles, way_bits / 8 / min(unit.count, panel_count) / way.bytes_per_clock)
        if sum_readback.counted() and level is not None and reduction_folds > 1 and unit.fold_pipelining == "pipelined":
            stripe = math.ceil(tile_rows * self.columns * self.psum / (8 * budget.granule_bytes)) * budget.granule_bytes
            held = 2 if overlapped and any(b.operand == "Z" for b in live) and tile_cols > self.columns else 1
            blocks = sum(math.ceil(p.columns / self.columns) * p.repetitions for p in panel_demands) / unit.count
            taken, added = sum_readback.per_array(reduction_folds, blocks, max(tile_rows, load), self.rows, op.compute_fmt,
                                                  stripe, held, workspace - live_bytes, path=way.clocks if way else 0)
            cycles = max(cycles, taken.cycles + fill)
            if added:
                live = (*live, BufferLifetime(level.name, "Z.turns", added * stripe, "partial sums of blocks taking turns"))
                reserved[level.name] += added * stripe * budget.bank_slots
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
        for (component, verb), count in seed_actions.items():
            output = accesses.setdefault(component_levels[component], {}).setdefault(self.operands["Z"], LevelTraffic())
            if verb == "read":
                output.read_bytes += count / 8
            else:
                output.write_bytes += count / 8
        tile = {"m": tile_rows, "n": tile_cols, "k": min(self.rows, op.k)}
        grid = {"g": op.count, "m": math.ceil(op.m / tile_rows), "n": math.ceil(op.n / tile_cols)}
        native_actions = tuple(
            NativeAction(component_levels.get(component, component),
                         "resident" if component in home_components else component.lower(),
                         None if role == "None" else role, verb, count,
                         "bits" if component != "Mac" else "operations")
            for (component, role, verb), count in sorted(actions.items())
        ) + tuple(NativeAction(component_levels[component], "resident" if component == z_home else "workspace",
                               "Z", verb, count, "bits", "initial accumulators")
                  for (component, verb), count in seed_actions.items())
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
        edge = tuple(wave_peak_sum(((edges_by_panel[panel.rows, panel.columns][i], panel.repetitions)
                                   for panel in panel_demands), unit.count) for i in range(2))
        return MappingResult(cycles, ideal / cycles, cycles - ideal, accesses, plan=plan,
                             pipeline_edges=(*edge, unit.array_edge_basis), extra_energy_pj=way_bits * way.pj_per_bit if way else 0.0,
                             model=f"AccelForge {ACCELFORGE_VERSION} native weight-stationary tiles",
                             cache_stream=_cache_stream(
                                 op, self.hw, self.operands, tile_rows, tile_cols, self.rows, self.columns, cache_input, seed_output))


class AccelForgeMapper:
    name = "accelforge"

    def __init__(self, attention_split="auto", coverage="contractions", ffm_template_limit=None, **options):
        if attention_split not in ATTENTION_SPLIT_CHOICES:
            raise EvaluationError(f"mapper option attention_split must be one of "
                                  f"{', '.join(ATTENTION_SPLIT_CHOICES)}, not {attention_split!r}")
        # ``disabled`` removes split-KV schedules from the attention search; ``auto``
        # prices them beside full-row and bank-local online attention.
        self.attention_split = attention_split
        self.coverage = coverage
        self.ffm_template_limit = ffm_template_limit
        self.fallback = make_mapper("analytic", **options)

    def vector_candidates(self, op, routes, hw, homes, budgets, constraint=None, addressed=(), allocation_names=None):
        from vlsr.mappers.vector import vector_candidates

        return vector_candidates(op, routes, hw, homes, budgets, constraint, addressed, allocation_names)

    def map(self, op, unit, hw, home_levels):
        # The evaluator supplies capacity and prices native candidates.
        return replace(self.fallback.map(op, unit, hw, home_levels), mapper_name=self.fallback.name)

    def group_kind(self, ops, units):
        from vlsr.mappers.attention import bind_attention
        from vlsr.mappers.projections import bind_projection
        from vlsr.mappers.norm_projection import bind_norm_projection, colocated
        from vlsr.mappers.systolic import modes

        if self.coverage == "all" and bind_norm_projection(ops) is not None:
            if colocated(ops, units):
                return "norm_projection", None
            return None, "RMS-to-projection fusion needs one colocated vector bank and systolic array"

        matrix = [unit for op, unit in zip(ops, units) if op.kind == "matmul"]
        if not matrix:
            return None, "the group has no matrix contraction"
        first = matrix[0]
        if (any(unit != first for unit in matrix) or first.kind != "systolic"
                or modes(first) != ("weight_stationary",)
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
            if vector.vector_instructions:
                from vlsr.vector import expand

                expand(replace(norm, compute_fmt=work_fmt), vector)
                return "attention", None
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
        if kind == "norm_projection":
            from vlsr.mappers.norm_projection import bind_norm_projection

            return {bind_norm_projection(ops).name}
        from vlsr.mappers.projections import bind_projection

        binding = bind_projection(ops)
        return {binding.names["Z"]} if binding.epilogue and not binding.bias else set()

    def plan_group(self, ops, units, hw, homes, local, budgets, kind=None):
        from vlsr.mappers.attention import build_attention
        from vlsr.mappers.projections import build_projection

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
        from vlsr.mappers.attention import attention_candidates
        from vlsr.mappers.projections import projection_candidates
        from vlsr.mappers.norm_projection import candidates as norm_projection_candidates

        try:
            if kind == "norm_projection":
                return norm_projection_candidates(self, ops, units, hw, homes, local, budgets)
            if kind == "attention":
                matrix = next(unit for op, unit in zip(ops, units) if op.kind == "matmul")
                return sum_readback.tried(lambda: attention_candidates(
                    ops, matrix, hw, homes, local, budgets[local.name], budgets=budgets, split_kv=self.attention_split == "auto"))
            return sum_readback.tried(lambda: projection_candidates(ops, units, hw, homes, local, budgets))
        except _NativeMappingRejected as exc:
            return (), f"the native evaluator declined the joined schedule ({exc})"

    def plan_candidates(self, op, unit, hw, homes, budgets, constraint=None):
        if op.kind != "matmul":
            return (), None
        if unit.direct_rate:
            return (), "the matrix unit has no clocked per-array fold schedule"
        if (constraint is not None and constraint.native) or unit.dataflows or unit.dataflow in (
            "input_stationary", "output_stationary"
        ) or self.ffm_template_limit is not None:
            from vlsr.mappers.systolic import systolic_candidates

            return systolic_candidates(op, unit, hw, homes, budgets, constraint,
                                       ffm_template_limit=self.ffm_template_limit)
        if unit.kind != "systolic" or unit.dataflow not in ("weight_stationary", "native"):
            return (), "requires a weight-stationary systolic unit"
        operands = _bound_operands(op, seed_output=self.coverage == "all")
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
        needs_acc = op.k > rows or bool(binding.z_initial_reads)
        psum = 0
        if needs_acc:
            width = partial_sum_bits(unit, op.compute_fmt, binding.bits["Z"], None)
            if not float(width).is_integer():
                return (), "requires a whole-bit accumulator format"
            psum = max(int(width), int(binding.bits["Z"]))
            if binding.z_initial_reads and width != binding.bits["Z"]:
                return (), "initial accumulator format disagrees with the stored result"

        output_index = hw.memory.index(homes[names["Z"]])
        input_index = hw.memory.index(homes[names["A"]])
        places = [(None, False)] if not needs_acc else []
        homes_of_sums = sum_home.allowed(hw, [level for index, level in enumerate(hw.memory) if level.name in budgets and _local_sram(hw, level)
                                              and index <= output_index and may_hold(level, "Z")])
        for index, level in enumerate(hw.memory):
            if level.name not in budgets or not _local_sram(hw, level):
                continue
            can_accumulate = level in homes_of_sums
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

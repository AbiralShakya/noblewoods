"""Evaluate stationary modes and constrained panel schedules on declared arrays."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import math

from vlsr.mappers import sum_home
from vlsr.weight_arrival import load_cycles
from vlsr.mappers.accelforge import (
    ACCELFORGE_VERSION, _NativeMappingRejected, _UNPRICED_ACTION, _UNPRICED_COMPONENT,
    _bound_operands, _local_sram, _loop, _memory, _run_tree, _store, _tile_sizes,
)
from vlsr.mappers.base import (
    BufferLifetime, CapacityError, LevelTraffic, MappingResult, NativeAction, Panel, TilePlan,
    ideal_matrix_cycles, level_capacity, wave_peak_sum,
)
from vlsr.mappers.timeloop import may_hold, partial_sum_bits


# Spatial row, spatial column, streamed axis and resident PE operand.
_MODES = {
    "weight_stationary": ("k", "n", "m", "B"),
    "input_stationary": ("k", "m", "n", "A"),
    "output_stationary": ("m", "n", "k", "Z"),
}
_PROJECTIONS = {"A": "mk", "B": "kn", "Z": "mn"}
_EXHAUSTIVE_TILE_BUDGET = 64


def modes(unit):
    fixed = "weight_stationary" if unit.dataflow == "native" else unit.dataflow
    return unit.dataflows or (fixed,)


def accepts_bypass(mode, constraint):
    return (constraint is None or not constraint.register_bypass_operands
            or (mode in _MODES and set(constraint.register_bypass_operands) == set(_PROJECTIONS) - {_MODES[mode][-1]}))


def accumulator_workspace(hw, level):
    return _local_sram(hw, level) and may_hold(level, "Z")


def describe_plan(plan):
    row, column, stream, stationary = _MODES[plan.dataflow]
    return {
        "spatial": {"array_rows": row, "array_columns": column},
        "streamed_axis": stream,
        "stationary_operand": stationary,
        "register_bypass_operands": sorted(set(_PROJECTIONS) - {stationary}),
        "reduction_owner": ("one output panel on one array" if plan.grid["k"] == 1 or stationary == "Z" else
                            "one output panel on one array with SRAM partial sums"),
        "workspace_bytes": plan.reserved_bytes,
    }


@dataclass(frozen=True)
class Fold:
    shape: tuple
    widths: tuple
    mode: str
    rows: int
    columns: int
    stream_tile: int | None = None

    @property
    def spec(self):
        from accelforge.frontend import arch, mapping
        from accelforge.frontend.spec import Spec
        from accelforge.frontend.workload import Workload

        row, col, stream, stationary = _MODES[self.mode]
        widths = dict(self.widths)
        # This boundary counts movement into the array. The outer panel binds
        # it to resident homes or a checked accumulator allocation.
        nodes = [_memory("Operands", math.inf),
                 arch.Container(name="Array", spatial=[dict(name="Rows", fanout=self.rows),
                                                       dict(name="Columns", fanout=self.columns)]),
                 _memory("Register", widths[stationary]),
                 arch.Compute(name="Mac", actions=[dict(name="compute", **_UNPRICED_ACTION)],
                              **_UNPRICED_COMPONENT)]
        stream_loops = [_loop(stream, 1)]
        if self.stream_tile is not None:
            stream_loops.insert(0, _loop(stream, self.stream_tile))
        schedule = [_store("Operands", widths),
                    mapping.Spatial(component="Array", name="Rows", rank_variable=row, tile_shape=1),
                    mapping.Spatial(component="Array", name="Columns", rank_variable=col, tile_shape=1),
                    _store("Register", [stationary]), *stream_loops,
                    mapping.Compute(einsum="Gemm", component="Mac")]
        workload = Workload(bits_per_value=widths, einsums=[dict(name="Gemm", tensor_accesses=[
            dict(name=role, projection=list(projection), output=role == "Z")
            for role, projection in _PROJECTIONS.items()
        ])], iteration_space_shape={rank: f"0 <= {rank} < {size}" for rank, size in zip("mnk", self.shape)})
        spec = Spec(arch=arch.Arch(nodes=nodes), mapping=mapping.Mapping(nodes=schedule), workload=workload)
        spec.config.component_models = []
        spec.config.use_installed_component_models = False
        return spec


def _add(ledger, tier, role, verb, size):
    traffic = ledger.setdefault(tier, {}).setdefault(role, LevelTraffic())
    if verb == "read":
        traffic.read_bytes += size
    else:
        traffic.write_bytes += size


def _panel(op, unit, mode, m, n, k_tile, rows, cols, widths, psum, home_names, workspace):
    stationary = _MODES[mode][-1]
    traffic, boundary, actions = {}, {}, defaultdict(float)
    ingress = cycles = values = loads = 0
    fill = unit.fill_drain_cycles(op.compute_fmt) if unit.fold_drain_basis else sum(unit.shape) - 2
    load = (load_cycles(unit, rows, op.compute_fmt) if stationary != "Z" else
            math.ceil(rows / unit.output_drain_rows_per_cycle))
    # An OS panel keeps its register allocation across the inner K blocks.
    # WS and IS instead reprogram their reduction axis between spatial folds.
    os_split = stationary == "Z" and k_tile < op.k
    folds = ((op.k, 1),) if stationary == "Z" else _tile_sizes(op.k, k_tile)
    for k, repeats in folds:
        widths_fold = {**widths, "Z": psum if stationary == "Z" else widths["Z"]}
        native = _run_tree(Fold((m, n, k), tuple(widths_fold.items()), mode, rows, cols,
                                k_tile if os_split else None))
        issued = native.get(("Gemm", "Mac", "None", "compute"), 0)
        if issued != m * n * k:
            raise _NativeMappingRejected("fold does not cover the exact contraction domain")
        in_bits = 0
        for role in ("A", "B"):
            count = native.get(("Gemm", "Operands", role, "read"), 0)
            size = count * repeats / 8
            expected = math.prod(dict(m=m, n=n, k=k)[rank] for rank in _PROJECTIONS[role]) * widths[role]
            if count != expected:
                raise _NativeMappingRejected(f"fold reads {count:g} bits of {role}; requires {expected:g}")
            for ledger in (traffic, boundary):
                _add(ledger, home_names[role], role, "read", size)
            in_bits += count
        ingress += repeats * in_bits / 8
        actions["Mac", None, "compute", "operations"] += repeats * issued
        if os_split:
            if native.get(("Gemm", "Operands", "Z", "read"), 0) or (
                native.get(("Gemm", "Operands", "Z", "write"), 0) != m * n * psum
            ):
                raise _NativeMappingRejected("output-stationary k blocks do not keep one resident accumulator")
            for verb in ("read", "write"):
                actions["Register", "Z", verb, "bits"] += native.get(("Gemm", "Register", "Z", verb), 0)
        if stationary != "Z":
            written = native.get(("Gemm", "Register", stationary, "write"), 0)
            if written <= 0:
                raise _NativeMappingRejected(f"fold does not load stationary operand {stationary}")
            values += repeats * written / widths[stationary]
            loads += repeats
        size = dict(m=m, n=n, k=k)[_MODES[mode][2]]
        # A complete output-stationary fold drains its output before reuse.
        # The declared WS/IS staging modes can overlap a stationary load.
        if unit.fold_pipelining == "none" or stationary == "Z":
            cycles += repeats * (size + fill + load)
        elif unit.fold_pipelining == "double_buffered":
            cycles += repeats * max(size + fill, load)
        else:
            cycles += repeats * max(size, load)
    if stationary != "Z" and unit.fold_pipelining == "pipelined":
        cycles += fill
    fold_count = math.ceil(op.k / k_tile)
    if fold_count > 1 and stationary != "Z":
        size = (fold_count - 1) * m * n * psum / 8
        _add(traffic, workspace.name, "Z", "read", size)
        _add(traffic, workspace.name, "Z", "write", size)
        ingress += size
    final = m * n * widths["Z"] / 8
    for ledger in (traffic, boundary):
        _add(ledger, home_names["Z"], "Z", "write", final)
    panel = Panel(m, n, 1, cycles, ingress, traffic, boundary_by_member={0: boundary},
                  entry_roles=("A", "B"), issued_macs=m * n * op.k,
                  arithmetic_entry_roles=("A", "B"), array_input_roles=("A", "B"))
    return panel, values, loads, actions


def _panel_runs(op, sizes, order):
    outer, inner = order[:2]
    extents = {axis: _tile_sizes(getattr(op, axis), sizes[axis]) for axis in (outer, inner)}
    # Homogeneous rectangles stay compressed. Fringe panels are interleaved
    # in the requested loop order, including at the boundary of each instance.
    if len(extents[inner]) == len(extents[outer]) == 1:
        (o, repeat_o), = extents[outer]
        (i, repeat_i), = extents[inner]
        yield {outer: o, inner: i}, op.count * repeat_o * repeat_i
        return
    for _ in range(op.count):
        for o, repeat_o in extents[outer]:
            if len(extents[inner]) == 1:
                (i, repeat_i), = extents[inner]
                yield {outer: o, inner: i}, repeat_o * repeat_i
            else:
                for _ in range(repeat_o):
                    for i, repeat_i in extents[inner]:
                        yield {outer: o, inner: i}, repeat_i


def _plan(op, unit, mode, names, homes, widths, tile, order, geom, psum, workspace, budget, array):
    rows, cols = geom
    count = unit.count if array is None else 1
    reserves = {}
    live = ()
    if workspace is not None:
        grain = budget.granule_bytes
        size = math.ceil(tile["m"] * tile["n"] * psum / (8 * grain)) * grain
        if size > budget.bytes_per_bank:
            raise CapacityError(f"{workspace.name} needs {size:g} B per array, with {budget.bytes_per_bank:g} B free")
        reserves[workspace.name] = size * (budget.bank_slots if array is None else 1)
        live = (BufferLifetime(workspace.name, "Z", size, "panel reduction through final write"),)
    home_names = {role: homes[name].name for role, name in names.items()}
    cached = {}
    panels = []
    totals, actions = {}, defaultdict(float)
    values = loads = 0
    for sizes, repeats in _panel_runs(op, tile, order):
        m, n = sizes["m"], sizes["n"]
        key = m, n
        if key not in cached:
            cached[key] = _panel(op, unit, mode, m, n, tile["k"], rows, cols, widths, psum, home_names, workspace)
        panel, written, loaded, arithmetic = cached[key]
        panels.append(replace(panel, repetitions=repeats))
        values += written * repeats
        loads += loaded * repeats
        for action, amount in arithmetic.items():
            actions[action] += amount * repeats
        for tier, operands in panel.operand_traffic_by_level.items():
            for role, traffic in operands.items():
                for verb, size in (("read", traffic.read_bytes), ("write", traffic.write_bytes)):
                    if size:
                        _add(totals, tier, names[role], verb, size * repeats)
                        actions[tier, role, verb, "bits"] += size * repeats * 8
    if values:
        actions["Register", _MODES[mode][-1], "write", "operations"] = values
    cycles = wave_peak_sum(((panel.array_cycles, panel.repetitions) for panel in panels), count)
    if len(modes(unit)) > 1:
        cycles += unit.dataflow_setup_cycles
    ideal = ideal_matrix_cycles(op, unit)
    if cycles < ideal and not math.isclose(cycles, ideal):
        raise _NativeMappingRejected("issued folds exceed the physical MAC service ceiling")
    grid = {axis: math.ceil(getattr(op, axis) / tile[axis]) for axis in "mnk"}
    n_panels = op.count * grid["m"] * grid["n"]
    plan = TilePlan(tile, {"g": op.count, **grid}, names, tuple(
        NativeAction(component, "register" if component == "Register" else "compute" if component == "Mac" else "memory",
                     role, verb, amount, measure) for (component, role, verb, measure), amount in actions.items()
    ), live, reserves, min(count, n_panels), math.ceil(n_panels / count),
        sum(panel.ingress_bytes * panel.repetitions for panel in panels),
        wave_peak_sum(((panel.ingress_bytes, panel.repetitions) for panel in panels), count), loads, values,
        panels=tuple(panels), dataflow=mode, loop_order=order, array_slot=array)
    return MappingResult(cycles, min(1.0, ideal / cycles), max(0.0, cycles - ideal), totals, plan=plan,
                         issued_macs=actions["Mac", None, "compute", "operations"],
                         extra_energy_pj=unit.dataflow_setup_energy_pj if len(modes(unit)) > 1 else 0.0,
                         model=f"AccelForge {ACCELFORGE_VERSION} {mode} folds")


def panel_orders(constraint):
    return tuple(order for order in (("m", "n", "k"), ("n", "m", "k"))
                 if constraint is None or constraint.accepts_order(order))


@lru_cache
def _ffm_panels(shape, widths, geometry, mode, template_limit):
    """Ask the pinned FFM mapper for temporal panels on this declared dataflow."""
    from accelforge.frontend import arch, mapping
    from vlsr.mappers.accelforge import _native_mapping_workers

    spec = Fold(shape, widths, mode, *geometry).spec
    spec.arch.nodes[0].tensors = arch.Tensors(keep="All")
    for node in spec.arch.nodes:
        if node.name == "Register":
            node.tensors = arch.Tensors(keep=_MODES[mode][-1])
    spec.mapping = mapping.Mapping(nodes=[])
    spec.mapper.max_pmapping_templates_per_einsum = template_limit
    with _native_mapping_workers():
        generated = spec.map_workload_to_arch(einsum_names=["Gemm"], print_progress=False)
    panels = {}
    for index in range(len(generated)):
        nodes = generated.mapping(index).nodes
        axes = [node for node in nodes if isinstance(node, (mapping.Temporal, mapping.Spatial))]
        if any(node.rank_variable not in "mnk" or type(node.tile_shape) is not int for node in axes):
            continue
        tiles = {axis: 1 for axis in "mnk"}
        order = {}
        for node in axes:
            rank = node.rank_variable
            tiles[rank] = max(tiles[rank], node.tile_shape)
            order.setdefault(rank, len(order))
        # A temporal K cut is materialized under the real accumulator law.
        output_order = tuple(sorted("mn", key=lambda axis: order.get(axis, len(order))))
        panels[tuple(tiles.items()), (*output_order, "k")] = None
    return tuple(panels)


def systolic_candidates(op, unit, hw, homes, budgets, constraint, *, ffm_template_limit=None):
    if unit.kind != "systolic" or len(unit.shape) != 2 or not unit.fold_pipelining:
        return (), "the compute unit needs a declared systolic shape and fold pipeline"
    operands = _bound_operands(op)
    if operands is None:
        return (), "the contraction lacks distinct rectangular operands and a complete dense reduction"
    binding, names = operands
    rows, physical_cols = unit.shape
    cols = physical_cols * unit.macs_per_pe_per_cycle.get(op.compute_fmt, 0)
    if not float(cols).is_integer() or cols < 1:
        return (), "the array format needs integral active columns"
    geom = rows, int(cols)
    widths = {role: int(bits) for role, bits in binding.bits.items()}
    allowed = modes(unit)
    if len(allowed) > 1 and unit.dataflow_setup_cycles is None:
        return (), f"compute.{unit.name}.dataflow_setup_cycles is required for a reconfigurable array"
    if len(allowed) > 1 and unit.dataflow_setup_energy_pj is None:
        return (), f"compute.{unit.name}.dataflow_setup_energy_pj is required for a reconfigurable array"
    target = constraint.dataflow if constraint else None
    if target and target not in allowed:
        return (), f"the array does not declare dataflow {target!r}"
    if (constraint and constraint.array is not None
            and (constraint.array >= unit.count or hw.meta.get("fabric", {}).get("wafer_stitch"))):
        return (), "the array slot is uninstalled or the active route does not expose its physical identity"
    array = constraint.array if constraint else None
    if array is not None and hw.meta.get("floorplan_branches"):
        matrices = [candidate for candidate in hw.compute if candidate.kind == "systolic"]
        floorplan = hw.meta.get("fabric", {}).get("floorplan", {})
        if matrices != [unit] or floorplan.get("bank_count") != unit.count:
            return (), "the selected systolic unit lacks a unique floorplan array inventory"
    pins = dict(constraint.tile) if constraint else {}
    orders = panel_orders(constraint)
    if not orders:
        return (), "the array panel requires k inside the independent output loops"
    candidates = []
    reasons = []
    for mode in (target,) if target else allowed:
        row, col, stream, stationary = _MODES[mode]
        if not accepts_bypass(mode, constraint):
            reasons.append(f"{mode} cannot honor register_bypass_operands")
            continue
        if stationary == "Z" and unit.output_drain_rows_per_cycle is None:
            reasons.append(f"compute.{unit.name}.output_drain_rows_per_cycle is required for output-stationary folds")
            continue
        limits = {axis: min(getattr(op, axis), extent) for axis, extent in zip((row, col), geom)}
        limits[stream] = getattr(op, stream)
        if any(size > limits[axis] for axis, size in pins.items()):
            reasons.append(f"{mode} tile exceeds the iteration domain or physical fanout {limits}")
            continue
        reductions = pins.get("k", limits["k"]) < op.k
        exhaustive = math.prod(1 if axis in pins else limits[axis] for axis in "mnk") <= _EXHAUSTIVE_TILE_BUDGET
        if reductions or exhaustive or stationary == "Z":
            psum = partial_sum_bits(unit, op.compute_fmt, widths["Z"], None)
            if not float(psum).is_integer():
                reasons.append(f"{mode} requires whole-bit accumulator format")
                continue
            psum = int(psum)
        else:
            psum = widths["Z"]
        max_output = hw.memory.index(homes[names["Z"]])
        workspaces = [level for index, level in enumerate(hw.memory) if index <= max_output
                      and level.name in budgets and accumulator_workspace(hw, level)]
        workspaces = sum_home.allowed(hw, workspaces)
        pinned_workspace = constraint.workspace if constraint else None
        if pinned_workspace is not None:
            workspaces = [level for level in workspaces if level.name == pinned_workspace]
        choices = {axis: (pins[axis],) if axis in pins else range(1, limits[axis] + 1) if exhaustive
                   else tuple(sorted({1, limits[axis]})) for axis in "mn"}
        k_tiles = ((pins.get("k", op.k),) if stationary == "Z" else (pins["k"],) if "k" in pins else
                   range(1, limits["k"] + 1) if exhaustive else (limits["k"],))
        generated = ()
        if ffm_template_limit is not None:
            shape = tuple(getattr(op, axis) for axis in "mnk")
            generated = _ffm_panels(shape, tuple(widths.items()), geom, mode, ffm_template_limit)
        # Keep the native sweeps and add independently proposed shapes and orders.
        offered = {((("m", m), ("n", n), ("k", k)), order): "native panel enumeration"
                   for m in choices["m"] for n in choices["n"] for k in k_tiles for order in orders}
        upstream = {}
        for shape, order in generated:
            tile = dict(shape)
            if (order in orders and all(tile[axis] <= limits[axis] for axis in "mnk")
                and all(tile[axis] == value for axis, value in pins.items())):
                upstream[shape, order] = "AccelForge FFM"
        for (shape, loop_order), source in (upstream | {key: source for key, source in offered.items() if key not in upstream}).items():
            tile = dict(shape)
            k = tile["k"]
            candidates_here = workspaces if k < op.k and stationary != "Z" else (None,)
            if pinned_workspace is not None and candidates_here == (None,):
                reasons.append(f"{mode} does not require the pinned SRAM workspace for this reduction tile")
                continue
            if not candidates_here:
                reasons.append(f"{mode} needs a compute-local accumulator workspace for k folds")
                continue
            for workspace in candidates_here:
                try:
                    result = _plan(op, unit, mode, names, homes, widths, tile, loop_order, geom, psum,
                                   workspace, budgets[workspace.name] if workspace else None, array)
                except (CapacityError, _NativeMappingRejected) as exc:
                    reasons.append(str(exc))
                    continue
                if source == "AccelForge FFM":
                    result.notes.append("AccelForge FFM proposed this loop plan; the installed mapper repriced its actions.")
                candidates.append(result)
    return candidates, "; ".join(dict.fromkeys(reasons)) or None

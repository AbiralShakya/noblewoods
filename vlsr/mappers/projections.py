"""Joined matrix projections, tile conversions and row epilogues."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import math

from vlsr.ir import FORMAT_BITS
from vlsr.mappers import sum_readback
from vlsr.weight_arrival import load_cycles
from vlsr.mappers.accelforge import (
    _NativeMappingRejected, _Tree, _UNPRICED_ACTION, _UNPRICED_COMPONENT, _local_sram, _loop, _memory, _run_tree,
    _store, _tile_sizes,
)
from vlsr.mappers.base import (
    BufferLifetime, CapacityError, EvaluationError, GroupMapping, LevelTraffic, MappingResult,
    NativeAction, Panel, TilePlan, level_capacity, link_path, wave_peak_sum,
)
from vlsr.mappers.timeloop import may_hold, partial_sum_bits


@dataclass(frozen=True)
class Projection:
    matrix: int
    conversions: tuple
    epilogue: str | None
    names: dict
    widths: dict
    bias: bool


def bind_projection(ops):
    """Accept only declared conversion edges and an explicitly typed epilogue."""
    matrices = [i for i, op in enumerate(ops) if op.kind == "matmul"]
    if len(ops) < 2 or len(matrices) != 1:
        return None
    i, = matrices
    mat = ops[i]
    if (len(ops) > i + 2 or any(op.phase != mat.phase for op in ops)
            or any(type(v) is not int or v < 1 for v in (mat.m, mat.n, mat.k, mat.count))
            or mat.flops != 2 * mat.m * mat.n * mat.k * mat.count):
        return None
    # One independent, typed weight matrix per contraction. A gather's operand
    # has separate placement and cannot be rebound as a resident weight.
    if any(a.operand_bytes is not None for a in mat.accesses):
        return None
    reads = [a for a in mat.accesses if a.read_bytes and not a.write_bytes]
    writes = [a for a in mat.accesses if a.write_bytes and not a.read_bytes]
    weights = [a for a in reads if a.tensor.cls in ("weight", "master_weight", "embedding_table")]
    if (len(reads) != 2 or len(writes) != 1 or len(weights) != 1
            or len(mat.accesses) != len(reads) + len(writes)):
        return None
    b, = weights
    a, = [v for v in reads if v != b]
    z, = writes
    bound = dict(A=a, B=b, Z=z)
    widths = {r: FORMAT_BITS[x.tensor.fmt] for r, x in bound.items()}
    if any(not w.is_integer() for w in widths.values()):
        return None
    elems = dict(A=mat.m * mat.k, B=mat.k * mat.n, Z=mat.m * mat.n)
    sizes = {r: elems[r] * mat.count * widths[r] / 8 for r in bound}
    ep = ops[-1] if i + 1 < len(ops) else None
    mode = ep.projection_epilogue if ep else None
    if ep and (ep.kind != "vector" or mode is None or ep.count != mat.count or ep.m != mat.m):
        return None
    bias = bool(ep and mode == "pointwise" and not ep.accesses)
    extra = mat.n * mat.count * widths["B"] / 8 if bias else 0
    if (a.read_bytes != sizes["A"] or b.read_bytes != sizes["B"] + extra or z.write_bytes != sizes["Z"]
            or any(v.tensor.bytes < v.read_bytes + v.write_bytes for v in bound.values())):
        return None
    names = {r: x.tensor.name for r, x in bound.items()}
    if len(set(names.values())) != len(names):
        return None
    conversions = []
    for conv in ops[:i]:
        role = conv.projection_operand
        if (conv.kind != "vector" or conv.accesses or role not in ("A", "B")
                or role in conversions or conv.compute_fmt != mat.compute_fmt):
            return None
        values = (sizes[role] + (extra if role == "B" else 0)) * 8 / widths[role]
        expected = {"convert": values} if role == "B" else {"mul": values, "convert": values}
        # A packed bias tail can end partway through the last reduction row.
        # Its logical conversion cardinality is carried by the class count.
        if conv.vector_ops != expected:
            return None
        if role == "B" and bias:
            if (conv.n, conv.m, conv.count) != (mat.k, round(values / mat.k), 1):
                return None
        elif conv.m * conv.n * conv.count != values:
            return None
        conversions.append(role)
    # A matmul marked "B" widens its stored integer weights in its own load path (options.weight_unpack).
    if any(bound[r].tensor.fmt != mat.compute_fmt for r in ("A", "B")
           if r not in conversions and not (r == "B" == mat.projection_operand)):
        return None
    if ep:
        length = mat.n // 2 if mode == "gated_pair" else mat.n
        if ep.n != length or (mode == "gated_pair" and mat.n != 2 * length):
            return None
        points = mat.m * length * mat.count
        if bias:
            if ep.vector_ops != {"add": points}:
                return None
        else:
            inputs = [v for v in ep.accesses if v.read_bytes == z.write_bytes and v.tensor == z.tensor
                      and not v.write_bytes and v.operand_bytes is None]
            if len(inputs) != 1 or not z.tensor.transient:
                return None
            if mode == "row_sample":
                if len(ep.accesses) != 1 or ep.vector_ops != {
                    "compare": 2 * points, "reduce": points, "add": points, "exp": points, "div": points,
                }:
                    return None
            elif mode in ("pointwise", "gated_pair"):
                if len(ep.accesses) != 2 or not ep.vector_ops or "reduce" in ep.vector_ops:
                    return None
                y, = [v for v in ep.accesses if v != inputs[0]]
                if (y.read_bytes or y.operand_bytes is not None or y.tensor.name in names.values()
                        or y.write_bytes != points * FORMAT_BITS[y.tensor.fmt] / 8 or y.tensor.bytes < y.write_bytes):
                    return None
                names["Y"] = y.tensor.name
                widths["Y"] = FORMAT_BITS[y.tensor.fmt]
            else:
                return None
    widths["C"] = FORMAT_BITS[mat.compute_fmt]
    if ep:
        widths["E"] = FORMAT_BITS[ep.compute_fmt]
    if any(not w.is_integer() for w in widths.values()):
        return None
    return Projection(i, tuple(conversions), mode, names, {r: int(w) for r, w in widths.items()}, bias)


def _layout(binding, m, n, k, rows, cols, psum):
    """Logical tensor views, including disjoint halves of a packed gate/up."""
    widths, backing, scratch = {}, {}, {}
    def tensor(name, width, role=None, elements=None):
        widths[name] = binding.widths[width] if isinstance(width, str) else width
        if role is not None:
            backing[name] = role
        if elements is not None:
            scratch[name] = elements * widths[name]
    tensor("A", "A", "A")
    halves = ("Gate", "Up") if binding.epilogue == "gated_pair" else ("",)
    for suffix in halves:
        tensor("B" + suffix, "B", "B")
        if "A" in binding.conversions:
            tensor("CA" + suffix, "C", elements=m * k)
        if "B" in binding.conversions:
            tensor("CB" + suffix, "C", elements=min(n, cols) * min(k, rows))
        if binding.epilogue == "shard_max":
            tensor("Z", "Z", "Z", elements=m * n)
            tensor("ShardMax", "E", "ShardMax", elements=m)
        elif binding.epilogue:
            tensor("Z" + suffix, "Z", elements=m * n)
        else:
            tensor("Z", "Z", "Z")
    if binding.bias:
        tensor("Bias", "B", "B")
        if "B" in binding.conversions:
            tensor("CBias", "C", elements=n)
        tensor("Y", "Z", "Z")
    elif binding.epilogue in ("gated_pair", "pointwise"):
        tensor("Y", "Y", "Y")
    elif binding.epilogue == "row_sample":
        for name in ("Maximum", "Sum", "Decision"):
            tensor(name, "E", elements=m)
        tensor("Exp", "E", elements=m * n)
    elif binding.epilogue == "row_sample_recompute":
        for name in ("Maximum", "Sum", "Decision"):
            tensor(name, "E", elements=m)
    if k > rows:
        scratch["Accumulator"] = m * min(n, cols) * psum
    return widths, backing, scratch, halves


@lru_cache
def _joined_tile(m, n, k, rows, cols, psum, conversions, epilogue, bias, width_items,
                 home_items, workspace):
    from accelforge.frontend import arch, mapping
    from accelforge.frontend.spec import Spec
    from accelforge.frontend.workload import Workload
    from joblib import hash as content_hash

    binding = Projection(len(conversions), conversions, epilogue, {}, dict(width_items), bias)
    widths, backing, scratch, halves = _layout(binding, m, n, k, rows, cols, psum)
    homes = dict(home_items)
    einsums, components, loops, stages = [], [], [], {}
    for component, capacity in sorted(set(homes.values())):
        roles = [role for role, home_role in backing.items() if homes[home_role][0] == component]
        if not roles:
            continue
        components.append(_memory(component, capacity * 8))
        loops.append(_store(component, roles))
    components.append(_memory("Scratch", 8 * workspace))
    # The activation conversion has no n rank, so it runs once ahead of the
    # column loop and its converted copy stays in scratch for every column tile.
    long_lived = [r for r in scratch if r in widths and (not r.startswith("C") or r.startswith("CA"))]
    if long_lived:
        loops.append(_store("Scratch", long_lived))
    components.append(_memory("Accumulator", 8 * workspace, {"Z" + s: psum for s in halves}))
    components.append(arch.Container(name="Array", spatial=[
        dict(name="Rows", fanout=rows), dict(name="Cols", fanout=cols)]))
    components.append(_memory("Register", max(widths.values())))
    for name in ("Mac", "Vector"):
        components.append(arch.Compute(name=name, actions=[dict(name="compute", **_UNPRICED_ACTION)],
                                       **_UNPRICED_COMPONENT))

    def stage(name, owner, reads, writes, nests=None):
        tensors = [dict(name=t, projection=list(p), output=o)
                   for o, access in ((False, reads), (True, writes)) for t, p in access]
        einsums.append(dict(name=name, tensor_accesses=tensors))
        stages[name] = owner
        if nests is None:
            ranks = dict.fromkeys(r for _, p in (*reads, *writes) for r in p)
            nests = [_loop(r, 1) for r in ranks]
        component = "Mac" if owner == binding.matrix else "Vector"
        return [*nests, mapping.Compute(einsum=name, component=component)]

    def sequential(branches):
        if len(branches) == 1:
            return branches[0]
        return [mapping.Sequential(nodes=[mapping.Nested(nodes=b) for b in branches])]

    branches = []
    for suffix in halves:
        weight, result = "B" + suffix, "Z" + suffix
        operands = {"A": "A", "B": weight}
        prefix = [_loop("n", min(cols, n))]
        if k > rows:
            prefix.append(_store("Accumulator", [result]))
        prefix.append(_loop("k", min(rows, k)))
        inner = []
        for idx, role in enumerate(conversions):
            dest = "CA" + suffix if role == "A" else "C" + operands[role]
            converted = stage("Convert" + role + suffix, idx, [(operands[role], "mk" if role == "A" else "kn")],
                              [(dest, "mk" if role == "A" else "kn")])
            if role == "A":
                branches.append(converted)
            else:
                inner.append(converted)
            operands[role] = dest
        if "B" in conversions:
            prefix.append(_store("Scratch", [operands["B"]]))
        spatial = [mapping.Spatial(component="Array", name="Rows", rank_variable="k", tile_shape=1),
                   mapping.Spatial(component="Array", name="Cols", rank_variable="n", tile_shape=1),
                   _store("Register", [operands["B"]]), _loop("m", 1)]
        inner.append(stage("Gemm" + suffix, binding.matrix, [(operands["A"], "mk"), (operands["B"], "kn")],
                           [(result, "mn")], spatial))
        branches.append(prefix + sequential(inner))
    owner = binding.matrix + 1
    if bias:
        weight = "Bias"
        if "B" in conversions:
            loops.append(_store("Scratch", ["CBias"]))
            branches.append(stage("ConvertBias", conversions.index("B"), [("Bias", "n")], [("CBias", "n")]))
            weight = "CBias"
        branches.append(stage("AddBias", owner, [("Z", "mn"), (weight, "n")], [("Y", "mn")]))
    elif epilogue in ("pointwise", "gated_pair"):
        branches.append(stage("Activate", owner, [("Z" + s, "mn") for s in halves], [("Y", "mn")]))
    elif epilogue == "shard_max":
        branches.append(stage("LocalMax", owner, [("Z", "mn")], [("ShardMax", "m")]))
    elif epilogue == "row_sample":
        # Live row maximum and sum establish both full-vocabulary dependencies.
        # Division and the final comparison share a lane. Decision is the
        # lane-local running result and has no externally written tensor.
        branches.append(stage("RowMax", owner, [("Z", "mn")], [("Maximum", "m")]))
        branches.append(stage("Exponent", owner, [("Z", "mn"), ("Maximum", "m")], [("Exp", "mn")]))
        branches.append(stage("RowSum", owner, [("Exp", "mn")], [("Sum", "m")]))
        branches.append(stage("Select", owner, [("Exp", "mn"), ("Sum", "m")], [("Decision", "m")]))
    elif epilogue == "row_sample_recompute":
        branches.append(stage("RowMax", owner, [("Z", "mn")], [("Maximum", "m")]))
        branches.append(stage("ExpSum", owner, [("Z", "mn"), ("Maximum", "m")], [("Sum", "m")]))
        branches.append(stage("Select", owner, [("Z", "mn"), ("Maximum", "m"), ("Sum", "m")],
                              [("Decision", "m")]))
    spec = Spec(arch=arch.Arch(nodes=components), mapping=mapping.Mapping(nodes=loops + sequential(branches)),
                workload=Workload(bits_per_value=widths, einsums=einsums, iteration_space_shape={
                    r: f"0 <= {r} < {s}" for r, s in dict(m=m, n=n, k=k).items()}))
    spec.config.component_models = []
    spec.config.use_installed_component_models = False
    return _run_tree(_Tree(content_hash(spec), spec)), stages


def build_projection(ops, units, hw, homes, local, budgets):
    return _build_projection(ops, units, hw, homes, local, budgets)


def _active_columns(unit, fmt):
    if len(unit.shape) != 2:
        return None
    width = unit.shape[1] * unit.macs_per_pe_per_cycle.get(fmt, 0)
    return int(width) if width >= 1 and float(width).is_integer() else None


def _reticle_weight_capacity(hw, homes, budgets, binding, mat, regions):
    home = homes[binding.names["B"]]
    budget = budgets[home.name]
    free = budget.bytes_per_bank * budget.bank_slots // regions
    # Replace the backing slice's share of the striped residency ledger
    # with the actual producer placement. Preserve all other residents.
    striped = (mat.k * mat.n * binding.widths["B"] / 8) // regions
    return home, min(level_capacity(hw, home) / regions, free + striped)


def _build_projection(ops, units, hw, homes, local, budgets, shard_width=None, exchange=None):
    binding = bind_projection(ops)
    if binding is None:
        return None, "projection requires typed conversion edges, dense matrix views and a supported epilogue"
    mat = ops[binding.matrix]
    unit = units[binding.matrix]
    if (unit.kind != "systolic" or unit.dataflow not in ("weight_stationary", "native")
            or not unit.fold_pipelining or len(unit.shape) != 2):
        return None, "projection requires a weight-stationary array with a declared fold pipeline"
    rows, _ = unit.shape
    cols = _active_columns(unit, mat.compute_fmt)
    if cols is None:
        return None, "projection needs an integral active array width at its compute precision"
    required = set(binding.conversions)
    if mat.k > rows or binding.epilogue:
        required.add("Z")
    if binding.epilogue:
        required.add("A")
    if not _local_sram(hw, local) or not all(may_hold(local, r) for r in required):
        return None, f"projection needs local SRAM supporting operand roles {sorted(required)}"
    budget = budgets[local.name]
    if shard_width is not None:
        binding = replace(binding, epilogue="shard_max")
    sample = binding.epilogue == "row_sample"
    if sample:
        # A sampling panel contains complete vocabulary rows. It cannot
        # occupy more array slots than the number of independent rows.
        regions = hw.meta.get("residency", {}).get("bank_regions", {}).get(local.name)
        if local.scope == "per_unit":
            regions = unit.count
        if regions is None:
            regions = 1
        installed_slots = math.ceil(unit.count / regions)
        active_slots = math.ceil(min(unit.count, mat.m * mat.count) / regions)
        if active_slots < installed_slots:
            budget = replace(budget, bytes_per_bank=(budget.bytes_per_bank * installed_slots) // active_slots,
                             bank_slots=regions * active_slots)
    psum = max(binding.widths["Z"], partial_sum_bits(unit, mat.compute_fmt, binding.widths["Z"], None))
    if not float(psum).is_integer():
        return None, "projection needs a whole-bit partial sum format"
    psum = int(psum)
    width = mat.n // 2 if binding.epilogue == "gated_pair" else mat.n
    def buffers(m, n):
        _, _, scratch, _ = _layout(binding, m, n, mat.k, rows, cols, psum)
        granule = budget.granule_bytes
        return tuple(BufferLifetime(local.name, role, math.ceil(bits / (8 * granule)) * granule,
                                    "joined projection panel") for role, bits in scratch.items())
    def fits(m, n):
        return sum(x.bytes_per_bank for x in buffers(m, n)) <= budget.bytes_per_bank
    def largest(limit, predicate):
        low, high = 0, limit
        while low < high:
            mid = (low + high + 1) // 2
            if predicate(mid):
                low = mid
            else:
                high = mid - 1
        return low

    if sample and not fits(1, width):
        # Keep the logits for both reductions, recomputing shifted exponentials
        # during normalization when a second full-row buffer would not fit.
        binding = replace(binding, epilogue="row_sample_recompute")
    tile_n = shard_width or (width if sample else largest(min(width, cols), lambda n: fits(1, n)))
    tile_m = largest(mat.m, lambda m: fits(m, tile_n)) if tile_n else 0
    stitch = hw.meta.get("fabric", {}).get("wafer_stitch")
    if sample and stitch and tile_m == mat.m and mat.count == 1:
        weights = mat.k * mat.n * binding.widths["B"] / 8
        home, region_capacity = _reticle_weight_capacity(hw, homes, budgets, binding, mat, stitch["regions"])
        if weights > region_capacity:
            raise CapacityError(f"{mat.name}: complete-row weights need {weights:g} B in one reticle; "
                                f"{region_capacity:g} B is available in {home.name} after other residents")
    if not tile_m:
        need = sum(x.bytes_per_bank for x in buffers(1, width if sample else 1))
        reason = (f"{mat.name}: joined projection needs {need:g} B per bank; "
                  f"{budget.bytes_per_bank:g} B free in {local.name}")
        if sample:
            return None, reason
        raise CapacityError(reason)
    live = buffers(tile_m, tile_n)
    tier_by_component = {f"Home{i}": lv.name for i, lv in enumerate(hw.memory)}
    backing_info = {r: (f"Home{hw.memory.index(homes[t])}", level_capacity(hw, homes[t]))
                    for r, t in binding.names.items()}
    if exchange is not None:
        shared_home = (f"Home{hw.memory.index(exchange)}", level_capacity(hw, exchange))
        backing_info.update(Z=shared_home, ShardMax=shared_home)
    role_names = {}
    unique_roles = {}
    traffic = [{} for _ in ops]
    native = defaultdict(float)
    panels, lane_work = [], []
    edge_demands = []
    loads = values = macs = 0.0
    used_names = set(homes)
    generated = []
    for m, rm in _tile_sizes(mat.m, tile_m):
        for n, rn in _tile_sizes(width, tile_n):
            reps = rm * rn * mat.count
            widths, backing, _, halves = _layout(binding, m, n, mat.k, rows, cols, psum)
            counts, owners = _joined_tile(m, n, mat.k, rows, cols, psum, binding.conversions,
                                         binding.epilogue, binding.bias, tuple(binding.widths.items()),
                                         tuple(backing_info.items()), budget.bytes_per_bank)
            part, ingress = {}, 0.0
            boundary = {}
            entry_roles = []
            entry_stage = next(iter(owners))
            resident_reads = defaultdict(float)
            work = [0.0] * len(ops)
            panel_macs = float()
            for (stage, component, role, verb), amount in counts.items():
                if not amount:
                    continue
                owner = owners[stage]
                count = float(amount)
                tier = tier_by_component.get(component)
                storage = "resident" if tier else component.lower()
                if component in ("Scratch", "Accumulator"):
                    tier, storage = local.name, "workspace"
                name = binding.names.get(backing.get(role))
                if role.startswith("Z") and binding.epilogue and not binding.bias:
                    name = binding.names["Z"]
                if role != "None" and role not in role_names:
                    if name is None:
                        name = f"{mat.name}.{role}"
                        while name in used_names:
                            name += "."
                        used_names.add(name)
                        generated.append((role, binding.matrix))
                    role_names[role] = name
                    unique_roles.setdefault(name, role)
                native[owner, tier or component, storage, role, verb] += count * reps
                if storage == "resident" and verb == "read":
                    resident_reads[role] += count / 8
                    if stage == entry_stage:
                        entry_roles.append(role)
                if component == "Register" and verb == "write":
                    values += reps * count / widths[role]
                if component == "Mac" and verb == "compute":
                    panel_macs += count
                    macs += count * reps
                if component == "Vector" and verb == "compute" and (
                        owner < binding.matrix or stage in ("Activate", "AddBias", "Select", "LocalMax")):
                    work[owner] += count
                if tier is None:
                    continue
                if owner == binding.matrix and verb == "read" and role.startswith(("A", "B", "CA", "CB")):
                    ingress += count / 8
                tensor = role_names[role]
                ledgers = [(traffic[owner], tensor, reps), (part, unique_roles[tensor], 1)]
                if storage == "resident":
                    ledgers.append((boundary.setdefault(owner, {}), role, 1))
                for ledger, key, factor in ledgers:
                    slot = ledger.setdefault(tier, {}).setdefault(key, LevelTraffic())
                    if verb == "read":
                        slot.read_bytes += count * factor / 8
                    elif verb == "write":
                        slot.write_bytes += count * factor / 8
            cf, kf = math.ceil(n / cols) * len(halves), math.ceil(mat.k / rows)
            folds = cf * kf
            fill = unit.fill_drain_cycles(mat.compute_fmt)
            load = load_cycles(unit, rows, mat.compute_fmt)
            if unit.fold_pipelining == "none":
                cycles = folds * (m + load + fill)
            elif unit.fold_pipelining == "double_buffered":
                cycles = folds * max(m + fill, load)
            else:
                cycles = cf * (kf * max(m, load) + fill)
            edge_demands.append((cf if unit.fold_pipelining == "pipelined" else folds, reps))
            loads += folds * reps
            post_array = len(ops) - 1 if binding.epilogue == "shard_max" else None
            panels.append(Panel(m, n, reps, cycles, ingress, part, dict(resident_reads), boundary,
                                tuple(dict.fromkeys(entry_roles)), panel_macs, post_array,
                                {"compare": work[post_array]} if post_array is not None else {},
                                arithmetic_entry_roles=("A", "B" + halves[0]),
                                array_input_roles=("A", *("B" + suffix for suffix in halves)),
                                terminal_input_roles=("Bias",) if binding.bias else ()))
            lane_work.append(work)
    if macs != mat.flops / 2:
        raise EvaluationError(f"{mat.name}: joined projection issued {macs:g} MACs, expected {mat.flops/2:g}")
    # Resident views may share one packed tensor (gate/up or matrix/bias).
    # Accumulate their counts before checking the declared external boundary.
    compulsory = {}
    for op in ops:
        for access in op.accesses:
            tensor = access.tensor.name
            if binding.epilogue and not binding.bias and tensor == binding.names["Z"]:
                continue
            for verb, size in (("read", access.read_bytes), ("write", access.write_bytes)):
                if size:
                    compulsory[tensor, verb] = compulsory.get((tensor, verb), 0.0) + size
    delivered = defaultdict(float)
    for (_, _, storage, role, verb), count in native.items():
        if storage == "resident":
            delivered[role_names[role], verb] += count / 8
    for (tensor, verb), size in compulsory.items():
        if delivered[tensor, verb] < size:
            raise EvaluationError(f"{mat.name}: {tensor} requires {size:g} B of resident {verb} traffic; "
                                  f"native projection delivered {delivered[tensor, verb]:g} B")

    def waves(pairs):
        return wave_peak_sum(pairs, unit.count)
    total = sum(p.repetitions for p in panels)
    array_cycles = waves((p.array_cycles, p.repetitions) for p in panels)
    edge_count = waves(edge_demands)
    if sum_readback.counted() and mat.k > rows and unit.fold_pipelining == "pipelined":
        stripe = math.ceil(tile_m * cols * psum / (8 * budget.granule_bytes)) * budget.granule_bytes
        blocks = sum(count * reps for count, reps in edge_demands) / unit.count
        taken, added = sum_readback.per_array(math.ceil(mat.k / rows), blocks, max(tile_m, load), rows, mat.compute_fmt, stripe, 1,
                                              budget.bytes_per_bank - sum(x.bytes_per_bank for x in live))
        array_cycles = max(array_cycles, taken.cycles + fill)
        if added:
            live = (*live, BufferLifetime(local.name, f"{mat.name}.turns", added * stripe, "partial sums of blocks taking turns"))
    edges = (unit.fill_drain_cycles(mat.compute_fmt) * edge_count, edge_count, unit.array_edge_basis)
    actions = tuple(NativeAction(component, storage, None if role == "None" else role, verb, amount,
                                 "operations" if verb == "compute" else "bits", ops[idx].name)
                    for (idx, component, storage, role, verb), amount in sorted(native.items()))
    weight_name = binding.names["B"]
    local_weights = any(a.tensor.name == weight_name and a.tensor.cls in {"weight", "embedding_table"}
                        for a in mat.accesses)
    local_roles = tuple(role for role, name in role_names.items() if name == weight_name and role.startswith("B"))
    plan = TilePlan(tile={"m": tile_m, "n": tile_n, "k": min(rows, mat.k)},
                    grid={"g": mat.count, "m": math.ceil(mat.m / tile_m), "n": math.ceil(width / tile_n)},
                    operands=role_names, native_actions=actions, lifetimes=live,
                    reserved_bytes={local.name: sum(x.bytes_per_bank for x in live) * budget.bank_slots},
                    active_banks=min(total, unit.count), waves=math.ceil(total / unit.count),
                    ingress_bytes=sum(p.ingress_bytes * p.repetitions for p in panels),
                    ingress_wave_bytes=waves((p.ingress_bytes, p.repetitions) for p in panels),
                    stationary_loads=int(loads), native_stationary_values=values, panels=tuple(panels),
                    shared_input_roles=("A",) if mat.count == 1 and tile_m == mat.m else (),
                    bank_local_input_roles=local_roles if local_weights else ())
    members = []
    for idx, op in enumerate(ops):
        member = MappingResult(array_cycles if idx == binding.matrix else 0.0, 0.0,
                               pipeline_edges=edges if idx == binding.matrix else None,
                               accesses=traffic[idx], model="AccelForge joined projection schedule")
        if idx == binding.matrix:
            member.issued_macs = macs
            member.partial_sum_depth = math.ceil(mat.k / rows) - 1
            member.partial_sum_adds = sum(panel.repetitions * panel.rows * panel.columns for panel in panels) * (
                member.partial_sum_depth) * len(halves)
        else:
            demands = [(work[idx], p.repetitions) for work, p in zip(lane_work, panels)]
            issued = sum(w * rep for w, rep in demands)
            member.bank_work = waves(demands) / issued
            logical = (op.vector_ops["convert"] if idx < binding.matrix else op.m * op.n * op.count)
            member.issued_vector_ops = {cls: val * issued / logical for cls, val in op.vector_ops.items()}
            if binding.epilogue == "shard_max" and idx > binding.matrix:
                member.issued_vector_ops = {"compare": issued}
            if idx > binding.matrix and binding.epilogue == "row_sample_recompute":
                for cls in ("add", "exp"):
                    member.issued_vector_ops[cls] += issued
        members.append(member)
    stream = ()
    if any(level.kind == "cache" for level in hw.memory) and not stitch:
        stream = _projection_cache_stream(mat, binding, panels, role_names, rows, cols, width, tile_m, tile_n)
    return GroupMapping(plan, tuple(members), tuple(generated), cache_stream=stream), None


def _projection_cache_stream(mat, binding, panels, role_names, rows, cols, width, tile_m, tile_n):
    """Ordered resident requests of a joined projection in its native panel order.

    Operands are row-major: A is m by k, B is k by n and the written result is
    m by its output width, one instance after another. A packed gate/up
    weight holds the gate columns before the up columns of every row. Each
    panel streams the weight rows of every column fold and reduction fold,
    reads its input rows once per panel or once per fold as the schedule
    issues them, and writes its output rows after the epilogue. A schedule
    whose per-panel resident volumes differ from this order emits no stream
    and keeps the ordinary backing route.
    """
    from vlsr.cache_stream import Repeat, scan_bits as scan

    if binding.bias or binding.epilogue not in (None, "pointwise", "gated_pair"):
        return ()
    out = "Y" if binding.epilogue else "Z"
    names = binding.names
    aw, bw, ow = (binding.widths[role] for role in ("A", "B", out))
    a_row, b_row, o_row = mat.k * aw, mat.n * bw, width * ow
    a_inst, b_inst, o_inst = mat.m * a_row, mat.k * b_row, mat.m * o_row
    halves = 2 if binding.epilogue == "gated_pair" else 1

    def runs(size, tile):
        whole, tail = divmod(size, tile)
        return ([(0, tile, whole)] if whole else []) + ([(whole * tile, tail, 1)] if tail else [])

    by_shape = {(panel.rows, panel.columns): panel for panel in panels}
    row_panels = []
    for row_start, m, rm in runs(mat.m, tile_m):
        column_panels = []
        for col_start, n, rn in runs(width, tile_n):
            panel = by_shape.get((m, n))
            if panel is None:
                return ()
            resident = defaultdict(lambda: [0.0, 0.0])
            for level in panel.operand_traffic_by_level.values():
                for role, traffic in level.items():
                    tensor = role_names.get(role)
                    if tensor in (names["A"], names["B"], names[out]):
                        resident[tensor][0] += traffic.read_bytes
                        resident[tensor][1] += traffic.write_bytes
            folds = runs(n, cols)
            fold_count = halves * sum(count for _, _, count in folds)
            a_once = m * a_row / 8
            a_reads = resident[names["A"]][0]
            if a_reads not in (a_once, a_once * fold_count) or a_once == 0:
                return ()
            per_fold = a_reads != a_once
            expected = {names["B"]: [n * mat.k * bw * halves / 8, float()], names[out]: [float(), m * n * ow / 8]}
            if names["A"] not in expected:
                expected[names["A"]] = [a_reads, 0.0]
            if any(tuple(resident[tensor]) != tuple(value) for tensor, value in expected.items()):
                return ()
            body = []
            if not per_fold:
                body.append(Repeat(m, (scan(names["A"], row_start * a_row, (a_inst, tile_m * a_row, 0, a_row),
                                            a_row),)))
            for half in range(halves):
                for fold_start, fold_width, fold_runs in folds:
                    reductions = []
                    if per_fold:
                        reductions.append(Repeat(m, (scan(names["A"], row_start * a_row,
                                                          (a_inst, tile_m * a_row, 0, 0, a_row), a_row),)))
                    for k_start, k_width, k_runs in runs(mat.k, rows):
                        start = (half * width + col_start + fold_start) * bw + k_start * b_row
                        weights = scan(names["B"], start, (b_inst, 0, tile_n * bw, cols * bw, rows * b_row, b_row),
                                       fold_width * bw)
                        reductions.append(Repeat(k_runs, (Repeat(k_width, (weights,)),)))
                    body.append(Repeat(fold_runs, tuple(reductions)))
            body.append(Repeat(m, (scan(names[out], row_start * o_row + col_start * ow,
                                        (o_inst, tile_m * o_row, tile_n * ow, o_row), n * ow, write=True),)))
            column_panels.append(Repeat(rn, tuple(body)))
        row_panels.append(Repeat(rm, tuple(column_panels)))
    return (Repeat(mat.count, tuple(row_panels)),)


@lru_cache
def _finish_sample(width, shards, logit_bits, work_bits, workspace, exchange_capacity, keep_exp):
    """Run the global row reductions on the coordinating bank in vocabulary order."""
    from accelforge.frontend import arch, mapping
    from accelforge.frontend.spec import Spec
    from accelforge.frontend.workload import Workload
    from joblib import hash as content_hash

    widths = {"Z": logit_bits, "ShardMax": work_bits, "Maximum": work_bits,
              "Sum": work_bits, "Decision": work_bits}
    if keep_exp:
        widths["Exp"] = work_bits
    reads_writes = [
        ("GlobalMax", [("ShardMax", "ms")], ("Maximum", "m")),
    ]
    if keep_exp:
        reads_writes += [
            ("Exponent", [("Z", "mn"), ("Maximum", "m")], ("Exp", "mn")),
            ("RowSum", [("Exp", "mn")], ("Sum", "m")),
            ("Select", [("Exp", "mn"), ("Sum", "m")], ("Decision", "m")),
        ]
    else:
        reads_writes += [
            ("ExpSum", [("Z", "mn"), ("Maximum", "m")], ("Sum", "m")),
            ("Select", [("Z", "mn"), ("Maximum", "m"), ("Sum", "m")], ("Decision", "m")),
        ]
    einsums, branches = [], []
    for stage, reads, write in reads_writes:
        operands = [dict(name=t, projection=list(p)) for t, p in reads]
        operands.append(dict(name=write[0], projection=list(write[1]), output=True))
        einsums.append(dict(name=stage, tensor_accesses=operands))
        ranks = dict.fromkeys(r for _, p in [*reads, write] for r in p)
        branches.append(mapping.Nested(nodes=[*[_loop(r, 1) for r in ranks],
                                              mapping.Compute(einsum=stage, component="Vector")]))
    scratch_roles = [r for r in widths if r not in ("Z", "ShardMax")]
    components = [
        _memory("Exchange", exchange_capacity * 8), _memory("Scratch", workspace * 8),
        arch.Compute(name="Vector", actions=[dict(name="compute", **_UNPRICED_ACTION)], **_UNPRICED_COMPONENT),
    ]
    loops = [_store("Exchange", ["Z", "ShardMax"]), _store("Scratch", scratch_roles),
             mapping.Sequential(nodes=branches)]
    spec = Spec(arch=arch.Arch(nodes=components), mapping=mapping.Mapping(nodes=loops),
                workload=Workload(bits_per_value=widths, einsums=einsums, iteration_space_shape={
                    r: f"0 <= {r} < {s}" for r, s in dict(m=1, n=width, s=shards).items()}))
    spec.config.component_models = []
    spec.config.use_installed_component_models = False
    return _run_tree(_Tree(content_hash(spec), spec))


def _exchange_tiers(hw, local, budgets, banks):
    """Require a physical route from every emitting bank to the coordinator."""
    fabric = hw.meta.get("fabric", {})
    routes = fabric.get("controller_routes", {}).values()
    corridors = {route["link"] for route in routes if route.get("link") and route.get("lanes_per_bank")
                 and route.get("lane_count") == banks * route["lanes_per_bank"]}
    for level in hw.memory:
        on_stitch_mesh = (fabric.get("wafer_stitch") and level.location == "on_die"
                          and level.technology == "sram")
        if (level != local and level.scope != "per_unit" and level.name in budgets and
                (on_stitch_mesh or corridors.intersection(link_path(level))) and
                (not level.holds or {"input", "output"}.issubset(level.holds))):
            yield level


def _sharded_sample(ops, units, hw, homes, local, budgets, binding, exchange, columns):
    mat = ops[binding.matrix]
    unit = units[binding.matrix]
    # A panel covers a contiguous output range. Prefer complete physical
    # column folds and permit a smaller final shard.
    tile_width = math.ceil(math.ceil(mat.n / columns) / unit.count) * columns
    shards = math.ceil(mat.n / tile_width)
    if shards <= 1:
        return None
    local_budget = budgets[local.name]
    shared_budget = budgets[exchange.name]
    logit_bits, work_bits = binding.widths["Z"], binding.widths["E"]
    def rounded(bits, granule):
        return math.ceil(bits / (8 * granule)) * granule

    # Disjoint row ranges and shard maxima live until the single consumer
    # completes. Each shard occupies a distinct aligned slice in shared memory.
    row_slots = list(_tile_sizes(mat.n, tile_width))
    transaction = math.ceil(exchange.access_granularity_bytes or 1)
    alignment = math.lcm(shared_budget.granule_bytes, transaction)
    exchange_bytes = sum(reps * (rounded(n * logit_bits, alignment) + rounded(work_bits, alignment))
                         for n, reps in row_slots)
    if exchange_bytes > shared_budget.bytes_per_bank * shared_budget.bank_slots:
        return None
    stitch = hw.meta.get("fabric", {}).get("wafer_stitch")
    if stitch:
        # Each emitted shard stays with its producer region until the
        # coordinator reads it. Idle regions cannot lend mailbox capacity.
        regions = stitch["regions"]
        per_region = shared_budget.bytes_per_bank * shared_budget.bank_slots // regions
        weight_home, weight_capacity = _reticle_weight_capacity(hw, homes, budgets, binding, mat, regions)
        occupied = defaultdict(int)
        weights = defaultdict(float)
        slot = 0
        for n, repetitions in row_slots:
            shard_bytes = rounded(n * logit_bits, alignment) + rounded(work_bits, alignment)
            weight_bytes = mat.k * n * binding.widths["B"] / 8
            for bank in range(slot, slot + repetitions):
                region = bank % unit.count % regions
                occupied[region] += shard_bytes
                weights[region] += weight_bytes
            slot += repetitions
        if max(occupied.values()) > per_region:
            raise CapacityError(f"{mat.name}: a producer reticle needs {max(occupied.values()):g} B "
                                f"of mailbox capacity; {per_region:g} B is free in {exchange.name}")
        peak = max(amount + (occupied[region] if weight_home == exchange else 0)
                   for region, amount in weights.items())
        if peak > weight_capacity:
            raise CapacityError(f"{mat.name}: a vocabulary shard needs {peak:g} B in one reticle; "
                                f"{weight_capacity:g} B is available in {weight_home.name} after other residents")
    group, _ = _build_projection(ops, units, hw, homes, local, budgets, tile_width, exchange)
    if group is None:
        return None
    producer, members = group.plan, list(group.members)
    member = members[-1]
    consumer_live = []
    for name in ("Maximum", "Sum", "Decision"):
        consumer_live.append(BufferLifetime(local.name, name, rounded(work_bits, local_budget.granule_bytes),
                                            "coordinator row reduction"))
    exp_size = rounded(mat.n * work_bits, local_budget.granule_bytes)
    scalar_bytes = sum(item.bytes_per_bank for item in consumer_live)
    if scalar_bytes > local_budget.bytes_per_bank:
        return None
    keep_exp = scalar_bytes + exp_size <= local_budget.bytes_per_bank
    if keep_exp:
        consumer_live.append(BufferLifetime(local.name, "Exp", exp_size, "coordinator row normalization"))
    consumer = _finish_sample(mat.n, shards, logit_bits, work_bits, local_budget.bytes_per_bank,
                              level_capacity(hw, exchange), keep_exp)
    roles = dict(producer.operands)
    actions, consumer_traffic, stage_work = [], {}, {}
    names = set(homes) | set(roles.values())
    generated = list(group.generated_operands)
    for (stage, component, role, verb), amount in sorted(consumer.items()):
        if not amount:
            continue
        if component == "Vector":
            stage_work[stage] = amount
            actions.append(NativeAction(component, "vector", None, verb, amount, "operations", ops[-1].name))
            continue
        tier = exchange.name if component == "Exchange" else local.name
        if role not in roles:
            name = f"{mat.name}.{role}"
            while name in names:
                name += "."
            roles[role] = name
            names.add(name)
            generated.append((role, binding.matrix))
        for led, key in ((member.accesses, roles[role]), (consumer_traffic, role)):
            slot = led.setdefault(tier, {}).setdefault(key, LevelTraffic())
            if verb == "read":
                slot.read_bytes += amount / 8
            elif verb == "write":
                slot.write_bytes += amount / 8
        actions.append(NativeAction(tier, "workspace", role, verb, amount, "bits", ops[-1].name))
    if stage_work["GlobalMax"] != shards or stage_work["Select"] != mat.n:
        raise EvaluationError(f"{mat.name}: joined sampling did not consume its full shard and vocabulary domains")
    # Confirm the producer and consumer use the same complete mailbox.
    exchanged = consumer_traffic[exchange.name]
    for role, bits in (("Z", mat.n * logit_bits), ("ShardMax", shards * work_bits)):
        produced = sum(a.count for a in producer.native_actions if
                       (a.component, a.operand, a.action) == (exchange.name, role, "write"))
        if produced != bits or exchanged[role].read_bytes < bits / 8:
            raise EvaluationError(f"{mat.name}: incomplete {role} exchange between projection and sampling")

    # Each independently addressed mailbox slice consumes complete memory
    # transfers. Keep useful native actions and physical padding distinct.
    padding_actions = []
    def pad(panel_access, role, owner, verb, useful_bytes, wire_bytes, repetitions):
        slot = panel_access.get(role)
        if slot is None or wire_bytes == useful_bytes:
            return
        field = verb + "_bytes"
        amount = getattr(slot, field)
        if not amount:
            return
        extra = amount * (wire_bytes - useful_bytes) / useful_bytes
        setattr(slot, field, amount + extra)
        total_extra = extra * repetitions
        aggregate = members[owner].accesses[exchange.name][roles[role]]
        setattr(aggregate, field, getattr(aggregate, field) + total_extra)
        padding_actions.append(NativeAction(exchange.name, "workspace", role, verb, total_extra * 8,
                                            "bits", ops[owner].name))

    for panel in producer.panels:
        tier_access = panel.operand_traffic_by_level[exchange.name]
        for role, bits, owner, verb in (("Z", panel.columns * logit_bits, binding.matrix, "write"),
                                        ("Z", panel.columns * logit_bits, len(ops) - 1, "read"),
                                        ("ShardMax", work_bits, len(ops) - 1, "write")):
            useful, wire = bits / 8, rounded(bits, transaction)
            pad(tier_access, role, owner, verb, useful, wire, panel.repetitions)
            boundary = panel.boundary_by_member.get(owner, {}).get(exchange.name, {})
            if role in boundary:
                field = verb + "_bytes"
                setattr(boundary[role], field, getattr(boundary[role], field) * wire / useful)
    read_size = sum(rep * rounded(n * logit_bits, transaction) for n, rep in row_slots)
    pad(exchanged, "Z", len(ops) - 1, "read", mat.n * logit_bits / 8, read_size, 1)
    pad(exchanged, "ShardMax", len(ops) - 1, "read", shards * work_bits / 8,
        shards * rounded(work_bits, transaction), 1)

    max_counts = member.issued_vector_ops["compare"]
    select = stage_work["Select"]
    exponent = stage_work["Exponent"] if keep_exp else stage_work["ExpSum"] + select
    total = {"compare": max_counts + stage_work["GlobalMax"] + select, "exp": exponent, "add": exponent,
             "reduce": stage_work["RowSum" if keep_exp else "ExpSum"], "div": select}
    work_by_class = dict.fromkeys(total, 1.0)
    worker_compare = member.bank_work * max_counts
    coordinator_compare = stage_work["GlobalMax"] + select
    work_by_class["compare"] = (worker_compare + coordinator_compare) / total["compare"]
    members[-1] = replace(member, bank_work=None, bank_work_by_class=work_by_class, issued_vector_ops=total,
                          phase_vector_ops=({"compare": worker_compare}, {**total, "compare": coordinator_compare}))
    # The coordinator reuses its own bank after all writes complete. Uniform
    # worker allocations already cover that bank up to its per-bank peak.
    coord_bytes = sum(item.bytes_per_bank for item in consumer_live)
    worker_bytes = sum(item.bytes_per_bank for item in producer.lifetimes)
    # Budgets are bank-uniform envelopes; reserve the larger per-slot live set
    # on all slots, including the coordinator, without summing disjoint phases.
    reserved = {local.name: max(worker_bytes, coord_bytes) * local_budget.bank_slots, exchange.name: exchange_bytes}
    exchange_live = tuple(
        BufferLifetime(exchange.name, f"row shards of {n} columns", rounded(n * logit_bits, alignment)
                       + rounded(work_bits, alignment), f"{rep} slots through coordinator read")
        for n, rep in row_slots)
    consumer_boundary = {exchange.name: exchanged}
    decision = consumer_traffic.get(local.name, {}).get("Decision")
    if decision is not None:
        consumer_boundary[local.name] = {"Decision": replace(decision, read_bytes=float())}
    consumer_panel = Panel(mat.m, mat.n, 1, 0.0, 0.0, consumer_traffic,
                           boundary_by_member={len(ops) - 1: consumer_boundary}, entry_roles=("ShardMax",),
                           terminal_input_roles=("Z", "ShardMax"))
    panels = (*producer.panels, consumer_panel)
    # Intermediate writes to the remote backing are actual SRAM/controller/
    # memory traffic, but not resident-model payload delivered to the arrays.
    worker_actions = tuple(replace(a, storage="workspace") if
                           a.component == exchange.name and a.operand in ("Z", "ShardMax") else a
                           for a in producer.native_actions)
    plan = replace(producer, grid={**producer.grid, "vocabulary_shards": shards}, operands=roles,
                   panels=panels, panel_phases=(producer.panels, (consumer_panel,)), waves=producer.waves + 1,
                   lifetimes=(*producer.lifetimes, *consumer_live, *exchange_live), reserved_bytes=reserved,
                   native_actions=(*worker_actions, *actions), derived_actions=tuple(padding_actions),
                   sampling_exchange=exchange.name, exchange_operands=("ShardMax", "Z"))
    return GroupMapping(plan, tuple(members), tuple(generated))


def projection_candidates(ops, units, hw, homes, local, budgets):
    """Return whole-row and route-backed sharded candidates for physical pricing."""
    binding = bind_projection(ops)
    wafer_sampling = (binding and binding.epilogue == "row_sample"
                      and hw.meta.get("fabric", {}).get("wafer_stitch"))
    capacity_error = None
    try:
        ordinary, reason = build_projection(ops, units, hw, homes, local, budgets)
    except CapacityError as exc:
        if not wafer_sampling:
            raise
        capacity_error = exc
        ordinary, reason = None, str(exc)
    except _NativeMappingRejected as exc:
        ordinary, reason = None, str(exc)
    candidates = [ordinary] if ordinary is not None else []
    if binding and binding.epilogue == "row_sample":
        mat = ops[binding.matrix]
        unit = units[binding.matrix]
        columns = _active_columns(unit, mat.compute_fmt)
        if mat.count == mat.m == 1 and unit.count > 1 and columns is not None:
            for exchange in _exchange_tiers(hw, local, budgets, unit.count):
                try:
                    group = _sharded_sample(ops, units, hw, homes, local, budgets, binding, exchange, columns)
                except (CapacityError, _NativeMappingRejected) as exc:
                    if isinstance(exc, CapacityError):
                        capacity_error = exc
                    if not candidates:
                        reason = f"{reason}; {exchange.name} sharded sampling: {exc}"
                    continue
                if group is not None:
                    candidates.append(group)
    if wafer_sampling and not candidates and capacity_error is not None:
        raise capacity_error
    return tuple(candidates), None if candidates else reason

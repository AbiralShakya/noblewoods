"""Common tensor homes for model stages that take turns on the same ranks."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import chain

from noblewoods import physical_placement
from noblewoods.evaluate import (_allocation_extent, _buffer_reservations, _pinned_level, _residency_class_limits,
                                 _stack_fusion, classify_transients, evaluate_wafer_layout, fused_groups, local_level,
                                 plan_residency)
from noblewoods.ir import Access, Op, Tensor
from noblewoods.mappers.base import level_capacity
from noblewoods.mappers.vector import bind_rotary_tables
from noblewoods.placement import prepare_placement
from noblewoods.stacks import load_stack


@dataclass
class PoolResidence:
    # Per-stage physical allocations for objects that survive a stage boundary.
    homes: dict
    bytes_by_tier: dict
    stripe: int | None
    partition_banks: dict
    hardware: object = None
    programs: dict = field(default_factory=dict)
    planning_options: dict = field(default_factory=dict)
    _occupancy: dict | None = field(default=None, repr=False)
    region_layouts: dict = field(default_factory=dict)
    region_explicit: frozenset = frozenset()
    region_ends: dict = field(default_factory=dict)
    region_usage: dict = field(default_factory=dict)
    regional_admission: dict = field(default_factory=dict)

    def options(self, stage, workload, rules, options, *, state_headroom=None):
        """Keep peer data and the largest reachable cache extent resident throughout a round."""
        result = self._tier_options(stage, workload, rules, options, state_headroom=state_headroom)
        reticles = (self.hardware.meta.get("fabric", {}).get("wafer_stitch") or {}).get("reticles") \
            if self.hardware is not None else None
        if reticles:
            result["_pool_reserved_regions"] = self._peer_regions(stage, workload, rules, result, len(reticles))
        return result

    def _layout(self, stage, workload, rules, options, *, admission_tensors=None):
        """Physical objects of one stage call with their per-reticle allocation."""
        # Only the placement and wafer layout are needed. Energy-only and
        # boundary options do not change where an object is stored.
        skipped = {"allow_mixed_terms", "link_activity", "link_miller", "floor_boundary", "_mapping_observer",
                   "_pool_reserved_regions"}
        kwargs = {key: value for key, value in options.items() if key not in skipped}
        if rules:
            kwargs["placement"] = rules
        records = evaluate_wafer_layout(self.hardware, workload, **kwargs,
                                        _wafer_admission_tensors=admission_tensors)
        homes = self.homes[stage]
        regions = len(self.hardware.meta["fabric"]["wafer_stitch"]["reticles"])
        layout = {}
        for record in records:
            home = homes.get(record.tensor)
            if record.is_transient or home is None:
                continue
            layout[home.tensor] = record.region_bytes or (record.charged_bytes / regions,) * regions
        return layout

    def _peer_regions(self, stage, workload, rules, options, regions):
        """Per-reticle bytes of every co-resident object this call does not address."""
        if self._occupancy is None:
            # Each object keeps its address layout. Every compiled shape,
            # including the largest, reserves its blocks on their owners.
            levels = {record.tensor: record for homes in self.homes.values() for record in homes.values()}
            occupancy = {}
            def reserve(layout):
                for name, pieces in layout.items():
                    prior = occupancy.get(name, (float(),) * regions)
                    occupancy[name] = tuple(max(a, b) for a, b in zip(prior, pieces))

            for label, calls in self.programs.items():
                for call, call_rules in calls:
                    call_options = self._tier_options(label, call, call_rules, self.planning_options)
                    reserve(self._layout(label, call, call_rules, call_options))
                if label in self.regional_admission:
                    admission, call_rules, tensors = self.regional_admission[label]
                    homes = self.homes[label]
                    admission_options = {**self.planning_options,
                                         "pin": {name: homes[name].level for name in tensors}}
                    reserve(self._layout(label, admission, call_rules, admission_options, admission_tensors=tensors))
            # An object that no call addresses keeps its striped reservation.
            for name, record in levels.items():
                occupancy.setdefault(name, (record.bytes / regions,) * regions)
            self._occupancy = occupancy
        own = self._layout(stage, workload, rules, options)
        peers = {tier: [float()] * regions for tier in options["_pool_reserved_bytes"]}
        records = {record.tensor: record for homes in self.homes.values() for record in homes.values()}
        for name, pieces in self._occupancy.items():
            # An addressed object may still hold room for a larger shape.
            current = own.get(name, (float(),) * regions)
            tier = peers[records[name].level]
            for region, (reserved, used) in enumerate(zip(pieces, current)):
                tier[region] += max(float(), reserved - used)
        return {tier: tuple(sizes) for tier, sizes in peers.items()}

    def _tier_options(self, stage, workload, rules, options, *, state_headroom=None):
        if any(unit.vector_instructions for unit in self.hardware.compute):
            from noblewoods.vector import with_vector_accesses

            workload = with_vector_accesses(workload)
        banks = self.partition_banks.get(stage, ())
        workload = bind_rotary_tables(workload, self.hardware, options.get("mapper"),
                                      options.get("mapper_options"), options.get("stack"),
                                      resident_inputs=self.homes[stage])
        prepared, _, _ = prepare_placement(workload, rules, partition_banks=banks)
        tensors = prepared.tensors()
        pins = dict(options.get("pin") or {})
        other = dict(self.bytes_by_tier)
        retained = prepared.retained_activations()
        state_classes = {"kv_cache", "recurrent_state"}
        if state_headroom is not None:
            allocations = {record.tensor: record for homes in self.homes.values() for record in homes.values()
                           if record.cls in state_classes}
            for record in allocations.values():
                state_headroom[record.level] += record.bytes
        for tensor in tensors.values():
            if (tensor.cls != "activation" or tensor.name in retained) and tensor.name not in self.homes[stage]:
                raise ValueError(f"stage {stage}: {tensor.name!r} is absent from the compiled shared pool layout")
        for name, record in self.homes[stage].items():
            if name in tensors:
                pins[name] = record.level
                # The physical reservation for a growing cache uses its largest branch.
                # A smaller branch accounts for its current extent in its own placement.
                extent = _allocation_extent(tensors[name].bytes, self.stripe)
                if extent > record.bytes:
                    raise ValueError(f"stage {stage}: {name!r} needs {extent:g} B beyond its compiled "
                                     f"shared extent of {record.bytes:g} B")
                other[record.level] -= extent
                if state_headroom is not None and record.cls in state_classes:
                    state_headroom[record.level] -= extent
        addresses = self._address_options(stage, tensors)
        return {**options, "pin": pins, "_pool_reserved_bytes": other,
                **({"_pool_address_layout": addresses} if addresses is not None else {}),
                **({"_pool_partition_banks": banks} if banks else {})}

    def _address_options(self, stage, tensors):
        if not self.region_usage:
            return None
        peers = {tier: list(sizes) for tier, sizes in self.region_usage.items()}
        explicit, defaults = {}, {}
        levels = {level.name: level for level in self.hardware.memory}
        for name, record in self.homes[stage].items():
            shared = self.region_layouts.get(record.tensor)
            if name not in tensors or shared is None:
                continue
            target = explicit if record.tensor in self.region_explicit else defaults
            target[name] = shared
            extent = tensors[name].bytes
            for region, amount in physical_placement.resident_regions(levels[record.level], extent, shared).items():
                peers[record.level][region] -= amount
        return physical_placement.SharedAddresses(explicit, defaults, self.region_ends, peers)


@dataclass
class _PoolTensor:
    tensor: Tensor
    levels: tuple
    restricted: bool
    users: set
    traffic: float = field(default_factory=float)
    address: physical_placement.Placement | None = None


def plan_pool_residence(hw, stages, options, *, owners=None, variants=(), extent_floors=None, admission_programs=None):
    """Place all persistent objects once before pricing each stage's active workspace.

    Extra shape variants contribute their actual object extents. Extent floors
    reserve persistent storage without compiling the admission shape's scratch.
    Each stage may
    declare a checkpoint owner for immutable parameters and a request owner for
    mutable state. Without that declaration the stage owns both. Nonpersistent
    buffers confined to one tier retain their required space across serial stages.
    Flexible tensors follow the declared reuse-ranked placement policy. This greedy
    choice does not search every bin packing. The planner prices no operations.
    """
    installed = hw
    stack = options.get("stack")
    if stack is not None:
        hw = _stack_fusion(hw, load_stack(stack))
    physical = {}
    owners = owners or {}
    extent_floors = extent_floors or {}
    namespaces = {label: i for i, label in enumerate(stages)}
    reserved = defaultdict(float)
    stripe = hw.meta.get("fabric", {}).get("wafer_stitch", {}).get("region_stripe_bytes")
    pin = options.get("pin") or {}
    limits = _residency_class_limits(hw, options.get("allowed_classes"))
    automatic = (hw.meta.get("residency") or {}).get("auto_classes", {})
    programs = list(chain(stages.items(), variants))
    vector_tables = set()
    if any(unit.vector_instructions for unit in hw.compute):
        from noblewoods.vector import with_vector_accesses

        vector_tables = {a.tensor.name for _, (w, _) in programs for op in w.ops for a in op.vector_extra_accesses}
        programs = [(label, (with_vector_accesses(w), rules)) for label, (w, rules) in programs]
    split_by_model = defaultdict(set)
    for label, (workload, rules) in programs:
        if any("experts" in rule for rule in rules):
            _, _, shards = prepare_placement(workload, rules)
            model, _ = owners.get(label, (label, label))
            split_by_model[model].update(shards.values())
    # A shared checkpoint bank is one physical allocation. When any consumer
    # partitions it, every stage must address the same expert shards.
    partitions = {label: tuple(sorted(split_by_model[owners.get(label, (label, label))[0]])) for label in stages}
    addressed_tiers = set()
    for label, (workload, rules) in programs:
        workload = bind_rotary_tables(workload, hw, options.get("mapper"), options.get("mapper_options"), stack)
        prepared, preferences, aliases = prepare_placement(workload, rules, partition_banks=partitions[label])
        tensors = prepared.tensors()
        if physical_placement.has_slices(rules) and (stripe or stack is not None or partitions[label]):
            raise ValueError("placement.slices requires stable rank-local physical residence")
        addresses = physical_placement.declared_regions(hw, prepared, rules)
        addressed_tiers.update(layout.tier for layout in addresses.values())
        retained = prepared.retained_activations()
        persistent = {n for n, t in tensors.items() if t.cls != "activation" or n in retained}
        groups = fused_groups(hw, prepared)
        transient = classify_transients(prepared, groups)
        internal = {t.name for t in tensors.values() if t.transient}
        internal.difference_update(prepared.ops[i].accesses[j].tensor.name for (i, j), ok in transient.items() if not ok)
        # Pure vector groups always use the fused scratch model. Native matrix
        # groups select and size their bank tiles later against the chosen homes.
        legacy = {g: indices for g, indices in groups.items() if stack is not None or
                  all(prepared.ops[i].kind != "matmul" for i in indices)}
        legacy_accesses = {ij: value for ij, value in transient.items() if prepared.ops[ij[0]].fusion_group in legacy}
        staging, scratch = _buffer_reservations(hw, prepared, legacy, legacy_accesses, local_level(hw))
        static = {m.name: staging.get(m.name, 0) + scratch.get(m.name, 0) for m in hw.memory}
        available = {m.name: level_capacity(hw, m) - static[m.name] for m in hw.memory if m.kind != "cache"}
        forced = {}
        traffic = defaultdict(float)
        for op in prepared.ops:
            for a in op.accesses:
                traffic[a.tensor.name] += a.read_bytes + a.write_bytes
        for name, tensor in tensors.items():
            fixed = _pinned_level(pin, tensor, aliases, prepared.meta.get("placement_aliases", {}))
            levels = preferences.get(name, ())
            # A peer may explicitly place a shared object in any physically
            # eligible tier. Automatic placement defaults govern an object only
            # when none of its consumers declares a binding policy.
            available_levels = tuple(m.name for m in hw.memory if m.kind != "cache" and (
                name in persistent or m.name not in automatic or tensor.cls in automatic[m.name]))
            legal = (fixed,) if fixed else levels or available_levels
            for tier in legal:
                if any(m.name == tier and m.kind == "cache" for m in hw.memory):
                    raise ValueError(f"placement.level: {tier!r} is hardware-managed and cannot hold allocated tensors")
            legal = tuple(t for t in legal if t not in limits or tensor.cls in limits[t])
            if name in persistent:
                floor = extent_floors.get(label, {}).get(name, 0.0)
                if floor > tensor.bytes:
                    tensor = replace(tensor, bytes=floor)
                immutable = tensor.cls in ("weight", "embedding_table")
                model, state = owners.get(label, (label, label))
                owner = model if immutable else label if name in retained else state
                key = owner, name, tensor.cls, tensor.fmt if immutable else None
                entry = physical.get(key)
                if entry is None:
                    scoped = f"{namespaces[label]}.{name}"
                    entry = _PoolTensor(replace(tensor, name=scoped), legal, bool(fixed or levels), set())
                    physical[key] = entry
                else:
                    if (entry.tensor.fmt != tensor.fmt
                            or (immutable and entry.tensor.bytes != tensor.bytes and name not in vector_tables)):
                        raise ValueError(f"shared tensor {name!r} changes storage format or parameter extent")
                    # A shared object has one physical home satisfying every
                    # user's binding policy. An explicit preference takes
                    # precedence over default nearest-first ordering.
                    order = legal if (fixed or levels) and not entry.restricted else entry.levels
                    entry.levels = tuple(t for t in order if t in entry.levels and t in legal)
                    entry.restricted |= bool(fixed or levels)
                    if tensor.bytes > entry.tensor.bytes:
                        entry.tensor = replace(entry.tensor, bytes=tensor.bytes)
                if address := addresses.get(name):
                    if entry.address is not None and (address.tier, address.addresses) != (
                        entry.address.tier, entry.address.addresses
                    ):
                        raise ValueError(f"{address.field}: shared tensor {name!r} has conflicting physical slices")
                    entry.address = address
                if not entry.levels:
                    raise ValueError(f"shared tensor {name!r} has no common eligible tier; "
                                     "use compatible placement across its stages")
                entry.users.add((label, name))
                entry.traffic += traffic[name]
            elif name not in internal:
                extent = _allocation_extent(tensor.bytes, stripe)
                legal = tuple(t for t in legal if t in available and extent <= available[t])
                if fixed or len(legal) == 1:
                    forced[name] = fixed or legal[0]
        # Tensor slots still use the original graph so fused operations and
        # dependency ordering constrain reuse even in this pins-only calculation.
        _, _, local = plan_residency(hw, prepared, pin=forced, skip=tensors.keys() - forced.keys(),
                                     allowed_classes=options.get("allowed_classes"), reserved_bytes=static)
        for tier, size in local.items():
            reserved[tier] = max(reserved[tier], size + static[tier])

    persistent_accesses = [Access(entry.tensor, read_bytes=entry.traffic) for entry in physical.values()]
    preferences = {entry.tensor.name: entry.levels for entry in physical.values() if entry.restricted}
    inventory = Op("pool residence", "gather", workload.phase, float(), workload.ops[0].compute_fmt,
                   tuple(persistent_accesses))
    catalog = replace(workload, ops=[inventory], meta={})
    _, records, used = plan_residency(hw, catalog, priority=options.get("priority"), preferred=preferences,
                                      allowed_classes=options.get("allowed_classes"), reserved_bytes=reserved)
    by_name = {record.tensor: record for record in records}
    homes = {stage: {} for stage in stages}
    for entry in physical.values():
        for label, name in entry.users:
            homes[label][name] = by_name[entry.tensor.name]
    calls = defaultdict(list)
    for label, program in programs:
        calls[label].append(program)
    result = PoolResidence(homes, used, stripe, partitions, installed, dict(calls), dict(options))
    if stripe and admission_programs:
        result.regional_admission = {label: (*program, extent_floors[label].keys() & homes[label].keys())
                                     for label, program in admission_programs.items() if extent_floors.get(label)}
    if addressed_tiers:
        _compile_addresses(hw, physical, by_name, addressed_tiers, result)
    return result


def _compile_addresses(hw, physical, by_name, addressed_tiers, result):
    levels = {level.name: level for level in hw.memory if level.name in addressed_tiers}
    layouts, explicit = {}, set()
    for entry in physical.values():
        record = by_name[entry.tensor.name]
        level = levels.get(record.level)
        if level is None or not record.bytes:
            continue
        if entry.address is not None:
            if record.bytes != entry.address.extent:
                raise ValueError(f"{entry.address.field}: shared tensor {entry.tensor.name!r} needs one "
                                 f"slice extent covering its {record.bytes:g} B reservation")
            layouts[record.tensor] = entry.address
            explicit.add(record.tensor)
        else:
            layouts[record.tensor] = physical_placement.default_layout(level, record.bytes)
    granules = {name: level.access_granularity_bytes or 1 for name, level in levels.items()}
    ends = physical_placement.bind_addresses(layouts, layouts, granules=granules)
    usage = {tier: [0] * physical_placement.region_count(level) for tier, level in levels.items()}
    for (tier, region), end in ends.items():
        usage[tier][region] = end
    result.region_layouts = layouts
    result.region_explicit = frozenset(explicit)
    result.region_ends = ends
    result.region_usage = usage

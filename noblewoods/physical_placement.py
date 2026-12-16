"""Addressed partitions of resident SRAM and HBM tiers."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
import math

from noblewoods.dram_timing import AddressedExtent, _stream_geometry, configured_pseudochannels, interleaved_payload
from noblewoods.mappers.base import CapacityError, EvaluationError, LevelTraffic, level_capacity
from noblewoods.marginal_trace import tracing
from noblewoods.placement import PlacementRule, _layer


@dataclass(frozen=True)
class Slice:
    start: int
    stop: int
    regions: tuple
    stripe: int
    domain: str

    def bytes_by_region(self):
        size = self.stop - self.start
        return {region: interleaved_payload(size, self.stripe, len(self.regions), i, i + 1)
                for i, region in enumerate(self.regions)}


def parse_slices(value, field):
    if not isinstance(value, list) or not value:
        raise EvaluationError(f"{field} must be a nonempty list")
    out = []
    keys = {"start_bytes", "stop_bytes", "stripe_bytes"}
    for i, raw in enumerate(value):
        path = f"{field}[{i}]"
        targets = set(raw) - keys if isinstance(raw, dict) else set()
        if not isinstance(raw, dict) or not keys <= set(raw) or targets not in (
            {"regions"}, {"channels"}, {"pseudochannels"}
        ):
            raise EvaluationError(f"{path} needs start_bytes, stop_bytes, stripe_bytes and exactly one of "
                                  "regions, channels or pseudochannels")
        start, stop, stripe = (raw[k] for k in ("start_bytes", "stop_bytes", "stripe_bytes"))
        if any(type(n) is not int for n in (start, stop, stripe)) or start < 0 or stop <= start or stripe <= 0:
            raise EvaluationError(f"{path} needs nonnegative integer start_bytes, larger stop_bytes, and positive stripe_bytes")
        domain, = targets
        regions = raw[domain]
        if (not isinstance(regions, list) or not regions or any(type(n) is not int or n < 0 for n in regions)
            or len(set(regions)) != len(regions)):
            raise EvaluationError(f"{path}.{domain} must list distinct zero-based IDs in stripe order")
        out.append(Slice(start, stop, tuple(regions), stripe, domain))
    return tuple(out)


# Distinct request shapes remembered per placement.
_PROJECTED_TRAFFIC = 4096


@dataclass(frozen=True)
class Placement:
    field: str
    tier: str
    extent: int
    slices: tuple
    addresses: tuple
    bases: tuple = ()

    def bytes_by_region(self):
        out = defaultdict(float)
        for item in self.addresses:
            for region, amount in item.bytes_by_region().items():
                out[region] += amount
        return out

    @cached_property
    def _sections(self):
        """Region-local bases are fixed before the first scheduled access."""
        cursors = defaultdict(int, self.bases)
        result = []
        for item in self.addresses:
            resident = item.bytes_by_region()
            result.append((item, tuple(cursors[region] for region in item.regions)))
            for region, size in resident.items():
                cursors[region] += size
        return tuple(result)

    def project(self, start, length):
        """Project one interval onto compact contiguous storage in each region."""
        projected = {}
        for item, bases in self._sections:
            left = max(item.start, start) - item.start
            right = min(item.stop, start + length) - item.start
            if right <= left:
                continue
            count = len(item.regions)
            first = int(left // item.stripe)
            stop = math.ceil(right / item.stripe)
            regions = (range(count) if stop - first >= count else
                       sorted(slot % count for slot in range(first, stop)))
            for i in regions:
                region = item.regions[i]
                lo = interleaved_payload(left, item.stripe, count, i, i + 1)
                hi = interleaved_payload(right, item.stripe, count, i, i + 1)
                if hi > lo:
                    base, size = projected.get(region, (bases[i] + lo, 0))
                    projected[region] = base, size + hi - lo
        return projected

    def ordered_extents(self, start, length, direction):
        """Visit each physical stripe of one declared request in logical order."""
        for item, bases in self._sections:
            left = max(item.start, start) - item.start
            right = min(item.stop, start + length) - item.start
            if len(item.regions) == 1 and right > left:
                yield AddressedExtent(item.regions[0], bases[0] + left,
                                      right - left if direction == "read" else float(),
                                      right - left if direction == "write" else float())
                continue
            while left < right:
                stripe, offset = divmod(left, item.stripe)
                whole, slot = divmod(stripe, len(item.regions))
                extent = min(item.stripe - offset, right - left)
                yield AddressedExtent(item.regions[slot], bases[slot] + whole * item.stripe + offset,
                                      extent if direction == "read" else float(),
                                      extent if direction == "write" else float())
                left += extent

    @cached_property
    def _projected_traffic(self):
        return {}

    def traffic(self, traffic, tensor):
        """Physical extents of one tensor's declared reads and writes.

        A placement is immutable and the extents depend only on the traffic's byte counts,
        randomness and address ranges, so each request shape is projected once outside
        traced pricing. Requests that need a physical address raise before anything is stored.
        """
        if tracing():
            return self._project_traffic(traffic, tensor)
        key = traffic.read_bytes, traffic.write_bytes, traffic.random, traffic.address_ranges
        known = self._projected_traffic.get(key)
        if known is None:
            known = self._project_traffic(traffic, tensor)
            if len(self._projected_traffic) >= _PROJECTED_TRAFFIC:
                self._projected_traffic.clear()
            self._projected_traffic[key] = known
        return known

    def _project_traffic(self, traffic, tensor):
        out = []
        for verb, amount in (("read", traffic.read_bytes), ("write", traffic.write_bytes)):
            if not amount:
                continue
            ranges = [(start, length) for direction, start, length in traffic.address_ranges if direction == verb]
            if not ranges and amount == self.extent:
                ranges = [(0, amount)]
            if (traffic.random or sum(length for _, length in ranges) != amount
                or any(start < 0 or start + length > self.extent for start, length in ranges)):
                raise EvaluationError(f"{self.field}: {tensor!r} needs a physical address for every {verb}")
            for start, length in ranges:
                out.extend(AddressedExtent(region, int(base), size if verb == "read" else 0.0,
                                           size if verb == "write" else 0.0)
                           for region, (base, size) in self.project(start, length).items())
        return tuple(out)


def bind_ordered_spans(op, accesses, layouts, dram_tiers):
    """Bind the executed resident traffic and return its physical request tape."""
    ranges = defaultdict(list)
    trace = defaultdict(list)
    for span in op.ordered_spans:
        layout = layouts.get(span.tensor)
        if layout is None:
            continue
        for repeat in range(span.count):
            start = span.offset_bytes + repeat * span.stride_bytes
            ranges[span.tensor].append((span.direction, start, span.size_bytes))
            if layout.tier in dram_tiers:
                trace[layout.tier].extend(layout.ordered_extents(start, span.size_bytes, span.direction))
    for name, spans in ranges.items():
        layout = layouts[name]
        traffic = accesses.get(layout.tier, {}).get(name)
        if traffic is None or any(
            sum(size for direction, _, size in spans if direction == verb) != getattr(traffic, f"{verb}_bytes")
            for verb in ("read", "write")
        ):
            raise EvaluationError(f"{layout.field}: {op.name!r} ordered_spans disagree with the executed traffic of {name!r}")
        if traffic.address_ranges and traffic.address_ranges != tuple(spans):
            raise EvaluationError(f"{layout.field}: {op.name!r} ordered_spans disagree with the typed vector addresses "
                                  f"of {name!r}")
        accesses[layout.tier][name] = replace(traffic, address_ranges=tuple(spans))
    return trace


@dataclass(frozen=True)
class SharedAddresses:
    """One pool's fixed allocations and the reservations outside this call."""

    explicit: dict
    defaults: dict
    ends: dict
    peers: dict


def bind_addresses(layouts, tensors, *, start=None, fixed=(), granules=None):
    """Place allocated tensors in logical declaration order on each region."""
    ends = defaultdict(int, start or {})
    granules = granules or {}
    for name in tensors:
        if name not in layouts or name in fixed:
            continue
        item = layouts[name]
        sizes = item.bytes_by_region()
        bases = tuple((region, ends[item.tier, region]) for region in sizes)
        granule = granules.get(item.tier)
        for region, size in sizes.items():
            reserved = math.ceil(size) if granule is None else math.ceil(size / granule) * granule
            ends[item.tier, region] += reserved
        layouts[name] = replace(item, bases=bases)
    return dict(ends)


def default_layout(level, extent):
    granule = level.access_granularity_bytes or 1
    stripe = (level.channel_interleave_bytes or granule) if level.dram_timing else granule
    section = Slice(0, extent, tuple(range(region_count(level))), stripe, "default")
    return Placement("vector_accesses", level.name, extent, (section,), (section,))


def default_dram_layouts(hw, workloads, residency, explicit, *, shared=None):
    """Bind addressable view backing stores beside the explicitly placed residents."""
    requested = {op.accesses[binding.index].tensor.name for op in workloads for binding in op.vector_accesses
                 if binding.offset_bytes or binding.group_indices is not None or binding.wrap_bytes is not None}
    if not requested:
        return {}
    tensor_order = dict.fromkeys(a.tensor.name for op in workloads for a in op.accesses)
    layouts = dict(explicit)
    tiers = {level.name: level for level in hw.memory if level.dram_timing}
    if shared is not None:
        layouts.update({name: item for name, item in shared.defaults.items() if item.tier in tiers})
    rows = {row.tensor: row for row in residency}
    owners = {}
    aliases = {}
    slot_bytes = defaultdict(float)
    for row in residency:
        if row.storage_slot is not None:
            slot_bytes[row.storage_slot] += row.charged_bytes
    for name in tensor_order:
        row = rows.get(name)
        if row is None or row.tensor in layouts or row.level not in tiers or not row.bytes:
            continue
        allocation = row.charged_bytes
        if row.storage_slot is not None:
            owner = owners.setdefault(row.storage_slot, name)
            if owner != name:
                aliases[name] = owner
                continue
            allocation = slot_bytes[row.storage_slot]
        stripe, _, regions = _stream_geometry(tiers[row.level])
        section = Slice(0, allocation, tuple(range(regions)), stripe, "default")
        layouts[name] = Placement("vector_accesses", row.level, allocation, (section,), (section,))
    if shared is None:
        bind_addresses(layouts, layouts)
    else:
        # Add stage-local backing after the common allocation and every
        # explicit local object without moving the already bound addresses.
        ends = dict(shared.ends)
        for layout in explicit.values():
            for region, (base, extent) in layout.project(0, layout.extent).items():
                key = layout.tier, region
                ends[key] = max(ends.get(key, 0), base + extent)
        granules = {name: level.access_granularity_bytes or 1 for name, level in tiers.items()}
        bind_addresses(layouts, layouts, start=ends, fixed=explicit.keys() | shared.defaults.keys(),
                       granules=granules)
    for name, owner in aliases.items():
        layouts[name] = layouts[owner]
    return {name: layouts[name] for name in requested if name in layouts and name not in explicit}


def region_count(level):
    if level.dram_timing:
        return configured_pseudochannels(level.dram_timing)
    return level.addressable_regions


def declared_regions(hw, workload, rules):
    if not has_slices(rules):
        return {}
    parsed = [PlacementRule.from_dict(rule) for rule in rules]
    tiers = {level.name: level for level in hw.memory}
    tensors = workload.tensors()
    weight_meta = workload.meta.get("weights", {})
    allocations = {}
    for index, (raw, rule) in enumerate(zip(rules, parsed)):
        if "slices" not in raw:
            continue
        field = f"placement[{index}].slices"
        if "level" not in raw or rule.selects_experts:
            raise EvaluationError(f"{field} needs one binding level and a tensor selector without expert sharding")
        level = tiers.get(raw["level"])
        dram = bool(level and level.dram_timing)
        sram = bool(level and level.technology == "sram" and level.addressable_regions is not None
                    and not hw.meta.get("floorplan_branches") and not level.dram_timing)
        if not (sram or dram) or level.scope == "per_unit":
            raise EvaluationError(f"{field} needs shared addressable SRAM or timed HBM")
        slices = sorted(parse_slices(raw["slices"], field), key=lambda item: item.start)
        granule = level.access_granularity_bytes or 1
        if any(item.start % granule or item.stop % granule or item.stripe % granule for item in slices):
            raise EvaluationError(f"{field} offsets and stripe size must align to the {granule:g} B access granule")
        addresses = []
        for item in slices:
            if (item.domain == "regions") != sram:
                raise EvaluationError(f"{field}.{item.domain} is incompatible with the physical tier {level.name!r}")
            slots = item.regions
            if item.domain == "channels":
                siblings = level.dram_timing["organization"]["pseudochannels_per_channel"]
                slots = tuple(pc for channel in slots for pc in range(channel * siblings, (channel + 1) * siblings))
            if any(slot >= region_count(level) for slot in slots):
                raise EvaluationError(f"{field}.{item.domain} includes an uninstalled target on {level.name!r}")
            addresses.append(Slice(item.start, item.stop, slots, item.stripe, item.domain))
        if slices[0].start != 0 or any(left.stop != right.start for left, right in zip(slices, slices[1:])):
            raise EvaluationError(f"{field} must cover the extent exactly once with no overlap or gaps")
        for tensor in tensors.values():
            layer = _layer(tensor.name, weight_meta)
            if not rule.matches(tensor, layer):
                continue
            if any(old.matches(tensor, layer) for old in parsed[:index]):
                raise EvaluationError(f"{field} is shadowed on {tensor.name!r} by an earlier placement rule")
            if slices[-1].stop != tensor.bytes or tensor.transient or tensor.scratch:
                raise EvaluationError(f"{field} must cover all {tensor.bytes:g} resident bytes of {tensor.name!r}")
            allocations[tensor.name] = Placement(field, level.name, slices[-1].stop, tuple(slices), tuple(addresses))
    return allocations


def prepare_regions(hw, workload, rules, *, unsupported=False, shared=None):
    if shared is None and not has_slices(rules):
        return {}
    if unsupported:
        raise EvaluationError("placement.slices requires stable physical residence")
    allocations = declared_regions(hw, workload, rules)
    tensors = workload.tensors()
    if shared is not None:
        allocations.update(shared.explicit)
        for name, layout in shared.explicit.items():
            if tensors[name].bytes != layout.extent:
                raise EvaluationError(f"{layout.field}: shared tensor {name!r} has {tensors[name].bytes:g} B "
                                      f"and its physical placement covers {layout.extent:g} B")
    group_sizes = defaultdict(int)
    for op in workload.ops:
        group_sizes[op.fusion_group] += 1
    for op in workload.ops:
        fused = (op.fusion_group is not None and group_sizes[op.fusion_group] > 1
                 and op.fusion_kind in (hw.fusion.patterns or ()))
        indexed = {(operand.index, operand.direction) for operand in op.vector_accesses}
        specified = {(span.tensor, span.direction) for span in op.ordered_spans}
        for index, access in enumerate(op.accesses):
            allocation = allocations.get(access.tensor.name)
            if allocation is None or (access.read_bytes == access.write_bytes == 0):
                continue
            if (fused or access.operand_bytes is not None
                or any(amount and (access.tensor.name, direction) not in specified
                       and (not op.vector_schedule or (amount != access.tensor.bytes and (index, direction) not in indexed))
                       for amount, direction in ((access.read_bytes, "read"), (access.write_bytes, "write")))):
                raise EvaluationError(f"{allocation.field}: {op.name!r} needs a typed vector address range or ordered_spans "
                                      f"to place {access.tensor.name!r} at explicit bank addresses")
    bind_addresses(allocations, tensors, start=shared.ends if shared is not None else None,
                   fixed=shared.explicit if shared is not None else ())
    return allocations


def has_slices(rules):
    return any(isinstance(rule, dict) and "slices" in rule for rule in (rules or ()))


def resident_regions(level, extent, layout=None):
    granule = level.access_granularity_bytes or 1
    if layout is None:
        layout = default_layout(level, extent)
    return {region: math.ceil(amount / granule) * granule
            for region, (_, amount) in layout.project(0, extent).items()}


def region_occupancy(hw, layouts, residency, reserved, peers=None):
    peers = peers or {}
    tiers = {item.tier for item in layouts.values()} | peers.keys()
    levels = {item.name: item for item in hw.memory if item.name in tiers}
    occupied = {name: list(peers.get(name, [float()] * region_count(level))) for name, level in levels.items()}
    for row in residency:
        level = levels.get(row.level)
        layout = layouts.get(row.tensor)
        if layout is not None and (level is None or row.level != layout.tier or row.charged_bytes != layout.extent):
            raise EvaluationError(f"{layout.field}: {row.tensor!r} must occupy {layout.extent:g} B in {layout.tier!r}")
        if level is None or not row.charged_bytes:
            continue
        # Ordinary objects use the installed stripe order. An addressed
        # allocation can instead concentrate its footprint on selected regions.
        for region, amount in resident_regions(level, row.charged_bytes, layout).items():
            occupied[row.level][region] += amount
    for name, level in levels.items():
        per_region = level_capacity(hw, level) / region_count(level)
        granule = level.access_granularity_bytes or 1
        reserve = math.ceil(reserved.get(name, 0.0) / (len(occupied[name]) * granule)) * granule
        for i, resident in enumerate(occupied[name]):
            if resident + reserve > per_region:
                region = "pseudochannel" if level.dram_timing else "region"
                raise CapacityError(f"placement.slices: {name!r} {region} {i} needs {resident + reserve:g} B; "
                                    f"the region has {per_region:g} B")
    return occupied


def region_traffic(level, access, layouts):
    slots = [dict() for _ in range(level.addressable_regions)]
    for name, traffic in access.items():
        layout = layouts.get(name)
        split = None
        if layout:
            split = defaultdict(LevelTraffic)
            for part in layout.traffic(traffic, name):
                split[part.pc].read_bytes += part.read_bytes
                split[part.pc].write_bytes += part.write_bytes
        for i, slot in enumerate(slots):
            if split is None:
                if traffic.staged:
                    granule = level.access_granularity_bytes or 1
                    slot[name] = LevelTraffic(
                        interleaved_payload(traffic.read_bytes, granule, len(slots), i, i + 1),
                        interleaved_payload(traffic.write_bytes, granule, len(slots), i, i + 1),
                        staged=True,
                    )
                    continue
                # Unknown co-traffic can contend with the selected region;
                # charge its full demand there to bound service conservatively.
                slot[name] = traffic
                continue
            slot[name] = split[i]
    return slots

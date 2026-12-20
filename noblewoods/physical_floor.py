"""Conditional service floors for a compiled workload and its physical paths."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from math import floor, inf, isclose, sqrt
from typing import Mapping

from noblewoods.dram_timing import (
    column_host_request_bytes, configured_pseudochannels, controller_burst_bytes, controller_command_ns,
    controller_data_port_ns, controller_issue_ns, controller_port_ns, host_request_links, request_packet_gaps,
    packet_header_bytes, request_transfer_links, untimed_request_bytes, whole_bursts,
)
from noblewoods.fixed_plan import UNCHANGED_RATE, array_service_multiplier
from noblewoods.marginal_trace import labelled, maximum, tracing
from noblewoods.ir import FORMAT_BITS
from noblewoods.mappers.base import (MATRIX_KINDS, _scope_multiplier, issue_rate, level_capacity, link_path,
                                     macs_of, operand_bytes)
from noblewoods.spec import parse_bytes

_BITS_PER_BYTE = 8
_HZ_PER_GHZ = 1e9
_SMITH = "Smith et al. (2017), Corollary 3.9, https://arxiv.org/abs/1702.02017"
_COLD_SCOPE = "One compiled stage call, per active rank, with the declared boundary credits."
_MEMBER_SCOPE = "One compiled operation, conditional on the stated input and output boundaries."
_BOUNDARY_FIELD = "options.floor_boundary"


@dataclass(frozen=True)
class Traffic:
    read_bytes: float = field(default_factory=float)
    write_bytes: float = field(default_factory=float)

    @property
    def total(self):
        return self.read_bytes + self.write_bytes

    def add(self, other):
        return Traffic(self.read_bytes + other.read_bytes, self.write_bytes + other.write_bytes)

    def maximum(self, other):
        return Traffic(max(self.read_bytes, other.read_bytes), max(self.write_bytes, other.write_bytes))

    def after_credit(self, credit):
        return Traffic(max(0.0, self.read_bytes - credit.read_bytes),
                       max(0.0, self.write_bytes - credit.write_bytes))


@dataclass(frozen=True)
class BoundaryCredit:
    compute_side: Traffic = Traffic()
    by_resource: dict[str, Traffic] = field(default_factory=dict)

    def validate_hardware(self, *hardware):
        if not self.by_resource:
            return
        names = set().union(*(boundary_resources(hw) for hw in hardware))
        for name, amount in self.by_resource.items():
            path = f"{_BOUNDARY_FIELD}.resources.{name}"
            if name not in names:
                choices = ", ".join(sorted(names)) or "none"
                raise ValueError(f"{path}: unknown physical resource. Choose from {choices}.")
            if name.startswith("intake:") and amount.write_bytes:
                raise ValueError(f"{path}.write_credit_bytes: no write traffic at the read-only logic intake")


def boundary_resources(hw):
    """Installed resources that can carry physical floor boundary traffic."""
    return ({f"memory:{level.name}" for level in hw.memory}
            | {f"link:{name}" for name in hw.links}
            | {f"intake:{unit.name}" for unit in hw.compute
               if unit.kind in MATRIX_KINDS and (unit.operand_ingress_bytes_per_s or unit.operand_ingress_bytes_per_s_by_format)
               and (unit.rate_ceiling_ghz or unit.hard_rate_ceiling)})


def boundary_credit(raw):
    """Read/write credits at the compute boundary and on explicitly named physical resources."""
    fields = {"read_credit_bytes", "write_credit_bytes"}
    label = _BOUNDARY_FIELD
    if not isinstance(raw, Mapping) or set(raw) - fields - {"resources"}:
        raise ValueError(f"{label} accepts read_credit_bytes, write_credit_bytes and resources")

    def directions(values, path):
        if not isinstance(values, Mapping) or set(values) - fields:
            raise ValueError(f"{path} must map read_credit_bytes and write_credit_bytes to byte counts")

        def amount(key):
            value = values.get(key, 0)
            if type(value) not in (int, float, str) or not 0 <= parse_bytes(value) < inf:
                raise ValueError(f"{path}.{key} must be a finite nonnegative byte count")
            return parse_bytes(value)

        return Traffic(amount("read_credit_bytes"), amount("write_credit_bytes"))

    resources = raw.get("resources", {})
    if not isinstance(resources, Mapping) or any(not isinstance(name, str) or ":" not in name for name in resources):
        raise ValueError(f"{label}.resources must map physical resource names to credit mappings")
    return BoundaryCredit(directions({k: v for k, v in raw.items() if k in fields}, label),
                          {name: directions(values, f"{label}.resources.{name}") for name, values in resources.items()})


@dataclass(frozen=True)
class Port:
    read_bytes_per_s: float | None = None
    write_bytes_per_s: float | None = None
    shared_bytes_per_s: float | None = None

    def direction(self, key):
        values = (getattr(self, key + "_bytes_per_s"), self.shared_bytes_per_s)
        return min((value for value in values if value is not None), default=None)

    @property
    def aggregate(self):
        read, write = self.direction("read"), self.direction("write")
        if read is None or write is None:
            return None
        return min(read + write, self.shared_bytes_per_s or inf)

    @property
    def copy_rate(self):
        """Payload rate when each byte needs a read and a write on this resource."""
        limits = (self.direction("read"), self.direction("write"),
                  self.shared_bytes_per_s / len(("read", "write")) if self.shared_bytes_per_s else None)
        return min((rate for rate in limits if rate is not None), default=None)


def _resource_rows(name, port, gross, net, *, commands_only=False):
    domains = (
        ("read", gross.read_bytes, net.read_bytes, port.direction("read")),
        ("write", gross.write_bytes, net.write_bytes, port.direction("write")),
        ("shared", gross.total, net.total, port.shared_bytes_per_s),
    )
    return {
        f"{name}:{direction}": {
            "resource": name, "direction": direction, "required_work": need, "charged_work": charged,
            "boundary_credit": need - charged, "work_unit": "B", "ceiling_per_s": rate,
            "seconds": charged / rate if rate else None,
            **({"carries": "commands"} if commands_only else {}),
        }
        for direction, need, charged, rate in domains
        if need and (direction != "shared" or rate)
    }


def _memory_port(hw, level):
    # A package-wide store may contribute its entire port and capacity to a single rank.
    multiplier = (_scope_multiplier(hw, level) if level.scope == "per_unit" else 1)
    shared = level.shared_ceiling_bytes_per_s
    if shared is None and level.dram_timing:
        shared = level.bandwidth_bytes_per_s  # The data pins carry reads and writes at the rated transfer frequency.
    read = level.read_ceiling_bytes_per_s
    issue = max(controller_issue_ns(level), controller_command_ns(level), controller_data_port_ns(level))
    if issue and level.dram_timing:
        record = level.dram_timing
        org = record["organization"]
        data_rate = configured_pseudochannels(record) * org["burst_bytes"] * _HZ_PER_GHZ
        shared = min(shared, data_rate / issue)
        if (credit := controller_port_ns(level)) > issue:
            credit_rate = data_rate / credit
            read = min(credit_rate, read) if read is not None else credit_rate
    return Port(*(rate * multiplier if rate is not None else None for rate in
                  (read, level.write_ceiling_bytes_per_s, shared)))


def _link_port(hw, name):
    link = hw.link(name)
    rate = link.bandwidth_bytes_per_s or None
    branches = hw.meta.get("floorplan_branches", {}).get(name)
    if branches:
        # The floor assumes the best possible placement of a divisible demand.
        # Each source group can use its own lanes. A balanced-stripe rate is
        # not an upper bound when one source can satisfy the entire access.
        sources = [source for branch in branches for source in branch.get("sources", (branch,))]
        rates = [source.get("bandwidth_bytes_per_s", source.get("source_supply_bytes_per_s"))
                 for source in sources]
        rate = sum(rates) if all(r is not None for r in rates) else None
    # A lane rate alone makes no claim about whether the two directions share a port.
    return Port(read_bytes_per_s=rate, write_bytes_per_s=rate,
                shared_bytes_per_s=rate if link.shared_directions else None)


def _total(accesses):
    total = Traffic()
    for access in accesses:
        total = total.add(access)
    return total


def _command_bytes(level, access, granule):
    """Command bytes of one access, in whole commands as the timed route issues them."""
    flit = (level.controller_pipeline or {}).get("request_bytes", 0)
    if controller_burst_bytes(level):
        # Each direction moves whole bursts, one request per burst.
        return flit * sum(whole_bursts(volume, granule) for volume in (access.read_bytes, access.write_bytes))
    # Column-command tiers issue one command per read unit or write burst; other tiers one per read granule.
    return untimed_request_bytes(level, access.read_bytes, (), access.write_bytes)


def _movement(hw, direct, staged, credit):
    """Series routes can stream concurrently. A repeated hop for one origin is charged once.

    ``direct`` and ``staged`` map a home tier to its independently addressed accesses.
    """
    resources = defaultdict(Traffic)
    staging_copies = defaultdict(Traffic)
    caps = {}
    levels = {level.name: level for level in hw.memory}
    memory_topology = hw.meta.get("fabric", {}).get("memory", {})
    track_commands = credit == BoundaryCredit()
    payload = set()
    gaps = defaultdict(set)

    def add(key, amount, port, copy=Traffic(), *, commands=False):
        resources[key] = resources[key].add(amount)
        staging_copies[key] = staging_copies[key].add(copy)
        caps[key] = port
        if not commands:
            payload.add(key)

    def add_commands(level, accesses, *, staging=False):
        # A partially filled transaction still needs a whole command, per access.
        # Whole-access command work is a lower bound on panel-by-panel rounding.
        timed_bursts = controller_burst_bytes(level)
        granule = timed_bursts or level.access_granularity_bytes
        if not granule:
            return
        links = request_transfer_links(level)
        if staging and not timed_bursts:
            gap = memory_topology.get(level.name, {}).get("sram_gap")
            links = (gap,) if gap else ()
        command = sum(_command_bytes(level, access, granule) for access in accesses)
        if command:
            for link in links:
                add(f"link:{link}", Traffic(write_bytes=command), _link_port(hw, link), commands=True)
        # Column-command tiers also carry host request packets: one per read granule, or one per
        # read response packet on a framed hop.
        for link in () if staging else host_request_links(level):
            if host := sum(column_host_request_bytes(level, access.read_bytes, link=hw.link(link))
                           for access in accesses):
                add(f"link:{link}", Traffic(write_bytes=host), _link_port(hw, link), commands=True)
        if staging:
            return
        # Without a stated packet the request work on its hops is unknown, not zero.
        for gap, hops in request_packet_gaps(level, *(sum(getattr(access, key) for access in accesses)
                                                      for key in ("read_bytes", "write_bytes")), hw.links).items():
            for link in hops:
                gaps[f"link:{link}"].add(gap)
            gaps[f"memory:{level.name}"].add(gap)

    for name, accesses in direct.items():
        home = levels[name]
        demand = _total(accesses)
        add(f"memory:{name}", demand, _memory_port(hw, home))
        if track_commands:
            add_commands(home, accesses)
        wire = {link: (demand, Traffic(), accesses) for link in link_path(home)}
        if name in staged:
            for stage in dict.fromkeys(home.staged_through or ()):
                # Only the directions that pass the staging tier visit it.
                visits = tuple(Traffic(passed, passed) for access in staged[name]
                               if (passed := home.staged_payload(stage, access.read_bytes, access.write_bytes)))
                if not visits:
                    continue
                directions = home.staging_directions.get(stage, ("read", "write"))
                copy = _total(Traffic(access.read_bytes if "read" in directions else 0.0,
                                      access.write_bytes if "write" in directions else 0.0)
                              for access in staged[name])
                # Every resident staging action needs an array write and a later array read.
                both = _total(visits)
                level = levels[stage]
                add(f"memory:{stage}", both, _memory_port(hw, level), copy)
                if track_commands:
                    add_commands(level, visits, staging=True)
                if not hw.capabilities.directional_serial_links:
                    for link in link_path(level):
                        wire.setdefault(link, (both, copy, visits))
        for link, (amount, copy, carried) in wire.items():
            # A framed hop also carries one header per packet of each access in each direction.
            amount = _total((amount, *(Traffic(*packet_header_bytes(hw.link(link), access)) for access in carried)))
            add(f"link:{link}", amount, _link_port(hw, link), copy)
    rows = {}
    for name, amount in resources.items():
        # Charge the call-wide credit once per physical resource. A skipped staging copy
        # may have saved a visit in the opposite physical direction as well.
        warm = credit.compute_side
        copies = staging_copies[name]
        allowance = Traffic(warm.read_bytes + min(warm.write_bytes, copies.write_bytes),
                            warm.write_bytes + min(warm.read_bytes, copies.read_bytes))
        paid = allowance.add(credit.by_resource.get(name, Traffic()))
        rows.update(_resource_rows(name, caps[name], amount, amount.after_credit(paid),
                                   commands_only=name not in payload))
    for row in rows.values():
        resource = row["resource"]
        if resource.startswith("link:") and row["ceiling_per_s"] is None:
            # A hop without a stated rate bounds nothing. Its service time is open, not zero.
            gaps[resource].add(f"links.{resource.removeprefix('link:')}.bandwidth")
        if missing := gaps.get(resource):
            row["missing"] = sorted(missing)
    return rows


def _limiting(resources, times):
    """The slowest resource and the other ports that take exactly as long. Ports keep the order in
    which the route added them (memory arrays before their links); links that carry only commands
    follow every payload port."""
    if not times:
        return None, []
    slowest = max(times.values())
    tied = [key for key, time in times.items() if isclose(time, slowest, rel_tol=1e-12)]
    first, *others = sorted(tied, key=lambda key: resources[key].get("carries") == "commands")
    # Another direction of the same port is the same binding; name each other port once.
    named = {resources[first].get("resource", first)}
    distinct = []
    for key in others:
        port = resources[key].get("resource", key)
        if port not in named:
            named.add(port)
            distinct.append(key)
    return first, distinct


def summarize(resources, *, scope):
    times = {key: row["seconds"] for key, row in resources.items() if row["seconds"] is not None}
    limit, tied = _limiting(resources, times)
    seconds = times[limit] if limit else None
    if times and tracing():
        seconds = maximum(labelled(labelled(time, name), resources[name].get("operation") or name)
                          for name, time in times.items())
    binding = limit if limit and times[limit] > 0 else None
    # A resource whose work lacks a stated input bounds the floor only from below.
    missing = sorted({field for row in resources.values() for field in row.get("missing", ())})
    return {"scope": scope, "seconds": seconds, "limiting_resource": binding,
            **({"tied_resources": tied} if binding and tied else {}), "resources": resources,
            **({"missing": missing} if missing else {})}


def transfer_memory_floor(hw, copies):
    """Service floor for a timed, materialized buffer copy. The caller supplies per-rank bytes."""
    direct = {tier: tuple(Traffic(t.read_bytes, t.write_bytes) for t in tensors.values())
              for tier, tensors in copies.items()}
    return _movement(hw, direct, direct, BoundaryCredit())


def resident_copy_floor(hw, report, copies, *, writes):
    """Price each validated copy's busiest-rank requirement at its resident home."""
    homes = {record.tensor: record.level for record in report.residency if not record.is_transient}
    resources = {}
    for copy in copies:
        size = copy.bytes_per_copy * copy.max_copies_per_rank
        demand = Traffic(write_bytes=size) if writes else Traffic(read_bytes=size)
        # Separate copy maxima need not occur on the same rank.
        merge_resource_max(resources, transfer_memory_floor(hw, {homes[copy.tensor]: {copy.tensor: demand}}))
    return resources


def directed_transfer_resource(name, traffic, rate, *, direction="send"):
    sent = Traffic(write_bytes=traffic)
    rows = _resource_rows(name, Port(write_bytes_per_s=rate), sent, sent)
    return {f"{name}:{direction}": {**row, "direction": direction} for row in rows.values()}


def _installed_capacity(hw, level):
    return level.capacity_bytes if level.scope == "per_package" else level_capacity(hw, level)


def _word_width(fmt):
    bits = FORMAT_BITS.get(fmt)
    return bits / _BITS_PER_BYTE if bits and bits.is_integer() else None


def _gemm_word(op, unit, effective):
    """Recognize the IR's single, full classical product with disjoint complete arrays."""
    if (op.kind != "matmul" or op.count != 1 or not min(op.m, op.n, op.k) > 0 or
            macs_of(op) != op.m * op.n * op.k or len(op.accesses) != len(("A", "B", "C")) or
            len({a.tensor.name for a in op.accesses}) != len(op.accesses) or
            unit.kind not in MATRIX_KINDS or effective.compute_fmt != op.compute_fmt or
            op.compute_fmt not in (unit.macs_per_s or unit.macs_per_pe_per_cycle)):
        return None
    reads, writes, words = [], [], []
    for a in op.accesses:
        word = _word_width(a.tensor.fmt)
        if word is None or a.operand_bytes is not None:
            return None
        if a.read_bytes == a.tensor.bytes and not a.write_bytes and a.tensor.fmt == op.compute_fmt:
            reads.append(a.read_bytes / word)
        elif a.write_bytes == a.tensor.bytes and not a.read_bytes:
            writes.append(a.write_bytes / word)
        else:
            return None
        words.append(word)
    accum = _word_width(unit.accumulator_fmt.get(op.compute_fmt))
    if accum and sorted(reads) == sorted((op.m * op.k, op.k * op.n)) and writes == [op.m * op.n]:
        return min(*words, accum)
    return None


def _gemm_io(hw, op, homes, word, staging):
    """All slower stores, including any spill target, must cross the candidate port."""
    fast = hw.meta.get("fabric", {}).get("logic", {}).get("unlisted_fast_state_bytes")
    if fast is None:
        return {}
    floors = {}
    for pos, level in enumerate(hw.memory):
        slow = hw.memory[pos:]
        otherwise = slow[1:]
        # Operand reads and the output write must both pass the candidate.
        cut = all(staging and level.name in other.stages("read") and level.name in other.stages("write")
                  for other in otherwise)
        capacity = floor(fast / word)
        rate = _memory_port(hw, level).aggregate
        if capacity and rate and cut and {home.name for home in homes.values()} <= {m.name for m in slow}:
            # Smith Corollary 3.9 grants an incomplete read phase of 2S and S live outputs.
            reads_less_last_phase = 2 * (op.m * op.n * op.k / sqrt(capacity) - capacity)
            io_bytes = max(0.0, word * (reads_less_last_phase - capacity))
            key = f"memory:{level.name}:gemm_io"
            floors[key] = {
                "resource": f"memory:{level.name}", "direction": "aggregate", "required_work": io_bytes,
                "charged_work": io_bytes, "boundary_credit": float(), "work_unit": "B", "ceiling_per_s": rate,
                "seconds": io_bytes / rate, "fast_state_upper_bytes": fast, "fast_words": capacity,
                "word_bytes": word, "source": _SMITH,
            }
        fast += _installed_capacity(hw, level)
    return floors


def _arithmetic(op, effective, unit, array_scale):
    """Count routed useful work using the hard issue rate, without instruction-shape assumptions."""
    if unit.rate_ceiling_ghz is None and not unit.hard_rate_ceiling:
        return {}
    clock = 1 if unit.direct_rate else unit.rate_ceiling_ghz * _HZ_PER_GHZ
    matrix = op.kind == "matmul" and unit.kind in MATRIX_KINDS
    emulation = (unit.emulates.get(op.compute_fmt)
                 if matrix and op.compute_fmt != effective.compute_fmt else None)
    passes = emulation["passes"] if emulation else 1
    route = ("materialized BF16 residual product" if op.matrix_emulated_format else
             "cross-fold accumulation" if op.kind == "matmul" and effective.kind == "vector" else
             "declared emulation" if emulation else
             "format substitution" if op.compute_fmt != effective.compute_fmt else "native")
    if matrix:
        rate = (unit if unit.direct_rate else replace(unit, freq_ghz=unit.rate_ceiling_ghz)).peak_macs_per_s(
            effective.compute_fmt)
        work = [("mac", macs_of(effective), rate * array_scale, "MAC")]
    else:
        if unit.vector_instructions:
            from noblewoods.vector import expand

            kinds = expand(effective, unit)
        else:
            kinds = ({"fma": macs_of(effective)} if op.kind == "matmul" else
                     effective.vector_ops or {"flop": effective.flops})
        work = [(kind, count, (issue_rate(unit, kind, effective.compute_fmt) or 0) * unit.count * clock,
                 "FLOP" if kind == "flop" else "element-op") for kind, count in kinds.items()]
    if unit.vector_resources and not matrix:
        group_work = {}
        for instruction, count, rate, _ in work:
            resource = unit.vector_resources[instruction]
            capacity = unit.vector_resource_width[resource] * unit.count * clock
            group_work[resource] = group_work.get(resource, 0.0) + count * capacity / rate
        work += [(f"{group}_issue", count, unit.vector_resource_width[group] * unit.count * clock,
                  "lane-cycle") for group, count in group_work.items()]
    return {
        f"compute:{unit.name}:{kind}": {
            "resource": f"compute:{unit.name}", "direction": kind, "required_work": count, "charged_work": count,
            "boundary_credit": float(), "work_unit": work_unit, "ceiling_per_s": rate, "seconds": count / rate,
            "requested_format": op.matrix_emulated_format or op.compute_fmt, "execution_format": effective.compute_fmt,
            "accumulator_format": unit.accumulator_fmt.get(effective.compute_fmt), "precision_route": route,
            "passes": passes, "clock_ceiling_ghz": unit.rate_ceiling_ghz, "instances": unit.count,
            "contract": ("Executes the declared passes in the execution format. Numerical equivalence depends on the recipe."
                         if emulation else "Runs the compiled work in the execution format."),
        }
        for kind, count, rate, work_unit in work if count > 0 and rate > 0
    }


class MappingArithmeticFloor:
    """Accumulate useful work on installed issue resources and hard array targets."""

    def __init__(self):
        self.resources = {}

    def record(self, hw, op, routes, array_slot):
        for unit, effective in routes:
            scale = array_service_multiplier(hw, unit.name)
            for key, row in _arithmetic(op, effective, unit, scale).items():
                self._charge(key, row, row["ceiling_per_s"])
                if array_slot is not None and row["work_unit"] == "MAC" and unit.kind in MATRIX_KINDS:
                    slot = f"compute:{unit.name}:array/{array_slot}:{row['direction']}"
                    self._charge(slot, row, row["ceiling_per_s"] / unit.count)

    def _charge(self, key, obligation, rate):
        row = self.resources.setdefault(key, {"required_work": float(), "ceiling_per_s": rate,
                                               "seconds": float(), "work_unit": obligation["work_unit"]})
        work = obligation["required_work"]
        row["required_work"] += work
        row["seconds"] += work / rate
        if row["ceiling_per_s"] != rate:
            row["ceiling_per_s"] = None

    @property
    def seconds(self):
        return max((row["seconds"] for row in self.resources.values()), default=float())


def _operand_word_time(hw, home, direction, word, staging):
    """Minimum passage time, using full installed directional rates and ideal streaming."""
    rates = [_memory_port(hw, home).direction(direction)]
    rates.extend(_link_port(hw, link).direction(direction) for link in link_path(home))
    if staging:
        for name in home.stages(direction):
            buffer = next(level for level in hw.memory if level.name == name)
            # A first word must visit this store in each direction. Do not
            # double its minimum by assuming the two visits cannot overlap.
            port = _memory_port(hw, buffer)
            rates.extend((port.direction("read"), port.direction("write")))
            rates.extend(_link_port(hw, link).direction(direction) for link in link_path(buffer))
    return max((word / rate for rate in rates if rate), default=float())


def ordered_extents(op):
    """Lower bounds on distinct bytes, without expanding affine progressions."""
    unique = {}
    for span in op.ordered_spans:
        key = span.tensor, span.direction
        count = span.size_bytes + (span.count - 1) * min(abs(span.stride_bytes), span.size_bytes)
        # Spans can overlap. Each progression alone supplies a valid bound on the union.
        unique[key] = max(unique.get(key, 0), count)
    return unique


class Boundaries:
    """Anonymous byte extents can overlap across operations. Retain their maximum per tensor."""

    def __init__(self):
        self.extents = {}
        self.staged = {}
        self.bypasses = {}
        self.produced = set()

    def record(self, op, homes, internal, conditional, staging):
        extents = ordered_extents(op)
        for j, a in enumerate(op.accesses):
            tensor = a.tensor
            if j in internal or tensor.name in conditional:
                continue
            read = min(tensor.bytes, a.read_bytes) if tensor.name not in self.produced else 0.0
            if op.kind == "gather" and op.gather_rows and op.gather_row_bytes and not tensor.address_index:
                read = min(read, op.gather_row_bytes)
            write = min(tensor.bytes, a.write_bytes)
            read = min(read, extents.get((tensor.name, "read"), read))
            write = min(write, extents.get((tensor.name, "write"), write))
            if read or write:
                key = homes[tensor.name].name, tensor.name
                amount = Traffic(read, write)
                self.extents[key] = self.extents.get(key, Traffic()).maximum(amount)
                if staging:
                    self.staged[key] = self.staged.get(key, Traffic()).maximum(amount)
                else:
                    self.bypasses[key] = self.bypasses.get(key, Traffic()).maximum(amount)
        self.produced.update(a.tensor.name for a in op.accesses if a.write_bytes)

    def resources(self, hw, credit):
        direct, staged = defaultdict(tuple), defaultdict(tuple)
        for (level, name), amount in self.extents.items():
            direct[level] += (amount,)
            # Anonymous extents may overlap with a path that can bypass the staging tier.
            copy = self.staged.get((level, name), Traffic()).after_credit(self.bypasses.get((level, name), Traffic()))
            if copy.total:
                staged[level] += (copy,)
        return _movement(hw, direct, staged, credit)


def merge_resource_max(resources, candidates):
    for key, row in candidates.items():
        old = resources.get(key)
        if old is None or (row["seconds"] or 0) > (old["seconds"] or 0):
            resources[key] = row


class StageFloor:
    """Accumulate floors from the evaluator's chosen homes and execution routes."""

    def __init__(self, hw, wl, credit, *, ranks, staging, expert_aliases, warm_tensors=()):
        credit.validate_hardware(hw)
        self.hw = hw
        self.credit = credit
        self.boundaries = Boundaries()
        self.warm_tensors = frozenset(warm_tensors)
        self.cache_backings = {level.cache["next_tier"] for level in hw.memory if level.kind == "cache"}
        self.possibly_warm = set(self.warm_tensors)
        self.boundaries.produced.update(self.warm_tensors)
        self.members = {}
        self.limits = {}
        self.write_credits = {name for name, amount in credit.by_resource.items() if amount.write_bytes}
        self.writers = Counter(a.tensor.name for op in wl.ops for a in op.accesses if a.write_bytes)
        self.conditional = set(wl.meta.get("expert_banks", {})) | set(expert_aliases)
        self.modeled_work = bool(wl.meta.get("moe_gemms") or self.conditional or any(
            stage.get("routing_estimate") for stage in wl.meta.get("pipeline_stages", ())))
        self.cut_available = (ranks == 1 and not hw.meta.get("fabric", {}).get("wafer_stitch"))
        self.staging = staging
        self.paths = {}
        self.rings = {}

    def record(self, op, homes, internal, routes, *, staging, member_summary=True):
        causal_candidate = (op.kind == "matmul" and len(routes) == 1 and not internal
                            and not self.credit.compute_side.total
                            and not any(a.tensor.name in self.conditional or
                                        (a.read_bytes and a.tensor.name in self.boundaries.produced)
                                        for a in op.accesses))
        movement = {}
        if member_summary or causal_candidate:
            member = Boundaries()
            member.produced.update(self.possibly_warm)
            member.record(op, homes, internal, self.conditional, staging)
            movement = member.resources(self.hw, self.credit)
        self.boundaries.record(op, homes, internal, self.conditional, staging)
        resources = {}
        for unit, effective in routes:
            if not any(a.tensor.name in self.conditional for a in op.accesses):
                merge_resource_max(resources, _arithmetic(
                    op, effective, unit, array_service_multiplier(self.hw, unit.name)))
            self._weight_paths(op, homes, unit, effective, internal, staging, resources)
        capacity = self._capacity(op, homes, internal, routes, staging)
        resources.update(capacity)
        if causal_candidate:
            resources.update(self._causal_gemm(op, homes, internal, routes, staging, movement))
        merge_resource_max(self.limits, {key: {**row, "operation": op.name} for key, row in resources.items()})
        if member_summary:
            self.members[op.name] = self._summary({**movement, **resources}, _MEMBER_SCOPE)
        self.possibly_warm.update(a.tensor.name for a in op.accesses
                                  if (a.read_bytes or a.write_bytes) and homes[a.tensor.name].name in self.cache_backings)

    def record_collective(self, operation, paths):
        """Use the routed wave ledger's serialization and causal route lower bounds."""
        bounds = {f"collective:{name}:{kind}": {
            "resource": name, "direction": kind, "required_work": seconds, "charged_work": seconds,
            "boundary_credit": float(), "work_unit": "s", "ceiling_per_s": None, "seconds": seconds,
        } for name, path in paths.items() for kind, seconds in (
            ("busiest-resource", path["busiest_resource_seconds_per_collective"]),
            ("causal-route", path["max_level_route_seconds_per_wave"]),
        ) if seconds}
        if operation in self.members:
            member = self.members[operation]["resources"]
            self.members[operation] = self._summary({**member, **bounds}, _MEMBER_SCOPE)
        merge_resource_max(self.limits, {name: {**row, "operation": operation} for name, row in bounds.items()})

    def _causal_gemm(self, op, homes, internal, routes, staging, movement):
        # Even a partial credit could already cover the first input or last
        # output word. General movement rows still apply with their credits.
        if (len(routes) != 1 or internal or self.credit.compute_side.total or
                any(row["boundary_credit"] for row in movement.values()) or
                any(a.tensor.name in self.conditional or a.tensor.name in self.possibly_warm or
                    (a.read_bytes and a.tensor.name in self.boundaries.produced) for a in op.accesses)):
            return {}
        unit, effective = routes[0]
        if self.credit.by_resource.get(f"intake:{unit.name}", Traffic()).read_bytes:
            return {}
        if not _gemm_word(op, unit, effective):
            return {}
        arithmetic = _arithmetic(op, effective, unit, array_service_multiplier(self.hw, unit.name)).get(f"compute:{unit.name}:mac")
        if not arithmetic:
            return {}
        reads, writes = [], []
        for access in op.accesses:
            direction = "read" if access.read_bytes else "write"
            period = _operand_word_time(self.hw, homes[access.tensor.name], direction,
                                        _word_width(access.tensor.fmt), self.staging and staging)
            (reads if access.read_bytes else writes).append(period)
        ready = max(reads)
        release = ready + arithmetic["seconds"]
        seconds = release + max(writes)
        return {f"causal:{unit.name}": {"resource": f"compute:{unit.name}", "direction": "causal",
                "required_work": arithmetic["required_work"], "charged_work": arithmetic["charged_work"],
                "boundary_credit": float(), "work_unit": "MAC",
                "ceiling_per_s": arithmetic["required_work"] / seconds, "seconds": seconds,
                "first_operand_not_before_s": ready, "last_result_release_not_before_s": release,
                "terminal_word_service_s": max(writes),
                "scope": "Independent classical product with cold inputs and a materialized output."}}

    def _capacity(self, op, homes, internal, routes, staging):
        if (not self.cut_available or op.ordered_spans or len(routes) != 1 or internal or self.credit.compute_side.write_bytes or
                any(a.tensor.name in self.conditional or a.tensor.name in self.possibly_warm
                    or self.writers[a.tensor.name] != bool(a.write_bytes)
                    for a in op.accesses)):
            return {}
        unit, effective = routes[0]
        word = _gemm_word(op, unit, effective)
        if not word:
            return {}
        staging = self.staging and staging
        if self.write_credits:
            output = next(a for a in op.accesses if a.write_bytes)
            writes = {homes[output.tensor.name].name: (Traffic(write_bytes=output.write_bytes),)}
            output_path = _movement(self.hw, writes, writes if staging else {}, BoundaryCredit())
            if any(row["direction"] == "write" and row["resource"] in self.write_credits
                   for row in output_path.values()):
                return {}
        return _gemm_io(self.hw, op, homes, word, staging)

    def _weight_paths(self, op, homes, unit, effective, internal, staging, resources):
        ingress = unit.operand_ingress(effective.compute_fmt)
        if (op.kind != "matmul" or unit.kind not in MATRIX_KINDS or not ingress
                or not (unit.rate_ceiling_ghz or unit.hard_rate_ceiling)):
            return
        ports = self.hw.meta.get("fabric", {}).get("logic", {}).get("ingress", {})
        rated = ports.get("peak_bytes_per_s", {}).get(effective.compute_fmt)
        scales = self.hw.meta.get("operand_intake_rate_multipliers", {})
        rate = rated * scales.get(unit.name, UNCHANGED_RATE) if rated else ingress
        if not unit.direct_rate:
            rate *= unit.rate_ceiling_ghz / unit.freq_ghz
        tier_bytes = defaultdict(dict)
        for i, a in enumerate(op.accesses):
            if (i not in internal and a.read_bytes and a.tensor.cls == "weight" and
                    a.tensor.fmt == effective.compute_fmt and a.tensor.name not in self.conditional):
                entry = tier_bytes[homes[a.tensor.name].name]
                entry[a.tensor.name] = max(entry.get(a.tensor.name, 0.0), min(a.read_bytes, a.tensor.bytes))
        total = (sum(operand_bytes(a) for i, a in enumerate(op.accesses)
                     if i not in internal and a.tensor.name not in self.conditional)
                 if unit.direct_rate else sum(sum(values.values()) for values in tier_bytes.values()))
        if not total:
            return
        key = f"intake:{unit.name}"
        demand = Traffic(read_bytes=total)
        paid = self.credit.compute_side.add(self.credit.by_resource.get(key, Traffic()))
        resources.update(_resource_rows(key, Port(read_bytes_per_s=rate), demand, demand.after_credit(paid)))
        for name, values in tier_bytes.items():
            values = {tensor: size for tensor, size in values.items() if tensor not in self.possibly_warm}
            if not values:
                continue
            label = (name, unit.name, effective.compute_fmt, staging)
            input_bytes = sum(values.values())
            if label in self.paths and input_bytes <= self.paths[label]["input_bytes"]:
                continue
            home = next(level for level in self.hw.memory if level.name == name)
            supply = _memory_port(self.hw, home).direction("read")
            rates = {f"memory:{name}": supply, key: rate}
            for link in link_path(home):
                rates[f"link:{link}"] = _link_port(self.hw, link).direction("read")
            if staging:
                for stage in home.stages("read"):
                    tier = next(level for level in self.hw.memory if level.name == stage)
                    rates[f"memory:{stage}"] = _memory_port(self.hw, tier).copy_rate
                    for link in link_path(tier):
                        rates.setdefault(f"link:{link}", _link_port(self.hw, link).copy_rate)
            known = {resource: ceiling for resource, ceiling in rates.items() if ceiling is not None}
            tier = self.hw.meta.get("rate_description", {}).get("memory", {}).get(name, {})
            complete = (not tier or tier.get("path_complete")) and len(known) == len(rates)
            binding = min(known, key=known.get) if complete else None
            self.paths[label] = {
                "home": name, "unit": unit.name, "format": effective.compute_fmt, "staging": staging,
                "installed_supply_bytes_per_s": supply, "logic_intake_bytes_per_s": rate,
                "effective_bytes_per_s": known.get(binding), "limiting_resource": binding,
                "route_bytes_per_s": rates, "input_bytes": input_bytes,
            }
            if self.hw.meta.get("floorplan_branches"):
                self.paths[label]["rate_scope"] = "optimistic floor ceiling with freely divisible branch traffic"

    def record_ring_round(self, name, sequence, round_cost):
        """Charge the declared serialization for every dependent transport round."""
        path = round_cost.path.name
        demand = round_cost.injection_bytes
        seconds = round_cost.serialization_s
        resources = self.members[name]["resources"]
        resources.update(directed_transfer_resource(f"link:{path}", demand, demand / seconds))
        self.members[name] = self._summary(resources, _MEMBER_SCOPE)
        row = self.rings.setdefault(sequence, {"resource": "gradient ring", "direction": "serial",
                                               "required_work": float(), "charged_work": float(),
                                               "boundary_credit": float(), "work_unit": "B",
                                               "seconds": float(), "paths": []})
        row["required_work"] += demand
        row["charged_work"] += demand
        row["seconds"] += seconds
        row["ceiling_per_s"] = row["charged_work"] / row["seconds"]
        if path not in row["paths"]:
            row["paths"].append(path)

    def result(self, cache=None):
        resources = self.boundaries.resources(self.hw, self.credit)
        resources.update(self.limits)
        resources.update({f"transport:{name}": row for name, row in self.rings.items()})
        if cache is not None:
            resources.update(cache.port_floor())
        result = self._summary(resources, _COLD_SCOPE)
        result["boundary_credits"] = asdict(self.credit)
        result["boundary_policy"] = {"inputs": "Declared cold input extents at their assigned homes.",
                                     "outputs": "Declared materialized writes at their assigned homes."}
        if self.warm_tensors:
            result["boundary_policy"]["inputs"] = (
                "Cold input extents except objects possibly served by the preceding call's retained cache state.")
        result["arithmetic_scope"] = "Largest single-operation obligation per unit and operation class."
        result["weight_delivery"] = [self.paths[key] for key in sorted(self.paths)]
        if not any(row["direction"] == "aggregate" for row in self.limits.values()):
            result["gemm_io_reason"] = ("Declare an upper bound on unlisted fast storage and use a complete cut for "
                                       "a native dense GEMM with independent inputs and committed output.")
        return result

    def _summary(self, resources, scope):
        result = summarize(resources, scope=scope)
        if self.modeled_work:
            result.update({"scope": scope + " Conditional on the compiled routing estimates.",
                           "time_unit": "modeled call", "conditional_workload": True})
        return result

    def kernel(self, names):
        members = {name: self.members[name] for name in names if name in self.members}
        if len(members) == 1:
            return next(iter(members.values()))
        return {"members": members} if members else None

"""Conditional service floors for a compiled workload and its physical paths."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from math import floor, inf, sqrt
from typing import Mapping

from noblewoods.ir import FORMAT_BITS
from noblewoods.mappers.base import MATRIX_KINDS, class_value, level_bandwidth, level_capacity, link_path, macs_of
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
               if unit.kind in MATRIX_KINDS and unit.operand_ingress_bytes_per_s and unit.rate_ceiling_ghz})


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


def _resource_rows(name, port, gross, net):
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
        }
        for direction, need, charged, rate in domains
        if need and (direction != "shared" or rate)
    }


def _memory_port(hw, level):
    # A package-wide store may contribute its entire port and capacity to a single rank.
    multiplier = (level_bandwidth(hw, level) / level.bandwidth_bytes_per_s if level.scope == "per_unit" else 1)
    shared = level.shared_ceiling_bytes_per_s
    if shared is None and level.dram_timing:
        shared = level.bandwidth_bytes_per_s  # The data pins carry reads and writes at the rated transfer frequency.
    return Port(*(rate * multiplier if rate is not None else None for rate in
                  (level.read_ceiling_bytes_per_s, level.write_ceiling_bytes_per_s, shared)))


def _link_port(hw, name):
    link = hw.link(name)
    rate = link.bandwidth_bytes_per_s or None
    # A lane rate alone makes no claim about whether the two directions share a port.
    return Port(read_bytes_per_s=rate, write_bytes_per_s=rate,
                shared_bytes_per_s=rate if link.shared_directions else None)


def _movement(hw, direct, staged, credit):
    """Series routes can stream concurrently. A repeated hop for one origin is charged once."""
    resources = defaultdict(Traffic)
    staging_copies = defaultdict(Traffic)
    caps = {}
    levels = {level.name: level for level in hw.memory}

    def add(key, amount, port, copy=Traffic()):
        resources[key] = resources[key].add(amount)
        staging_copies[key] = staging_copies[key].add(copy)
        caps[key] = port

    for name, demand in direct.items():
        home = levels[name]
        add(f"memory:{name}", demand, _memory_port(hw, home))
        wire = {link: (demand, Traffic()) for link in link_path(home)}
        if name in staged:
            copy = staged[name]
            # Every resident staging action needs an array write and a later array read.
            both = Traffic(copy.total, copy.total)
            for stage in dict.fromkeys(home.staged_through or ()):
                level = levels[stage]
                add(f"memory:{stage}", both, _memory_port(hw, level), copy)
                for link in link_path(level):
                    wire.setdefault(link, (both, copy))
        for link, (amount, copy) in wire.items():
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
        rows.update(_resource_rows(name, caps[name], amount, amount.after_credit(paid)))
    return rows


def summarize(resources, *, scope):
    times = {key: row["seconds"] for key, row in resources.items() if row["seconds"] is not None}
    limit = max(times, key=times.get, default=None)
    return {"scope": scope, "seconds": times[limit] if limit else None,
            "limiting_resource": limit if limit and times[limit] > 0 else None, "resources": resources}


def transfer_memory_floor(hw, copies):
    """Service floor for a timed, materialized buffer copy. The caller supplies per-rank bytes."""
    direct = {tier: Traffic(sum(t.read_bytes for t in tensors.values()), sum(t.write_bytes for t in tensors.values()))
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


def directed_transfer_resource(name, traffic, rate):
    sent = Traffic(write_bytes=traffic)
    rows = _resource_rows(name, Port(write_bytes_per_s=rate), sent, sent)
    return {f"{name}:send": {**row, "direction": "send"} for row in rows.values()}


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
            op.compute_fmt not in unit.macs_per_pe_per_cycle):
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
        cut = all(staging and level.name in (other.staged_through or ()) for other in otherwise)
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


def _arithmetic(op, effective, unit):
    """Count routed useful work using the hard issue rate, without instruction-shape assumptions."""
    if unit.rate_ceiling_ghz is None:
        return {}
    clock = unit.rate_ceiling_ghz * _HZ_PER_GHZ
    matrix = op.kind == "matmul" and unit.kind in MATRIX_KINDS
    emulation = (unit.emulates.get(op.compute_fmt)
                 if matrix and op.compute_fmt != effective.compute_fmt else None)
    passes = emulation["passes"] if emulation else 1
    route = ("declared emulation" if emulation else
             "format substitution" if op.compute_fmt != effective.compute_fmt else "native")
    if matrix:
        rate = replace(unit, freq_ghz=unit.rate_ceiling_ghz).peak_macs_per_s(effective.compute_fmt)
        work = [("mac", macs_of(effective), rate, "MAC")]
    else:
        kinds = ({"fma": macs_of(effective)} if op.kind == "matmul" else
                 effective.vector_ops or {"flop": effective.flops})
        work = [(kind, count, (unit.flops_per_cycle if kind == "flop" else
                              class_value(unit.vector_rates, kind, effective.compute_fmt) or 0) * unit.count * clock,
                 "FLOP" if kind == "flop" else "element-op") for kind, count in kinds.items()]
    return {
        f"compute:{unit.name}:{kind}": {
            "resource": f"compute:{unit.name}", "direction": kind, "required_work": count, "charged_work": count,
            "boundary_credit": float(), "work_unit": work_unit, "ceiling_per_s": rate, "seconds": count / rate,
            "requested_format": op.compute_fmt, "execution_format": effective.compute_fmt,
            "accumulator_format": unit.accumulator_fmt.get(effective.compute_fmt), "precision_route": route,
            "passes": passes, "clock_ceiling_ghz": unit.rate_ceiling_ghz, "instances": unit.count,
            "contract": ("Executes the declared passes in the execution format. Numerical equivalence depends on the recipe."
                         if emulation else "Runs the compiled work in the execution format."),
        }
        for kind, count, rate, work_unit in work if count > 0 and rate > 0
    }


def _operand_word_time(hw, home, direction, word, staging):
    """Minimum passage time, using full installed directional rates and ideal streaming."""
    rates = [_memory_port(hw, home).direction(direction)]
    rates.extend(_link_port(hw, link).direction(direction) for link in link_path(home))
    if staging:
        for name in home.staged_through or ():
            buffer = next(level for level in hw.memory if level.name == name)
            # A first word must visit this store in each direction. Do not
            # double its minimum by assuming the two visits cannot overlap.
            port = _memory_port(hw, buffer)
            rates.extend((port.direction("read"), port.direction("write")))
            rates.extend(_link_port(hw, link).direction(direction) for link in link_path(buffer))
    return max((word / rate for rate in rates if rate), default=float())


class Boundaries:
    """Anonymous byte extents can overlap across operations. Retain their maximum per tensor."""

    def __init__(self):
        self.extents = {}
        self.staged = {}
        self.bypasses = {}
        self.produced = set()

    def record(self, op, homes, internal, conditional, staging):
        for j, a in enumerate(op.accesses):
            tensor = a.tensor
            if j in internal or tensor.name in conditional:
                continue
            read = min(tensor.bytes, a.read_bytes) if tensor.name not in self.produced else 0.0
            if op.kind == "gather" and op.gather_rows and op.gather_row_bytes:
                read = min(read, op.gather_row_bytes)
            write = min(tensor.bytes, a.write_bytes)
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
        direct, staged = defaultdict(Traffic), defaultdict(Traffic)
        for (level, name), amount in self.extents.items():
            direct[level] = direct[level].add(amount)
            # Anonymous extents may overlap with a path that can bypass the staging tier.
            copy = self.staged.get((level, name), Traffic()).after_credit(self.bypasses.get((level, name), Traffic()))
            if copy.total:
                staged[level] = staged[level].add(copy)
        return _movement(hw, direct, staged, credit)


def merge_resource_max(resources, candidates):
    for key, row in candidates.items():
        old = resources.get(key)
        if old is None or (row["seconds"] or 0) > (old["seconds"] or 0):
            resources[key] = row


class StageFloor:
    """Accumulate floors from the evaluator's chosen homes and execution routes."""

    def __init__(self, hw, wl, credit, *, ranks, staging, expert_aliases):
        credit.validate_hardware(hw)
        self.hw = hw
        self.credit = credit
        self.boundaries = Boundaries()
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

    def record(self, op, homes, internal, routes, *, staging):
        member = Boundaries()
        member.record(op, homes, internal, self.conditional, staging)
        self.boundaries.record(op, homes, internal, self.conditional, staging)
        movement = member.resources(self.hw, self.credit)
        resources = {}
        for unit, effective in routes:
            if not any(a.tensor.name in self.conditional for a in op.accesses):
                merge_resource_max(resources, _arithmetic(op, effective, unit))
            self._weight_paths(op, homes, unit, effective, internal, staging, resources)
        capacity = self._capacity(op, homes, internal, routes, staging)
        resources.update(capacity)
        resources.update(self._causal_gemm(op, homes, internal, routes, staging, movement))
        merge_resource_max(self.limits, {key: {**row, "operation": op.name} for key, row in resources.items()})
        self.members[op.name] = self._summary({**movement, **resources}, _MEMBER_SCOPE)

    def _causal_gemm(self, op, homes, internal, routes, staging, movement):
        # Even a partial credit could already cover the first input or last
        # output word. General movement rows still apply with their credits.
        if (len(routes) != 1 or internal or self.credit.compute_side.total or
                any(row["boundary_credit"] for row in movement.values()) or
                any(a.tensor.name in self.conditional or
                    (a.read_bytes and a.tensor.name in self.boundaries.produced) for a in op.accesses)):
            return {}
        unit, effective = routes[0]
        if self.credit.by_resource.get(f"intake:{unit.name}", Traffic()).read_bytes:
            return {}
        if not _gemm_word(op, unit, effective):
            return {}
        arithmetic = _arithmetic(op, effective, unit).get(f"compute:{unit.name}:mac")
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
        if (not self.cut_available or len(routes) != 1 or internal or self.credit.compute_side.write_bytes or
                any(a.tensor.name in self.conditional or self.writers[a.tensor.name] != bool(a.write_bytes)
                    for a in op.accesses)):
            return {}
        unit, effective = routes[0]
        word = _gemm_word(op, unit, effective)
        if not word:
            return {}
        staging = self.staging and staging
        if self.write_credits:
            output = next(a for a in op.accesses if a.write_bytes)
            writes = {homes[output.tensor.name].name: Traffic(write_bytes=output.write_bytes)}
            output_path = _movement(self.hw, writes, writes if staging else {}, BoundaryCredit())
            if any(row["direction"] == "write" and row["resource"] in self.write_credits
                   for row in output_path.values()):
                return {}
        return _gemm_io(self.hw, op, homes, word, staging)

    def _weight_paths(self, op, homes, unit, effective, internal, staging, resources):
        if (op.kind != "matmul" or unit.kind not in MATRIX_KINDS or
                not unit.operand_ingress_bytes_per_s or unit.rate_ceiling_ghz is None):
            return
        ports = self.hw.meta.get("fabric", {}).get("logic", {}).get("ingress", {})
        rate = (ports.get("peak_bytes_per_s", {}).get(effective.compute_fmt) or unit.operand_ingress_bytes_per_s)
        rate *= unit.rate_ceiling_ghz / unit.freq_ghz
        tier_bytes = defaultdict(dict)
        for i, a in enumerate(op.accesses):
            if (i not in internal and a.read_bytes and a.tensor.cls == "weight" and
                    a.tensor.fmt == effective.compute_fmt and a.tensor.name not in self.conditional):
                entry = tier_bytes[homes[a.tensor.name].name]
                entry[a.tensor.name] = max(entry.get(a.tensor.name, 0.0), min(a.read_bytes, a.tensor.bytes))
        total = sum(sum(values.values()) for values in tier_bytes.values())
        if not total:
            return
        key = f"intake:{unit.name}"
        demand = Traffic(read_bytes=total)
        paid = self.credit.compute_side.add(self.credit.by_resource.get(key, Traffic()))
        resources.update(_resource_rows(key, Port(read_bytes_per_s=rate), demand, demand.after_credit(paid)))
        for name, values in tier_bytes.items():
            home = next(level for level in self.hw.memory if level.name == name)
            supply = _memory_port(self.hw, home).direction("read")
            rates = {f"memory:{name}": supply, key: rate}
            for link in link_path(home):
                rates[f"link:{link}"] = _link_port(self.hw, link).direction("read")
            if staging:
                for stage in home.staged_through or ():
                    tier = next(level for level in self.hw.memory if level.name == stage)
                    rates[f"memory:{stage}"] = _memory_port(self.hw, tier).copy_rate
                    for link in link_path(tier):
                        rates.setdefault(f"link:{link}", _link_port(self.hw, link).copy_rate)
            known = {resource: ceiling for resource, ceiling in rates.items() if ceiling is not None}
            binding = min(known, key=known.get)
            label = (name, unit.name, effective.compute_fmt, staging)
            candidate = {"home": name, "unit": unit.name, "format": effective.compute_fmt, "staging": staging,
                         "installed_supply_bytes_per_s": supply, "logic_intake_bytes_per_s": rate,
                         "effective_bytes_per_s": known[binding], "limiting_resource": binding,
                         "route_bytes_per_s": rates, "input_bytes": sum(values.values())}
            if label not in self.paths or candidate["input_bytes"] > self.paths[label]["input_bytes"]:
                self.paths[label] = candidate

    def result(self):
        resources = self.boundaries.resources(self.hw, self.credit)
        resources.update(self.limits)
        result = self._summary(resources, _COLD_SCOPE)
        result["boundary_credits"] = asdict(self.credit)
        result["boundary_policy"] = {"inputs": "Declared cold input extents at their assigned homes.",
                                     "outputs": "Declared materialized writes at their assigned homes."}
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

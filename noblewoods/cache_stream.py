"""Ordered affine accesses at the hardware cache port.

Compound accesses and local reuse are resolved by the mapper. A scan issues one
request to each distinct cache line intersecting the given byte interval.
Tensor names identify separate cache-line-aligned allocations. Tile loops are
kept symbolic when handing the stream to an external counter.
"""
from collections import Counter
from dataclasses import dataclass, replace
from contextvars import ContextVar
from functools import lru_cache
from math import gcd, prod
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from noblewoods.dram_timing import BITS_PER_BYTE


# Bound the offline analytical work in an interactive design; neither value affects the hardware.
# Budgets are projected HayStack seconds, never elapsed time: the same stream reaches the same
# symbolic or bounded result on an idle or a loaded host.
QUERY_BUDGET_SECONDS = 1.0
# Projected seconds of one HayStack query: process launch plus a cost per pair of emitted
# references. Fit through the 57 distinct queries of the published cache examples.
QUERY_LAUNCH_SECONDS = 0.015
QUERY_SECONDS_PER_REFERENCE_PAIR = 0.0015
# Host hang guard only. A query that outlives it raises and nothing is published.
HANG_GUARD_SECONDS = 120.0
HANG_GUARD_MULTIPLE = 20
analysis_budget = ContextVar("cache_analysis_budget", default=None)


def projected_query_seconds(references):
    """Projected HayStack seconds for a SCoP with this many emitted references."""
    return QUERY_LAUNCH_SECONDS + QUERY_SECONDS_PER_REFERENCE_PAIR * references * references


class AnalysisBudget:
    """Projected HayStack seconds left for one call's candidate or selected queries.

    Each distinct query is charged once per call before it runs, whether or not the
    process already holds its counts, so neither host speed nor process history can
    change which windows are symbolic.
    """

    def __init__(self, seconds, charged=None):
        self.remaining = seconds
        self.charged = set() if charged is None else charged


def _share_immutable(self, memo):
    """Copies share a record whose fields are all immutable."""
    return self


@dataclass(frozen=True)
class Affine:
    __deepcopy__ = _share_immutable
    constant: int
    coefficients: tuple[int, ...] = ()

    def expression(self, indices):
        if len(self.coefficients) > len(indices):
            raise ValueError("cache access uses an index outside its affine loop")
        terms = [str(self.constant)]
        terms.extend(f"({weight}) * {index}" for index, weight in zip(indices, self.coefficients) if weight)
        return " + ".join(terms)


@dataclass(frozen=True)
class Scan:
    __deepcopy__ = _share_immutable
    tensor: str
    start: Affine
    nbytes: int
    write: bool = False
    bits: bool = False

    @property
    def useful_bytes(self):
        return self.nbytes / BITS_PER_BYTE if self.bits else self.nbytes


@dataclass(frozen=True)
class Repeat:
    __deepcopy__ = _share_immutable
    count: int
    body: tuple


def scan_bits(tensor, start, strides, width, *, write=False):
    """Use byte spans where aligned and otherwise retain the exact packed span."""
    if not (start % BITS_PER_BYTE or width % BITS_PER_BYTE or any(stride % BITS_PER_BYTE for stride in strides)):
        offsets = Affine(start // BITS_PER_BYTE, tuple(stride // BITS_PER_BYTE for stride in strides))
        return Scan(tensor, offsets, width // BITS_PER_BYTE, write=write)
    return Scan(tensor, Affine(start, strides), width, write=write, bits=True)


@dataclass(frozen=True)
class Reference:
    __deepcopy__ = _share_immutable
    source_line: int
    tensor: str
    write: bool
    useful_bytes: int | float
    warmup: bool = False


@dataclass(frozen=True)
class Demand:
    __deepcopy__ = _share_immutable
    tensor: str
    write: bool
    requests: int
    compulsory: int
    capacity: int
    useful_bytes: int | float


class AffineAnalysisTimeout(TimeoutError):
    """The query's projected HayStack seconds exceed the per-query budget."""


class AffineAnalysisBudgetExhausted(AffineAnalysisTimeout):
    """The workload call exhausted its projected HayStack seconds."""


class AffineCounterError(ValueError):
    """The counter failed to run or did not produce usable counts."""


class AffineHostTimeout(TimeoutError):
    """The host stopped HayStack at the hang guard. No result may be published from the call."""


def _check_budget():
    budget = analysis_budget.get()
    if budget is not None and budget.remaining <= 0:
        raise AffineAnalysisBudgetExhausted("hardware.cache: the call's projected affine analysis budget is exhausted")


def _admit(references, key):
    """Charge a query's projected seconds before it runs, or refuse it when they exceed a budget."""
    projected = projected_query_seconds(references)
    budget = analysis_budget.get()
    if budget is not None and key in budget.charged:
        return projected
    remaining = budget.remaining if budget is not None else QUERY_BUDGET_SECONDS
    if projected > min(QUERY_BUDGET_SECONDS, remaining):
        if budget is not None and remaining <= QUERY_BUDGET_SECONDS:
            raise AffineAnalysisBudgetExhausted(
                f"hardware.cache: the call's projected affine analysis budget is exhausted: the next "
                f"{references}-reference HayStack query is projected at {projected:.4g} s and "
                f"{max(remaining, 0):.4g} s remain")
        if budget is not None:
            # A refused query costs the per-query budget, as a query stopped at that limit would.
            budget.remaining -= QUERY_BUDGET_SECONDS
        raise AffineAnalysisTimeout(
            f"hardware.cache: the {references}-reference HayStack query is projected at {projected:.4g} s, "
            f"over the {QUERY_BUDGET_SECONDS:g} s per-query budget")
    if budget is not None:
        budget.charged.add(key)
        budget.remaining -= projected
    return projected


def _scan_domain(node, limits, extents, units_per_byte):
    if len(node.start.coefficients) > len(limits):
        raise ValueError("cache access uses an index outside its affine loop")
    axes = tuple(zip(node.start.coefficients, limits))
    reach = [coefficient * (count - 1) for coefficient, count in axes]
    low = node.start.constant + sum(min(0, value) for value in reach)
    high = node.start.constant + sum(max(0, value) for value in reach) + node.nbytes
    if not 0 <= low < high <= extents[node.tensor] * units_per_byte or node.nbytes <= 0:
        raise ValueError(f"cache stream for {node.tensor!r} references bytes outside its allocation")
    return axes


@lru_cache
def _line_crossings(axes, start, line, threshold):
    """Count affine starts above a residue threshold without enumerating loop trips."""
    phases = Counter((start,))
    for stride, trips in axes:
        stride %= line
        if not stride or trips == 1:
            phases = {phase: count * trips for phase, count in phases.items()}
            continue
        period = line // gcd(stride, line)
        cycles, tail = divmod(trips, period)
        shifted = {}
        for phase, count in phases.items():
            for index in range(min(trips, period)):
                residue = (phase + stride * index) % line
                shifted[residue] = shifted.get(residue, 0) + count * (cycles + (index < tail))
        phases = shifted
    return sum(count for phase, count in phases.items() if phase >= threshold)


def affine_line_demand(program, extents, line_bytes):
    """Yield exact line demand and a distinct-line lower bound for each affine scan."""
    def visit(nodes, limits):
        for node in nodes:
            if isinstance(node, Repeat):
                if type(node.count) is not int or node.count <= 0:
                    raise ValueError("cache repeat count must be a positive integer")
                yield from visit(node.body, (*limits, node.count))
                continue
            units = BITS_PER_BYTE if node.bits else 1
            axes = _scan_domain(node, limits, extents, units)
            line = line_bytes * units
            full, tail = divmod(node.nbytes - 1, line)
            trips = prod(limits)
            requests = (full + 1) * trips
            if tail:
                requests += prod(limits[len(axes):]) * _line_crossings(
                    axes, node.start.constant % line, line, line - tail)
            # Every individual span visits at least this many lines. Along any
            # one axis, interval starts either progress through consecutive
            # lines or jump to a different line on every iteration.
            distinct = max((min(count, abs(stride) * (count - 1) // line + 1)
                            for stride, count in axes), default=full + 1)
            yield node, requests, max(distinct, full + 1), trips * node.useful_bytes

    return visit(program, ())


def rename_program(program, names):
    return tuple(replace(node, body=rename_program(node.body, names)) if isinstance(node, Repeat)
                 else replace(node, tensor=names.get(node.tensor, node.tensor)) for node in program)


def _allocation_offsets(extents, line_bytes, sets, gap, bases):
    offsets = {}
    total = 0
    for name, size in extents.items():
        _check_budget()
        base = total if bases is None else bases[name]
        if sets > 1:
            # Compact disjoint allocations while preserving each line's set.
            # This also places synthetic warmup ranges at nonnegative offsets.
            base = total + ((base - total) // line_bytes % sets) * line_bytes
        offsets[name] = base
        padded = -(-size // line_bytes) * line_bytes
        total = max(total, base + padded + gap * line_bytes)
    return offsets, total


def compile_program(program, extents, line_bytes, *, linear_address_space=False,
                    sets=1, warmup=(), allocation_gap_lines=0, allocation_bases=None):
    """Lower the mapper's line-coalesced scans to one annotated C SCoP.

    HayStack gives each array its own address identity. For modulo-indexed
    simulation a single array instead gives every tensor an explicit,
    disjoint, line-aligned offset in one address space. The projected
    program orders independent modulo sets outside their original
    reference order. No line can recur in a different set's subsequence.
    """
    linear_address_space = linear_address_space or sets > 1
    offsets, total = _allocation_offsets(extents, line_bytes, sets, allocation_gap_lines, allocation_bases)
    arrays = {name: f"a{index}" for index, name in enumerate(offsets)}
    code = ["void accesses(void) {", "  unsigned char sink = 0;"]
    if not linear_address_space:
        for name, size in extents.items():
            padded = -(-size // line_bytes) * line_bytes
            code.append(f"  unsigned char {arrays[name]}[{padded}];")
    if linear_address_space:
        code.append(f"  unsigned char address_space[{total}];")
    code.append("#pragma scop")
    references = []
    if sets > 1:
        code.append(f"  for (long cache_set = 0; cache_set < {sets}; ++cache_set) {{")

    def emit(nodes, indices, limits, repeats, is_warmup):
        indent = "  " * (len(indices) + 1 + (sets > 1))
        for node in nodes:
            _check_budget()
            if isinstance(node, Repeat):
                if type(node.count) is not int or node.count <= 0:
                    raise ValueError("cache repeat count must be a positive integer")
                loop = f"i{len(indices)}"
                code.append(f"{indent}for (long {loop} = 0; {loop} < {node.count}; ++{loop}) {{")
                emit(node.body, (*indices, loop), (*limits, node.count), repeats * node.count, is_warmup)
                code.append(f"{indent}}}")
                continue
            units_per_byte = BITS_PER_BYTE if node.bits else 1
            _scan_domain(node, limits, extents, units_per_byte)
            start = node.start.expression(indices)
            array, address_base = arrays[node.tensor], offsets[node.tensor]
            base = 0
            if linear_address_space:
                array = "address_space"
                base = address_base
            line_units = line_bytes * units_per_byte
            if sets > 1:
                # The physical line is q * sets + cache_set. Solve the scan's
                # first and last line inequalities for q, using nonnegative
                # dividends so C division implements floor exactly.
                base_line = base // line_bytes
                period = line_units * sets
                shift = f"({base_line + sets} - cache_set) * {line_units}"
                first = f"((({start}) + {shift} - {line_units}) / {period})"
                stop = f"((({start}) + {node.nbytes - 1} + {shift}) / {period})"
                address = f"{array}[(q * {sets} + cache_set) * {line_bytes}]"
                code.append(f"{indent}for (long q = {first}; q < {stop}; ++q) {{")
            else:
                first = f"(({start}) / {line_units})"
                last = f"((({start}) + {node.nbytes - 1}) / {line_units})"
                address = f"{array}[{base} + q * {line_bytes}]"
                code.append(f"{indent}for (long q = {first}; q <= {last}; ++q) {{")
            references.append(Reference(len(code) + 1, node.tensor, node.write, repeats * node.useful_bytes, is_warmup))
            code.append(indent + "  " + (f"{address} = 0;" if node.write else f"sink = {address};"))
            code.append(f"{indent}}}")

    emit(warmup, (), (), 1, True)
    emit(program, (), (), 1, False)
    if sets > 1:
        code.append("  }")
    code += ["#pragma endscop", "}", ""]
    return "\n".join(code), tuple(references)


def _engine():
    command = os.environ.get("NOBLEWOODS_HAYSTACK")
    path = shutil.which(command if command is not None else "haystack")
    if path is None and command is not None:
        raise ValueError("hardware.cache: install the pinned HayStack executable with the absolute counts adapter "
                         "or set NOBLEWOODS_HAYSTACK to its path")
    return path


def hang_guard_seconds(projected):
    return max(HANG_GUARD_SECONDS, HANG_GUARD_MULTIPLE * projected)


@lru_cache()
def _count_affine(path, code, capacity, line_bytes, guard_s):
    environment = {**os.environ, "LC_ALL": "C"}
    try:
        with tempfile.TemporaryDirectory(prefix="noblewoods-cache-") as folder:
            source = Path(folder) / "stream.c"
            source.write_text(code)
            result = subprocess.run([path, "--input-file", str(source), "--scop-function", "accesses",
                                     "--cache-sizes", str(capacity), "--line-size", str(line_bytes)],
                                     check=True, text=True, capture_output=True, env=environment, timeout=guard_s)
    except subprocess.TimeoutExpired as exc:
        raise AffineHostTimeout(f"hardware.cache: HayStack was stopped by the host hang guard after {guard_s:g} "
                                "seconds. A host this slow cannot give a reproducible result, so none is "
                                "published") from exc
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise AffineCounterError("hardware.cache: HayStack did not complete the affine analysis") from exc
    rows = []
    try:
        for row in result.stdout.splitlines():
            if row.startswith("CACHE_COUNTS "):
                _, line, verb, count, cold, capacity = row.split()
                rows.append((int(line), verb, int(count), int(cold), int(capacity)))
    except ValueError as exc:
        raise AffineCounterError("hardware.cache: HayStack returned malformed access counts") from exc
    if not rows:
        raise AffineCounterError("hardware.cache: HayStack returned no exact access counts; install the counts adapter")
    return tuple(rows)


def _modulo_counts(program, warmup, extents, line_bytes, sets, ways, gap, bases):
    # These are host work and memory limits for choosing between two exact
    # counters. Symbolic analysis remains available for larger traces.
    max_replay_bytes = 32 * 1024**2
    max_replay_work = 2**29
    offsets, total = _allocation_offsets(extents, line_bytes, sets, gap, bases)
    lines = total // line_bytes
    if ways <= 0 or gap < 0 or total >= 2**60 or (lines + 7) // 8 + 8 * sets * ways > max_replay_bytes:
        return None

    work = 0
    instructions = []
    scan_count = 0

    def emit(nodes, limits, trips):
        nonlocal scan_count, work
        for node in nodes:
            _check_budget()
            if isinstance(node, Repeat):
                enter = len(instructions)
                instructions.append((1, node.count))
                emit(node.body, (*limits, node.count), trips * node.count)
                if len(instructions) == enter + 1:
                    instructions.pop()
                else:
                    instructions.append((2, 0, enter + 1))
                continue
            units = line_bytes * (BITS_PER_BYTE if node.bits else 1)
            # A scan can cross one more line than its aligned span.
            work += trips * (1 + -(-(node.nbytes - 1) // units)) * (ways + 1)
            strides = tuple(stride if count > 1 else 0
                            for stride, count in zip(node.start.coefficients, limits))
            instructions.append((0, scan_count, offsets[node.tensor] // line_bytes,
                                 units, node.start.constant, node.nbytes, *strides))
            scan_count += 1

    emit(warmup, (), 1)
    emit(program, (), 1)
    if work > max_replay_work or not instructions:
        return None

    from noblewoods.cache_replay import replay_modulo

    return replay_modulo(tuple(instructions), lines, sets, ways, scan_count)


def _replayable_program(nodes):
    program = []
    for node in nodes:
        _check_budget()
        if isinstance(node, Repeat):
            if type(node.count) is not int or node.count <= 0:
                raise ValueError("cache repeat count must be a positive integer")
            node = replace(node, body=_replayable_program(node.body))
        program.append(node)
    return tuple(program)


def count_affine(program, extents, *, capacity, line_bytes, sets=1, warmup=(), allocation_gap_lines=0,
                 allocation_bases=None):
    engine = _engine()
    if engine is None:
        return ()
    if sets > 1:
        # Both lowerings must see the same stream, including generator bodies.
        warmup = _replayable_program(warmup)
        program = _replayable_program(program)
    code, references = compile_program(program, extents, line_bytes, sets=sets, warmup=warmup,
                                       allocation_gap_lines=allocation_gap_lines, allocation_bases=allocation_bases)
    projected = _admit(len(references), (code, capacity // sets, line_bytes))
    if sets > 1:
        counts = _modulo_counts(program, warmup, extents, line_bytes, sets, capacity // sets // line_bytes,
                                allocation_gap_lines, allocation_bases)
        if counts is not None:
            return tuple(Demand(ref.tensor, ref.write, int(requests), int(cold), int(replaced), ref.useful_bytes)
                         for ref, (requests, cold, replaced) in zip(references, counts, strict=True)
                         if not ref.warmup)
    expected = {ref.source_line: ref for ref in references}
    results = []
    for source_line, verb, requests, cold, capacity_misses in _count_affine(
            engine, code, capacity // sets, line_bytes, hang_guard_seconds(projected)):
        _check_budget()
        ref = expected.pop(source_line, None)
        if (ref is None or verb != ("wr" if ref.write else "rd") or
                not 0 <= cold + capacity_misses <= requests or min(cold, capacity_misses) < 0):
            raise AffineCounterError("hardware.cache: HayStack counts did not match the emitted affine access")
        if not ref.warmup:
            results.append(Demand(ref.tensor, ref.write, requests, cold, capacity_misses, ref.useful_bytes))
    if expected:
        raise AffineCounterError("hardware.cache: HayStack did not account for every emitted affine access")
    return tuple(results)

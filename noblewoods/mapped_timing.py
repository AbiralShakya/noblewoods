"""Causal kernel-boundary events for selected native bank waves."""

from dataclasses import dataclass, field, replace

from noblewoods.fixed_plan import array_service_multiplier
from noblewoods.marginal_trace import labelled, maximum, minimum
from noblewoods.mappers.base import wave_peak_sum
from noblewoods.memory_completion import MemoryPath, memory_paths, path_tail, path_timing


@dataclass(frozen=True)
class OperandPath:
    member: int
    role: str
    path: MemoryPath
    entry: bool = False
    arithmetic_entry: bool = False
    array_input: bool = False
    terminal_input: bool = False


@dataclass(frozen=True)
class MaterializedBarrier:
    writes: tuple[OperandPath, ...]
    reads: tuple[OperandPath, ...]


@dataclass(frozen=True)
class WaveBoundary:
    reads: tuple[OperandPath, ...]
    writes: tuple[OperandPath, ...]
    banks: int
    post_array: MaterializedBarrier | None = None
    array_s: float | None = None
    arithmetic_s: float = field(default_factory=float)
    post_array_member: int | None = None
    post_array_ops: dict[str, float] = field(default_factory=dict)
    bank_slot: int | None = None


@dataclass(frozen=True)
class DependencyPhase:
    first_wave: tuple[WaveBoundary, ...]
    last_wave: tuple[WaveBoundary, ...]
    array_s: float
    arithmetic_s: float
    wave_count: int


def _edge_wave(panels, slots):
    """Select one wave boundary without unrolling panel repetitions."""
    selected = []
    for panel in panels:
        if panel.repetitions:
            selected.append((panel, min(slots, panel.repetitions)))
            slots -= panel.repetitions
            if slots <= 0:
                break
    return selected


def compile_boundaries(hw, unit, plan, compute_fmt, stage_access, memory_backend=None, *, retained=()):
    """Use the physical phase boundaries and the actual first and last bank waves."""
    from noblewoods.evaluate import HZ_PER_GHZ
    from noblewoods.floorplan_traffic import bank_specific

    if not plan.panels or any(panel.boundary_by_member is None for panel in plan.panels):
        return ()
    result = []
    scale = array_service_multiplier(hw, unit.name)
    peak = unit.peak_macs_per_s(compute_fmt) * scale
    clock = unit.freq_ghz * HZ_PER_GHZ * scale
    slots = unit.count if plan.array_slot is None else 1
    resource = f"compute:{unit.name}"

    def price_wave(panel, wave):
        return replace(wave, array_s=labelled(panel.array_cycles / clock, resource),
                       arithmetic_s=labelled(panel.issued_macs * unit.count / peak, resource)
                       if peak else float())

    def operand_paths(access, slot):
        # The aggregate phase owns entry refresh. Native edges describe the
        # same traffic's dependencies without spending its refresh budget again.
        return memory_paths(hw, stage_access(access), memory_backend, initial_state=False, bank_slot=slot)

    for panels in plan.panel_phases or (plan.panels,):
        total = sum(panel.repetitions for panel in panels)
        if not total:
            continue
        first = _edge_wave(panels, slots)
        last = _edge_wave(reversed(panels), total % slots or slots)
        placed = bank_specific(hw) or (plan.array_slot is not None and bool(hw.meta.get("floorplan_branches")))
        if placed:
            first = [(panel, 1) for panel, count in first for _ in range(count)]
            last = [(panel, 1) for panel, count in last for _ in range(count)]
        first = [(panel, banks, index if placed else None)
                 for index, (panel, banks) in enumerate(first, plan.array_slot or 0)]
        last = [(panel, banks, index if placed else None)
                for index, (panel, banks) in enumerate(reversed(last), plan.array_slot or 0)]
        cycles = wave_peak_sum(((panel.array_cycles, panel.repetitions) for panel in panels), slots)
        issued = sum(panel.issued_macs * panel.repetitions for panel in panels)
        if retained:
            previous = retained[len(result)]
            result.append(replace(
                previous,
                first_wave=tuple(price_wave(panel, wave) for (panel, _, _), wave in zip(first, previous.first_wave)),
                last_wave=tuple(price_wave(panel, wave) for (panel, _, _), wave in zip(last, previous.last_wave)),
                array_s=labelled(cycles / clock, resource),
                arithmetic_s=labelled(issued / peak, resource) if peak else float(),
            ))
            continue
        cache = {}
        for panel, _, slot in (*first, *last):
            key = id(panel), slot
            if key in cache:
                continue
            entries, writes, deferred = [], [], []
            already_written = set()
            for member, tiers in sorted(panel.boundary_by_member.items()):
                for tier, operands in tiers.items():
                    for role, traffic in operands.items():
                        # Path keys remain in the native role namespace. Packed
                        # operands can have distinct order on a common backing.
                        if traffic.read_bytes:
                            one = {tier: {role: replace(traffic, write_bytes=float())}}
                            if (tier, role) not in already_written:
                                entries.extend(
                                    OperandPath(member, role, path, role in panel.entry_roles,
                                                role in (panel.arithmetic_entry_roles or panel.entry_roles),
                                                role in panel.array_input_roles, role in panel.terminal_input_roles)
                                    for path in operand_paths(one, slot)
                                )
                            elif panel.post_array_member == member:
                                deferred.extend(OperandPath(member, role, path)
                                                for path in operand_paths(one, slot))
                        if traffic.write_bytes:
                            one = {tier: {role: replace(traffic, read_bytes=float())}}
                            writes.extend(OperandPath(member, role, path)
                                          for path in operand_paths(one, slot))
                already_written.update((tier, role) for tier, operands in tiers.items()
                                       for role, traffic in operands.items() if traffic.write_bytes)
            barrier = None
            if deferred:
                inputs = {(item.path.tier, item.role) for item in deferred}
                before = tuple(item for item in writes if item.member < panel.post_array_member and
                               (item.path.tier, item.role) in inputs)
                if before:
                    barrier = MaterializedBarrier(before, tuple(deferred))
                    writes = [item for item in writes if item.member >= panel.post_array_member]
            cache[key] = WaveBoundary(tuple(entries), tuple(writes), panel.repetitions, barrier,
                                            labelled(panel.array_cycles / clock, resource),
                                            labelled(panel.issued_macs * unit.count / peak, resource) if peak else float(),
                                            panel.post_array_member, panel.post_array_ops, slot)
        result.append(DependencyPhase(tuple(replace(cache[id(panel), slot], banks=banks) for panel, banks, slot in first),
                                      tuple(replace(cache[id(panel), slot], banks=banks) for panel, banks, slot in last),
                                      labelled(cycles / clock, resource),
                                      labelled(issued / peak, resource) if peak else float(),
                                      (total + slots - 1) // slots))
    return tuple(result)


def _finish_wave(wave, array_ready, vector, terminal_ready, logic, memory, stream_scale=None):
    """Finish one bank's terminal panel after its array has released data."""
    release = array_ready + vector
    committed = None
    if barrier := wave.post_array:
        committed = maximum(path_timing(item.path, logic=logic, memory=memory, stream_scale=stream_scale,
                                    release_s=array_ready)[1] for item in barrier.writes)
        ready = [path_timing(item.path, logic=logic, memory=memory, stream_scale=stream_scale, release_s=committed)
                 for item in barrier.reads]
        release = maximum(maximum(first for first, _, _, _ in ready) + vector,
                      maximum(last for _, last, _, _ in ready))
    release = maximum(release, terminal_ready)
    if barrier or wave.bank_slot is not None:
        outputs = [path_timing(item.path, logic=logic, memory=memory, stream_scale=stream_scale, release_s=release)
                   for item in wave.writes]
        tails = [tail for _, _, tail, _ in outputs]
        complete = maximum((last for _, last, _, _ in outputs), default=release)
    else:
        tails = [path_tail(item.path, logic=logic, memory=memory) for item in wave.writes]
        complete = release + minimum(tails, default=float())
    return release, complete, tails, committed


def boundary_timing(phases, *, logic, memory, memory_floors=(), vector_floors=(), post_array_floors=None, details=False,
                    stream_scale=None, stitch=None):
    """Compose wave events as a separate bound alongside existing resource service."""
    elapsed = float()
    records = []
    for phase_index, phase in enumerate(phases):
        inputs, outputs, wave_ready, arithmetic_ready, wave_start, tails = [], [], [], [], [], []
        terminal_releases, terminal_completions, barriers, vector_suffixes = [], [], [], []
        latest_array_releases, latest_array_completions = [], []
        routed = stitch.get(phase_index) if stitch else None
        receiver_complete = float()
        if routed is not None:
            receiver_complete = maximum(routed.last_input_complete_s or float(),
                                        routed.mailbox_complete_s or float())
        for bank, wave in enumerate(phase.first_wave):
            ready, arithmetic = [], []
            has_arithmetic = any(item.arithmetic_entry for item in wave.reads)
            for item in wave.reads:
                if not (item.entry or item.arithmetic_entry or details):
                    continue
                first, last, _, trace = path_timing(item.path, logic=logic, memory=memory, stream_scale=stream_scale,
                                                    details=details and wave.bank_slot is not None)
                if item.entry:
                    ready.append(first)
                if item.arithmetic_entry or (item.entry and not has_arithmetic):
                    arithmetic.append(first)
                if details:
                    inputs.append({"panel_run": bank, "member": item.member, "role": item.role,
                                   "tier": item.path.tier, "entry": item.entry, "active_banks": wave.banks,
                                   "arithmetic_entry": item.arithmetic_entry,
                                   "array_input": item.array_input, "terminal_input": item.terminal_input,
                                   **({"bank_slot": wave.bank_slot, "stages": trace} if trace else {}),
                                   "first_beat_not_before_s": elapsed + first,
                                   "last_beat_not_before_s": elapsed + last})
            wave_ready.append(maximum(ready, default=float()))
            arithmetic_ready.append(maximum(arithmetic, default=float()))
            wave_start.append(minimum(ready, default=float()))
        synchronous = any(wave.bank_slot is not None for wave in phase.first_wave)
        sync = maximum if synchronous else minimum
        earliest_start = sync(wave_start, default=float())
        first_ready = sync(wave_ready, default=float())
        last_wave_span = maximum((wave.array_s if wave.array_s is not None else phase.array_s
                              for wave in phase.last_wave), default=phase.array_s)
        final_wave_start = earliest_start + (phase.array_s - last_wave_span) / logic
        earliest_arithmetic = sync(arithmetic_ready, default=float())
        array_release = maximum(earliest_start + phase.array_s / logic, earliest_arithmetic + phase.arithmetic_s / logic)
        single_terminal_bank = sum(wave.banks for wave in phase.last_wave) == 1
        for bank, wave in enumerate(phase.last_wave):
            barrier = wave.post_array
            bank_array = wave.array_s if wave.array_s is not None else phase.array_s
            has_arithmetic = any(item.arithmetic_entry for item in wave.reads)
            ready = last_operand = terminal_ready = float()
            for item in wave.reads:
                if not (item.entry or item.arithmetic_entry or item.array_input or item.terminal_input):
                    continue
                first, last, _, _ = path_timing(item.path, logic=logic, memory=memory, stream_scale=stream_scale)
                if item.arithmetic_entry or (item.entry and not has_arithmetic):
                    ready = maximum(ready, first)
                if item.array_input:
                    last_operand = maximum(last_operand, last)
                if item.terminal_input:
                    terminal_ready = maximum(terminal_ready, last)
            if single_terminal_bank:
                terminal_ready = maximum(terminal_ready, receiver_complete)
            bank_array_ready = maximum(final_wave_start + bank_array / logic,
                                   maximum(ready, final_wave_start) + wave.arithmetic_s / logic, last_operand)
            if single_terminal_bank:
                bank_array_ready = maximum(bank_array_ready, array_release)
            local_vector = (post_array_floors or {}).get((phase_index, bank), float()) / logic
            released, complete, bank_tails, committed = _finish_wave(
                wave, bank_array_ready, local_vector, terminal_ready, logic, memory, stream_scale,
            )
            tails.append(minimum(bank_tails, default=float()))
            terminal_releases.append(released)
            terminal_completions.append(complete)
            # At least one terminal bank follows the phase-wide array floor.
            # Charge the least possible suffix without choosing which bank it is.
            if array_release > bank_array_ready and (barrier or local_vector):
                latest_released, latest_complete, _, _ = _finish_wave(
                    wave, array_release, local_vector, terminal_ready, logic, memory, stream_scale,
                )
            else:
                latest_released = maximum(array_release, released)
                latest_complete = maximum(latest_released + tails[-1], complete)
            latest_array_releases.append(latest_released)
            latest_array_completions.append(latest_complete)
            if details:
                for item, tail in zip(wave.writes, bank_tails):
                    trace = {}
                    if wave.bank_slot is not None:
                        first, last, _, stages = path_timing(item.path, logic=logic, memory=memory, details=True,
                                                            stream_scale=stream_scale, release_s=released)
                        trace = {"bank_slot": wave.bank_slot, "stages": stages,
                                 "first_beat_not_before_s": elapsed + first,
                                 "last_beat_not_before_s": elapsed + last}
                    outputs.append({"panel_run": bank, "member": item.member, "role": item.role,
                                    "tier": item.path.tier, "tail_after_release_s": tail, "active_banks": wave.banks,
                                    **trace})
                if barrier:
                    barriers.append({"panel_run": bank, "materialized_roles": sorted({item.role for item in barrier.reads}),
                                     "shard_write_complete_not_before_s": elapsed + committed,
                                     "write_to_vector_release_s": released - bank_array_ready,
                                     "bank_vector_service_s": local_vector})
                elif local_vector:
                    vector_suffixes.append({"panel_run": bank, "member": wave.post_array_member,
                                            "start_not_before_s": elapsed + bank_array_ready,
                                            "service_s": local_vector,
                                            "release_not_before_s": elapsed + released})
        vector = vector_floors[phase_index] if phase_index < len(vector_floors) else float()
        release = maximum(maximum(terminal_releases, default=array_release), first_ready + vector / logic,
                      receiver_complete,
                      minimum(latest_array_releases, default=array_release))
        terminal_done = maximum(release + minimum(tails, default=float()),
                            maximum(terminal_completions, default=array_release),
                            minimum(latest_array_completions, default=array_release))
        earliest_done = terminal_done
        if phase_index < len(memory_floors):
            earliest_done = maximum(earliest_done, memory_floors[phase_index])
        if routed is not None:
            earliest_done = maximum(earliest_done, routed.service_s)
        if details:
            records.append({"dependency_phase": phase_index, "waves": phase.wave_count,
                            "phase_start_not_before_s": elapsed,
                            "first_wave_input_ready_not_before_s": elapsed + first_ready,
                            "first_wave_arithmetic_ready_not_before_s": elapsed + earliest_arithmetic,
                            "terminal_compute_release_not_before_s": elapsed + release,
                            "last_output_beat_not_before_s": elapsed + terminal_done if all(
                                wave.writes for wave in phase.last_wave) else None,
                            "completion_not_before_s": elapsed + earliest_done,
                            "post_array_barriers": barriers,
                            "post_array_vector_suffixes": vector_suffixes,
                            "first_wave_reads": inputs, "last_wave_writes": outputs})
            if routed is not None:
                offsets = {
                    "first_wave_first_beat": routed.first_input_receive_s,
                    "first_wave_last_beat": routed.first_input_complete_s,
                    "last_wave_first_beat": routed.last_input_receive_s,
                    "last_wave_last_beat": routed.last_input_complete_s,
                    "mailbox_first_beat": routed.mailbox_first_receive_s,
                    "mailbox_last_beat": routed.mailbox_complete_s,
                }
                records[-1]["stitch_receive_not_before_s"] = {
                    event: elapsed + offset for event, offset in offsets.items() if offset is not None
                }
                records[-1]["stitch_service_with_crossings_s"] = routed.service_s
        elapsed += earliest_done
    return elapsed, records

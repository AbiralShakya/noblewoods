"""Retime the memory events of a retained kernel."""

from dataclasses import replace


def _memory_kernel(kernel, retime, native_paths):
    def operands(items):
        return tuple(item if (path := retime(item.path)) is item.path else replace(item, path=path) for item in items)

    def wave(w):
        reads, writes = operands(w.reads), operands(w.writes)
        barrier = w.post_array
        if barrier:
            barrier_reads, barrier_writes = operands(barrier.reads), operands(barrier.writes)
            if barrier_reads != barrier.reads or barrier_writes != barrier.writes:
                barrier = replace(barrier, writes=barrier_writes, reads=barrier_reads)
        return w if reads == w.reads and writes == w.writes and barrier is w.post_array else replace(
            w, reads=reads, writes=writes, post_array=barrier)

    paths = tuple(retime(path) for path in kernel.memory_paths)
    phases = tuple(_memory_kernel(phase, retime, native_paths) for phase in kernel.ordered_memory)
    boundaries = kernel.mapped_boundaries
    if native_paths and boundaries:
        out = []
        for phase in boundaries:
            first, last = tuple(map(wave, phase.first_wave)), tuple(map(wave, phase.last_wave))
            out.append(phase if first == phase.first_wave and last == phase.last_wave else
                       replace(phase, first_wave=first, last_wave=last))
        boundaries = tuple(out)
    if paths == kernel.memory_paths and phases == kernel.ordered_memory and boundaries == kernel.mapped_boundaries:
        return kernel
    return replace(kernel, memory_paths=paths, ordered_memory=phases, mapped_boundaries=boundaries)

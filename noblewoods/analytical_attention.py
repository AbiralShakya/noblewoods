"""Query-row dependency bounds for the compulsory-traffic attention model."""

from dataclasses import dataclass, replace

from noblewoods.memory_completion import MemoryPath, completion, memory_paths, path_tail, path_timing


SCOPE = ("Analytical query-row tile over one KV cohort, using mean arithmetic service per row and the "
         "cohort's declared K/V extent. Each member waits for the preceding member's writes. Tile timing "
         "shares the full kernel's compulsory traffic ledger. The terminal bound uses the full issue demand "
         "on the busiest compute unit and the final output's path. Inter-tile overlap, K/V rereads, "
         "device instruction latency and occupancy remain unspecified.")


@dataclass(frozen=True)
class QueryTile:
    rows: int
    cohorts: int
    shared_inputs: tuple[str, str]

    def streams(self, member, accesses):
        """Partition output and scratch by query row; load one cohort of K or V."""
        shared = self.shared_inputs[0] if member == 0 else self.shared_inputs[1] if member == 2 else None
        for direction in ("read_bytes", "write_bytes"):
            sliced = {}
            for tier, tensors in accesses.items():
                for name, traffic in tensors.items():
                    if traffic.staged or not getattr(traffic, direction):
                        continue
                    if traffic.random or traffic.gather_reads or traffic.independent_lines:
                        return
                    count = self.cohorts if direction == "read_bytes" and name == shared else self.rows
                    size = getattr(traffic, direction) / count
                    if not float(size).is_integer():
                        return
                    sliced.setdefault(tier, {})[name] = replace(
                        traffic, read_bytes=size if direction == "read_bytes" else float(),
                        write_bytes=size if direction == "write_bytes" else float(),
                    )
            yield sliced


def query_tile(ops):
    """Recognize QK, row softmax, PV by shapes and typed data dependencies."""
    if (tuple(op.kind for op in ops) != ("matmul", "vector", "matmul")
            or any(op.ordered_spans for op in ops)):
        return None
    from noblewoods.mappers.attention import bind_attention

    qk, softmax, _ = ops
    if softmax.softmax_reduction is None or softmax.softmax_reduction.key_ranges:
        return None
    binding = bind_attention(ops)
    if binding is None:
        return None
    operands, _ = binding
    return QueryTile(softmax.m * softmax.count, qk.count, (operands["K"], operands["V"]))


@dataclass(frozen=True)
class TilePhase:
    name: str
    reads: tuple[MemoryPath, ...]
    writes: tuple[MemoryPath, ...]
    inputs: tuple[tuple[str, MemoryPath], ...]
    compute_s: float


def tile_phase(hw, tile, member, op, accesses, compute_s, stage_access, memory_backend):
    streams = tuple(tile.streams(member, accesses))
    if len(streams) != 2:
        return None
    read_stream, write_stream = streams
    reads, writes = (memory_paths(hw, stage_access(stream), memory_backend) for stream in streams)
    if reads and writes:
        inputs = tuple((name, path) for tier, tensors in read_stream.items() for name, traffic in tensors.items()
                       for path in memory_paths(hw, stage_access({tier: {name: traffic}}), memory_backend))
        return TilePhase(op.name, reads, writes, inputs, compute_s / tile.rows)
    return None


def tile_timing(phases, *, logic, memory, kernel_issue_s, details=False, stream_scale=None):
    """Carry one row through the three dependent members on the modeled ports."""
    done = float()
    rows = []
    for index, phase in enumerate(phases):
        read_s, _ = completion(phase.reads, logic=logic, memory=memory, stream_scale=stream_scale)
        arrivals = [(name, path, path_timing(path, logic=logic, memory=memory, stream_scale=stream_scale)[:2])
                    for name, path in phase.inputs]
        ready = done + max(first for _, _, (first, _) in arrivals)
        if index == 0:
            first_input = ready
        released = max(ready + phase.compute_s / logic, done + read_s)
        write_s, writes = completion(phase.writes, logic=logic, memory=memory,
                                     details=details, stream_scale=stream_scale)
        if details:
            rows.append({
                "operation": phase.name, "request_not_before_s": done, "operands_ready_not_before_s": ready,
                "output_release_not_before_s": released, "output_committed_not_before_s": released + write_s,
                "input_paths": [{"tensor": name, "tier": path.tier, "first_beat_not_before_s": done + first,
                                 "last_beat_not_before_s": done + last} for name, path, (first, last) in arrivals],
                "output_paths": [{"tier": row["tier"], "first_beat_not_before_s": released + row["first_beat_s"],
                                  "last_beat_not_before_s": released + row["last_beat_s"]} for row in writes],
            })
        done = released + write_s
    terminal_release = max(released, first_input + kernel_issue_s / logic)
    tail = min(path_tail(path, logic=logic, memory=memory) for path in phases[-1].writes)
    bound = max(done, terminal_release + tail)
    return bound, {
        "scope": SCOPE, "completion_not_before_s": bound, "phases": rows,
        "terminal_output_release_not_before_s": terminal_release,
        "terminal_output_tail_s": tail,
    } if details else {}

"""Logical block provenance for the dimension-ordered and flat ring schedules."""


def shard_flow(groups, axes, kind, payload, padded, *, direct=False):
    """Trace who holds each logical block and which inputs it contains.

    Axes use mixed-radix strides in physical rank order. An empty axes list
    describes the ring in communicator order. Blocks use communicator order
    for ownership in either case.
    """
    output = []
    for group in groups:
        block = int(padded) // len(group)
        owners = dict(enumerate(group))
        blocks = [{"owner_rank": rank, "start_byte": i * block,
                   "logical_bytes": max(0, min(block, int(payload) - i * block)),
                   "transport_bytes": block} for i, rank in owners.items()]
        gather_only = kind == "all_gather"
        if direct:
            phases = []
            if not gather_only:
                messages = []
                for j, dst in owners.items():
                    accumulated = [dst]
                    for src in group:
                        if src != dst:
                            messages.append({"sender_rank": src, "receiver_rank": dst,
                                             "contributors_by_shard": {j: [src]},
                                             "reduction_inputs_in_order": {j: (accumulated.copy(), [src])}})
                            accumulated.append(src)
                phases.append({"operation": "reduce_scatter", "messages": messages})
            if kind != "reduce_scatter":
                phases.append({"operation": "all_gather", "messages": [
                    {"sender_rank": src, "receiver_rank": dst,
                     "contributors_by_shard": {j: [src] if gather_only else sorted(group)}}
                    for j, src in owners.items() for dst in group if src != dst]})
            output.append({"blocks": blocks, "rounds": phases, "final_contributors_by_rank": {
                rank: {j: [owner] if gather_only else sorted(group)
                       for j, owner in owners.items() if kind != "reduce_scatter" or owner == rank}
                for rank in group}})
            continue
        state = {rank: ({i: {rank}} if gather_only else {j: {rank} for j in owners})
                 for i, rank in owners.items()}
        stages = []
        ordered = sorted(group)
        coordinates = {rank: rank - ordered[0] if axes else i for i, rank in owners.items()}
        dimensions = axes or ((1, len(group)),)
        ranks_at = {coordinate: rank for rank, coordinate in coordinates.items()}
        directions = []
        if not gather_only:
            directions.extend(("reduce_scatter", stride, size) for stride, size in dimensions)
        if kind != "reduce_scatter":
            directions.extend(("all_gather", stride, size) for stride, size in reversed(dimensions))
        for operation, stride, size in directions:
            reducing = operation == "reduce_scatter"
            for round_index in range(size - 1):
                messages = []
                for rank, coord in coordinates.items():
                    digit = coord // stride % size
                    peer = ranks_at[coord + ((digit + 1) % size - digit) * stride]
                    shard_digit = (digit - round_index - int(reducing)) % size
                    shards = [j for j, owner in owners.items()
                              if coordinates[owner] % stride == coord % stride
                              and coordinates[owner] // stride % size == shard_digit]
                    messages.append((rank, peer, {j: state[rank][j].copy() for j in shards}))
                rows = []
                for sender, receiver, shards in messages:
                    reduction_order = {}
                    for shard, contributors in shards.items():
                        if reducing:
                            reduction_order[shard] = (sorted(state[receiver][shard]), sorted(contributors))
                            state[receiver][shard].update(contributors)
                            del state[sender][shard]
                        else:
                            state[receiver][shard] = contributors
                    rows.append({"sender_rank": sender, "receiver_rank": receiver,
                                 "contributors_by_shard": {j: sorted(values) for j, values in shards.items()},
                                 **({"reduction_inputs_in_order": reduction_order} if reducing else {})})
                stages.append({"operation": operation, "axis_stride": stride, "round": round_index, "messages": rows})
        output.append({"blocks": blocks, "rounds": stages,
                       "final_contributors_by_rank": {rank: {j: sorted(values) for j, values in shards.items()}
                                                      for rank, shards in state.items()}})
    return output

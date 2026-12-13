"""Static page extents for a packed full-attention KV cache."""

from dataclasses import dataclass, replace
from math import isfinite

from noblewoods.ir import Access
from noblewoods.mappers import EvaluationError


@dataclass(frozen=True)
class PagePolicy:
    page_tokens: int
    near_bytes: int

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict) or raw.keys() != {"page_tokens", "near_bytes"}:
            raise EvaluationError("placement.kv_pages needs page_tokens and near_bytes")
        tokens, size = raw["page_tokens"], raw["near_bytes"]
        if type(tokens) is not int or tokens < 1 or type(size) is not int or size < 0:
            raise EvaluationError("placement.kv_pages needs positive integer page_tokens and non-negative integer near_bytes")
        return cls(tokens, size)


@dataclass(frozen=True)
class Pages:
    """Half-open token range per sequence, with physically allocated whole pages."""

    tensor: object
    tier: str
    start: int
    stop: int

    def overlap(self, start, stop):
        return max(0, min(stop, self.stop) - max(start, self.start))


def split_kv(workload, selected):
    """One allocation and traffic ledger for prompt appends and attention reads."""
    if not selected:
        return workload, {}
    end = workload.seq_len
    query = workload.meta.get("per_chip", {}).get("new_tokens_per_sequence")
    if not query:
        raise EvaluationError("placement.kv_pages needs a model-built inference call")
    start = end - query
    policy_rows, layouts = {}, {}
    by_group = {op.fusion_group: op.softmax_reduction for op in workload.ops if op.softmax_reduction is not None}
    for op in workload.ops:
        for access in op.accesses:
            name = access.tensor.name
            if name in selected and access.read_bytes:
                mask = by_group.get(op.fusion_group)
                if (mask is None or mask.mask != "causal" or mask.kv_layout != "packed" or mask.key_offset
                        or mask.key_extent != end):
                    raise EvaluationError("placement.kv_pages requires a packed full-causal cache; "
                                          "sliding windows, indexed KV and dense masks need their own addresses")
                layouts.setdefault(op.fusion_group, name)
    if set(selected) != set(layouts.values()):
        raise EvaluationError("placement.kv_pages must select a packed full-causal KV tensor read by attention")
    tensors = workload.tensors()
    occupied = set(tensors)
    for name, tensor in tensors.items():
        if name not in selected:
            continue
        near, far = selected[name].levels
        policy = selected[name].pages
        row_bytes = tensor.bytes / (end * workload.batch)
        try:
            page_bytes = row_bytes * policy.page_tokens
        except OverflowError:
            page_bytes = float("inf")
        if not isfinite(page_bytes):
            raise EvaluationError("placement.kv_pages.page_tokens makes the physical page size too large")
        if not page_bytes.is_integer() or policy.near_bytes % int(page_bytes):
            raise EvaluationError(f"placement.kv_pages.near_bytes for {name} must be aligned to "
                                  f"{page_bytes:g} B per page per sequence per rank")
        boundary = (policy.near_bytes // int(page_bytes)) * policy.page_tokens
        pieces = []
        for tier, lo, hi, suffix in (
            (near, 0, min(boundary, end), "first"), (far, boundary, end, "remaining"),
        ):
            if hi > lo:
                page_count = (hi - lo + policy.page_tokens - 1) // policy.page_tokens
                extent = workload.batch * page_count * page_bytes
                if not isfinite(extent):
                    raise EvaluationError("placement.kv_pages.page_tokens makes the physical allocation too large")
                label = f"{name}#pages={suffix}"
                while label in occupied:
                    label += "#"
                occupied.add(label)
                pieces.append(Pages(replace(tensor, name=label, bytes=extent, kv_page_range=(lo, hi)), tier, lo, hi))
        policy_rows[name] = pieces

    def partition(access):
        pieces = policy_rows.get(access.tensor.name)
        if pieces is None:
            return (access,)
        if access.write_bytes and access.write_bytes != access.tensor.bytes * query / end:
            raise EvaluationError("placement.kv_pages append bytes disagree with the declared query extent")
        return tuple(Access(piece.tensor, read_bytes=access.read_bytes * piece.overlap(0, end) / end,
                            write_bytes=access.write_bytes * piece.overlap(start, end) / query)
                     for piece in pieces)

    def rebind_append(op, split_accesses):
        if op.vector_schedule != "row_copy":
            return op.vector_accesses
        bindings = []
        base = 0
        for index, (source, pieces) in enumerate(zip(op.accesses, split_accesses, strict=True)):
            for binding in op.vector_accesses:
                if binding.index != index:
                    continue
                pages = policy_rows.get(source.tensor.name)
                if pages is None:
                    bindings.append(replace(binding, index=base))
                    continue
                destinations = [(part, page) for part, page in enumerate(pages) if pieces[part].write_bytes]
                if len(destinations) != 1 or binding.direction != "write":
                    # A boundary-crossing append needs multiple projected destinations.
                    return op.vector_accesses
                part, page = destinations[0]
                row_bytes = source.tensor.bytes / (end * workload.batch)
                continuous = (binding.group_indices is None and (workload.batch == 1 or query == end))
                grouped = (binding.group_indices, binding.group_stride_bytes) == (query, end * row_bytes)
                if (not row_bytes.is_integer() or binding.offset_bytes != start * row_bytes
                    or binding.wrap_bytes is not None or binding.group_offsets_bytes is not None
                    or binding.value_stride_bytes is not None or not (continuous or grouped)):
                    raise EvaluationError(f"placement.kv_pages: {op.name!r} has an incompatible append address view")
                stride = page.tensor.bytes / workload.batch
                per_sequence = ({"group_indices": query, "group_stride_bytes": int(stride)}
                                if workload.batch > 1 else {})
                bindings.append(replace(binding, index=base + part, offset_bytes=int((start - page.start) * row_bytes),
                                        **per_sequence))
            base += len(pieces)
        return tuple(bindings)

    ops = []
    for op in workload.ops:
        reduction = op.softmax_reduction
        if reduction is not None and op.fusion_group in layouts:
            pieces = policy_rows[layouts[op.fusion_group]]
            reduction = replace(reduction, key_ranges=tuple((p.tensor.name, p.start, p.stop) for p in pieces))
        split_accesses = tuple(partition(access) for access in op.accesses)
        ops.append(replace(op, accesses=tuple(part for parts in split_accesses for part in parts),
                           vector_accesses=rebind_append(op, split_accesses), softmax_reduction=reduction))
    preferred = {piece.tensor.name: (piece.tier,) for pieces in policy_rows.values() for piece in pieces}
    return replace(workload, ops=ops), preferred

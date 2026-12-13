"""Ordered tensor-placement rules and the physical shards of packed MoE banks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from noblewoods.ir import Access, Tensor, Workload
from noblewoods.kv_extent import PagePolicy, split_kv
from noblewoods.mappers import EvaluationError


def _indices(value: Any, label: str) -> Optional[frozenset[int]]:
    if value is None:
        return None
    if type(value) is int:
        value = [value]
    if isinstance(value, str):
        items = set()
        for part in value.split(","):
            match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part.strip())
            if not match:
                raise EvaluationError(f"{label} needs an integer, list, or inclusive range such as '0-7,12'")
            start = int(match[1])
            end = int(match[2]) if match[2] is not None else start
            if end < start:
                raise EvaluationError(f"{label} range {part!r} has its endpoints reversed")
            items.update(range(start, end + 1))
        return frozenset(items)
    if (not isinstance(value, (list, tuple)) or not value
            or any(type(item) is not int or item < 0 for item in value)):
        raise EvaluationError(f"{label} needs non-negative integer IDs")
    return frozenset(value)


@dataclass(frozen=True)
class PlacementRule:
    levels: Tuple[str, ...]
    tensor: str = "*"
    cls: Optional[str] = None
    layers: Optional[frozenset[int]] = None
    expert_ids: Optional[frozenset[int]] = None
    expert_rank: Optional[Tuple[str, int]] = None
    optional: bool = False
    pages: Optional[PagePolicy] = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PlacementRule:
        if not isinstance(raw, Mapping):
            raise EvaluationError("each placement rule must be a mapping")
        valid = {"level", "levels", "tensor", "class", "layers", "experts", "optional", "slices", "kv_pages"}
        unknown = set(raw) - valid
        if unknown:
            raise EvaluationError(f"unknown placement rule fields: {', '.join(sorted(unknown))}")
        if ("level" in raw) == ("levels" in raw):
            raise EvaluationError("a placement rule needs exactly one of 'level' or 'levels'")
        levels = [raw["level"]] if "level" in raw else raw["levels"]
        if not isinstance(levels, (list, tuple)) or not levels or any(not isinstance(x, str) or not x for x in levels):
            raise EvaluationError("placement levels must be non-empty names, in preference order")
        if len(set(levels)) != len(levels):
            raise EvaluationError("placement levels must be distinct")
        pattern = raw.get("tensor", "*")
        tensor_class = raw.get("class")
        if not isinstance(pattern, str) or not pattern or (tensor_class is not None and not isinstance(tensor_class, str)):
            raise EvaluationError("placement tensor glob and class must be names")
        selector = raw.get("experts")
        rank = re.fullmatch(r"(hot|cold):(\d+)", selector) if isinstance(selector, str) else None
        optional = raw.get("optional", False)
        if not isinstance(optional, bool):
            raise EvaluationError("placement optional must be a boolean")
        if "slices" in raw:
            from noblewoods.physical_placement import parse_slices

            parse_slices(raw["slices"], "placement.slices")
        pages = PagePolicy.from_dict(raw["kv_pages"]) if "kv_pages" in raw else None
        if pages is not None and (len(levels) != 2 or tensor_class != "kv_cache" or selector is not None):
            raise EvaluationError("placement.kv_pages needs class kv_cache and two ordered levels")
        return cls(tuple(levels), pattern, tensor_class, _indices(raw.get("layers"), "placement layers"),
                   None if rank else _indices(selector, "placement experts"),
                   (rank[1], int(rank[2])) if rank else None, optional, pages)

    @property
    def selects_experts(self) -> bool:
        return self.expert_ids is not None or self.expert_rank is not None

    def matches(self, tensor: Tensor, layer: Optional[int]) -> bool:
        return (fnmatchcase(tensor.name, self.tensor) and (self.cls is None or self.cls == tensor.cls)
                and (self.layers is None or layer in self.layers))

    def experts(self, entries: Mapping[int, Mapping[str, float]]) -> frozenset[int]:
        if self.expert_ids is not None:
            return self.expert_ids.intersection(entries)
        if self.expert_rank is None:
            return frozenset(entries)
        side, limit = self.expert_rank
        ranked = sorted(entries, key=lambda i: (-entries[i]["probability"], i))
        hot = frozenset(ranked[:limit])
        return hot if side == "hot" else frozenset(entries) - hot


def _layer(tensor: str, weight_meta: Mapping[str, Any]) -> Optional[int]:
    if tensor in weight_meta:
        return weight_meta[tensor]["layer"]
    match = re.search(r"(?:^|\.)L(\d+)\.", tensor)
    return int(match[1]) if match else None


def prepare_placement(
    workload: Workload, rules: Sequence[Mapping[str, Any]], *, partition_banks: Sequence[str] = (),
    matched_rules: Optional[set[int]] = None,
) -> Tuple[Workload, Dict[str, Tuple[str, ...]], Dict[str, str]]:
    """Return an IR with explicitly selected expert shards, candidate levels, and shard-to-bank aliases.

    Rules are first-match. ``tensor`` is a shell glob or an exact tensor name, ``layers`` is a list or inclusive
    range, and ``experts`` is a global-ID list/range, ``hot:N`` (largest routing marginals on the modeled EP rank),
    or ``cold:N`` (remaining experts). Missing routing statistics imply uniform marginals and global-ID tie-breaks.
    Multiple candidate ``levels`` allow the caller to fill a near level by traffic per resident byte and spill to the
    later levels. A single ``level`` is binding. An unmatched rule is an error unless explicitly marked optional.
    """
    policy = [PlacementRule.from_dict(rule) for rule in rules]
    if not policy and not partition_banks:
        return workload, {}, {}
    matches: set[int] = set()
    logical_names = workload.meta.get("placement_aliases", {})
    weights = workload.meta.get("weights", {})
    banks = workload.meta.get("expert_banks", {})
    preferences = {}
    aliases = {}
    partitions = {}
    pages = {}
    for name, tensor in workload.tensors().items():
        logical = replace(tensor, name=logical_names[name]) if name in logical_names else tensor
        layer = _layer(logical.name, weights)
        applies = [(i, rule) for i, rule in enumerate(policy) if rule.matches(tensor, layer)
                   or (name in logical_names and rule.matches(logical, layer))]
        if name in banks and (name in partition_banks or any(rule.selects_experts for _, rule in applies)):
            expert_data = {int(i): entry for i, entry in banks[name]["experts"].items()}
            total_fetches = sum(entry["expected_reads"] for entry in expert_data.values())
            layer_data = {int(i): entry for i, entry in banks[name].get("layer_experts", {}).items()} or expert_data
            selected = {}
            for idx, rule in applies:
                for exp in rule.experts(layer_data).intersection(expert_data):
                    if exp not in selected:
                        selected[exp] = rule.levels
                        matches.add(idx)
            pieces = []
            for eid, entry in sorted(expert_data.items()):
                shard = replace(tensor, name=f"{name}#expert={eid}", bytes=tensor.bytes / len(expert_data),
                                expert_shard=(name.split(".moe.", 1)[0], eid))
                aliases[shard.name] = name
                frac = entry["expected_reads"] / total_fetches if total_fetches else 1.0 / len(expert_data)
                pieces.append((shard, frac))
                if eid in selected:
                    preferences[shard.name] = selected[eid]
            partitions[name] = pieces
        else:
            for idx, rule in applies:
                if not rule.selects_experts:
                    if rule.pages is None:
                        preferences[name] = rule.levels
                    else:
                        pages[name] = rule
                    matches.add(idx)
                    break

    if matched_rules is not None:
        matched_rules.update(matches)
    elif len(matches) < len(policy):
        unmatched = [str(i + 1) for i, rule in enumerate(policy) if i not in matches and not rule.optional]
        if unmatched:
            raise EvaluationError(f"placement rule(s) {', '.join(unmatched)} selected no tensor after earlier rules")

    workload, page_homes = split_kv(workload, pages)
    preferences.update(page_homes)
    if not partitions:
        return workload, preferences, aliases

    def accesses(access: Access) -> Sequence[Access]:
        pieces = partitions.get(access.tensor.name)
        if pieces is None:
            return (access,)
        if access.write_bytes:
            raise EvaluationError(f"expert placement currently requires read-only bank {access.tensor.name!r}")
        # A grouped GEMM consumes one logical operand even when its upstream fetch used multiple physical levels.
        # Keep the full no-traffic operand descriptor once for analytic mapper reuse; each shard keeps its own reads.
        return tuple(Access(shard, access.read_bytes * frac,
                            operand_bytes=(access.operand_bytes if j == 0 else 0.0)
                            if access.operand_bytes is not None else None)
                     for j, (shard, frac) in enumerate(pieces))

    ops = [replace(op, accesses=tuple(part for acc in op.accesses for part in accesses(acc))) for op in workload.ops]
    return replace(workload, ops=ops), preferences, aliases

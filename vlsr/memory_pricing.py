"""Short-lived memoization for deterministic memory pricing during evaluation."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields, is_dataclass
from itertools import chain
from math import copysign

from vlsr.marginal_trace import exact_key


class _PricingMemo:
    def __init__(self):
        self.compile_routes = _compiled_declaration.get()
        self.compiled_routes = None
        self.hardware = OrderedDict()
        self.timing = OrderedDict()
        self.geometry = OrderedDict()
        self.paths = OrderedDict()
        self.tier_paths = OrderedDict()
        self.charged_paths = OrderedDict()
        self.events = OrderedDict()
        self.bandwidth = OrderedDict()
        self.addressed = OrderedDict()
        self.service = OrderedDict()
        self.transfers = OrderedDict()
        self.route_snapshots = OrderedDict()
        self.snapshot_levels = OrderedDict()
        self.compiled_levels = OrderedDict()
        self.verified_tokens = {}


active_pricing = ContextVar("active_memory_pricing", default=None)
_route_snapshot = ContextVar("memory_route_snapshot", default=None)
_compiled_declaration = ContextVar("compiled_declaration_routes", default=False)
_rank_routes = ContextVar("compiled_expert_rank_routes", default=None)


class _RankRoutes:
    def __init__(self):
        self.routes = OrderedDict()
        self.transfers = OrderedDict()


@contextmanager
def compiled_rank_routes():
    """Reuse native memory pricing across ranks of one private expert study."""
    if not _compiled_declaration.get() or _rank_routes.get() is not None:
        yield
        return
    marker = _rank_routes.set(_RankRoutes())
    try:
        yield
    finally:
        _rank_routes.reset(marker)


class _RouteBatch:
    def __init__(self, memo, hw):
        self.memo = memo
        self.hw = hw
        self.configuration = None

    def resolve(self):
        if self.configuration is None:
            memo, hw = self.memo, self.hw
            token = configuration_token(memo.hardware, hw, hw, native_only=True)
            if token is None:
                self.configuration = hw, None
                return self.configuration
            snapshot = memo.route_snapshots.get(token)
            if snapshot is None:
                try:
                    snapshot_hw = deepcopy(hw)
                except RecursionError:
                    # Deep unused metadata can exceed the copy stack even
                    # when the live route needs none of it.
                    self.configuration = hw, None
                    return self.configuration
                snapshot = snapshot_hw, object()
                remember(memo.route_snapshots, token, snapshot, limit=16)
                for level in snapshot_hw.memory:
                    remember(memo.snapshot_levels, id(level), (level, object()), limit=128)
            self.configuration = snapshot
        return self.configuration


@contextmanager
def compiled_declaration_routes(enabled):
    """Use stable identities for hardware compiled from a private declaration."""
    marker = _compiled_declaration.set(enabled)
    try:
        yield
    finally:
        _compiled_declaration.reset(marker)


@contextmanager
def memory_pricing_scope():
    """Bound reuse to one evaluation."""
    token = active_pricing.set(_PricingMemo())
    try:
        yield
    finally:
        active_pricing.reset(token)


def remember(cache, key, value, *, limit=4096):
    if len(cache) >= limit:
        cache.popitem(last=False)
    cache[key] = value
    return value


@contextmanager
def memory_route_snapshot(hw):
    """Reuse private route inputs in a batch priced by the built-in backends.

    The caller owns the batch and runs no extension callbacks inside it.
    Observe the source at the first eligible lookup in each batch.
    The private copy is never handed to the mapper or the caller.
    """
    memo = active_pricing.get()
    marker = _route_snapshot.set(_RouteBatch(memo, hw) if memo is not None else None)
    try:
        yield
    finally:
        _route_snapshot.reset(marker)


def disable_compiled_routes():
    """Use live inputs for the rest of an evaluation that invokes an extension."""
    memo = active_pricing.get()
    if memo is not None:
        memo.compile_routes = False
        memo.compiled_routes = None
        memo.compiled_levels.clear()
    ranks = _rank_routes.get()
    if ranks is not None:
        ranks.routes.clear()
        ranks.transfers.clear()


def invoke_pricing_extension(callback, /, **options):
    """Run a registry extension without inheriting compiled declaration ownership."""
    disable_compiled_routes()
    with compiled_declaration_routes(False):
        return callback(**options)


def prepare_compiled_routes(hw, *, callbacks=False):
    """Assign identities after selecting the hardware for this evaluation."""
    memo = active_pricing.get()
    if memo is None or not memo.compile_routes:
        return
    if callbacks or not _compiled_declaration.get():
        disable_compiled_routes()
        return
    if memo.compiled_routes is None:
        memo.compiled_routes = OrderedDict()
    _compiled_route(memo, hw)


def _compiled_route(memo, hw):
    routes = memo.compiled_routes
    entry = routes.get(id(hw))
    if entry is not None:
        return entry[1]

    ranks = _rank_routes.get()
    shared = ranks.routes.get(id(hw)) if ranks is not None else None
    if shared is None:
        snapshot = _RouteBatch(memo, hw).resolve()
        if ranks is not None and snapshot[1] is not None:
            remember(ranks.routes, id(hw), (hw, snapshot), limit=32)
    else:
        snapshot = shared[1]
    remember(routes, id(hw), (hw, snapshot), limit=32)
    route_hw, identity = snapshot
    if identity is not None:
        remember(routes, id(route_hw), (route_hw, snapshot), limit=32)
        if shared is not None:
            for level in route_hw.memory:
                if id(level) not in memo.snapshot_levels:
                    remember(memo.snapshot_levels, id(level), (level, object()), limit=128)
        for level in hw.memory:
            if id(level) not in memo.compiled_levels:
                remember(memo.compiled_levels, id(level), (level, object()), limit=128)
    return snapshot


def route_configuration(memo, hw):
    if memo.compiled_routes is not None:
        return _compiled_route(memo, hw)
    active = _route_snapshot.get()
    if active is not None and active.memo is memo and active.hw is hw:
        return active.resolve()
    return hw, configuration_token(memo.hardware, hw, hw)


def active_route_snapshot(hw):
    """Return private route inputs for native transfer pricing."""
    memo = active_pricing.get()
    if memo is not None and memo.compiled_routes is not None:
        snapshot, token = _compiled_route(memo, hw)
        ranks = _rank_routes.get()
        transfers = ranks.transfers if ranks is not None else memo.transfers
        return (transfers, snapshot, token) if token is not None else None
    active = _route_snapshot.get()
    if active is None:
        return None
    if hw is active.hw:
        snapshot, token = active.resolve()
    elif active.configuration is not None and hw is active.configuration[0]:
        snapshot, token = active.configuration
    else:
        return None
    if token is not None:
        return active.memo.transfers, snapshot, token
    return None


def configuration_token(cache, owner, *values, native_only=False):
    """Return the same token while the observed configuration is unchanged."""
    identity = id(owner)
    entry = cache.get(identity)
    if entry is not None:
        _, token, _, _, native, watch = entry
        # Fast path: skip _unchanged when already verified in this pricing scope.
        memo = active_pricing.get()
        if memo is not None:
            verified = memo.verified_tokens.get(identity)
            if verified is not None and verified[0] is cache and verified[1] is token:
                return token if native or not native_only else None
        if _unchanged(*watch):
            if memo is not None:
                memo.verified_tokens[identity] = (cache, token)
            return token if native or not native_only else None
        del cache[identity]
        if memo is not None:
            memo.verified_tokens.pop(identity, None)

    mappings = []
    lists = []
    native = True
    seen = set()
    pending = list(values)
    while pending:
        value = pending.pop()
        kind = type(value)
        if kind in (type(None), bool, int, float, str, bytes) or id(value) in seen:
            continue
        seen.add(id(value))
        if kind is dict:
            keys, items = tuple(value), tuple(value.values())
            # Retain the original references so their identities cannot be recycled.
            mappings.append((value, (keys, items), tuple(map(id, keys)), tuple(map(id, items))))
            pending.extend(keys)
            pending.extend(items)
        elif kind is list:
            items = tuple(value)
            lists.append((value, items, tuple(map(id, items))))
            pending.extend(items)
        elif kind in (tuple, frozenset):
            pending.extend(value)
        elif is_dataclass(value) and kind.__dataclass_params__.frozen:
            native = native and kind.__module__.startswith("vlsr.")
            pending.extend(getattr(value, field.name) for field in fields(value))
        else:
            # An opaque object may carry state we cannot track.
            return None

    token = object()
    dicts = tuple(mapping for mapping, _, _, _ in mappings)
    sequences = tuple(sequence for sequence, _, _ in lists)
    watch = (dicts, tuple(len(keys) for _, _, keys, _ in mappings),
             tuple(chain.from_iterable(ids for _, _, keys, items in mappings for ids in (keys, items))),
             sequences, tuple(len(items) for _, _, items in lists),
             tuple(chain.from_iterable(items for _, _, items in lists)))
    remember(cache, identity, (owner, token, mappings, lists, native, watch), limit=128)
    return token if native or not native_only else None


def _unchanged(dicts, dict_lengths, dict_ids, sequences, sequence_lengths, sequence_ids):
    """Whether every observed dict and list still holds the same objects in order.

    With each container's length unchanged, the concatenated identities split
    at the same boundaries, so one flat comparison equals a per-container one.
    The original key and item tuples stay referenced by the cache entry, so no
    recorded identity can be recycled while the entry lives.
    """
    return (tuple(map(len, dicts)) == dict_lengths
            and tuple(map(len, sequences)) == sequence_lengths
            and tuple(map(id, chain.from_iterable(chain.from_iterable(zip(dicts, map(dict.values, dicts))))))
            == dict_ids
            and tuple(map(id, chain.from_iterable(sequences))) == sequence_ids)


def scalar_key(value):
    # Native nonzero floats already have exact equality. Tag other types and
    # distinguish signed zeros so a hit preserves the original arithmetic.
    if type(value) is float:
        return value if value else (float, copysign(1.0, value))
    return exact_key(value)

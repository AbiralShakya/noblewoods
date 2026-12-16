"""Whole read credits and their causal release at the requesting controller."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, ulp

from noblewoods.mappers.base import LevelTraffic, link_path, reservation_bytes
from noblewoods.marginal_trace import maximum


@dataclass(frozen=True)
class CreditPath:
    controller_sram: str | None
    transactions: int
    slots: int
    single_read: object
    transaction_bytes: float
    pin_spacing_s: float = float()
    controller_register_link: str | None = None
    minimum_round_trip_s: float = float()


def install_asserted_windows(hw):
    """Install explicit credit bounds on the same controller issue/release path."""
    from noblewoods.fabric import read_window_paths
    from noblewoods.memory_completion import path_timing
    from noblewoods.mappers.base import LevelTraffic

    declarations = hw.meta.get("asserted_read_windows", {})
    if not declarations:
        return hw
    credits = {}
    topology = hw.meta["fabric"]["memory"]
    for level in hw.memory:
        if level.name not in declarations:
            continue
        base = topology[level.name]["read_window"]
        granule = base["transaction_bytes"]
        access = {level.name: {"transaction": LevelTraffic(read_bytes=granule)}}
        candidates = []
        boundary = f"asserted.memory.{level.name}.read_window"
        for path in read_window_paths(hw, level, access, initial_state=False):
            if path.credit_cut is None:
                raise ValueError(f"{boundary}: requires a resolved controller issue and release")
            issue, release = path.credit_cut
            single = replace(path, stages=path.stages[issue:release], credit_cut=None, read_credits=None)
            candidates.append((path_timing(single)[1], single))
        if not candidates:
            raise ValueError(f"{boundary}: requires a priced read path")
        minimum, single = max(candidates, key=lambda row: row[0])
        if "round_trip_s" in declarations[level.name]:
            value = declarations[level.name]["round_trip_s"]
            if value < minimum:
                raise ValueError(f"{boundary}.round_trip_s.value: must cover {minimum:g} s of causal return")
        credits[level.name] = (base.get("buffer_tier") or base["buffer_link"], base["minimum_outstanding_transactions"],
                               single, granule, granule / level.bandwidth_bytes_per_s)
    return replace(hw, meta={**hw.meta, "range_read_credits": credits})


def resolve_windows(base, changed, reports):
    """Recheck shared SRAM, grow all windows that fit, and cap issue otherwise."""
    from noblewoods.fabric import read_window_paths
    from noblewoods.memory_completion import path_timing

    fabric = base.meta.get("fabric", {})
    current = base.meta.get("residency", {}).get("controller_buffer_bytes", {})
    topology = fabric.get("memory", {})
    windows, required, controller_paths = {}, defaultdict(int), {}
    changed_stages = changed.meta.get("range_memory_delays", {})
    for level in changed.memory:
        old = topology.get(level.name, {}).get("read_window")
        if old is None:
            continue
        windows[level.name] = old
        links = (*link_path(level), *(level.request_path or ()))
        location_changed = any((kind, name, direction) in changed_stages
                               for kind, names, directions in (
                                   ("memory_port", (level.name,), ("read",)),
                                   ("device_first_beat", (level.name,), ("read",)),
                                   ("controller_stage", (level.name,), ("request", "response")),
                                   ("crossing_phase", (level.name,), (None,)),
                                   ("memory_idle_read", (level.name,), (None,)),
                                   ("link_delay", links, ("read", "request")),
                                   ("link_router", links, ("read", "request")))
                               for name in names for direction in directions)
        if location_changed:
            granule = old["transaction_bytes"]
            access = {level.name: {"transaction": LevelTraffic(read_bytes=granule)}}
            known = None
            for path in read_window_paths(changed, level, access, initial_state=False):
                if path.credit_cut is None:
                    from noblewoods.fixed_plan import ReplayUnavailable

                    buffer, amount = old.get("buffer_tier") or old["buffer_link"], old["reserved_bytes"]
                    raise ReplayUnavailable(f"memory.{buffer}.capacity_bytes: {level.name} has no known controller "
                                            f"issue/release cut for the {amount:g} B read-window reservation")
                issue, release = path.credit_cut
                stages = path.stages[issue:release]
                if any(stage.range_cost for stage in stages):
                    single = replace(path, stages=stages, credit_cut=None)
                    seconds = path_timing(single)[1]
                    if known is None or seconds > known:
                        known = seconds
                        controller_paths[level.name] = single
            if known is not None:
                round_trip = max(old["nominal_round_trip_s"], known)
                asserted = base.meta.get("asserted_read_windows", {}).get(level.name, {})
                fixed = asserted.get("slots")
                slots = fixed if fixed is not None else ceil(level.bandwidth_bytes_per_s * round_trip / granule)
                windows[level.name] = dict(old, reserved_bytes=slots * granule,
                                           minimum_outstanding_transactions=slots, nominal_round_trip_s=round_trip,
                                           known_read_completion_s=known)
        if buffer := old.get("buffer_tier"):
            required[buffer] += windows[level.name]["reserved_bytes"]
    if not windows:
        return changed
    extra_fits = {}
    for buffer, amount in required.items():
        free = min((row.capacity_bytes - row.used_bytes - row.reserved_staging_bytes -
                    row.reserved_scratch_bytes - (report.options.get("pool_reserved_bytes") or {}).get(buffer, int())
                    for report in reports for row in report.levels if row.name == buffer), default=int())
        # Peak reticle occupancy can be tighter than the pooled capacity. Keep
        # those regions' allocation fixed if their spare locality is unknown.
        if any(row.busiest_reticle_bytes is not None for report in reports
               for row in report.levels if row.name == buffer):
            free = 0
        level = next(tier for tier in base.memory if tier.name == buffer)
        extra_fits[buffer] = reservation_bytes(base, level, amount) - reservation_bytes(base, level, current[buffer]) <= max(0, free)
    credits, ledger = dict(base.meta.get("range_read_credits", {})), {}
    for name, window in windows.items():
        old = topology[name]["read_window"]
        buffer = old.get("buffer_tier")
        installed = window if buffer and extra_fits[buffer] else old
        ledger[name] = {
            "controller_sram": buffer, "controller_host": topology[name].get("host"),
            **({"controller_register_link": old["buffer_link"]} if "buffer_link" in old else {}),
            "reservation_bytes": installed["reserved_bytes"],
            "requested_bytes": window["reserved_bytes"], "slots": installed["minimum_outstanding_transactions"],
            "transaction_bytes": old["transaction_bytes"], "baseline_bytes": old["reserved_bytes"],
            "release": "read response delivered to the requesting controller, before optional staging",
        }
        if name in controller_paths:
            # Host delivery and staging follow the release of this credit.
            level = next(tier for tier in changed.memory if tier.name == name)
            granule = old["transaction_bytes"]
            credits[name] = (buffer or old["buffer_link"], installed["minimum_outstanding_transactions"],
                             controller_paths[name], granule, granule / level.bandwidth_bytes_per_s)
    pool_reservations = {buffer: required[buffer] if fits else current[buffer]
                         for buffer, fits in extra_fits.items()}
    meta = {**changed.meta, "range_read_credits": credits, "range_read_windows": ledger,
            "residency": {**changed.meta.get("residency", {}), "controller_buffer_bytes": pool_reservations}}
    memory = {**topology, **{name: {**topology[name], "read_window": {
        **window, "reserved_bytes": ledger[name]["reservation_bytes"],
        "minimum_outstanding_transactions": ledger[name]["slots"]}}
        for name, window in windows.items()}}
    return replace(changed, meta={**meta, "fabric": {**changed.meta["fabric"], "memory": memory}})


def read_credits(hw, name, wire_bytes):
    credit = hw.meta.get("range_read_credits", {}).get(name)
    if credit is None:
        return None
    buffer, slots, single, granule, pin_spacing = credit
    register_link = (hw.meta.get("fabric", {}).get("memory", {}).get(name, {})
                     .get("read_window", {}).get("buffer_link"))
    minimum = hw.meta.get("asserted_read_windows", {}).get(name, {}).get("round_trip_s", float())
    return CreditPath(None if register_link else buffer, ceil(wire_bytes / granule - ulp(wire_bytes / granule)),
                      slots, single, granule, pin_spacing, register_link, minimum)


def credit_completion(credit, first, last, logic, memory, stream_scale, walk):
    """Compose credit reuse at issue with the existing sustained-service train.

    For FIFO credits the kth response is at least one unloaded round trip
    after the response k-slots. The no-credit stream supplies the other
    predecessor (spacing after the previous response). For N transactions
    this max-plus recurrence has a closed form, so a large tensor needs no
    per-burst allocation. Read and write still share ordinary DQ service.
    """
    from noblewoods.fixed_plan import fixed_memory_replay

    span = credit.transactions - 1
    groups, remainder = divmod(span, credit.slots)
    active = fixed_memory_replay()
    if active is None:
        round_trip = walk(credit.single_read, logic, memory, 0.0, False, stream_scale)[1]
    else:
        rtts = active[0].credit_roundtrips
        key = (id(credit.single_read), logic, memory, tuple((stream_scale or {}).items()))
        if key not in rtts:
            rtts[key] = walk(credit.single_read, logic, memory, 0.0, False, stream_scale)[1]
        round_trip = rtts[key]
    if credit.minimum_round_trip_s:
        round_trip = maximum(round_trip, credit.minimum_round_trip_s)
    spacing = (last - first) / span if span else 0.0
    # A window that sustains even installed DQ cannot impose a lower
    # rate on the shared path. Finite first/last-beat bounds do not
    # necessarily expose the trailing slot of the controller stream.
    supports_pin_rate = credit.slots * credit.pin_spacing_s / memory >= round_trip
    final = last if not groups or supports_pin_rate else max(last, first + groups * round_trip + remainder * spacing)
    return final, {"controller_sram": credit.controller_sram, "transactions": credit.transactions,
                   **({"controller_register_link": credit.controller_register_link}
                      if credit.controller_register_link else {}),
                   "slots": credit.slots, "transaction_bytes": credit.transaction_bytes,
                   "release": "read response", "credit_round_trip_s": round_trip, "binding": final > last}


def unsupported_mixed_credits(tier, credit):
    from noblewoods.fixed_plan import ReplayUnavailable

    register = credit.get("controller_register_link")
    field = f"links.{register}" if register else f'memory.{credit["controller_sram"]}.capacity_bytes'
    slots = credit["slots"]
    capacity = slots * credit["transaction_bytes"]
    raise ReplayUnavailable(f"{field}: {tier} has {slots} credits in {capacity:g} B; "
                            "credit-limited mixed read/write DQ needs the command order for this path")

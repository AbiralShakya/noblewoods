"""Repeated speculative-round heat on the installed cooling boundaries."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import fsum, isfinite

from noblewoods.backends import hotspot as hs, physical_thermal
from noblewoods.dram_temperature import apply_state, temperature_state, tier_state
from noblewoods.evaluate import BITS_PER_BYTE, DEFAULT_INCLUDE_LATENCY, PJ
from noblewoods.mappers.base import LevelTraffic
from noblewoods.range_transport import message_leg
from noblewoods.serving_schedule_heat import (QUALIFIED, _Assembly, _billed_standby, _close,
                                             _dram_operating_record, _temperature_priced)
from noblewoods.serving_thermal import REQUEST_ENERGY_GAP, unqualified
from noblewoods.serving_transport import (adapter_pipeline, adapter_standby, copy_seconds, pace_adapter,
                                           price_resident_copy)
from noblewoods.thermal import PackageThermal
from noblewoods.thermal_transient import power_phases


def _require(condition, reason):
    if not condition:
        raise hs.StackError(reason)


def _amount(value):
    return value is not None and isfinite(value) and value >= 0


def _complete(row):
    return bool(row and row.get("status") == "complete" and not row.get("missing"))


class _PackageHeat:
    """Use the reviewed placement and standby bounds on one existing stack."""

    def __init__(self, name, pool, options):
        self.pool = pool
        self.reasons = set()
        self.reference = {}
        self.refresh = defaultdict(set)
        self.placements = {}
        self.modules = {}
        hw = pool.hardware
        fabric = hw.meta.get("fabric", {})
        _require(physical_thermal(hw) and fabric and pool.replicas == 1,
                 f"Pool {name} needs one physical replica with generated package geometry.")
        _require(not (fabric.get("wafer_stitch") or fabric.get("power_delivery") or hw.package.thermal_stack
                      or hw.thermal.transient is not None or hw.meta.get("thermal_component_characterization")
                      or hw.package.static_power_w_per_c
                      or any(level.location == "off_package" for level in hw.memory)),
                 f"Pool {name} needs fixed thermal materials, supported call prices and local power sources.")
        model = PackageThermal(hw, link_die_fraction=options.get("link_die_fraction"))
        stack, blocks, chips = model.geometry
        _require(chips == hw.system.chips, f"Pool {name} needs a placed receipt for each physical package.")
        self.modules[name] = model
        limits = {"*": model.values["tj_limit_c"], **hw.thermal.tj_max_c}
        self.assembly = _Assembly(hw, (stack, blocks, chips), limits)
        self.dynamic = Counter()
        self.board_dynamic = Counter()
        self.copy_levels = set()

    def standby(self, pool, chips, priced_hw, terms, report):
        hw = self.modules[pool].hw
        if not terms or any(not key.startswith("static:") or not isfinite(watts) or watts < 0
                            for key, watts in terms.items()):
            raise hs.StackError("Installed standby needs a local source for every priced term.")
        # The isolated report prices the hottest installed adapter. Restore each
        # chip's compiled idle value once in the repeated standby map.
        adapters = hw.meta.get("serving_adapter_idle_w_by_chip", {})
        for port, watts in adapters.items():
            key = f"static:serving_adapter:{port}"
            if len(watts) != hw.system.chips or key not in terms or any(not isfinite(w) or w < 0 for w in watts):
                raise hs.StackError(f"The installed {port} standby does not map to every chip.")
        for chip in chips:
            row = {**terms, **{f"static:serving_adapter:{port}": watts[chip] for port, watts in adapters.items()}}
            previous = self.reference.setdefault((pool, chip), {})
            for term, watts in row.items():
                previous[term] = max(watts, previous.get(term, 0.0))
        for level in priced_hw.memory:
            if _temperature_priced(level):
                row = report.thermal_detail.get("dram_temperature", {}).get(level.name, {})
                if row.get("status") != "within specification" or "energy_reason" in row:
                    raise hs.StackError(f"{level.name} needs a qualified refresh operating band.")
                self.refresh[pool, level.name].add(self._refresh_price(level))

    @staticmethod
    def _refresh_price(level):
        timing = _dram_operating_record(level)
        return timing["refresh_mode"], timing["refresh_rate_multiplier"], tuple(sorted(timing["timings_ns"].items()))

    def _place(self, choices):
        if choices in self.placements:
            return self.placements[choices]
        placed = Counter()
        ranks = set()
        for pool, chip, term in choices:
            model = self.modules[pool]
            ranks.add((pool, chip))
            if term.startswith("static:serving_adapter:") and (
                    f"adapter:{term.split(':', 2)[2]}" not in model.targets):
                raise hs.StackError(f"Pool {pool} has an unplaced serving adapter standby source.")
            # Keep the static tag for DRAM's base/core placement rules.
            single = {term: 1.0}
            for rail in (0.0, 1.0):
                on, off = model.place(single, base_share=rail, active=1, rank=chip)
                if off or not any(on.values()):
                    raise hs.StackError(f"Pool {pool}, chip {chip} cannot place all of {term}.")
                for block, fraction in on.items():
                    if fraction:
                        placed[block] = max(placed[block], fraction)
        self.placements[choices] = placed, ranks
        return self.placements[choices]

    def _standby_map(self):
        placed, board, domains = Counter(), {}, {}
        for pool, model in self.modules.items():
            rows = [row for (name, _), row in self.reference.items() if name == pool]
            if not rows:
                raise hs.StackError(f"Pool {pool} has no installed standby receipt.")
            common = {key: max(row.get(key, 0.0) for row in rows) for key in set().union(*rows)}
            adapters = model.hw.meta.get("serving_adapter_idle_w_by_chip", {})
            for chip in range(model.hw.system.chips):
                # The evaluator's declared reference terms describe the installed
                # device even if this chip did not execute a pipeline stage.
                reference = self.reference.get((pool, chip), {
                    **common, **{f"static:serving_adapter:{port}": watts[chip] for port, watts in adapters.items()}})
                laws, _ = model.leakage_laws(reference)
                upper, bounds = model.leakage_upper(reference, laws)
                board[pool, chip] = fsum(upper.values())
                for term, watts in upper.items():
                    if not watts:
                        continue
                    weights, _ = self._place(((pool, chip, term),))
                    for block, share in weights.items():
                        placed[block] += watts * share
                        if term in bounds:
                            maximum = bounds[term][1]
                            domains[block] = min(domains.get(block, maximum), maximum)
        return placed, board, domains

    def _check_refresh(self, bound):
        for pool, model in self.modules.items():
            local = {"block_assignments": model.geometry[1],
                     "tj_c": {name: bound["tj_c"][name] for name in {row["die"] for row in model.geometry[1].values()}}}
            for level in model.hw.memory:
                timing = _dram_operating_record(level)
                if _temperature_priced(level):
                    maximum = tier_state(level, local)
                    minimum = temperature_state(level.technology, bound["ambient_c"], timing.get("temperature"))
                    if minimum["status"] != "within specification" or maximum["status"] != "within specification":
                        self.reasons.add(f"Pool {pool}, {level.name} needs a qualified temperature and refresh band.")
                        continue
                    required = apply_state(level, maximum, static_enabled=True)
                    cold = apply_state(level, minimum, static_enabled=True)
                    if (maximum["status"] != "within specification" or "energy_reason" in maximum
                            or minimum["status"] != "within specification" or "energy_reason" in minimum
                            or self.refresh[pool, level.name] != {self._refresh_price(required)}
                            or self._refresh_price(required) != self._refresh_price(cold)):
                        self.reasons.add(f"Pool {pool}, {level.name} needs joint refresh and service repricing.")
                elif timing:
                    dies = {row["die"] for row in local["block_assignments"].values()
                            if f"memory:{level.name}" in row["inputs"] or f"base:memory:{level.name}" in row["inputs"]}
                    if not dies or max(local["tj_c"][die] for die in dies) > model.values["dram_normal_refresh_max_c"]:
                        self.reasons.add(f"Pool {pool}, {level.name} lacks a resolved normal-refresh temperature bound.")


    def _power(self, name, chip, terms):
        watts = Counter()
        for term, power in terms.items():
            weights, _ = self._place(((name, chip, term),))
            for block, share in weights.items():
                watts[block] += share * power
        return watts

    def _upper(self, heat):
        for block, watts in heat.items():
            self.dynamic[block] = max(self.dynamic[block], watts)

    def call(self, name, report):
        model = self.modules[name]
        detail = report.thermal_detail
        _require(report.feasible is True and report.thermal_checked and report.thermal_policy != "ignore"
                 and detail.get("status") == QUALIFIED,
                 f"Pool {name} needs a qualified call operating point. "
                 + (detail.get("reason") or detail.get("status", "Call heat is unavailable.")))
        _require(report.options.get("include_latency", DEFAULT_INCLUDE_LATENCY) and _complete(report.memory_completion),
                 f"Pool {name} needs complete call timing. "
                 + ", ".join((report.memory_completion or {}).get("missing", ())))
        _require(not report.metric_coverage.get("step_energy") and report.energy_by_component,
                 f"Pool {name} needs complete call energy. "
                 + ", ".join(report.metric_coverage.get("step_energy", ())))
        _require(not detail.get("power_off_stack_w") and detail.get("block_assignments") == model.geometry[1]
                 and report.power_limit_w == model.hw.package.power_limit_w and report.expert_routing is None,
                 f"Pool {name} needs installed call footprints and board boundaries.")
        trace = getattr(report, "_scheduled_heat", lambda: None)()
        _require(trace is not None, f"Pool {name} needs scheduled component visits and standby from the dispatched call.")
        seconds, visits, standby = trace
        ledger = report.energy_by_component
        _require(_amount(seconds) and seconds > 0 and _close(seconds, report.step_time_s)
                 and all(map(_amount, ledger.values())) and _amount(report.chip_energy_j)
                 and _close(fsum(ledger.values()), report.chip_energy_j),
                 f"Pool {name} call component energy or elapsed time disagrees with its report.")
        _require(report.chips == 1, f"Pool {name} needs independently placed per-chip call power.")
        dynamic_j = fsum(j for term, j in ledger.items() if not _billed_standby(term))
        energy = detail.get("energy_balance", {})
        _require(energy and _close(energy["report_j_installed"], report.system_energy_j)
                 and _close(energy["report_j_per_rank"], report.chip_energy_j)
                 and _close(report.chip_energy_j * report.chips + energy["installed_idle_j"], report.system_energy_j),
                 f"Pool {name} needs a reconciled installed call energy ledger.")
        _require(all(_amount(start) and _amount(span) and all(map(_amount, terms.values()))
                     for start, span, terms in visits)
                 and _close(fsum(j for _, _, terms in visits for j in terms.values()), dynamic_j),
                 f"Pool {name} placed dynamic energy or timing disagrees with its dispatched call.")
        _require(all(_amount(value) for value in standby.values())
                 and _close((dynamic_j + seconds * fsum(detail.get("leakage_w_per_rank", {}).get(term, watts)
                                                       for term, watts in standby.items())), report.chip_energy_j),
                 f"Pool {name} installed standby disagrees with its dispatched call.")
        priced = _refresh_hardware(model.hw, detail)
        chips = range(report.chips)
        self.standby(name, chips, priced, standby, report)
        peak = 0.0
        for _, _, terms in power_phases(seconds, visits):
            peak = max(peak, fsum(terms.values()))
            self._upper(self._power(name, 0, terms))
        scope = model.hw.package.power_limit_scope
        for chip in chips:
            self.board_dynamic[name, chip] = max(self.board_dynamic[name, chip],
                                                 peak if scope == "kernel" else dynamic_j / seconds)
        calls = report.provenance.get("workload_meta", {}).get("pipeline_stages", ())
        return {"seconds": seconds, "dynamic_j": dynamic_j * report.chips,
                "priced_j": report.system_energy_j, "active_chips": report.chips,
                "contexts": [call["context"] for call in calls] if calls else [report.seq_len]}

    def transfer_group(self, name, watts):
        # Each leg has its own occupied span. Unknown relative starts permit
        # their powers to coincide anywhere in the transfer phase.
        self._upper(self._power(name, 0, watts))
        self.board_dynamic[name, 0] = max(self.board_dynamic[name, 0], fsum(watts.values()))
        return fsum(watts.values())

    def verdict(self, name):
        model = self.modules[name]
        static, standby, limits = self._standby_map()
        power = dict(static + self.dynamic)
        bound = self.assembly.qualify(power)
        details = {key: bound[key] for key in (
            "status", "ambient_c", "cooler", "limiting", "margin_c", "tj_c", "grid", "mesh", "reason") if key in bound}
        result = {"envelope": details, "installed_standby_upper_w": fsum(standby.values()),
                  "spatial_upper_map_w": fsum(power.values())}
        if bound["status"] != QUALIFIED:
            self.reasons.add(f"Pool {name}. {bound.get('reason') or bound['status']}")
        else:
            if any(bound["block_temperature_c"][block] > limit for block, limit in limits.items()):
                self.reasons.add(f"Pool {name} exceeds the characterized standby range.")
            self._check_refresh(bound)
            self._check_copy_refresh(name, bound)
        if (limit := model.hw.package.power_limit_w) is not None:
            watts = [power + self.board_dynamic[owner] for owner, power in standby.items()]
            result["board"] = {"limit_w_per_chip": limit, "upper_w_by_chip": watts,
                               "scope": model.hw.package.power_limit_scope or "step"}
            if max(watts) > limit:
                self.reasons.add(f"Pool {name} cannot establish its repeated round board power limit.")
        return result

    def _check_copy_refresh(self, name, bound):
        model = self.modules[name]
        local = {"block_assignments": model.geometry[1], "tj_c": bound["tj_c"]}
        for level in model.hw.memory:
            if level.name not in self.copy_levels or not _temperature_priced(level):
                continue
            state = tier_state(level, local)
            required = apply_state(level, state, static_enabled=True) if state["status"] == "within specification" else None
            if (required is None or state["status"] != "within specification" or "energy_reason" in state
                    or self._refresh_price(required) != self._refresh_price(level)):
                self.reasons.add(f"Pool {name}, {level.name} needs the endpoint copy repriced at the matched refresh band.")


def _refresh_hardware(hw, detail):
    levels = []
    for level in hw.memory:
        _require("array_standby" not in (_dram_operating_record(level) or {}),
                 f"{level.name} needs temperature-dependent installed standby repricing.")
        if _temperature_priced(level):
            band = detail.get("dram_temperature", {}).get(level.name, {})
            _require(band.get("status") == "within specification" and "energy_reason" not in band,
                     f"{level.name} has no qualified DRAM refresh receipt.")
            level = apply_state(level, dict(band), static_enabled=True)
            timing = _dram_operating_record(level)
            _require(timing["refresh_mode"] == band.get("priced_refresh_mode")
                     and timing["refresh_rate_multiplier"] == band.get("priced_refresh_rate_multiplier"),
                     f"{level.name} refresh prices disagree with the call operating band.")
        levels.append(level)
    return replace(hw, memory=levels)


def _copy(package, pool, report, copies, *, writes, label):
    from noblewoods.serving import _kv_rank_copy

    hw = package.modules[pool].hw
    leg = price_resident_copy(hw, report, copies, writes=writes, label=label)
    _require(_amount(leg.energy_j) and _complete(leg.memory_completion),
             f"{label} needs resident copy energy and completion.")
    seconds = copy_seconds(hw, report, leg.seconds, leg.peak_rank_energy_j, label,
                           additional_idle_w=package.pool.transport_power.reserve_w
                           if package.pool.transport_power else 0.0)
    terms = Counter()
    residence = {row.tensor: row.level for row in report.residency if not row.is_transient}
    for copy in copies:
        _require(copy.copies == copy.max_copies_per_rank == 1, f"{label} needs per-chip ownership of copies.")
        level = residence[copy.tensor]
        traffic = (LevelTraffic(write_bytes=copy.bytes_per_copy) if writes
                   else LevelTraffic(read_bytes=copy.bytes_per_copy))
        _, priced_j, _ = _kv_rank_copy(hw, {level: {copy.tensor: traffic}}, report, copy.copies, set(), label=label,
                                       heat_j=terms)
        _require(_amount(priced_j), f"{label} lacks the component sources of its copy.")
        package.copy_levels.add(level)
    _require(_close(fsum(terms.values()), leg.energy_j), f"{label} placed copy energy disagrees with its billed legs.")
    return seconds, leg.energy_j, terms


def _watts(target, terms, seconds, label):
    _require(_amount(seconds) and all(map(_amount, terms.values())) and (seconds or not any(terms.values())),
             f"{label} needs a valid powered service interval.")
    if seconds:
        target.update({term: joules / seconds for term, joules in terms.items() if joules})


def _edge(packages, row, path, calls, buffers, powers):
    label = f"Link {row['link']} ({row['tensor']})"
    _require(not (row.get("missing_energy") or row.get("power_unverified_reasons")
                  or row.get("power_infeasibility_reasons") or row.get("unknown_network_stages")
                  or path.get("timing_unknown") or path.get("chip_links"))
             and _complete(row["memory_completion"]),
             f"{label} needs complete scalar wire, protocol, board and endpoint completion evidence.")
    wire = message_leg(path, row["bytes_per_call"], row["messages_per_call"])
    _require(_amount(wire.dynamic_j) and all(_amount(x) for x in (wire.hold_s, wire.completion_s))
             and not any(wire.endpoint_w.values()), f"{label} has unresolved external wire energy or standby.")
    used = row["calls_per_request"]
    payload = row["bytes_per_call"]
    _require(used == row["messages_per_call"] == 1 and _amount(row["link_energy_j_per_request"])
             and _close(wire.dynamic_j * used, row["link_energy_j_per_request"])
             and _close(wire.completion_s * used, row["wire_completion_delay_s_per_request"]),
             f"{label} wire charge disagrees with the dispatched edge.")
    serialization = payload / path["bandwidth_bytes_per_s"]
    payload_j = payload * BITS_PER_BYTE * path["energy_pj_per_bit"] * PJ
    wire_power = Counter()
    port = f"adapter:{row['link']}"
    _watts(wire_power, {port: payload_j}, serialization, label)
    event_j = path.get("range_costs", {}).get(("serving_event", None), ("", 0.0))[1] * PJ
    _require(_close(wire.dynamic_j, payload_j + event_j), f"{label} needs a reconciled wire energy breakdown.")
    _watts(wire_power, {port: event_j}, wire.hold_s - serialization, label)
    sent, received, generated = buffers[row["from"], row["to"], row["tensor"]]
    energies, legs, elapsed = [], [], []
    for side, descriptors, write_flags in (
            ("source", (sent, generated), (False, True)),
            ("target", (received, received), (True, False))):
        pool = row[f"{side}_pool"]
        package = packages[pool]
        report = calls[row["from"] if side == "source" else row["to"]]
        adapter = path["endpoints"][pool]
        model = package.modules[pool]
        port = f"adapter:{adapter.name}"
        _require(report.chips == 1 and model.hw.system.chips == 1 and port in model.targets
                 and (path.get("endpoint_placements") or {}).get(pool),
                 f"{label}, pool {pool} needs one installed adapter and chip owner for each leg.")
        _require(report.thermal_detail.get("clock_domain", {}).get("factor") == 1 and not report.clock_limited_by,
                 f"{label} needs a matched endpoint clock at the selected call point.")
        copy_s = copy_j = float()
        local = powers[pool]
        for copies, writes in zip(descriptors, write_flags):
            if copies:
                seconds, joules, terms = _copy(package, pool, report, copies, writes=writes, label=label)
                _watts(local, terms, seconds, label)
                copy_s += seconds
                copy_j += joules
        leg = adapter.cost(row["bytes_per_call"], row["messages_per_call"],
                           message_sizes=(row["bytes_per_call"],))
        reserve = package.pool.transport_power
        leg = pace_adapter(leg, copy_seconds(model.hw, report, 0.0, leg.energy_j, label,
                                             additional_idle_w=reserve.reserve_w if reserve else 0.0))
        occupied = row["seconds_per_call"] - wire.completion_s
        idle_j = adapter_standby(model.hw, adapter, report.options) * occupied
        _require(_close(copy_j * used, row[f"{side}_buffer_j_per_request"])
                 and _close((copy_s + leg.seconds) * used, row[f"{side}_copy_s_per_request"])
                 and _close((leg.energy_j + idle_j) * used, row[f"{side}_adapter_j_per_request"])
                 and _close((copy_j + leg.energy_j + idle_j) * used, row[f"{side}_copy_j_per_request"])
                 and adapter.idle_w == model.hw.meta["serving_adapter_idle_w"][adapter.name],
                 f"{label}, pool {pool} does not reconcile its paced copy, adapter and idle charges.")
        carrier_j = payload * BITS_PER_BYTE * adapter.energy_pj_per_bit * PJ
        clock_j = fsum(visit.dynamic_j_per_call for visit in leg.clock_visits)
        _require(_close(carrier_j + clock_j, leg.energy_j), f"{label} needs a reconciled adapter energy breakdown.")
        carrier_s = payload / adapter.bandwidth_bytes_per_s if adapter.lane_count else float()
        _watts(local, {port: carrier_j}, carrier_s, label)
        for visit in leg.clock_visits:
            _watts(local, {port: visit.dynamic_j_per_call}, visit.seconds_per_call, label)
        local.update(wire_power)
        energies.append(copy_j + leg.energy_j)
        legs.append(leg)
        elapsed.append(copy_s)
    dynamic = wire.dynamic_j + fsum(energies)
    stream, startup = adapter_pipeline((serialization,), *legs)
    wire_service = fsum((stream, wire.hold_s, -serialization))
    duration = fsum((*elapsed, startup, wire_service, wire.completion_s))
    held_j = tuple(row.get(f"{side}_{term}_j_per_request", 0.0)
                   for side in ("source", "target") for term in ("clock", "board_standby"))
    _require(all(map(_amount, held_j)) and _amount(row["seconds_per_call"]) and _close(duration, row["seconds_per_call"])
             and _close(wire_service * used, row["link_seconds_per_request"])
             and _close(row["seconds_per_call"] * used, row["seconds_per_request"])
             and _amount(row["energy_j_per_request"])
             and _close(row["energy_j_per_request"], fsum((*held_j, *(row[key] for key in
                        ("link_energy_j_per_request", "source_copy_j_per_request", "target_copy_j_per_request"))))),
             f"{label} needs a reconciled transfer duration and energy.")
    return {"link": row["link"], "tensor": row["tensor"], "seconds": row["seconds_per_call"], "dynamic_j": dynamic,
            "wire_hold_s": wire.hold_s, "wire_completion_s": wire.completion_s,
            "source_copy_s": elapsed[0], "target_copy_s": elapsed[1],
            "source_adapter_s": legs[0].seconds, "target_adapter_s": legs[1].seconds}


def qualify_speculative(pools, draft, verifier, verify_report, branches, transfers, links, buffers, capacity, options):
    """Cover every reachable complete branch under arbitrary back-to-back repetition."""
    evidence = {"branches": {}, "cooling_boundaries": {}}
    try:
        _require(branches and branches.keys() == transfers.keys()
                 and all(_amount(probability) for probability, _ in branches.values())
                 and _close(fsum(probability for probability, _ in branches.values()), 1.0),
                 "Speculative heat needs the unweighted visits for every reachable branch.")
        _require(set(capacity) == set(pools) == {draft.pool, verifier.pool} and all(capacity.values()),
                 "Speculative heat needs simultaneous residence and workspace reservations in each used pool.")
        excluded = set(options["exclude_terms"])
        _require(not (excluded & {"thermal", "static_power"}) and
                 ("power_limit" not in excluded or all(p.hardware.package.power_limit_w is None
                                                       for p in pools.values())),
                 "Speculative heat needs enabled thermal, installed standby and board checks.")
        labels = [pool.package for pool in pools.values() if pool.package is not None]
        _require(len(labels) == len(set(labels)), "Speculative traffic needs one resolved cooling boundary per pool.")
        packages = {name: _PackageHeat(name, pool, options) for name, pool in pools.items()}
        check = packages[verifier.pool].call(verifier.pool, verify_report)
        for branch, (probability, report) in branches.items():
            proposal = packages[draft.pool].call(draft.pool, report)
            phases = []
            for producer in (draft, verifier):
                powers = {name: Counter() for name in packages}
                edges = [_edge(packages, row, links[row["link"]],
                               {draft.name: report, verifier.name: verify_report}, buffers, powers)
                         for row in transfers[branch] if row["from"] == producer.name]
                peak = {name: packages[name].transfer_group(name, power) for name, power in powers.items() if power}
                phases.append({"seconds": fsum(edge["seconds"] for edge in edges), "edges": edges,
                               "coincident_dynamic_upper_w_by_pool": peak})
            evidence["branches"][branch] = {
                "probability": probability, "proposal": proposal, "verifier": check,
                "outbound": phases[0], "return": phases[1],
                "duration_s": fsum((proposal["seconds"], check["seconds"], *(p["seconds"] for p in phases))),
                "dynamic_j": fsum((proposal["dynamic_j"], check["dynamic_j"],
                                   *(edge["dynamic_j"] for phase in phases for edge in phase["edges"]))),
            }
        for name, package in packages.items():
            evidence["cooling_boundaries"][name] = package.verdict(name)
        reasons = sorted({reason for package in packages.values() for reason in package.reasons})
        _require(not reasons, " ".join(reasons))
    except (hs.StackError, hs.HotSpotRunError, hs.HotSpotNotInstalled, KeyError) as exc:
        return unqualified(f"The repeated speculative schedule has incomplete physical qualification. {exc}", **evidence)
    return {"status": QUALIFIED,
            "scope": "Back-to-back ordered speculative rounds at the modeled contexts, starting at ambient. "
                     "The steady spatial upper map covers every reachable branch and coincident transfer legs. "
                     "Each installed package retains its own cooling boundary.",
            "energy_basis": "Additive price of dispatched calls and transfers at their modeled operating points.",
            **({"request_energy_unavailable_reason": REQUEST_ENERGY_GAP} if draft.pool != verifier.pool else {}),
            **evidence}

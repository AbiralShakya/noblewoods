"""Thermal qualification of serving visits on independently cooled packages."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import chain
from math import fsum, isfinite

from noblewoods.backends import hotspot as hs, physical_thermal
from noblewoods.dram_temperature import apply_state, temperature_state, tier_state
from noblewoods.serving_schedule_heat import (QUALIFIED, _Assembly, _Trace, _billed_standby, _close,
                                             _dram_operating_record, _peak_load, _temperature_priced, rank_heat)
from noblewoods.serving_thermal import REQUEST_ENERGY_GAP, unqualified
from noblewoods.thermal import PackageThermal


def linked_heat(pools, stages, transfers, paths, options):
    if (len(stages) != 2 or len(pools) != 2 or len(transfers) != 1
            or {stage.scenario.phase for stage in stages.values()} != {"prefill", "decode"}
            or any(stage.scenario.parallelism.chips != 1 or stage.source.build.get("expert_routing") is not None
                   for stage in stages.values())
            or not all(physical_thermal(pool.hardware) for pool in pools.values())):
        return None
    edge, = transfers
    labels = [pool.package for pool in pools.values() if pool.package is not None]
    if edge["tensor"] != "kv_cache" or len(labels) != len(set(labels)):
        return None
    path = paths[edge["link"]]
    if ("chip_links" in path or path.get("length_source") == "placement"
            or not all(path.get("endpoint_placements", {}).get(pool) for pool in pools)):
        return None
    asserted = {row["endpoint"] for row in path.get("asserted", {}).values() if row["field"] == "idle_w"}
    if "transceiver" not in path and path.get("phy_idle_power_w") is None and not any(
            pool in asserted or ("serving_standby", pool) in path.get("range_costs", {}) for pool in pools):
        return None
    return LinkedServingHeat(pools, edge, path, options)


def _refresh_price(level):
    timing = _dram_operating_record(level)
    return timing["refresh_mode"], timing["refresh_rate_multiplier"], timing["timings_ns"]


def _complete(receipt):
    return receipt is not None and receipt.get("status") == "complete" and not receipt.get("missing")


class LinkedServingHeat:
    """Bound coincident loads separately on each installed cooling assembly."""

    def __init__(self, pools, edge, path, options):
        self.link = edge["link"]
        self.path = path
        self.models = {}
        self.solvers = {}
        self.ready = False
        self.reasons = set()
        self.standby = {}
        self.endpoint_standby = {}
        self.prices = {}
        self.traces = []
        self.placements = {}
        self.transfer_visits = ()
        try:
            self._compile(pools, options)
        except (hs.StackError, hs.HotSpotRunError, hs.HotSpotNotInstalled, KeyError) as exc:
            self.reasons.add(str(exc))

    def _compile(self, pools, options):
        exclusions = set(options["exclude_terms"])
        if {"thermal", "static_power"} & exclusions:
            raise hs.StackError("Linked heat requires thermal evaluation and installed standby.")
        timing = self.path.get("timing_unknown", ())
        if timing:
            self.reasons.add(f"Link {self.link} has incomplete physical completion: {', '.join(timing)}.")
        if self.path.get("energy_pj_per_bit") is None:
            self.reasons.add(f"Link {self.link} has no wire energy.")
        # The local adapter models only its bus and crossings. The external
        # transport needs separate standby evidence, or an asserted total at
        # each endpoint that explicitly replaces the local-only model.
        from noblewoods.range_transport import message_leg

        standby = message_leg(self.path, 0, 0).endpoint_w
        asserted = {row["endpoint"] for row in self.path.get("asserted", {}).values() if row["field"] == "idle_w"}
        for name, pool in pools.items():
            if (name not in asserted and "transceiver" not in self.path and self.path.get("phy_idle_power_w") is None
                    and ("serving_standby", name) not in self.path.get("range_costs", {})):
                self.reasons.add(f"Link {self.link}, pool {name} has no external endpoint standby evidence.")
            if name in asserted and standby[name]:
                self.reasons.add(f"Link {self.link}, pool {name} has overlapping endpoint standby declarations.")
            self.endpoint_standby[name] = standby[name]
            hardware = pool.hardware
            fabric = hardware.meta.get("fabric", {})
            if (pool.replicas != 1 or not (fabric.get("floorplan") or {}).get("package")
                    or options.get("thermal_policy", hardware.thermal.policy) == "ignore"
                    or fabric.get("wafer_stitch") or fabric.get("power_delivery")
                    or hardware.package.thermal_stack or hardware.thermal.transient is not None
                    or hardware.meta.get("thermal_component_characterization") or hardware.package.static_power_w_per_c
                    or any(level.location == "off_package" for level in hardware.memory)
                    or hardware.system.collective_hierarchy.get("levels")
                    or hardware.package.power_limit_w is not None and "power_limit" in exclusions):
                raise hs.StackError(f"Pool {name} needs independently placed packages with complete fixed-material "
                                    "thermal and electrical boundaries.")
            model = PackageThermal(hardware, link_die_fraction=options.get("link_die_fraction"))
            _, _, ranks = model.geometry
            if ranks != 1 or set(model.targets.get(f"adapter:{self.link}", ())) != {0}:
                raise hs.StackError(f"Pool {name} needs one chip assembly per package and a placed serving port.")
            self.models[name] = model
            self.solvers[name] = _Assembly(hardware, model.geometry, hardware.thermal.tj_max_c)
        self.ready = not self.reasons

    @staticmethod
    def call_options(options):
        # The existing capture requires a declared peer reservation. Each
        # complete call on this path owns the pool and has no resident peers.
        return {"_pool_reserved_bytes": {}, **options, "_capture_scheduled_heat": True}

    def call(self, pool, report):
        """Check the installed receipt and return dynamic intervals and priced memory."""
        try:
            hw = self.models[pool].hw
            self._check_call(hw, report)
            capture = getattr(report, "_scheduled_heat", None)
            scheduled = capture() if capture else None
            if scheduled is None:
                raise hs.StackError("A placed schedule heat trace is required.")
            seconds, visits, reference = scheduled
            if seconds != report.step_time_s or not reference or any(
                    not name.startswith("static:") or not isfinite(watts) or watts < 0
                    for name, watts in reference.items()):
                raise hs.StackError("Installed standby or the mapped call interval is unresolved.")
            adapter = self.path["endpoints"][pool]
            term = f"static:serving_adapter:{self.link}"
            if not _close(reference.get(term, 0.0), adapter.idle_w):
                raise hs.StackError("Placed adapter standby disagrees with installed standby.")
            solved = report.thermal_detail["leakage_w_per_rank"]
            static = fsum(j for name, j in report.energy_by_component.items() if _billed_standby(name))
            if not _close(fsum(solved.get(name, watts) for name, watts in reference.items()),
                          static / seconds):
                raise hs.StackError("The mapped standby sources do not account for the complete static ledger.")
            local = {term: watts for term, watts in reference.items() if watts}
            prior = self.standby.get(pool)
            if prior is not None and prior != local:
                raise hs.StackError("Dispatched profiles need a common installed standby map.")
            self.standby[pool] = local
            priced = self._priced_memory(pool, hw, report)
            dynamic = fsum(j for name, j in report.energy_by_component.items() if not _billed_standby(name))
            intervals = tuple((offset, span, rank_heat(pool, (0,), terms)) for offset, span, terms in visits)
            return dynamic, intervals, priced
        except (hs.StackError, KeyError) as exc:
            self.reasons.add(f"Pool {pool}: {exc}")
            return None, None, self.models[pool].hw

    @staticmethod
    def _check_call(hw, report):
        detail = report.thermal_detail
        if (report.chips != 1 or report.feasible is not True or report.expert_routing is not None
                or detail.get("status") != QUALIFIED or report.metric_coverage.get("step_energy")
                or report.metric_coverage.get("idle_power") or report.missing_energy
                or report.power_limit_w != hw.package.power_limit_w
                or any(check.get("policy") != "ignore" for check in report.unchecked_constraints().values())):
            raise hs.StackError("The dispatched call needs a qualified physical timing, energy and power receipt.")
        if (not _complete(report.memory_completion)
                or report.clock_limited_by
                or any(row.get("status") == "incomplete" for row in (report.fixed_operation_time or {}).values()
                       if isinstance(row, dict))):
            raise hs.StackError("The dispatched call or its endpoint copy has unresolved operating-point timing.")
        balance = detail.get("energy_balance", {})
        epoch = report.step_time_s
        group_rows = detail["package_occupancy"]
        if (not balance or not detail.get("block_assignments") or not detail.get("power_on_stack_w")
                or detail["power_off_stack_w"] or balance["report_interval_s"] != epoch
                or not _close(balance["report_j_installed"], report.system_energy_j)
                or not _close(balance["report_j_per_rank"], fsum(report.energy_by_component.values()))
                or not _close(balance["report_j_per_rank"] + balance["installed_idle_j"],
                              balance["report_j_installed"])
                or not _close(balance["installed_idle_j"], detail["installed_idle_power_w"] * epoch)
                or not _close(fsum(detail["power_on_stack_w"].values()), detail["power_map_power_w_per_package"])
                or not _close(balance["mapped_stage_j_installed"],
                              detail["installed_mapped_power_w"] * balance["stage_interval_s"])
                or not _close(balance["report_j_installed"],
                              balance["mapped_stage_j_installed"] + balance["pipeline_bubble_static_j_installed"])
                or sum(group["packages"] for group in group_rows) != hw.system.chips
                or sum(group["active_ranks_per_package"] * group["packages"] for group in group_rows) != report.chips
                or any(group["status"] != QUALIFIED for group in group_rows)
                or not _close(fsum(group["mapped_w_per_package"] * group["packages"] for group in group_rows),
                              detail["installed_mapped_power_w"])
                or not _close(fsum(group["idle_w_per_package"] * group["packages"] for group in group_rows),
                              detail["installed_idle_power_w"])):
            raise hs.StackError("The call's installed heat and energy ledger is missing or inconsistent.")

    def _priced_memory(self, pool, hw, report):
        memory = []
        for level in hw.memory:
            if "array_standby" in (_dram_operating_record(level) or {}):
                raise hs.StackError(f"Memory {level.name} needs temperature-dependent installed standby repricing.")
            if _temperature_priced(level):
                row = dict(report.thermal_detail["dram_temperature"][level.name])
                if row.get("status") != "within specification" or "energy_reason" in row:
                    raise hs.StackError(f"Memory {level.name} needs a qualified refresh operating band.")
                level = apply_state(level, row, static_enabled=True)
                mode, rate, _ = _refresh_price(level)
                if (row.get("status") != "within specification" or "energy_reason" in row
                        or (mode, rate) != (row["priced_refresh_mode"], row["priced_refresh_rate_multiplier"])):
                    raise hs.StackError(f"Memory {level.name} has inconsistent priced refresh timing.")
                key = pool, level.name
                signature = _refresh_price(level)
                if self.prices.setdefault(key, signature) != signature:
                    raise hs.StackError(f"Memory {level.name} has different refresh prices across dispatched calls.")
            memory.append(level)
        return replace(hw, memory=memory)

    def copy(self, pool, seconds, joules, terms, receipts):
        if not receipts or not all(_complete(row) for row in receipts):
            self.reasons.add(f"Pool {pool} has incomplete live KV memory completion.")
        if joules is None or terms is None:
            return None
        return ((0.0, seconds, rank_heat(pool, (0,), terms)),)

    def wire(self, seconds, joules):
        # Thermal and electrical limits bound either endpoint by the full
        # unresolved partition. The dispatched ledger bills the channel once.
        sites = tuple((pool, 0, f"adapter:{self.link}") for pool in self.models)
        return None if joules is None else ((0.0, seconds, {sites: joules}),)

    def adapter(self, pool, leg, *, bound=None):
        terms = {f"adapter:{self.link}": leg.energy_j}
        if not leg.stream_s:
            return ((0.0, leg.seconds, rank_heat(pool, (0,), terms), bound or leg.seconds),)
        if len(leg.stream_s) != 1:
            self.reasons.add(f"Pool {pool} has unresolved adapter message overlap.")
            return None
        span, = leg.stream_s
        energy, = leg.stream_j
        rest = leg.seconds - span
        serial_energy = 0.0 if _close(leg.energy_j, energy) else leg.energy_j - energy
        local = f"adapter:{self.link}"
        # The placement ledger sustains each mean load across its possible
        # interval. Charge serial and streaming activity exactly once each.
        return ((0.0, rest, rank_heat(pool, (0,), {local: serial_energy}), bound or rest),
                (0.0 if bound else rest, span, rank_heat(pool, (0,), {local: energy}), bound or span))

    def transfer(self, source, target, seconds, energy, wire, send, receive, streaming, read, write):
        """Record the billed analytical handoff without charging its streams twice."""
        read_s, read_j, _, _ = read
        write_s, write_j, _, _ = write
        outbound = self.copy(source, *read)
        inbound = self.copy(target, *write)
        channel = self.wire(wire.hold_s, wire.dynamic_j)
        if None in (energy, read_j, write_j, channel, outbound, inbound):
            self.reasons.add(f"Link {self.link} has no complete handoff heat ledger.")
            return
        if not _close(fsum((read_j, write_j, wire.dynamic_j, send.energy_j, receive.energy_j)), energy):
            self.reasons.add(f"Link {self.link} heat and transfer energy disagree.")
            return
        if streaming:
            occupied = seconds - read_s - write_s - wire.completion_s
            first = self.adapter(source, send, bound=occupied)
            last = self.adapter(target, receive, bound=occupied)
            if first is None or last is None:
                return
            middle = (*first, (0.0, wire.hold_s, channel[0][2], occupied), *last)
            channel_visits = ((occupied, fsum((wire.dynamic_j, send.energy_j, receive.energy_j)), middle),)
        else:
            channel_visits = ((send.seconds, send.energy_j, self.adapter(source, send)),
                              (wire.hold_s, wire.dynamic_j, channel))
        delay = ((wire.completion_s, 0.0, ()),)
        receive_visit = () if streaming else ((receive.seconds, receive.energy_j, self.adapter(target, receive)),)
        self.transfer_visits = ((read_s, read_j, outbound), *channel_visits, *delay, *receive_visit,
                                (write_s, write_j, inbound))
        if not _close(fsum(span for span, _, _ in self.transfer_visits), seconds):
            self.reasons.add(f"Link {self.link} heat and transfer duration disagree.")

    def trace(self, rate, duration, warmup):
        trace = _Trace(rate, duration, warmup)
        self.traces.append(trace)
        return trace

    def cycle(self, prompt, decode, count):
        """Observe one same-shape wave of the analytical resource schedule."""
        if not self.transfer_visits or None in (prompt[1], decode[1]):
            self.reasons.add("The analytical schedule has no complete dispatched service.")
            return
        duration = fsum((prompt[0], *(span for span, _, _ in self.transfer_visits), decode[0] * count))
        trace = self.trace(None, duration, 0.0)
        now = 0.0
        # Identical consecutive decode calls use the same placed visit map.
        # Keep one instance for peak power and scale the energy ledger.
        for seconds, energy, heat in chain((prompt,), self.transfer_visits, (decode,)):
            trace.visit(now, now + seconds, seconds, energy, energy, heat)
            now = fsum((now, seconds))
        extra = decode[1] * (count - 1)
        trace.dispatched_j.append(extra)
        trace.measured_j.append(extra)
        trace.finish(drained=True, service_j=fsum((prompt[1], decode[1] * count,
                                                  *(energy for _, energy, _ in self.transfer_visits))))

    def _place(self, pool, term):
        key = pool, term
        if key not in self.placements:
            model = self.models[pool]
            placed = Counter()
            for rail in (0.0, 1.0):
                on, off = model.place({term: float(True)}, base_share=rail, active=1)
                if off or not any(on.values()):
                    raise hs.StackError(f"Pool {pool} cannot place all of {term}.")
                for block, weight in on.items():
                    placed[block] = max(placed[block], weight)
            self.placements[key] = placed
        return self.placements[key]

    def _dynamic(self):
        top, peak, receipts = defaultdict(Counter), Counter(), []
        for trace in self.traces:
            measured = fsum(trace.measured_j)
            if trace.service_j is None or not _close(measured, trace.service_j):
                raise hs.StackError("Measured heat does not reconcile to dispatched service energy.")
            for _, powers in _peak_load(trace.duration, trace.events):
                placed, board = defaultdict(Counter), Counter()
                for choices, watts in powers.items():
                    for pool, chip, term in choices:
                        if chip != 0:
                            raise hs.StackError(f"Pool {pool} has a dispatch without a known chip owner.")
                        for block, weight in self._place(pool, term).items():
                            placed[pool][block] += watts * weight
                    for pool in {pool for pool, _, _ in choices}:
                        board[pool] += watts
                for pool, blocks in placed.items():
                    for block, watts in blocks.items():
                        top[pool][block] = max(top[pool][block], watts)
                for pool, watts in board.items():
                    peak[pool] = max(peak[pool], watts)
            receipts.append({"arrival_rate_rps": trace.rate, "duration_s": trace.duration, "drained": trace.drained,
                             "dispatched_dynamic_j": fsum(trace.dispatched_j), "measurement_dynamic_j": measured})
        return top, peak, receipts

    def _check_refresh(self, pool, bound):
        model = self.models[pool]
        local = {**bound, "block_assignments": model.geometry[1]}
        for level in model.hw.memory:
            timing = _dram_operating_record(level)
            if _temperature_priced(level):
                required = tier_state(level, local)
                ambient = temperature_state(level.technology, bound["ambient_c"], timing.get("temperature"))
                if required["status"] == ambient["status"] == "within specification":
                    hot = apply_state(level, required, static_enabled=True)
                    cold = apply_state(level, ambient, static_enabled=True)
                    # A common price across the entire interval also rules
                    # out temperature-dependent timing changes during idle.
                    if (required["status"] == ambient["status"] == "within specification"
                            and "energy_reason" not in required and "energy_reason" not in ambient
                            and _refresh_price(hot) == _refresh_price(cold) == self.prices[pool, level.name]):
                        continue
                raise hs.StackError(f"Pool {pool}, memory {level.name} needs refresh and service repricing.")
            if timing:
                owners = {f"memory:{level.name}", f"base:memory:{level.name}"}
                dies = {row["die"] for row in local["block_assignments"].values()
                        if owners.intersection(row["inputs"])}
                if not dies or max(bound["tj_c"][die] for die in dies) > model.values["dram_normal_refresh_max_c"]:
                    raise hs.StackError(f"Pool {pool}, memory {level.name} has no resolved normal-refresh bound.")

    def _package(self, pool, dynamic, peak):
        model = self.models[pool]
        standby = self.standby[pool]
        leakage, _ = model.leakage_laws(standby)
        upper, domains = model.leakage_upper(standby, leakage)
        placed, ceilings = Counter(), {}
        for term, watts in upper.items():
            for block, weight in self._place(pool, term).items():
                if weight:
                    placed[block] += watts * weight
                    if term in domains:
                        ceilings[block] = min(ceilings.get(block, domains[term][1]), domains[term][1])
        static = fsum(upper.values())
        endpoint_w = self.endpoint_standby[pool]
        endpoint = Counter({block: endpoint_w * weight for block, weight in
                            self._place(pool, f"adapter:{self.link}").items()})
        package = model.hw.package
        demand = fsum((static, endpoint_w, peak))
        result = {"installed_packages": model.hw.system.chips, "standby_upper_w_per_package": static,
                  "channel_endpoint_standby_w": endpoint_w, "active_board_upper_w": demand,
                  "board_limit_w": package.power_limit_w,
                  "board_limit_scope": package.power_limit_scope}
        if package.power_limit_w is not None and demand > package.power_limit_w:
            self.reasons.add(f"Pool {pool} cannot establish its combined board power limit.")
        for label, load in (("active", placed + endpoint + dynamic), ("idle", placed)):
            if label == "idle" and model.hw.system.chips == 1:
                continue
            bound = self.solvers[pool].qualify(dict(load))
            result[label] = {"spatial_upper_w": fsum(load.values()), **{key: bound[key] for key in (
                "status", "margin_c", "limiting", "tj_c", "grid", "mesh", "reason") if key in bound}}
            if bound["status"] != QUALIFIED:
                self.reasons.add(f"Pool {pool}, {label} package: {bound.get('reason') or bound['status']}.")
            elif any(bound["block_temperature_c"][block] > ceiling for block, ceiling in ceilings.items()):
                self.reasons.add(f"Pool {pool}, {label} package exceeds the characterized leakage range.")
            else:
                self._check_refresh(pool, bound)
        return result

    def checks(self):
        evidence = {"link": self.link}
        for trace in self.traces:
            self.reasons.update(trace.reasons)
        if not self.reasons:
            try:
                if not self.traces or set(self.standby) != self.models.keys() or not any(
                        trace.dispatched_j for trace in self.traces):
                    raise hs.StackError("Dispatched work and installed standby are required on both packages.")
                dynamic, peak, receipts = self._dynamic()
                evidence["traces"] = receipts
                evidence["packages"] = {pool: self._package(pool, dynamic[pool], peak[pool]) for pool in self.models}
            except (hs.StackError, hs.HotSpotRunError, hs.HotSpotNotInstalled, KeyError) as exc:
                self.reasons.add(str(exc))
        if self.reasons:
            missing = sorted(self.reasons)
            return unqualified("The linked serving schedule has unresolved physical heat or timing. "
                               + " ".join(missing), missing=missing, **evidence)
        return {"status": QUALIFIED,
                "scope": "Dispatched call and endpoint intervals on independently cooled packages. Steady spatial "
                         "upper maps include coincident phase-average loads and installed standby from ambient.",
                "request_energy_unavailable_reason": REQUEST_ENERGY_GAP, **evidence}

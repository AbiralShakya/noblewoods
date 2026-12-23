"""Steady-state junction constraint and thermal bookkeeping for a declared package."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
import math

from vlsr.backends import hotspot as hs
from vlsr.backends.builtin import OFF_STACK, package_static_residual_parts
from vlsr.clock_domains import bridge_component
from vlsr.hardware_coverage import PACKAGE_STATIC_RESIDUAL_PATH
from vlsr.mappers.base import link_path
from vlsr import bond_heat
from vlsr.accuracy import choice
from vlsr.thermal_stack import DEFAULTS, MATERIALS, explicit_package_plates, stack_from_design
from vlsr.thermal_leakage import POWER_ACCOUNTING_TOL, balance, logic_curve, sram_curve
from vlsr.thermal_characterization import LOGIC_ENERGY_STATUS, logic_energy_basis, logic_temperatures, point_at


_FULL_SHARE = 1.0
_RELATIVE_PERTURBATION = 0.1
_MESH_SCREEN_C = 5.0
_MESH_TOLERANCE_C = 1.0
_TEMPERATURE_SENSITIVITY_C = 1.0
# Budgets are projected solver seconds (hs.projected_solve_seconds), not elapsed time.
_SOLVE_BUDGET_S = 180
_SENSITIVITY_BUDGET_S = 3000  # Opt-in matrix over the thermal defaults.
_SENSITIVITY_CASE_BUDGET_S = 1800  # Includes leakage iteration on the finer mesh.
_SENSITIVITY_WORKERS = 2
_MAX_SOLVER_CELLS = 350_000  # Includes passive layers, spreader and sink.
_MAX_CLOCK_TRIALS = 9
_FINE_CLOCK_TRIALS = 6                                          # after a clock that passes is found
CLOCK_RESOLUTION = 1 / 128                                      # of the rated clock


def assessment_budget():
    """A fresh deterministic budget for one package assessment and the replays that share it."""
    return hs.SolverBudget(_SOLVE_BUDGET_S)


def sram_temperature_status(records):
    """Carry the boundary evidence of every contributing thermal assessment."""
    failures = []
    for record in records:
        for row in record.get("sram_temperature_failures", ()):
            if row not in failures:
                failures.append(row)
    return ({"operating_point_qualification": "unqualified", "sram_temperature_failures": failures}
            if failures else {})


def qualifies(point, policy):
    """A tested clock point meets the junction (unless the policy ignores it), board and grid limits."""
    thermal_ok = point["status"] == "within modeled junction limit"
    return ((thermal_ok or policy == "ignore") and not point.get("sram_temperature_failures")
            and not point.get("dram_energy_missing") and not point["board_limit_exceeded"]
            and not point.get("grid_limit_failure"))


def _clock_at_limit(assessed, slow, fast, power_limit):
    """The clock at which the limits the faster point breaks are just met, by interpolation between assessed points (clock -> point), or None where they carry no number to go by.

    Power and temperature rise with the clock and bend down: through two points the line, through three or more the curve of the clock over the excess (Lagrange's, on the three nearest)."""
    over = []
    if assessed[fast].get("board_limit_exceeded") and power_limit is not None:
        over.append(lambda p: None if (w := p.get("board_cap_required_w_per_rank", p.get("board_power_w_per_rank"))) is None else w - power_limit)
    if assessed[fast]["status"] == "over junction limit":
        over.append(lambda p: None if p.get("margin_c") is None else -p["margin_c"])
    elif assessed[fast]["status"] != "within modeled junction limit":
        return None
    found = []
    for excess in over:
        known = sorted((abs(e), e, clock) for clock, p in assessed.items() if (e := excess(p)) is not None)
        if not {slow, fast} <= {clock for _, _, clock in known}:
            return None
        known = [(e, clock) for _, e, clock in known]
        for count in (3, 2):                                     # the curve, or the line if the curve leaves the gap
            near = known[:count] if count == 3 else [(e, c) for e, c in known if c in (slow, fast)]
            if len({e for e, _ in near}) < count:
                continue
            clock = math.fsum(c * math.prod(e2 / (e2 - e) for e2, _ in near if e2 != e) for e, c in near)
            if slow < clock < fast:
                found.append(clock)
                break
    return min(found, default=None)


def _refined(run, assess, checks, assessed, passed, failed, step, power_limit, spare, note):
    """Close in on the fastest clock that passes, between one that did (clock, schedule, point) and a clock that did not: to within ``step``, and only ever onto a clock that was
    tested. Three trials as a rule where the limit is one of power or heat; without a number to go by the gap is halved."""
    from vlsr.dram_temperature import CLOCK_BUDGET_EXHAUSTED

    for attempt in range(_FINE_CLOCK_TRIALS):
        clock = passed[0]
        gap = failed - clock
        if gap <= step * (1 + 1e-9) or not spare(len(assessed)):
            break
        aim = _clock_at_limit(assessed, clock, failed, power_limit) if attempt < _FINE_CLOCK_TRIALS - 2 else None
        if aim is None:
            candidate = clock + gap / 2
        else:                                                    # just under the aim; from there, one step up
            candidate = min(max(aim - step / 2 if aim - step / 2 > clock + step / 4 else clock + step, clock + step / 2), failed - step / 2)
        trial = run(candidate)
        sampled = assess(trial, candidate)
        if sampled["status"] == CLOCK_BUDGET_EXHAUSTED or sampled.get("dram_energy_missing"):
            break                                                # not assessed: the point already found stands
        note(candidate, sampled)
        assessed[candidate] = sampled
        if checks(sampled):
            passed = candidate, trial, sampled
        else:
            failed = candidate
    return passed, failed


def select_operating_point(run, assess, nominal, *, floor, policy, nominal_factor=1.0, fixed=False, pinned=None, power_limit=None, spare=lambda trials: True):
    """Return a tested single-domain point and an explicit finite-search receipt.

    The clock is halved until every limit is met, and then raised to the fastest that still meets them, to ``CLOCK_RESOLUTION`` of the rated clock.
    ``spare(trials)``: whether a costly thermal model can afford to go on after so many trials.

    ``pinned`` names the clock ``factor`` to assess and carries the receipts of the trials the search
    rejected, each priced at its own solved component temperatures (``receipts`` by factor): only
    ``factor`` is assessed, and the rejected receipts lead the reported trials."""
    from vlsr.dram_temperature import CLOCK_BUDGET_EXHAUSTED, uncovered_clock_receipt

    def trial_receipt(clock, point):
        if missing := point.get("dram_energy_missing"):
            return uncovered_clock_receipt({"factor": clock, **point, **sram_temperature_status((point,))}, missing)
        return {"factor": clock, **{key: point[key] for key in (
            "status", "reason", "margin_c", "board_static_w_per_rank", "board_power_w_per_rank",
            "board_limit_exceeded", "grid_limit_failure", "grid_unresolved_rail",
            "spatial_energy_out_of_range") if key in point}, **sram_temperature_status((point,))}

    lowerable = {"over junction limit", "outside leakage characterization", "outside component characterization",
                 "characterized clock limit", "unqualified SRAM temperature",
                 "outside DRAM temperature coverage", "mesh-sensitive junction limit",
                 "unqualified DRAM rail allocation"}
    if pinned:
        # The trials before ``factor`` were rejected at their own temperatures; assess only ``factor``.
        factor, receipts = pinned["factor"], pinned["receipts"]
        schedule = nominal if factor == nominal_factor else run(factor)
        result = assess(schedule, factor)
        trials = [*receipts.values(), trial_receipt(factor, result)]
        if unavailable := pinned.get("unavailable"):
            if unavailable["factor"] == factor:
                trials[-1] = unavailable
            else:
                trials.append(unavailable)
        binding = {"power limit" for trial in receipts.values() if trial["board_limit_exceeded"]}
        binding |= {"thermal limit" for trial in receipts.values()
                    if policy == "throttle" and trial["status"] in lowerable}
        if any(trial["status"] == CLOCK_BUDGET_EXHAUSTED for trial in trials):
            result["clock_search_stop"] = CLOCK_BUDGET_EXHAUSTED
        elif (not qualifies(result, policy) and not result.get("sram_temperature_failures")
                and not any(trial.get("dram_energy_missing") for trial in trials)):
            result["clock_search_stop"] = "no qualified clock found within search budget"
        result["clock_search"] = {"tested_factors": [trial["factor"] for trial in trials], "trials": trials,
                                  "declared_floor_factor": floor, "maximum_trials": _MAX_CLOCK_TRIALS}
        result["clock_domain"] = {"name": "shared", "factor": factor,
                                  "binding": sorted(binding) if factor < nominal_factor else []}
        return factor, schedule, result

    factor = nominal_factor
    schedule = nominal
    result = assess(schedule, factor)
    trials = [trial_receipt(factor, result)]
    binding = set()

    def checks(point):
        return qualifies(point, policy)

    if result["status"] == CLOCK_BUDGET_EXHAUSTED:
        result["clock_search_stop"] = result["status"]
    elif (not fixed and not result.get("dram_energy_missing") and not checks(result)
          and (result["board_limit_exceeded"] or (policy == "throttle" and result["status"] in lowerable))
          and not any(result.get("ambient_c", -math.inf) > row["qualified_range_c"][1]
                      for row in result.get("sram_temperature_failures", ()))):
        if result["board_limit_exceeded"]:
            binding.add("power limit")
        if policy == "throttle" and result["status"] in lowerable:
            binding.add("thermal limit")
        failed, assessed = factor, {factor: result}             # the slowest clock that did not pass
        sequence = (nominal_factor * 2.0 ** -i for i in range(1, _MAX_CLOCK_TRIALS))
        for candidate in dict.fromkeys(max(floor or 0.0, x) for x in sequence):
            if candidate >= nominal_factor:
                break
            trial = run(candidate)
            sampled = assessed[candidate] = assess(trial, candidate)
            trials.append(trial_receipt(candidate, sampled))
            if sampled["status"] == CLOCK_BUDGET_EXHAUSTED:
                result["clock_search_stop"] = sampled["status"]
                break
            if sampled.get("dram_energy_missing"):
                break
            if checks(sampled):
                factor, schedule, result = candidate, trial, sampled
                break
            failed = candidate
        if factor == nominal_factor and not trials[-1].get("dram_energy_missing"):
            result["clock_search_stop"] = result.get("clock_search_stop", "no qualified clock found within search budget")
        elif factor < nominal_factor and choice("clock_search") != "halving":
            (factor, schedule, result), failed = _refined(run, assess, checks, assessed, (factor, schedule, result), failed, nominal_factor * CLOCK_RESOLUTION,
                                                power_limit, spare, lambda clock, point: trials.append(trial_receipt(clock, point)))
    result["clock_search"] = {"tested_factors": [trial["factor"] for trial in trials], "trials": trials,
                              "declared_floor_factor": floor,
                              "maximum_trials": _MAX_CLOCK_TRIALS + _FINE_CLOCK_TRIALS}
    if factor < nominal_factor:
        result["clock_search"]["slowest_failed_factor"] = failed                    # how close the search came
    result["clock_domain"] = {"name": "shared", "factor": factor,
                              "binding": sorted(binding) if factor < nominal_factor else []}
    return factor, schedule, result


def memory_instance_shares(level, traffic, *, read=True):
    """Partition an access by the same controller stripe rotor used for service."""
    from vlsr.dram_timing import interleaved_group
    from vlsr.floorplan_traffic import interleaved_access

    if level.dram_energy_timing and not level.dram_timing:
        level = replace(level, dram_timing=level.dram_energy_timing)
    record = level.dram_timing
    instances = record.get("instances", 1) if record else 1
    if instances == 1:
        return [1.0]
    organization = record["organization"]
    pseudochannels = organization["pseudochannels_per_instance"]
    channels = instances * pseudochannels
    # Match the command model's defaults for independently addressed streams and gathers.
    stream_stripe = level.channel_interleave_bytes or organization["burst_bytes"]
    gather_stripe = level.channel_interleave_bytes or organization["page_bytes"]
    streamed_read, gathers = interleaved_access(level, traffic) if read else (0.0, ())
    write = 0.0 if read else traffic.write_bytes
    amounts = []
    for instance in range(instances):
        first, stop = instance * pseudochannels, (instance + 1) * pseudochannels
        stream = interleaved_group(streamed_read, write, (), stream_stripe, channels, first, stop)
        gather, _ = interleaved_group(0.0, 0.0, gathers, gather_stripe, channels, first, stop)
        amounts.append(stream[0] + gather if read else stream[1])
    total = math.fsum(amounts)
    return [amount / total for amount in amounts] if total else [1.0 / instances] * instances


class PackageThermal:
    def __init__(self, hardware, *, active_ranks=None, link_die_fraction=None, workdir=None):
        self.hw = hardware
        self.active_ranks = hardware.system.chips if active_ranks is None else active_ranks
        self.workdir = workdir
        self.link_die_fraction = link_die_fraction
        self.budget = None
        # Upper-bound transport load on each rank's supplied dies outside the placed map (power_delivery.PlacedGrid).
        self.grid_transport_w = 0.0
        # Count successful grid evaluations, including backend cache hits.
        self.grid_evaluations = 0
        # Superposition engines of this assessment only (reset by assess), so a result never
        # depends on which anchors or fields other assessments in the process left behind.
        self.responses = {}
        self.values = {k: value for k, (value, _) in DEFAULTS.items()}
        self.values.update({f"material.{k}": row["k_w_per_mk"] for k, row in MATERIALS.items()})
        self.leakage_exponent = 1.0
        if choice("bond_heat") and (bond := bond_heat.layer(link.kind for link in hardware.links.values())):
            # Only the layer between dies this package bonds; not the bonds inside an HBM stack, nor what holds a die to an interposer.
            self.values["bonded_area_k_mm2_per_w"] = bond["value"]
        if hardware.thermal.transient is not None and "grid_short_side" in hardware.thermal.transient:
            self.values["grid_short_side"] = hardware.thermal.transient["grid_short_side"]
        if hardware.thermal.ambient_c is not None:
            self.values["ambient_c"] = hardware.thermal.ambient_c

    @cached_property
    def geometry(self):
        return stack_from_design(self.hw, self.values)

    def junction_limits(self, stack_override=None):
        stack, blocks, _ = self.geometry
        stack = stack if stack_override is None else stack_override
        stated = self.hw.thermal.tj_max_c
        unknown = (set(stated) - {"*"} - {row["die"] for row in blocks.values()}
                   - {layer.name for layer in stack.layers if layer.junction})
        if unknown:
            raise hs.StackError(f"thermal.tj_max_c: unknown generated die or junction layer {sorted(unknown)}")
        return {"*": self.values["tj_limit_c"], **stated}

    @cached_property
    def targets(self):
        _, blocks, _ = self.geometry
        targets = defaultdict(dict)
        for block, row in blocks.items():
            for key in row["inputs"]:
                targets[key].setdefault(row["rank"], {})[block] = row["area_mm2"]
        return targets

    @cached_property
    def power_grid(self):
        if delivery := self.hw.meta.get("fabric", {}).get("power_delivery"):
            from vlsr.power_delivery import PlacedGrid

            return PlacedGrid(delivery, self.targets, self.grid_transport_w)
        return None

    @cached_property
    def pdn_grids(self):
        from vlsr.power_delivery import PlacedGrid

        return tuple(PlacedGrid(row, self.targets, self.grid_transport_w)
                     for row in self.hw.meta.get("fabric", {}).get("pdn_grids", {}).values())

    def endpoint(self, host, port):
        """Find the physical parent of a priced terminal, including PHY channel-group children."""
        while port:
            key = f"endpoint:{host}:{port}"
            if key in self.targets:
                return key
            port = port.rpartition("/")[0]
        raise hs.StackError(f"thermal.power: no physical block owns priced endpoint {host}/{port}")

    @cached_property
    def declared_clock_power(self):
        from vlsr.evaluate import _unit_clock_power

        return _unit_clock_power(self.hw)

    def inactive_clock_power(self, component, watts):
        """Keep clocks at the routed energy reference on ranks outside the temperature feedback."""
        if component.startswith("static:clock:"):
            name = component.removeprefix("static:clock:").partition(":site:")[0]
            reference = self.hw.meta.get("_compute_powered_idle_reference_w", {}).get(name)
            if reference is not None:
                declared = self.declared_clock_power.get(f"compute:{name}", 0.0)
                priced = self.hw.meta["compute_powered_idle_w"][name]
                if priced + declared:
                    return watts * (reference + declared) / (priced + declared)
        return watts

    def array_site(self, block):
        return next((key for key in self.geometry[1][block]["inputs"]
                     if key.startswith("endpoint:") and ":array/" in key), None)

    def clock_sites(self, name, active, rank):
        return self.hw.meta.get("_compute_powered_idle_site_w", {}).get(name, {}).get(active, {}).get(rank, {})

    def clock_power_on_rank(self, component, watts, active, rank):
        if not watts or not component.startswith("static:clock:"):
            return watts
        if rank >= active:
            return self.inactive_clock_power(component, watts)
        name = component.removeprefix("static:clock:")
        if sites := self.clock_sites(name, active, rank):
            declared = self.declared_clock_power.get(f"compute:{name}", 0.0)
            priced = self.hw.meta["compute_powered_idle_w"][name]
            return watts * (math.fsum(sites.values()) + declared) / (priced + declared)
        return watts

    @cached_property
    def link_sites(self):
        hw = self.hw
        fabric = hw.meta.get("fabric", {})
        logic = next((f"host:{d['name']}" for d in fabric.get("dies", ()) if d["role"] == "logic"), "host:compute")
        tiers = fabric.get("memory", {})
        routes = {row["link"]: f"host:{host}" if "host" not in row else f"host:{row['host']}"
                  for host, row in fabric.get("controller_routes", {}).items() if row.get("link")}
        sites = {name: [(host, _FULL_SHARE)] for name, host in routes.items()}
        outside = {"offchip", "serdes", "optical"}
        fraction = self.link_die_fraction
        if fraction is not None and (type(fraction) not in (int, float) or not 0 <= fraction <= 1):
            raise hs.StackError("meta.thermal_attribution.link_die_fraction: expect a number in [0, 1]")
        endpoint_share = self.values["endpoint_share"]
        for level in hw.memory:
            info = tiers.get(level.name, {})
            host = f"host:{info['host']}" if "host" in info else logic
            path = link_path(level)
            local = info.get("attachment") == "on_die" or level.location == "on_die"
            if not path or local:
                continue
            link = path[0]
            port = f"port:{level.name}" if f"port:{level.name}" in self.targets else host
            if level.location == "off_package":
                share = _FULL_SHARE if fraction is None else fraction
                sites[link] = [(port, share), (None, _FULL_SHARE - share)]
            else:
                # A bundled route with distinct physical endpoints shares its power between them.
                remote = f"base:memory:{level.name}"
                device = remote if remote in self.targets else f"memory:{level.name}"
                sites[link] = [(port, endpoint_share), (device, _FULL_SHARE - endpoint_share)]
        carrier = fabric.get("carrier_link", {})
        if carrier and "carrier_bond" in hw.links:
            sites["carrier_bond"] = ([('bond', _FULL_SHARE)] if "bond" in self.targets else
                                     [(f"host:{carrier['from']}", endpoint_share),
                                      (f"host:{carrier['to']}", _FULL_SHARE - endpoint_share)])
        for name, row in fabric.get("networks", {}).items():
            link = row.get("link")
            if link:
                port = f"network:{name}" if f"network:{name}" in self.targets else logic
                sites[link] = [(port, _FULL_SHARE)]
        for name, link in hw.links.items():
            if name not in sites:
                share = fraction if link.kind in outside and fraction is not None else _FULL_SHARE
                sites[name] = [(logic, share), (None, _FULL_SHARE - share)]
        return logic, sites

    def place(self, power, *, active=None, base_share=None, rank=None):
        hw = self.hw
        stack, _, ranks = self.geometry
        logic, sites = self.link_sites
        active = min(ranks, self.active_ranks) if active is None else active
        if rank is not None and not 0 <= rank < ranks:
            raise hs.StackError(f"thermal.power: no installed rank {rank}")
        off_tiers = {m.name for m in hw.memory if m.location == "off_package"}
        bridges = {bridge_component(pair): bridge for pair, bridge in hw.meta.get("_clock_bridges", {}).items()}
        on = dict.fromkeys(stack.power_keys(), 0.0)
        off = defaultdict(float)
        for component, watts in power.items():
            if not math.isfinite(watts) or watts < 0:
                raise hs.StackError(f"thermal.power.{component}: must be finite and nonnegative")
            if not watts:
                continue
            label = component.removeprefix("static:")
            kind, _, name = label.partition(":")
            if label in bridges:
                # A clock-domain handoff dissipates on the die that hosts its registers.
                bridge = bridges[label]
                host = f"host:{bridge.host}" if bridge.host is not None else logic
                if host not in self.targets:
                    if bridge.on_logic_die:
                        host = logic
                    elif bridge.host == "external":
                        host = None
                destinations = [(host, _FULL_SHARE)]
            elif kind == "receiver":
                link, _, instance = name.partition("/")
                port = sites[link][0][0]
                port = f"{port}/{instance}" if f"{port}/{instance}" in self.targets else port
                destinations = [(port, 1.0)]
            elif kind == "attachment":
                link, _, instance = name.partition("/")
                port, remote = (target for target, _ in sites[link])
                port = f"{port}/{instance}" if f"{port}/{instance}" in self.targets else port
                remote = f"{remote}/{instance}" if f"{remote}/{instance}" in self.targets else remote
                destinations = [(port, sites[link][0][1]), (remote, sites[link][1][1])]
            elif kind == "memory" and f"base:{label}" in self.targets and (
                    component.startswith("static:") or next(m.io_included for m in hw.memory if m.name == name.split("/")[0])):
                share = self.values["hbm_unseparated_base_share"] if base_share is None else base_share
                destinations = [(f"base:{label}", share), (label, 1.0 - share)]
            elif label in self.targets:
                destinations = [(label, _FULL_SHARE)]
            elif kind == "memory" and name in off_tiers:
                destinations = [(None, _FULL_SHARE)]
            elif kind == "clock":
                name, _, site = name.partition(":site:")
                destinations = [(site or f"compute:{name}", _FULL_SHARE)]
            elif kind == "clock_tree":
                destinations = [(name, _FULL_SHARE)]
            elif kind == "memory_controller":
                fabric = hw.meta.get("fabric", {})
                host = fabric.get("memory", {}).get(name, {}).get("host")
                destinations = [(f"host:{host}" if host else logic, _FULL_SHARE)]
            elif kind == "remote":
                destinations = [(None, _FULL_SHARE)]
            elif kind == "link" and name in sites:
                destinations = sites[name]
            elif kind == "collective":
                port = f"network:{name}"
                destinations = [(port if port in self.targets else logic, _FULL_SHARE)]
            elif label == "interconnect":
                destinations = sites.get(hw.system.interconnect.link, [(logic, _FULL_SHARE)])
            elif component == "static:package_static_residual":
                parts = package_static_residual_parts(hw)
                logic_hosts = {f"host:{die['name']}" for die in hw.meta.get("fabric", {}).get("dies", ())
                               if die["role"] == "logic"} or {logic}
                logic_blocks = {block for host in logic_hosts for weights in self.targets.get(host, {}).values()
                                for block in weights}
                destinations = []
                for target, share in parts.items():
                    if target != OFF_STACK and (not self.targets.get(target) or any(
                            logic_blocks.intersection(weights) for weights in self.targets[target].values())):
                        raise hs.StackError(f"{PACKAGE_STATIC_RESIDUAL_PATH}: {target!r} must name a "
                                            "placed non-logic destination or off_stack")
                    destinations.append((None if target == OFF_STACK else target, share))
            elif label == "package_static" or kind in ("serving_adapter", "serving_adapter_dynamic"):
                port = f"adapter:{name}"
                destinations = [(port if port in self.targets else logic, _FULL_SHARE)]
            else:
                raise hs.StackError(f"thermal.power.{component}: no physical destination in the package")
            count = ranks if component.startswith("static:") else active
            owners = range(count) if rank is None else (rank,)
            for target, share in destinations:
                if not share:
                    continue
                if target is None:
                    off[component] += watts * share * len(owners)
                else:
                    rank_weights = self.targets.get(target, {})
                    for owner in owners:
                        weights = rank_weights.get(owner)
                        if not weights:
                            raise hs.StackError(f"thermal.power.{component}: no blocks for {target} on rank {owner}")
                        if kind == "clock":
                            # Each array slot carries the same installed circuitry for this unit.
                            rank_watts = self.clock_power_on_rank(component, watts, active, owner)
                            priced = self.clock_sites(name, active, owner) if owner < active and not site else {}
                            if priced:
                                declared = self.declared_clock_power.get(f"compute:{name}", 0.0) / len(weights)
                                shares = {block: priced[self.array_site(block) or f"compute:{name}"] + declared
                                          for block in weights}
                                total = math.fsum(shares.values())
                                for block, local_watts in shares.items():
                                    on[block] += rank_watts * share * local_watts / total
                            else:
                                for block in weights:
                                    on[block] += rank_watts * share / len(weights)
                        else:
                            total = math.fsum(weights.values())
                            for block, weight in weights.items():
                                on[block] += watts * share * weight / total
        incoming = math.fsum(
            math.fsum(self.clock_power_on_rank(key, value, active, owner)
                      for owner in (range(ranks) if rank is None else (rank,)))
            if key.startswith("static:clock:") else value * (
                (ranks if key.startswith("static:") else active) if rank is None else 1)
            for key, value in power.items())
        mapped = math.fsum((*on.values(), *off.values()))
        if not math.isclose(incoming, mapped, rel_tol=POWER_ACCOUNTING_TOL):
            raise hs.StackError(f"thermal.power: ledger supplies {incoming:g} W; map accounts for {mapped:g} W")
        return on, dict(off)

    def rail_envelope(self, power, active):
        low, off = self.place(power, active=active, base_share=0.0)
        high, _ = self.place(power, active=active, base_share=1.0)
        return {key: max(low[key], high[key]) for key in low}, off

    def place_visits(self, visits, active, *, rail_envelope=False):
        placed = []
        for start, duration, joules in visits:
            on, off = (self.rail_envelope(joules, active) if rail_envelope
                       else self.place(joules, active=active))
            placed.append((start, duration, {key: value for key, value in (*on.items(), *off.items()) if value}))
        return placed

    def assess(self, power, *, trace=None, bound_leakage=False, logic_activity=None):
        """Check one operating point, optionally at full-range characterized leakage."""
        self.responses = {}
        hw = self.hw
        fabric = hw.meta.get("fabric", {})
        if fabric.get("wafer_stitch"):
            return {"model": "hotspot", "status": "unsupported geometry",
                    "logic_energy_status": LOGIC_ENERGY_STATUS,
                    "reason": "The installed wafer reticles require a zoned coolant boundary and a resolved gateway/stitch power map.",
                    "unresolved_power_w_per_rank": dict(power), "leakage_w_per_rank": {}}
        _, _, ranks = self.geometry
        installed = max(hw.system.chips, self.active_ranks)
        full, partial = divmod(self.active_ranks, ranks)
        packages = (installed + ranks - 1) // ranks
        groups = [(ranks, full), (partial, int(bool(partial))),
                  (0, packages - full - int(bool(partial)))]
        before = self.grid_evaluations
        options = {"trace": trace} if trace is not None else {}
        if bound_leakage:
            options["bound_leakage"] = True
        groups = [(active, count, self._assess_package(power, active, **options))
                  for active, count in groups if count]
        failed = next((row for _, _, row in groups if "power_map_power_w_per_package" not in row), None)
        if failed is not None:
            return {**failed, "grid_evaluations": self.grid_evaluations - before,
                    "logic_energy_status": LOGIC_ENERGY_STATUS}
        weakest = next((row for _, _, row in groups
                        if row["status"] not in ("within modeled junction limit", "over junction limit")), None)

        def operating_margin(row):
            if trace is None:
                if bound_leakage:
                    return min(row["margin_c"], (row.get("hbm_rail_envelope") or {}).get("margin_c", math.inf))
                return row["margin_c"]
            transient = row.get("transient", {})
            return min(row["margin_c"], (row.get("hbm_rail_envelope") or {}).get("margin_c", math.inf),
                       transient.get("junction_margin_c", math.inf),
                       transient.get("hbm_rail_envelope", {}).get("junction_margin_c", math.inf))

        representative = min((row for _, _, row in groups), key=operating_margin)
        result = {**(weakest or representative), "logic_energy_status": LOGIC_ENERGY_STATUS,
                  "logic_energy_basis": logic_energy_basis(power)}
        if qualification := sram_temperature_status(row for _, _, row in groups):
            result.update(qualification)
            if result["status"] in ("within modeled junction limit", "outside leakage characterization",
                                    "outside component characterization"):
                result.update(status="unqualified SRAM temperature",
                              reason="SRAM temperatures fall outside the selected macro's continuous qualified range. "
                                     "The thermal map is diagnostic.")
        logic = {}
        activity_temperature = {}
        activity_samples = {}
        clock_temperature = {}
        clock_sites = defaultdict(dict)
        for active, packages, row in groups:
            for name, temperature in (row.get("logic_temperature_c", {}) if active else {}).items():
                logic[name] = max(temperature, logic.get(name, -math.inf))
            weighted_samples = {}
            if active and logic_activity:
                samples = logic_temperatures(hw, self.targets, row["block_temperature_c"], active,
                                             activity=logic_activity, samples_by_component=weighted_samples)
                for name, temperature in samples.items():
                    activity_temperature[name] = max(temperature, activity_temperature.get(name, -math.inf))
            if active:
                for name, group_samples in {**row.get("logic_activity_temperature_samples", {}),
                                            **weighted_samples}.items():
                    activity_samples.setdefault(name, []).extend(group_samples)
            if active and "block_temperature_c" in row:
                temperatures = row["block_temperature_c"]
                samples = logic_temperatures(hw, self.targets, temperatures, active, clocks=True)
                for name, temperature in samples.items():
                    clock_temperature[name] = max(temperature, clock_temperature.get(name, -math.inf))
                    for rank in range(active):
                        for block in self.targets[name].get(rank, {}):
                            site = self.array_site(block) or name
                            clock_sites[name][f"{active}/{rank}/{packages}/{site}"] = temperatures[block]
        if logic:
            result["logic_temperature_c"] = logic
        if activity_temperature:
            result["logic_activity_temperature_c"] = activity_temperature
        if activity_samples:
            result["logic_activity_temperature_samples"] = activity_samples
        if clock_temperature:
            result["logic_clock_temperature_c"] = clock_temperature
        if clock_sites:
            result["logic_clock_site_temperatures_c"] = dict(clock_sites)
        if hw.meta.get("thermal_component_characterization"):
            components = {}
            for active, _, row in groups:
                if not active:
                    continue
                for name, point in row.get("component_characterization", {}).items():
                    prior = components.get(name)
                    if prior is None:
                        components[name] = point
                    elif "status" in prior or "status" in point:
                        components[name] = prior if "status" in prior else point
                    else:
                        hotter = max((prior, point), key=lambda sample: sample["temperature_c"])
                        components[name] = {**hotter, "period_bound_s": max(prior["period_bound_s"],
                                                                           point["period_bound_s"])}
            result["component_characterization"] = components
        leakage = defaultdict(float)
        for active, count, row in groups:
            for component, watts in row["leakage_w_per_rank"].items():
                leakage[component] += active * count * watts / self.active_ranks
        result["leakage_w_per_rank"] = dict(leakage)
        result["grid_evaluations"] = self.grid_evaluations - before
        result["max_active_static_w"] = max((row["max_active_static_w"] for active, _, row in groups if active), default=float())
        result["max_idle_static_w"] = max(row.get("max_idle_static_w", float()) for _, _, row in groups)
        result["installed_idle_power_w"] = math.fsum(
            count * row["installed_idle_peer_power_w"] for _, count, row in groups)
        result["installed_mapped_power_w"] = math.fsum(
            count * row["power_map_power_w_per_package"] for _, count, row in groups)
        if self.active_ranks < installed and hw.meta.get("_compute_powered_idle_reference_w"):
            result["installed_idle_clock_basis"] = "Routed reference energy per cycle at the tested clock."
        result["package_occupancy"] = [
            {"active_ranks_per_package": active, "packages": count,
             "mapped_w_per_package": row["power_map_power_w_per_package"],
             "idle_w_per_package": row["installed_idle_peer_power_w"],
             "idle_bank_clock_w_per_package": row.get("installed_idle_bank_clock_w", 0.0),
             "margin_c": row["margin_c"], "status": row["status"],
             **({"operating_junction_margin_c": operating_margin(row)}
                if trace is not None or bound_leakage else {})}
            for active, count, row in groups]
        if trace is not None:
            result["operating_junction_margin_c"] = min(operating_margin(row) for _, _, row in groups)
            if self.hw.thermal.transient.get("copper_links"):
                active_temperatures = {}
                _, blocks, _ = self.geometry
                for active, _, row in groups:
                    for key, temperature in row["block_temperature_c"].items():
                        if blocks[key]["rank"] < active:
                            active_temperatures[key] = max(active_temperatures.get(key, -math.inf), temperature)
                result["active_block_temperature_upper_c"] = active_temperatures
            result["temperature_extrema_c_by_die"] = {}
            for _, _, row in groups:
                for field in (row["tj_c"], (row.get("hbm_rail_envelope") or {}).get("tj_c", {})):
                    for name, temperature in field.items():
                        bounds = result["temperature_extrema_c_by_die"].setdefault(name, [temperature, temperature])
                        bounds[0] = min(bounds[0], temperature)
                        bounds[1] = max(bounds[1], temperature)
                envelope = row["transient"].get("hbm_rail_envelope", {})
                for name, temperature in envelope.get("junction_peak_c", {}).items():
                    bounds = result["temperature_extrema_c_by_die"][name]
                    bounds[1] = max(bounds[1], temperature)
            result.pop("transient", None)
            result["transient_packages"] = [
                {"active_ranks_per_package": active, "packages": count, **row["transient"]}
                for active, count, row in groups]
            trace_j = math.fsum(row["packages"] * row["trace_energy_j"] for row in result["transient_packages"])
            ledger_j = result["installed_mapped_power_w"] * trace[0]
            if not math.isclose(trace_j, ledger_j, rel_tol=POWER_ACCOUNTING_TOL):
                raise hs.StackError(f"thermal.power: the scheduled trace accounts for {trace_j:g} J "
                                    f"against {ledger_j:g} J in the installed energy ledger")
            result["transient_installed_energy_j"] = trace_j
        if self.power_grid is not None or self.pdn_grids:
            result["max_active_pre_grid_static_w"] = max(
                (row["max_active_pre_grid_static_w"] for active, _, row in groups if active), default=float())
        if self.power_grid is not None:
            selected = result["power_delivery"]
            selected["representative_package_active_ranks"] = result["active_package_ranks"]
            selected["package_groups"] = [
                {"active_ranks_per_package": active, "packages": count,
                 "rank_power": row["power_delivery"]["rank_power"]}
                for active, count, row in groups]
            for field in ("grid_loss_w", "standby_grid_loss_w", "pre_grid_load_w"):
                selected[f"active_{field}_per_rank"] = math.fsum(
                    count * entry[field] for active, count, row in groups
                    for rank, entry in row["power_delivery"]["rank_power"].items() if rank < active
                ) / self.active_ranks
            selected["active_supplied_die_power_w_per_rank"] = (
                selected["active_pre_grid_load_w_per_rank"] + selected["active_grid_loss_w_per_rank"])
            selected["max_active_grid_loss_w"] = max(
                (entry["grid_loss_w"] for active, _, row in groups
                 for rank, entry in row["power_delivery"]["rank_power"].items() if rank < active), default=float())
            selected["installed_idle_grid_loss_w"] = math.fsum(
                count * entry["grid_loss_w"] for active, count, row in groups
                for rank, entry in row["power_delivery"]["rank_power"].items() if rank >= active)
            selected["worst_grid_peak_drop_v"] = max(
                entry["grid_peak_drop_v"] for _, _, row in groups
                for entry in row["power_delivery"]["rank_power"].values())
            if trace is not None:
                selected["peak_dynamic_board_w_per_rank"] = max(
                    row["power_delivery"]["peak_dynamic_board_w_per_rank"] for _, _, row in groups)
                selected["peak_active_grid_loss_w"] = max(
                    (entry["scheduled_peak_grid_loss_w"] for active, _, row in groups
                     for rank, entry in row["power_delivery"]["rank_power"].items() if rank < active), default=0.0)
        for die, selected in result.get("pdn_grid_loss", {}).items():
            def rank_rows():
                return ((active, count, rank, entry) for active, count, row in groups
                        for rank, entry in row["pdn_grid_loss"][die]["rank_power"].items())

            for field in ("grid_loss_w", "standby_grid_loss_w"):
                selected[f"active_{field}_per_rank"] = math.fsum(
                    count * entry[field] for active, count, rank, entry in rank_rows() if rank < active
                ) / self.active_ranks
            selected["installed_idle_grid_loss_w"] = math.fsum(
                count * entry["grid_loss_w"] for active, count, rank, entry in rank_rows() if rank >= active)
            selected["max_active_grid_loss_w"] = max(
                entry["grid_loss_w"] for active, _, rank, entry in rank_rows() if rank < active)
            if trace is not None:
                selected["peak_active_grid_loss_w"] = max(
                    entry["scheduled_peak_grid_loss_w"] for active, _, rank, entry in rank_rows() if rank < active)
                selected["peak_dynamic_board_w_per_rank"] = max(
                    row["pdn_grid_loss"][die]["peak_dynamic_board_w_per_rank"] for _, _, row in groups)
        return result

    def component_points(self, tables, temperatures, active):
        from vlsr.evaluate import NS
        from vlsr.thermal_characterization import sram_service_range

        points = {}
        for name, table in tables.items():
            blocks = [block for rank, weights in self.targets.get(name, {}).items() if rank < active for block in weights]
            if not blocks:
                continue
            cold, temperature = min(temperatures[block] for block in blocks), max(temperatures[block] for block in blocks)
            source = {"source": table["source"], "sha256": table["sha256"], "temperature_c": temperature}
            if "nominal_timing" in table:
                source["nominal_timing"] = table["nominal_timing"]
            if "physical_macro" in table:
                source.update({key: table[key] for key in (
                    "physical_macro", "macro_manifest_sha256", "qualified_temperatures_c", "failed_corners")})
            if "stock_liberty" in table:
                source["stock_liberty"] = table["stock_liberty"]
            try:
                if name.startswith("memory:"):
                    minimum, maximum = sram_service_range(table)
                    if not minimum <= cold <= temperature <= maximum:
                        raise ValueError(f"SRAM service requires characterized temperatures in {minimum:g} to {maximum:g} °C")
                hot, low = point_at(table, temperature), point_at(table, cold)
            except ValueError as error:
                points[name] = {**source, "status": "outside characterization"}
                if "physical_macro" in table or "stock_liberty" in table:
                    points[name]["reason"] = str(error)
                continue
            kind = "clock_period_s" if "clock_period_s" in hot else "min_period_ns"
            candidates = [low[kind], hot[kind]]
            candidates.extend(row[kind] for row in table["rows"] if cold < row["temperature_c"] < temperature)
            points[name] = {**source, **hot, "period_bound_s": max(candidates) * (NS if kind == "min_period_ns" else 1)}
        return points

    def sram_temperature_failures(self, tables, fields):
        from vlsr.thermal_characterization import sram_service_range

        failures = []
        for name, table in tables.items():
            if not name.startswith("memory:"):
                continue
            blocks = {block for weights in self.targets.get(name, {}).values() for block in weights}
            if not blocks:
                continue
            temperatures = [field[block] for field in fields for block in blocks]
            qualified = list(sram_service_range(table))
            observed = [min(temperatures), max(temperatures)]
            if qualified[0] <= observed[0] and observed[1] <= qualified[1]:
                continue
            reason = (f"SRAM tier {name.removeprefix('memory:')} reached a modeled range of "
                      f"{observed[0]} to {observed[1]} °C. Its qualified range is "
                      f"{qualified[0]:g} through {qualified[1]:g} °C inclusive.")
            if "physical_macro" in table or "stock_liberty" in table:
                reason += " The 25 °C reference requires a continuous interval of qualified corner measurements."
            elif table["rows"][-1]["temperature_c"] > qualified[1]:
                reason += " Hot operation requires the routed macro manifest and same-macro corner measurements."
            failures.append({"component": name, "temperature_range_c": observed, "qualified_range_c": qualified,
                             "source": table["source"], "sha256": table["sha256"], "reason": reason,
                             "failed_corners": table.get("failed_corners", [])})
        return failures

    def leakage_laws(self, power):
        hw = self.hw
        tables = hw.meta.get("thermal_component_characterization", {})
        reference = hw.meta.get("thermal_sram_reference_c", {})
        curves = {f"static:memory:{name}": (temperature, sram_curve(temperature)[0])
                  for name, temperature in reference.items() if f"memory:{name}" not in tables}
        sources = {"SRAM": sram_curve()[1]} if any(power.get(key) for key in curves) else {}
        if hw.meta.get("thermal_logic_corner") and any(
            key.startswith("static:compute:") and key.removeprefix("static:") not in tables for key in power
        ):
            points, temperature, source = logic_curve()
            curves.update({f"static:compute:{unit.name}": (temperature, points) for unit in hw.compute
                           if f"compute:{unit.name}" not in tables})
            sources["logic"] = source
        for name, table in tables.items():
            curves[f"static:{name}"] = (table["reference_c"], table["leakage"])
            if power.get(f"static:{name}"):
                sources[name] = table["source"]
        return curves, sources

    def leakage_upper(self, power, curves):
        from vlsr.thermal_leakage import at_temperature

        stack, _, _ = self.geometry
        upper = dict(power)
        domain = {}
        for name, (reference, curve) in curves.items():
            if not power.get(name):
                continue
            if stack.cooling.ambient_c < curve[0][0]:
                raise hs.StackError(f"thermal.power.{name}: ambient is below the characterized leakage range")
            domain[name] = [curve[0][0], curve[-1][0]]
            ratio = max(value for _, value in curve) / at_temperature(curve, reference)
            upper[name] *= ratio ** self.leakage_exponent
        return upper, domain

    def _assess_package(self, power, active, *, trace=None, bound_leakage=False):
        hw = self.hw
        _, blocks, ranks = self.geometry
        tables = hw.meta.get("thermal_component_characterization", {})
        curves, sources = self.leakage_laws(power)
        upper_temperature = {}
        leakage_domain = {}
        if bound_leakage:
            power, leakage_domain = self.leakage_upper(power, curves)
            for name, (_, maximum) in leakage_domain.items():
                placed, remote = self.place({name: power[name]}, active=active)
                if remote:
                    raise hs.StackError(f"thermal.power.{name}: leakage bound requires a modeled junction")
                for block, watts in placed.items():
                    if watts:
                        upper_temperature[block] = min(upper_temperature.get(block, maximum), maximum)
            curves = {}
        fixed_terms = {k: v for k, v in power.items() if k not in curves}
        fixed, off = self.place(fixed_terms, active=active)
        terms = []
        for name, (temperature, curve) in curves.items():
            if not power.get(name):
                continue
            placements, remote = self.place({name: power[name]}, active=active)
            if remote:
                raise hs.StackError(f"thermal.power.{name}: local leakage law requires a modeled junction")
            if self.leakage_exponent != 1.0:
                curve = tuple((t, w ** self.leakage_exponent) for t, w in curve)
            terms.extend(((name, blocks[block]["rank"]), block, watts, temperature, curve)
                         for block, watts in placements.items() if watts)
        stack, _, _ = self.geometry
        scheduled_grid = rail_grid_load = ()
        grids = (*((self.power_grid,) if self.power_grid is not None else ()), *self.pdn_grids)

        def heat_from(callbacks):
            # Each die owns disjoint blocks. All grids see the same pre-grid load.
            return {"extra_heat": lambda power: {block: watts for callback in callbacks
                                                  for block, watts in callback(power).items()}}

        grid_feedback = heat_from(grids) if grids else {}
        if trace is not None:
            span, visits, _ = trace
            placed_visits = self.place_visits(visits, active)
            if grids:
                from vlsr.power_delivery import ScheduledGrid

                scheduled_grid = tuple(ScheduledGrid(grid, span, placed_visits, active) for grid in grids)
                grid_feedback = heat_from([grid.mean_heat for grid in scheduled_grid])
        mesh_history = []
        try:
            result, hot_leakage, feedback = balance(self.solve, fixed, terms, **grid_feedback)
            mesh_history.append({"grid": result["grid"], "margin_c": result["margin_c"]})
            # Near a junction threshold, estimate discretization error on the actual converged power map. A die held at one temperature has none.
            if self.hw.thermal.fixed_junction_c is None and abs(result["margin_c"]) <= _MESH_SCREEN_C and any(result["power_on_stack_w"].values()):
                for _ in range(2):
                    fine = replace(stack, grid_rows=2 * stack.grid_rows, grid_cols=2 * stack.grid_cols)
                    candidate, leakage, refined = balance(lambda p: self.solve(p, stack_override=fine), fixed, terms,
                                                           **grid_feedback)
                    mesh_error = max(abs(candidate["tj_c"][name] - t) for name, t in result["tj_c"].items())
                    result, hot_leakage, feedback, stack = candidate, leakage, refined, fine
                    mesh_history.append({"grid": result["grid"], "margin_c": result["margin_c"],
                                         "peak_change_c": mesh_error})
                    if mesh_error <= _MESH_TOLERANCE_C:
                        break
        except hs.HotSpotRunError as err:
            return {"model": "hotspot", "status": "qualification budget exhausted" if isinstance(err, hs.HotSpotBudgetError) else "solver failure",
                    "reason": str(err), "mesh_history": mesh_history,
                    "unresolved_power_w_per_rank": dict(power), "leakage_w_per_rank": {}}
        # Unknown HBM base/core fractions are enclosed componentwise. The envelope
        # has deliberately more heat than the actual ledger and is never charged as energy.
        rail_bound = None
        if any(row["die"].endswith("/base") for row in blocks.values()) and any(fixed.values()):
            low, _ = self.place(fixed_terms, active=active, base_share=0.0)
            high, _ = self.place(fixed_terms, active=active, base_share=1.0)
            if low != high:
                envelope = {key: max(low[key], high[key]) for key in fixed}
                try:
                    rail_feedback = grid_feedback
                    if trace is not None:
                        rail_visits = self.place_visits(visits, active, rail_envelope=True)
                        if scheduled_grid:
                            rail_grid_load = tuple(ScheduledGrid(grid, span, rail_visits, active) for grid in grids)
                            rail_feedback = heat_from([grid.mean_heat for grid in rail_grid_load])
                    upper, _, upper_feedback = balance(lambda p: self.solve(p, stack_override=stack), envelope, terms,
                                                        **rail_feedback)
                    upper_change = None
                    if self.hw.thermal.fixed_junction_c is None and abs(upper["margin_c"]) <= _MESH_SCREEN_C:
                        rail_grid = stack
                        for _ in range(2):
                            rail_grid = replace(rail_grid, grid_rows=2 * rail_grid.grid_rows,
                                                grid_cols=2 * rail_grid.grid_cols)
                            finer, _, upper_feedback = balance(lambda p: self.solve(p, stack_override=rail_grid),
                                                               envelope, terms, **rail_feedback)
                            upper_change = max(abs(finer["tj_c"][name] - t) for name, t in upper["tj_c"].items())
                            upper = finer
                            if upper_change <= _MESH_TOLERANCE_C:
                                break
                except hs.HotSpotRunError as err:
                    return {"model": "hotspot", "status": "qualification budget exhausted" if isinstance(err, hs.HotSpotBudgetError)
                            else "solver failure", "reason": str(err), "mesh_history": mesh_history,
                            "unresolved_power_w_per_rank": dict(power), "leakage_w_per_rank": {}}
                rail_bound = {"margin_c": upper["margin_c"], "tj_c": upper["tj_c"], "grid": upper["grid"],
                              "successive_peak_change_c": upper_change,
                              "feedback": upper_feedback["status"],
                              "extra_bounding_w": math.fsum(envelope.values()) - math.fsum(fixed.values()),
                              "scope": "Componentwise upper envelope over HBM base/core splits on the reported mesh."}
        if trace is not None:
            try:
                static = {key: watts for key, watts in fixed_terms.items() if key.startswith("static:")}
                dynamic, _ = self.place({key: watts for key, watts in fixed_terms.items() if key not in static},
                                        active=active)
                _, remote = self.place(static, active=active)
                extra = feedback.get("extra_power_w_by_block", {})
                baseline = {key: max(0.0, watts - extra.get(key, 0.0) - dynamic[key])
                            for key, watts in result["power_on_stack_w"].items()}
                transient = self.transient(span, stack, result, baseline, remote, placed_visits, scheduled_grid)
                result["transient"] = transient
                if scheduled_grid and not math.isclose(
                    transient["grid_energy_j"], span * math.fsum(extra.values()), rel_tol=POWER_ACCOUNTING_TOL
                ):
                    raise hs.StackError("thermal.power: scheduled grid loss and equilibrium grid heat disagree")
                if rail_bound:
                    upper_static, _ = self.rail_envelope(static, active)
                    nominal_static, _ = self.place(static, active=active)
                    rail_baseline = {key: watts + (upper_static[key] - nominal_static[key])
                                     for key, watts in baseline.items()}
                    bounded = self.transient(span, stack, result, rail_baseline, remote, rail_visits, rail_grid_load)
                    transient["hbm_rail_envelope"] = {
                        "junction_margin_c": bounded["junction_margin_c"], "limiting": bounded["limiting"],
                        "limiting_time_s": bounded["limiting_time_s"],
                        "junction_peak_c": {name: max(row["junction_peak_c"][name] for row in bounded["samples"])
                                            for name in result["junctions_by_die"]},
                        "extra_bounding_j": bounded["trace_energy_j"] - transient["trace_energy_j"],
                        "scope": "Componentwise HBM base/core heat envelope at the reported sample resolution. "
                                 "Uses the nominal trace conductivity and equilibrium leakage.",
                    }
            except hs.HotSpotRunError as err:
                return {"model": "hotspot", "status": "qualification budget exhausted"
                        if isinstance(err, hs.HotSpotBudgetError) else "transient solver failure",
                        "reason": str(err), "unresolved_power_w_per_rank": dict(power), "leakage_w_per_rank": {}}
        result["hbm_rail_envelope"] = rail_bound
        last_change = mesh_history[-1].get("peak_change_c", float())
        result["mesh"] = {"history": mesh_history, "screen_c": _MESH_SCREEN_C,
                          "successive_peak_tolerance_c": _MESH_TOLERANCE_C,
                          "scope": "Successive-grid junction differences; the screening window is an engineering assumption."}
        feedback["sources"] = sources
        solved_active = defaultdict(float)
        for (component, rank), watts in hot_leakage.items():
            if rank < active:
                solved_active[component] += watts
        leakage = {k: v / active for k, v in solved_active.items()}
        idle_peer_w = math.fsum(w for (k, rank), w in hot_leakage.items() if rank >= active)
        fixed_idle = {key: self.inactive_clock_power(key, watts) for key, watts in power.items()
                      if key.startswith("static:") and key not in curves}
        fixed_idle_w = math.fsum(fixed_idle.values())
        idle_bank_clock_w = math.fsum(watts for key, watts in fixed_idle.items() if key.startswith("static:clock:"))
        idle_peer_w += (ranks - active) * fixed_idle_w
        grid_rows = []
        if grids:
            extra = feedback.pop("extra_power_w_by_block")
            dynamic, _ = self.place({key: watts for key, watts in power.items() if not key.startswith("static:")},
                                    active=active)
            for index, grid in enumerate(grids):
                rows = grid.summarize(result["power_on_stack_w"], extra, dynamic)
                grid_rows.append(rows)
                idle_peer_w += math.fsum(row["grid_loss_w"] for rank, row in rows.items() if rank >= active)
                heat = {block: extra[block] for blocks in grid.weights.values() for block in blocks}
                detail = {**grid.delivery, "rank_power": rows, "grid_heat_w_by_block": heat}
                if scheduled_grid:
                    detail["peak_dynamic_board_w_per_rank"] = scheduled_grid[index].summarize(rows)
                if grid is self.power_grid:
                    result["power_delivery"] = detail
                else:
                    result.setdefault("pdn_grid_loss", {})[grid.delivery["die"]] = detail
        clock_delta = [math.fsum(self.clock_power_on_rank(key, watts, active, rank) - watts
                                 for key, watts in power.items() if key.startswith("static:clock:"))
                       for rank in range(active)]
        mapped_w = math.fsum((*result["power_on_stack_w"].values(), *off.values()))
        ledger_w = math.fsum(leakage.get(k, v) for k, v in power.items()) * active + idle_peer_w + math.fsum(clock_delta)
        ledger_w += math.fsum(row["grid_loss_w"] for rows in grid_rows for rank, row in rows.items() if rank < active)
        if not math.isclose(mapped_w, ledger_w, rel_tol=POWER_ACCOUNTING_TOL, abs_tol=POWER_ACCOUNTING_TOL):
            raise hs.StackError(f"thermal.power: {ledger_w:g} W in the ledger and {mapped_w:g} W in the solved map")
        from vlsr.dram_temperature import uses_temperature_profile

        unmodeled_refresh = [m.name for m in hw.memory
                             if (m.dram_timing or (m.technology or "").lower().startswith(("hbm", "dram", "sedram")))
                             and not uses_temperature_profile(m)]
        leakage_fields = (result["block_temperature_c"],)
        if rail_bound:
            leakage_fields += (upper["block_temperature_c"],)
        if failures := self.sram_temperature_failures(tables, leakage_fields):
            result["sram_temperature_failures"] = failures
        if feedback["status"] not in ("converged", "fixed leakage inputs"):
            status = feedback["status"]
            reason = ("No qualified leakage equilibrium is available within the characterized temperature domain. "
                      "Temperatures describe a diagnostic power map.")
        elif last_change > _MESH_TOLERANCE_C or (last_change > 0 and abs(result["margin_c"]) <= last_change):
            status = "mesh-sensitive junction limit"
            reason = "Successive meshes do not resolve the junction decision at the specified tolerance."
        elif result["margin_c"] < 0:
            status = "over junction limit"
            reason = (f"{result['limiting']} reaches {result['tj_c'][result['limiting']]:.2f} C "
                      f"against its {result['tj_max_c'][result['limiting']]:g} C junction limit")
        elif trace is not None and transient["junction_margin_c"] < 0:
            status = "over junction limit"
            reason = (f"{transient['limiting']} exceeds its junction limit by {-transient['junction_margin_c']:.2f} C "
                      f"at {transient['limiting_time_s']:.6g} s")
        elif rail_bound and (rail_bound["feedback"] not in ("converged", "fixed leakage inputs")
                             or rail_bound["margin_c"] < max(last_change, upper_change or 0.0)
                             or upper_change is not None and upper_change > _MESH_TOLERANCE_C):
            status = "unqualified DRAM rail allocation"
            reason = "The HBM base/core allocation envelope does not meet the junction and leakage qualification."
        elif rail_bound and trace is not None and transient["hbm_rail_envelope"]["junction_margin_c"] < 0:
            status = "unqualified DRAM rail allocation"
            reason = "The sampled HBM base/core allocation envelope exceeds a junction limit."
        elif any(field[block] > limit for block, limit in upper_temperature.items() for field in leakage_fields):
            status = "outside leakage characterization"
            reason = "The scheduled power bound exceeds the characterized leakage range."
        elif any(t > self.values["dram_normal_refresh_max_c"]
                  for field in ((rail_bound or result)["tj_c"], *(row["junction_peak_c"]
                                 for row in result.get("transient", {}).get("samples", ())),
                                result.get("transient", {}).get("hbm_rail_envelope", {}).get("junction_peak_c", {}))
                  for die, t in field.items()
                  if any((die.split("/", 2)[2] if die.startswith("rank/") else die).startswith(f"{m}/")
                         for m in unmodeled_refresh)):
            status = "outside DRAM temperature coverage"
            reason = "A DRAM device exceeds the assumed normal-refresh temperature range; hot refresh and service are unpriced."
        else:
            status = "within modeled junction limit"
            reason = ""
        spatial_basis = ("The spatial peak uses steady operation at the componentwise scheduled power upper bound."
                         if bound_leakage else
                         "The spatial peak uses steady operation at the evaluated stage-average power.")
        evidence = [spatial_basis,
                    "DRAM standby and refresh use the electrical ledger values for the tested operating point.",
                    "Aggregate heat is apportioned by installed block area where the ledger lacks spatial activity."]
        logic_note = ("The logic response transfers the largest normalized ratio of the sampled inverter and flop states "
                      "to the routed-unit budget at nominal voltage. This sample does not bound the full cell library.")
        if not tables or any(f"compute:{unit.name}" not in tables for unit in hw.compute):
            evidence.insert(1, logic_note)
        activity_samples = {}
        if logic := logic_temperatures(hw, self.targets, result["block_temperature_c"], active,
                                       samples_by_component=activity_samples):
            result["logic_temperature_c"] = logic
            result["logic_activity_temperature_samples"] = activity_samples
        if tables:
            points = self.component_points(tables, result["block_temperature_c"], active)
            if rail_bound:
                rail_points = self.component_points(tables, upper["block_temperature_c"], active)
                for name, point in points.items():
                    rail_point = rail_points[name]
                    if "status" in rail_point:
                        points[name] = rail_point
                    elif "period_bound_s" in point:
                        point["period_bound_s"] = max(point["period_bound_s"], rail_point["period_bound_s"])
                        point["rail_envelope_temperature_c"] = rail_point["temperature_c"]
            result["component_characterization"] = points
            evidence.append("Attached curves supply leakage, timing and access measurements within their sampled "
                            "temperatures. Timing and access use the hottest active block mean when qualified.")
            if status == "within modeled junction limit" and (
                any(row.get("status") == "outside characterization" for row in points.values())
                or active and tables.keys() - points.keys()
            ):
                status = "outside component characterization"
                reason = "An attached characterization needs an active placed block within its measured temperatures."
            if status == "within modeled junction limit" and trace is not None and active:
                status = "unqualified transient component timing"
                reason = "Transient results have junction and layer peaks; component clock bounds need block temperatures."
        fixed_static_w = math.fsum(w for key, w in power.items() if key.startswith("static:") and key not in curves)
        rank_static = defaultdict(float)
        for (_, rank), watts in hot_leakage.items():
            rank_static[rank] += watts
        for rank, watts in enumerate(clock_delta):
            rank_static[rank] += watts
        if grid_rows:
            result["max_active_pre_grid_static_w"] = (
                fixed_static_w + max(rank_static[rank] for rank in range(active)) if active else float())
        for rows in grid_rows:
            for rank, row in rows.items():
                rank_static[rank] += row["standby_grid_loss_w"] if rank < active else row["grid_loss_w"]
        result["max_active_static_w"] = (fixed_static_w + max(rank_static[rank] for rank in range(active))
                                         if active else float())
        result["max_idle_static_w"] = (fixed_idle_w + max(rank_static[rank] for rank in range(active, ranks))
                                       if active < ranks else float())
        result.update(status=status, reason=reason, leakage_feedback=feedback, leakage_w_per_rank=leakage,
                      power_off_stack_w=off, ledger_power_w_per_package=ledger_w, power_map_power_w_per_package=mapped_w,
                      active_package_ranks=active, installed_idle_peer_power_w=idle_peer_w,
                      installed_idle_bank_clock_w=(ranks - active) * idle_bank_clock_w, coverage=evidence)
        if bound_leakage:
            result["leakage_temperature_domain_c"] = leakage_domain
        return result

    def assumptions(self, result, *, replay=None, extended_budget=False):
        # The opt-in matrix gives every case its own budget, so cases may run concurrently; its total
        # cap is applied afterwards in task order, so the published cases do not depend on scheduling.
        shared = None if extended_budget else self.budget
        case_budget = _SENSITIVITY_CASE_BUDGET_S if extended_budget else _SOLVE_BUDGET_S
        defaults = {f"thermal.{key}": {"value": value, "basis": DEFAULTS[key][1], "status": "default assumption"}
                    for key, value in self.values.items() if key in DEFAULTS}
        for key, material in MATERIALS.items():
            defaults[f"thermal.material.{key}"] = {
                "value": self.values[f"material.{key}"], "basis": material["source"],
                "status": "default assumption" if key == "oxide" else "constant conductivity assumption",
            }
        defaults["thermal.leakage_exponent"] = {
            "value": self.leakage_exponent, "status": "default assumption",
            "basis": "Transfer the normalized temperature response of the characterized logic sample and SRAM macro.",
        }
        if self.hw.thermal.ambient_c is not None:
            defaults.pop("thermal.ambient_c")
        if "*" in self.hw.thermal.tj_max_c:
            defaults.pop("thermal.tj_limit_c")
        if self.hw.package.cooler:
            for key in ("ambient_c", "sink_area_k_mm2_per_w", "spreader_um", "sink_um"):
                defaults.pop(f"thermal.{key}", None)
        if self.hw.thermal.transient is not None:
            defaults = {field: row for field, row in defaults.items()
                        if not field.startswith("thermal.material.") and field != "thermal.tim_area_k_mm2_per_w"}
            if "grid_short_side" in self.hw.thermal.transient:
                defaults.pop("thermal.grid_short_side", None)
        tasks = []
        for field, entry in defaults.items():
            key, value = field.removeprefix("thermal."), entry["value"]
            if key in ("endpoint_share", "hbm_unseparated_base_share"):
                variants = (0.0, 1.0)
            elif key in ("ambient_c", "tj_limit_c", "dram_normal_refresh_max_c"):
                variants = (value + _TEMPERATURE_SENSITIVITY_C,)
            elif key == "grid_short_side":
                variants = (2 * value,)
            else:
                variants = (value * (1 + _RELATIVE_PERTURBATION),)
            entry["perturbation_values"] = variants
            if replay is None or "margin_c" not in result:
                entry["sensitivity_status"] = "closed-loop replay not requested" if replay is None else "unavailable at an unresolved point"
                continue
            entry["sensitivity_cases"] = []
            tasks.extend((field, key, changed) for changed in variants)

        def replay_case(task):
            field, key, changed = task
            row = {"value": changed}
            if shared is not None and shared.exhausted:
                return field, {**row, "status": "qualification budget exhausted"}, 0.0
            model = PackageThermal(self.hw, active_ranks=self.active_ranks,
                                   link_die_fraction=self.link_die_fraction, workdir=self.workdir)
            model.values = {**self.values, key: changed}
            if key == "leakage_exponent":
                model.leakage_exponent = changed
            model.budget = shared.child(case_budget) if shared is not None else hs.SolverBudget(case_budget)
            try:
                return field, {**row, **replay(model)}, model.budget.charged_s
            except (hs.StackError, hs.HotSpotRunError) as err:
                return field, {**row, "status": "replay unavailable", "reason": str(err)}, model.budget.charged_s

        if extended_budget and tasks:
            # Give the finest solve its own worker while regular cases use the other.
            tasks.sort(key=lambda task: task[1] != "grid_short_side")
            charged = 0.0
            with ThreadPoolExecutor(_SENSITIVITY_WORKERS) as pool:
                for field, row, cost in pool.map(replay_case, tasks):
                    charged += cost
                    if charged > _SENSITIVITY_BUDGET_S:
                        row = {"value": row["value"], "status": "qualification budget exhausted"}
                    defaults[field]["sensitivity_cases"].append(row)
        else:
            for field, row, _ in map(replay_case, tasks):
                defaults[field]["sensitivity_cases"].append(row)
        return defaults

    def transient(self, span, stack, equilibrium, baseline, outside, visits, scheduled_grid):
        from vlsr.thermal_transient import check_grid_budget, power_bins, run, with_conductivities

        settings = self.hw.thermal.transient
        stack, _ = explicit_package_plates(stack)
        check_grid_budget(stack, settings["samples"])
        _, blocks, _ = self.geometry
        grid_visits = [visit for grid in scheduled_grid for visit in grid.heat_visits(baseline)]
        interval, bins = power_bins(span, settings["samples"], (*visits, *grid_visits), {**baseline, **outside})

        law = equilibrium["conductivity"]
        effective = with_conductivities(stack, law["materials"], law["conductivity_w_per_mk"])
        if self.budget is None:
            self.budget = assessment_budget()
        grids, source = run(effective, [{key: row[key] for key in baseline} for row in bins], interval,
                            budget=self.budget, workdir=self.workdir)
        self.grid_evaluations += 1
        layer_names = (*[layer.name for layer in stack.layers], "spreader", "sink")
        die_cells = defaultdict(list)
        for li, _, region, row, col, _, _ in _junction_cells(stack):
            key, = region.keys
            die_cells[blocks[key]["die"]].append((li, row, col))
        rows = []
        for index, (grid, power) in enumerate(zip(grids, bins), 1):
            by_die = {name: max(grid[li][row][col] for li, row, col in cells) for name, cells in die_cells.items()}
            rows.append({"time_s": index * interval, "junction_peak_c": by_die,
                         "layer_peak_c": {name: max(value for row in layer for value in row)
                                          for name, layer in zip(layer_names, grid)},
                         "power_on_stack_w": {key: power[key] for key in baseline if power[key]},
                         "power_off_stack_w": {key: value for key, value in power.items()
                                               if key not in baseline and value}})
        bin_j = math.fsum(math.fsum(row.values()) * interval for row in bins)
        grid_j = math.fsum(math.fsum(energy.values()) for _, _, energy in grid_visits)
        ledger_j = math.fsum(math.fsum(energy.values()) for _, _, energy in visits) + grid_j
        ledger_j += span * math.fsum((*baseline.values(), *outside.values()))
        if not math.isclose(bin_j, ledger_j, rel_tol=POWER_ACCOUNTING_TOL):
            raise hs.StackError("thermal.power: bin energy and scheduled ledger disagree")
        peaks = [(temperature, row["time_s"], name) for row in rows
                 for name, temperature in row["junction_peak_c"].items()]
        peak, when, node = max(peaks, default=(None, None, None))
        margin, limiting, limiting_time = min(
            (limit - (row["junction_peak_c"][name] if name in row["junction_peak_c"] else row["layer_peak_c"][name]),
             name, row["time_s"])
            for row in rows for name, limit in equilibrium["tj_max_c"].items())
        return {"initial_c": stack.cooling.ambient_c, "interval_s": interval, "samples": rows,
                "peak_c": peak, "peak_time_s": when, "peak_junction": node,
                "junction_margin_c": margin, "limiting": limiting, "limiting_time_s": limiting_time,
                "trace_energy_j": bin_j, "ledger_energy_j": ledger_j,
                "scope": "Initially ambient package. Conductivity and leakage use the continuous operating point "
                         "of this package group. Grid losses, when priced, integrate the scheduled die load. "
                         "Peak temperatures are sampled at interval ends.",
                **({"grid_energy_j": grid_j} if scheduled_grid else {}),
                "conductivity_w_per_mk": law["conductivity_w_per_mk"], "source": source}

    def solve(self, on, *, stack_override=None):
        stack, blocks, ranks = self.geometry
        if stack_override is not None:
            stack = stack_override
        named_limits = self.junction_limits(stack)
        stack, origin = explicit_package_plates(stack)
        if self.budget is None:
            self.budget = assessment_budget()
        cells = stack.grid_rows * stack.grid_cols * (len(stack.layers) + 2)
        if cells > _MAX_SOLVER_CELLS:
            raise hs.HotSpotBudgetError(f"HotSpot: qualification budget exhausted ({cells:,} mesh cells exceed the "
                                        f"{_MAX_SOLVER_CELLS:,}-cell solver cap)")

        def steady(current, **options):
            # Charged once per requested steady state, as an exact solve of this mesh, before it runs,
            # however it is answered (exact, grid cache or superposed fields), so the verdict does not
            # depend on which solves earlier assessments in this process left behind.
            self.budget.charge(current.grid_rows * current.grid_cols * (len(current.layers) + 2))
            if options:
                result = hs.steady_state(current, on, workdir=self.workdir, keep_grid=True, **options)
            else:
                # Constant conductivity: leakage iterations reuse solved fields of the same stack.
                result = hs.superposed_steady(current, on, responses=self.responses, workdir=self.workdir)
            self.grid_evaluations += 1
            return result

        law = None
        try:
            if self.hw.thermal.fixed_junction_c is not None:
                # Fixed-temperature mode: every die at the stated junction temperature, no solve.
                result = hs.fixed_state(stack, on, self.hw.thermal.fixed_junction_c)
                self.grid_evaluations += 1
            elif self.hw.thermal.transient is None:
                result = steady(stack)
            else:
                from vlsr.thermal_transient import coupled, grid_inputs, material_means

                def rasterized(current):
                    return steady(current, render=lambda spatial, power: grid_inputs(spatial, [power]),
                                  _self_contained_render=True)

                result, law = coupled(stack, self.hw.thermal.transient["materials"], rasterized,
                                      lambda result: material_means(stack, result["grid_c"]))
        except hs.HotSpotNotInstalled as err:
            raise hs.StackError(f"thermal.model hotspot: {str(err).splitlines()[0]}") from err
        grid = result.pop("grid_c")
        result["source"].pop("date_utc", None)
        by_die, by_layer, by_block = self.junctions(stack, blocks, grid, origin=origin)
        if self.hw.thermal.fixed_junction_c is not None:
            # Area-weighted means of a uniform field differ from it by float rounding (25 C -> 24.999999999999996),
            # just outside a leakage law's sampled domain: state the fixed temperature exactly.
            tj = float(self.hw.thermal.fixed_junction_c)
            by_block = dict.fromkeys(by_block, tj)
            for rows in (by_die, by_layer):
                for row in rows.values():
                    row["peak_c"] = row["mean_c"] = tj
        for location in result["hotspot_by_layer"].values():
            location["x_mm"] -= origin[0] * 1000
            location["y_mm"] -= origin[1] * 1000
        default_limit = named_limits.get("*", self.values["tj_limit_c"])
        tj = {name: row["peak_c"] for name, row in by_die.items()}
        tj.update({name: by_layer[name]["peak_c"] for name in named_limits if name in by_layer})
        limits = {name: named_limits.get(name, default_limit) for name in tj}
        limiting = min(tj, key=lambda name: limits[name] - tj[name])
        fixed = ({"fixed_junction_c": float(self.hw.thermal.fixed_junction_c)}
                 if self.hw.thermal.fixed_junction_c is not None else {})
        return {"model": "hotspot", **fixed, "stack": stack.name, "cooler": stack.cooling.name,
                "ambient_c": stack.cooling.ambient_c, "r_convec_k_per_w": stack.cooling.r_convec_k_per_w,
                "tj_c": tj, "tj_max_c": limits, "limiting": limiting, "margin_c": limits[limiting] - tj[limiting],
                "junctions_by_die": by_die, "junctions_by_layer": by_layer,
                "temperature_peak_c_by_layer": result["tmax_c_by_layer"],
                "temperature_mean_c_by_layer": result["tmean_c_by_layer"],
                "hotspot_by_layer": result["hotspot_by_layer"],
                "power_on_stack_w": on, "block_temperature_c": by_block, "block_assignments": blocks,
                "warnings": result["warnings"], "package_ranks": ranks,
                "power_scope": "One package with active ranks packed in slot order and the other installed ranks idle.",
                "grid": [stack.grid_rows, stack.grid_cols], "source": result["source"],
                **({"conductivity": law} if law else {})}

    @staticmethod
    def junctions(stack, blocks, grid, *, origin=(0.0, 0.0)):
        """Use intersection-weighted cell averages and include every touching cell in peak bounds."""
        dies, layers, local = defaultdict(list), defaultdict(list), defaultdict(list)
        dx = stack.width_m / stack.grid_cols
        dy = stack.height_m / stack.grid_rows
        x_centres, y_centres = hs._cell_centres(stack)

        def hotspot(sample):
            _, _, region, row, col, width, height, layer, die = sample
            y = stack.grid_rows - row - 1
            return {"x_mm": (max(region.x_m, col * dx) + width / 2 - origin[0]) * 1000,
                    "y_mm": (max(region.y_m, y * dy) + height / 2 - origin[1]) * 1000,
                    "grid_cell_center_mm": [(x_centres[col] - origin[0]) * 1000,
                                            (y_centres[row] - origin[1]) * 1000],
                    "coordinate_scope": "center of the die and hottest cell intersection",
                    "layer": layer, "die": die}

        for li, layer, region, row, col, width, height in _junction_cells(stack):
            name, = region.keys
            die = blocks[name]["die"]
            # Volume weighting leaves a die average unchanged if a foreign z boundary splits its device layer.
            sample = (grid[li][row][col], width * height * layer.thickness_m,
                      region, row, col, width, height, layer.name, die)
            dies[die].append(sample)
            layers[layer.name].append(sample)
            local[name].append(sample)
        return _junction_stats(dies, hotspot), _junction_stats(layers, hotspot), {
            name: _junction_mean(values) for name, values in local.items()}


def _junction_cells(stack):
    dx = stack.width_m / stack.grid_cols
    dy = stack.height_m / stack.grid_rows
    min_width = math.ulp(dx)
    min_height = math.ulp(dy)
    for li, layer in enumerate(stack.layers):
        for region in layer.regions:
            if not region.keys:
                continue
            columns = []
            for x in range(max(0, int(region.x_m / dx)), min(stack.grid_cols, math.ceil((region.x_m + region.w_m) / dx))):
                width = min(region.x_m + region.w_m, (x + 1) * dx) - max(region.x_m, x * dx)
                if width > min_width:
                    columns.append((x, width))
            for y in range(max(0, int(region.y_m / dy)), min(stack.grid_rows, math.ceil((region.y_m + region.h_m) / dy))):
                height = min(region.y_m + region.h_m, (y + 1) * dy) - max(region.y_m, y * dy)
                if height > min_height:
                    row = stack.grid_rows - y - 1
                    for col, width in columns:
                        yield li, layer, region, row, col, width, height


def _junction_mean(values):
    return math.fsum(sample[0] * sample[1] for sample in values) / math.fsum(sample[1] for sample in values)


def _junction_stats(groups, hotspot):
    result = {}
    for name, values in groups.items():
        peak = max(values, key=lambda sample: sample[0])
        result[name] = {"peak_c": peak[0], "mean_c": _junction_mean(values), "hotspot": hotspot(peak)}
    return result

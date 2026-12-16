"""Reticle-grid heat accounting with a bounded, zoned, reduced cooling model."""
from collections import defaultdict
import math

from noblewoods.backends.builtin import OFF_STACK, package_static_residual_parts
from noblewoods.backends.hotspot import StackError, _ZERO_C_K
from noblewoods.clock_domains import bridge_component
from noblewoods.hardware_coverage import PACKAGE_STATIC_RESIDUAL_PATH
from noblewoods.thermal_characterization import LOGIC_ENERGY_STATUS, logic_energy_basis
from noblewoods.thermal_leakage import POWER_ACCOUNTING_TOL, at_temperature, logic_curve, sram_curve
from noblewoods.thermal_stack import DEFAULTS


def reticle_id(row):
    return f"wafer_region_{row['row']}_{row['column']}"


def compile_zones(zones, stitch):
    field = "hardware.cooling.wafer_zones"
    if not isinstance(zones, list) or not zones:
        raise ValueError(f"{field}: give a nonempty list of cooling zones")
    by_row = {}
    names = set()
    for index, zone in enumerate(zones):
        where = f"{field}[{index}]"
        keys = {"name", "rows", "inlet_c", "area_resistance_k_mm2_per_w", "source"}
        optional = {"local_rise_bound_k_per_w", "source_tiles_per_reticle"}
        if not isinstance(zone, dict) or (not keys <= zone.keys() or set(zone) - keys - optional):
            raise ValueError(f"{where}: expected {', '.join(sorted(keys))}")
        name, rows = zone["name"], zone["rows"]
        inlet, resistance = zone["inlet_c"], zone["area_resistance_k_mm2_per_w"]
        if (not isinstance(name, str) or not name.strip() or name in names
                or not isinstance(zone["source"], str) or not zone["source"].strip()):
            raise ValueError(f"{where}: expected a unique name and a source")
        if (not isinstance(rows, list) or not rows or any(type(row) is not int or not 0 <= row < stitch["rows"] for row in rows)
                or len(set(rows)) != len(rows) or set(by_row).intersection(rows)):
            raise ValueError(f"{where}.rows: every row must be assigned at most once and lie within the reticle grid")
        if (type(inlet) not in (int, float) or not math.isfinite(inlet) or inlet <= -_ZERO_C_K
                or type(resistance) not in (int, float) or not 0 < resistance < math.inf):
            raise ValueError(f"{where}: expected a finite inlet in Celsius and positive areal resistance")
        if "local_rise_bound_k_per_w" in zone:
            rise = zone["local_rise_bound_k_per_w"]
            if type(rise) not in (int, float) or not 0 <= rise < math.inf:
                raise ValueError(f"{where}.local_rise_bound_k_per_w: give a finite nonnegative spreading bound")
        if "source_tiles_per_reticle" in zone:
            tiles = zone["source_tiles_per_reticle"]
            if tiles not in ("compute_banks", "striped_banks") or "local_rise_bound_k_per_w" in zone or not stitch.get("compute_banks_per_region"):
                raise ValueError(f"{where}.source_tiles_per_reticle: use compute_banks or striped_banks with an installed bank count "
                                 "and one junction boundary method")
        names.add(name)
        by_row.update({row: zone for row in rows})
    if any(row["row"] not in by_row for row in stitch["reticles"]):
        raise ValueError(f"{field}: every installed reticle requires a cooling zone")
    return {reticle_id(row): by_row[row["row"]] for row in stitch["reticles"]}


class WaferThermal:
    """Steady reticle-node envelope. Conductive coupling cannot raise its global maximum."""

    def __init__(self, hardware, *, active_ranks, link_die_fraction, workdir=None):
        self.hw = hardware
        self.active_ranks = active_ranks
        self.stitch = hardware.meta["fabric"]["wafer_stitch"]
        self.zones = self.stitch.get("thermal_zones", {})
        self.link_die_fraction = 1.0 if link_die_fraction is None else link_die_fraction

    def junction_limits(self):
        limits = self.hw.thermal.tj_max_c
        die = self.hw.meta["fabric"]["dies"][0]["name"]
        nodes = [reticle_id(row) for row in self.stitch["reticles"]]
        unknown = set(limits) - {"*", die} - set(nodes)
        if unknown:
            raise StackError(f"thermal.tj_max_c: unknown wafer die or reticle {sorted(unknown)}")
        common = limits.get(die, limits.get("*", DEFAULTS["tj_limit_c"][0]))
        return {node: limits.get(node, common) for node in nodes}

    def place(self, power):
        reticles = {reticle_id(row): defaultdict(float) for row in self.stitch["reticles"]}
        gateway = self.stitch["gateway"]
        bridges = {bridge_component(pair): bridge for pair, bridge in self.hw.meta.get("_clock_bridges", {}).items()}
        idle_clocks = {f"static:clock:{unit.name}" for unit in self.hw.compute}
        off = defaultdict(float)
        for term, watts in power.items():
            if not math.isfinite(watts) or watts < 0:
                raise StackError(f"thermal.power.{term}: expected finite nonnegative watts")
            if not watts:
                continue
            kind, _, name = term.removeprefix("static:").partition(":")
            if kind == "stitch":
                a, b = name.split(":")
                for node in (a, b):
                    reticles[node][term] += watts / 2
            elif term == "static:package_static_residual":
                if set(package_static_residual_parts(self.hw)) != {OFF_STACK}:
                    raise StackError(f"{PACKAGE_STATIC_RESIDUAL_PATH}: the wafer model requires off_stack "
                                     "for non-reticle heat")
                off[term] += watts
            elif kind in ("link", "interconnect", "collective"):
                if name == "wafer_stitch":
                    if term.startswith("static:"):
                        for destination in reticles.values():
                            destination[term] += watts / len(reticles)
                    else:
                        raise StackError("thermal.power.wafer_stitch: dynamic energy requires priced reticle edges")
                else:
                    reticles[gateway][term] += watts * self.link_die_fraction
                    off[term] += watts * (1.0 - self.link_die_fraction)
            elif (kind in ("compute", "memory", "package_static", "clock_tree")
                  or term in idle_clocks or term.removeprefix("static:") in bridges):
                # Logic, local memory and clock-domain handoffs are replicated in every reticle.
                for destination in reticles.values():
                    destination[term] += watts / len(reticles)
            else:
                raise StackError(f"thermal.power.{term}: no wafer heat owner")
        total = math.fsum([*(v for destination in reticles.values() for v in destination.values()), *off.values()])
        if not math.isclose(total, math.fsum(power.values()), rel_tol=POWER_ACCOUNTING_TOL, abs_tol=POWER_ACCOUNTING_TOL):
            raise StackError("thermal.power: wafer reticle and remote heat do not reconcile")
        return {name: dict(terms) for name, terms in reticles.items()}, dict(off)

    def assess(self, power):
        model = {"model": "hotspot", "leakage_w_per_rank": {}, "logic_energy_status": LOGIC_ENERGY_STATUS,
                 "logic_energy_basis": logic_energy_basis(power)}
        if cooler := self.stitch.get("cooler"):
            model["cooler"] = cooler
        if not self.zones:
            return {**model, "status": "unsupported geometry",
                    "reason": "The installed reticles need a complete declared hardware.cooling.wafer_zones boundary.",
                    "unresolved_power_w_per_rank": dict(power)}
        # Solve an upper heat balance by holding each characterized leakage term
        # at its largest in-domain value. Charge the same bound in the system ledger.
        points, logic_reference, logic_source = logic_curve()
        _, sram_source = sram_curve()
        references = self.hw.meta.get("thermal_sram_reference_c", {})
        curves = {f"static:memory:{name}": (sram_curve(reference)[0], reference) for name, reference in references.items()}
        curves.update({f"static:compute:{u.name}": (points, logic_reference) for u in self.hw.compute})
        hot = {term: watts * max(value for _, value in curve) / at_temperature(curve, reference)
               for term, watts in power.items() if term in curves for curve, reference in (curves[term],)}
        power = {**power, **hot}
        reticles, off = self.place(power)
        area = self.stitch["area_mm2_per_region"]
        limits = self.junction_limits()
        tj = {node: (self.hw.thermal.ambient_c if self.hw.thermal.ambient_c is not None else self.zones[node]["inlet_c"])
              + math.fsum(terms.values()) * self.zones[node]["area_resistance_k_mm2_per_w"] / area
              for node, terms in reticles.items()}
        # At the hottest reticle, every lateral conductive branch removes heat or carries zero heat.
        # Each reticle's decoupled solution is a local diagnostic; their global maximum is the envelope.
        upper = max(tj.values())
        budgets = {node: limits[node] for node in tj}
        limiting = min(budgets, key=budgets.get)
        active_static = math.fsum(w for key, w in power.items() if key.startswith("static:"))
        coldest = min(self.hw.thermal.ambient_c if self.hw.thermal.ambient_c is not None else zone["inlet_c"]
                      for zone in self.zones.values())
        local_rise = [row["local_rise_bound_k_per_w"] * math.fsum(reticles[node].values())
                      for node, row in self.zones.items() if "local_rise_bound_k_per_w" in row]
        # At the hottest tile every in-plane branch removes heat. With all of
        # the reticle's watts in one uniform tile, its own vertical column alone
        # must be able to remove that power. The local tile is a declared model
        # resolution and this bound applies to the tile junction temperature.
        tile_upper = {}
        tile_loads = {}
        bank_counts = {f"static:memory:{name}": row["banks_per_wafer_region"]
                       for name, row in self.hw.meta["fabric"]["memory"].items()
                       if row.get("banks_per_wafer_region")}
        for node, zone in self.zones.items():
            if zone.get("source_tiles_per_reticle") in ("compute_banks", "striped_banks"):
                inlet = self.hw.thermal.ambient_c if self.hw.thermal.ambient_c is not None else zone["inlet_c"]
                tiles = self.stitch["compute_banks_per_region"]
                # Evenly striped installed banks leak at their physical locations. Concentrate
                # every unplaced term in the same tile, including all traffic and gateway work.
                def tile_share(term):
                    if zone["source_tiles_per_reticle"] == "striped_banks":
                        if term.startswith("static:compute:"):
                            return 1 / tiles
                        if count := bank_counts.get(term):
                            return math.ceil(count / tiles) / count
                    return 1.0

                tile_loads[node] = math.fsum(watts * tile_share(term) for term, watts in reticles[node].items())
                tile_upper[node] = inlet + tile_loads[node] * zone["area_resistance_k_mm2_per_w"] / (area / tiles)
        junction_upper = max(upper + max(local_rise, default=0.0), max(tile_upper.values(), default=upper))
        margin = budgets[limiting] - junction_upper
        has_local_coverage = len(local_rise) + len(tile_upper) == len(reticles)
        if not has_local_coverage:
            status = "unqualified wafer junction hot spots"
            reason = "Sub-reticle source concentrations require a placed heat map or local rise bound in every zone."
        elif any(power[term] and (coldest < curves[term][0][0][0] or junction_upper > curves[term][0][-1][0])
                 for term in hot):
            status = "outside leakage characterization"
            reason = "The junction envelope extends outside the characterized leakage temperature range."
        elif margin < 0:
            status = "unqualified wafer junction bound"
            reason = "The conservative junction envelope exceeds the minimum declared junction budget."
        else:
            status = "within modeled junction limit"
            reason = ""
        peak_node = max(tj, key=tj.get)
        results = {**model, "status": status, "reason": reason, "reticle_temperature_upper_c": upper,
                   "reticle_decoupled_temperature_c": tj, "reticle_power_w": reticles,
                   "reticle_zones": {node: zone["name"] for node, zone in self.zones.items()},
                   "power_off_stack_w": off, "tj_max_c": budgets, "reticle_peak": peak_node,
                   "power_scope": "One wafer; directionally priced stitch heat goes to the two route terminals and board heat to the gateway.",
                   "method": "Steady reticle-node envelope with upper in-domain leakage and declared local spreading bounds.",
                   "ambient_c": coldest, "max_active_static_w": active_static, "leakage_w_per_rank": hot,
                   "max_idle_static_w": active_static if self.hw.system.chips > self.active_ranks else float(),
                   "power_map_power_w_per_package": math.fsum(power.values()),
                   "installed_mapped_power_w": math.fsum(power.values()) * self.active_ranks
                   + active_static * (self.hw.system.chips - self.active_ranks),
                   "installed_idle_power_w": active_static * (self.hw.system.chips - self.active_ranks),
                   "active_package_ranks": 1, "power_on_stack_w": {node: math.fsum(terms.values()) for node, terms in reticles.items()},
                   "leakage_feedback": {"status": "upper in-domain leakage inputs", "sources": {"SRAM": sram_source, "logic": logic_source}}}
        if has_local_coverage:
            results.update(junction_temperature_upper_c=junction_upper, margin_c=margin,
                           tj_c={limiting: junction_upper}, limiting=limiting)
            if tile_upper:
                results["junction_bound"] = {
                    "method": "Bank-tile vertical column envelope at worst reticle-local concentration",
                    "tile_area_mm2": area / self.stitch["compute_banks_per_region"],
                    "tile_temperature_upper_c_by_reticle": tile_upper,
                    "peak_tile_power_bound_w_by_reticle": tile_loads,
                    "placement_by_reticle": {node: self.zones[node]["source_tiles_per_reticle"] for node in tile_upper},
                    "scope": ("Heat is uniform within a tile. Striped banks distribute compute leakage evenly and "
                              "SRAM leakage by the maximum installed bank count per tile. All other heat may "
                              "coincide in one tile. The compute_banks mode concentrates the entire load."),
                }
        return results

    def assumptions(self, result, *, replay=None, extended_budget=False):
        return {}

"""Placed on-die supply losses and package first-droop sizing."""

from collections.abc import Mapping
from functools import cache, lru_cache
import math

from noblewoods.derivations.pdn_droop import first_droop, gate_oxide_density
from noblewoods.rate_schema import _number, _shape, text
from silicon.links import PDN_SUBLATTICE_MAX, PDN_SUBLATTICE_MIN, cell_ir_drop, grid_sheet_resistance, load_power_grid
from silicon.tech import load_tech

INDUCTANCE_PATH = "package.inductance_ph"
JOINT_TRANSPORT_GAP = "routed transport needs a joint endpoint load and supplied-die map"
_FIELD = "hardware.power_delivery"
# Metric prefix conversions. A square millimeter contains one million square micrometers.
_UM2_PER_MM2 = 1e6
_PH_PER_NH = 1e3
_PH_PER_H = 1e12


def _inductance(value, path):
    if isinstance(value, str):
        from noblewoods.asserted import _NUMBER_WITH_UNIT

        match = _NUMBER_WITH_UNIT.fullmatch(value.strip())
        if match is None or match[2] not in ("pH", "nH", "H"):
            raise ValueError(f"{path}: give a number in pH or a quantity with units pH, nH or H")
        value = float(match[1])
        if match[2] != "pH":
            value *= _PH_PER_H if match[2] == "H" else _PH_PER_NH
    _number(value, path, positive=True)
    return value


@cache
def _grid_template():
    return load_power_grid()


@lru_cache
def _grid_coefficients(technology, pad_kind, pitch_um, spacing, temperature):
    grid = _grid_template()
    tech = load_tech(technology)
    cell_um = spacing * pitch_um
    pad = grid.pads[pad_kind]
    sheet = grid_sheet_resistance(tech, grid, temperature)
    # Choose one ampere per cell to read the one-net resistance directly.
    result = cell_ir_drop(*sheet, cell_um, cell_um, pad["shape"], pad["size_over_pitch"] * pitch_um,
                          (1 / cell_um)**2, landing=grid.landing())
    return result["loss_w"], result["max_v"]


def compile_delivery(data, dies, assertions):
    """Compile the explicitly selected grid and reserve any derived decap area."""
    if "power_delivery" not in data:
        return None
    required = ("die", "grid", "pad_kind", "pad_pitch_um", "pad_spacing_sites", "max_dc_drop_fraction", "source")
    row = _shape(data["power_delivery"], _FIELD, required, ("grid_temperature_c", "first_droop"))
    host = text(row["die"], f"{_FIELD}.die")
    if host not in dies:
        raise ValueError(f"{_FIELD}.die: choose a declared die")
    from noblewoods.process_nodes import process_node

    technology = process_node(dies[host]["node"], f"hardware.dies.{host}.node").wiring_technology
    if data["system"].get("wafer_stitch") is not None:
        raise ValueError(f"{_FIELD}: the package grid requires discrete die geometry outside the wafer stitch map")
    grid = _grid_template()
    if row["grid"] != grid.name:
        raise ValueError(f"{_FIELD}.grid: choose {grid.name!r}")
    if technology != grid.raw["tech"]:
        raise ValueError(f"{_FIELD}.grid: {grid.name} requires {grid.raw['tech']} wiring characterization")
    kind = text(row["pad_kind"], f"{_FIELD}.pad_kind")
    if kind not in grid.pads:
        raise ValueError(f"{_FIELD}.pad_kind: choose one of {', '.join(grid.pads)}")
    pitch, spacing = row["pad_pitch_um"], row["pad_spacing_sites"]
    _number(pitch, f"{_FIELD}.pad_pitch_um", positive=True)
    _number(spacing, f"{_FIELD}.pad_spacing_sites", integer=True)
    if not PDN_SUBLATTICE_MIN <= spacing <= PDN_SUBLATTICE_MAX:
        raise ValueError(f"{_FIELD}.pad_spacing_sites: expected {PDN_SUBLATTICE_MIN} through {PDN_SUBLATTICE_MAX} sites")
    area = dies[host]["area_mm2"]
    pitch_field = f"{_FIELD}.pad_pitch_um"
    cell_mm = pitch / math.sqrt(_UM2_PER_MM2) * spacing
    side = math.sqrt(area)
    floorplan = data.get("floorplan")
    outlines = floorplan.get("dies", {}) if isinstance(floorplan, Mapping) else {}
    outline = outlines.get(host, {}) if isinstance(outlines, Mapping) else {}
    if not isinstance(outline, Mapping):
        raise ValueError(f"hardware.floorplan.dies.{host}: expected a die outline mapping")
    width, height = outline.get("width_mm", side), outline.get("height_mm", side)
    for axis, size in (("width", width), ("height", height)):
        _number(size, f"hardware.floorplan.dies.{host}.{axis}_mm", positive=True)
    if cell_mm > min(width, height):
        raise ValueError(f"{pitch_field}: the square pad cell must fit both dimensions of the selected die")
    cell_area = cell_mm * cell_mm
    cell_um = pitch * spacing
    try:
        effective_cells = area / cell_area
        unit_current_density = (1 / cell_um)**2
    except ArithmeticError as exc:
        raise ValueError(f"{pitch_field}: pad cell area and current density must be representable") from exc
    if not all(math.isfinite(value) and value > 0 for value in (effective_cells, unit_current_density)):
        raise ValueError(f"{pitch_field}: pad cell area and current density must be finite and positive")
    drop_fraction = row["max_dc_drop_fraction"]
    _number(drop_fraction, f"{_FIELD}.max_dc_drop_fraction", positive=True)
    # Evaluating V·I at the nominal rail would understate constant-power
    # current by this fraction at the minimum accepted voltage.
    max_fraction = grid.raw["max_nominal_drop_fraction"]
    if drop_fraction > max_fraction:
        raise ValueError(f"{_FIELD}.max_dc_drop_fraction: nominal-voltage modeling supports at most "
                         f"{max_fraction:g} of the supply voltage")
    tech = load_tech(technology)
    temp = row.get("grid_temperature_c", tech.corner("TT").temp_c)
    _number(temp, f"{_FIELD}.grid_temperature_c")
    source = text(row["source"], f"{_FIELD}.source")
    try:
        sheet = grid_sheet_resistance(tech, grid, temp)
    except ArithmeticError as exc:
        raise ValueError(f"{_FIELD}.grid_temperature_c: grid sheet resistance must be finite and positive") from exc
    if any(not math.isfinite(r) or r <= 0 for r in sheet):
        raise ValueError(f"{_FIELD}.grid_temperature_c: grid sheet resistance must be finite and positive")
    try:
        grid_r, peak_r = _grid_coefficients(technology, kind, pitch, spacing, temp)
    except (ArithmeticError, ValueError) as exc:
        raise ValueError(f"{pitch_field}: could not represent the pad lattice at this grid temperature") from exc
    loop_r = grid_r * 2 / effective_cells
    peak_r = peak_r * 2 / effective_cells
    if not all(math.isfinite(value) and value > 0 for value in (loop_r, peak_r)):
        raise ValueError(f"{pitch_field}: pad lattice resistance must be finite and positive")
    compiled = {
        "die": host, "die_area_mm2": area, "grid": grid.name, "grid_source": grid.source, "source": source,
        "grid_temperature_c": temp, "pad_kind": kind, "pad_pitch_um": pitch, "pad_spacing_sites": spacing,
        "effective_cells": effective_cells, "vdd_v": tech.vdd_nom,
        "loop_resistance_ohm": loop_r, "peak_drop_ohm": peak_r,
        "max_dc_drop_fraction": drop_fraction, "max_dc_drop_v": drop_fraction * tech.vdd_nom,
        "dynamic_droop_status": "dynamic droop not evaluated: no package inductance given",
    }
    path = f"{_FIELD}.first_droop"
    if "first_droop" in row:
        fields = ("current_step_a", "droop_budget_v")
        droop = _shape(row["first_droop"], path, (*fields, "source"))
        for name in fields:
            _number(droop[name], f"{path}.{name}", positive=True)
        if droop["droop_budget_v"] >= tech.vdd_nom:
            raise ValueError(f"{path}.droop_budget_v: expected a budget below supply voltage")
        basis = text(droop["source"], f"{path}.source")
    if assertions is not None and INDUCTANCE_PATH in assertions.entries:
        if "first_droop" not in row:
            raise ValueError(f"{path}: declare the load step and budget for asserted inductance")
        inductance = assertions.compiled_value(
            INDUCTANCE_PATH, scope="package", field="meta.fabric.power_delivery.first_droop.inductance_ph",
            parse=_inductance)
        try:
            density = gate_oxide_density(tech.card)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: cannot derive decap density from the device card: {exc}") from exc
        try:
            result = first_droop(inductance, droop["current_step_a"], droop["droop_budget_v"], density)
        except ArithmeticError as exc:
            raise ValueError(f"{path}: LC sizing must yield representable capacitance, area and peak time") from exc
        if not all(math.isfinite(x) and x > 0 for x in result.values()):
            raise ValueError(f"{path}: LC sizing must yield positive finite capacitance, area and peak time")
        compiled["first_droop"] = {
            **result, "source": basis, "model": "lossless LC current step",
            "decap_density_source": f"{tech.card.nmos} epsrox and toxe from {tech.card.source}",
            "decap_area_basis": "ideal NMOS gate area",
        }
        compiled["dynamic_droop_status"] = "sized from asserted package inductance"
    return compiled


def derived_delivery(fields, dies, explicit, wafer):
    """Convert the pad study's reference grid loss to an installed die resistance."""
    from noblewoods.design_attachments import _pdn_options, pdn_option
    from noblewoods.process_nodes import process_node

    grids = {}
    for die, kind, pitch in dict.fromkeys(fields):
        if explicit and explicit["die"] == die:
            continue
        path = f"hardware.dies.{die}"
        data = _pdn_options()
        from noblewoods.techpack import active as active_techpack

        pack = active_techpack()
        # A pack that carries the pad study (derivations.pdn) from another process prices the grid on that study's
        # wiring; otherwise the die's own wiring must match the study's.
        tech = (pack.carried_technology if "derivations.pdn" in pack.carried else None) \
            or process_node(dies[die]["node"], f"{path}.node").wiring_technology
        if wafer or tech is None or load_tech(tech).name != data["tech"]:
            raise ValueError(f"{path}: PDN pad loss requires discrete die placement and {data['tech']} wiring")
        row = pdn_option(kind, pitch, path)
        area = dies[die]["area_mm2"]
        vdd = data["vdd"]
        reference_density = data["reference_tile"]["design_w_per_mm2"]
        # L = A × loss_density × (P / (A × reference_density))². Exclude bond heat.
        resistance = row["loss_w_per_mm2"]["die_grid"] / area * (vdd / reference_density)**2
        # A whole-die approximation uses the greatest derived resistance when several fields serve one die.
        if die not in grids or resistance > grids[die]["loop_resistance_ohm"]:
            grids[die] = {"die": die, "vdd_v": vdd, "loop_resistance_ohm": resistance,
                          "pad_spacing_um": row["pad_spacing_um"], "option": row["option"],
                          "source": "data/derivations/pdn.json on-die grid loss at the reference tile load"}
    return grids


def grid_loss_w(delivery, load_w):
    return delivery["loop_resistance_ohm"] * (load_w / delivery["vdd_v"])**2


def peak_grid_drop_v(delivery, load_w):
    return delivery["peak_drop_ohm"] * load_w / delivery["vdd_v"]


class PlacedGrid:
    """Use existing host block areas for grid heat on each modeled rank.

    transport_w is an upper bound on transport power each rank's supplied die draws outside the placed map,
    such as serving adapters and routed pipeline endpoints. Grid loss is convex in load, so adding the bound
    to every rank and every grid overstates the loss.
    """

    def __init__(self, delivery, targets, transport_w=0.0):
        self.delivery = delivery
        self.transport_w = transport_w
        self.weights = {}
        for rank, areas in targets[f"host:{delivery['die']}"].items():
            total = math.fsum(areas.values())
            self.weights[rank] = {block: area / total for block, area in areas.items()}

    def loads(self, power, *, transport=True):
        extra = self.transport_w if transport else 0.0
        return {rank: math.fsum(power.get(block, 0.0) for block in blocks) + extra
                for rank, blocks in self.weights.items()}

    def __call__(self, power):
        losses = {rank: grid_loss_w(self.delivery, load) for rank, load in self.loads(power).items()}
        return self.place_losses(losses)

    def place_losses(self, losses):
        return {block: losses[rank] * share
                for rank, blocks in self.weights.items() for block, share in blocks.items()}

    def summarize(self, total, extra, dynamic):
        watts = self.loads(extra, transport=False)
        load = self.loads({block: total[block] - extra.get(block, 0.0) for block in total})
        dynamic_w = self.loads(dynamic)
        return {rank: {"grid_loss_w": value,
                       "standby_grid_loss_w": grid_loss_w(self.delivery, max(0.0, load[rank] - dynamic_w[rank])),
                       "pre_grid_load_w": load[rank],
                       **({"grid_peak_drop_v": peak_grid_drop_v(self.delivery, load[rank])}
                          if "peak_drop_ohm" in self.delivery else {})}
                for rank, value in watts.items()}


class ScheduledGrid:
    """Integrate the fixed-rail loss law on the rectangular operation schedule."""

    def __init__(self, grid, span, visits, active):
        from noblewoods.thermal_transient import power_phases

        self.grid = grid
        load_visits = []
        for start, duration, energy in visits:
            loads = grid.loads(energy, transport=False)
            loads["board"] = math.fsum(energy.values()) / active if active else 0.0
            load_visits.append((start, duration, loads))
        self.phases = list(power_phases(span, load_visits))
        self.mean = {rank: math.fsum(duration * loads.get(rank, 0.0) for _, duration, loads in self.phases) / span
                     for rank in grid.weights}
        # E[I²] = E[I]² + Var(I). Standby and equilibrium leakage are constant
        # on the trace, so the variance is independent of the leakage trial.
        self.correction = grid.place_losses({
            rank: grid_loss_w(grid.delivery, math.sqrt(math.fsum(
                duration * (loads.get(rank, 0.0) - mean)**2
                for _, duration, loads in self.phases) / span))
            for rank, mean in self.mean.items()
        })

    def mean_heat(self, load):
        return {block: watts + self.correction[block] for block, watts in self.grid(load).items()}

    def heat_visits(self, baseline):
        standby = self.grid.loads(baseline)
        for start, duration, loads in self.phases:
            heat = self.grid.place_losses({
                rank: grid_loss_w(self.grid.delivery, watts + loads.get(rank, 0.0)) * duration
                for rank, watts in standby.items()
            })
            yield start, duration, heat

    def summarize(self, rows):
        for rank, row in rows.items():
            mean = row["pre_grid_load_w"]
            peak = mean + (max(loads.get(rank, 0.0) for _, _, loads in self.phases) - self.mean[rank])
            row["grid_loss_of_mean_load_w"] = grid_loss_w(self.grid.delivery, mean)
            row["scheduled_peak_grid_loss_w"] = grid_loss_w(self.grid.delivery, peak)
            if "peak_drop_ohm" in self.grid.delivery:
                row["grid_peak_drop_v"] = peak_grid_drop_v(self.grid.delivery, peak)
        return max(loads.get("board", 0.0) for _, _, loads in self.phases)

"""Scheduler power intervals and HotSpot conductivity feedback."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
import math

from noblewoods.backends import hotspot as hs

_MAX_ITERATIONS = 20
_K_REL_TOL = 1e-4
_MAX_GRID_SAMPLES = 2_000_000
# Bound the retained per-cell geometry and formatted deck strings.
_MAX_CACHED_RASTER_CELLS = 32_768
# Limits in HotSpot 7.0 flp.h and util.h.
_HOTSPOT_MAX_UNITS = 8192
_HOTSPOT_LINE_SIZE = 65536
# HotSpot 7.0 applies C_FACTOR in getcap. Supply rho*c_p/C_FACTOR to
# preserve the physical heat capacity of each grid cell.
_HOTSPOT_C_FACTOR = 0.333
_CAPACITY_SOURCE = ("HotSpot v7.0, temperature.h C_FACTOR and RCutil.c getcap, "
                    "https://raw.githubusercontent.com/uvahotspot/HotSpot/v7.0/RCutil.c")


def settings(raw):
    if raw is None:
        return None
    path = "thermal.transient"
    if (not isinstance(raw, Mapping)
            or (set(raw) - {"copper_links", "grid_short_side", "solder_resistance"}) != {"samples", "materials"}):
        raise hs.StackError(f"{path}: give samples and a materials mapping")
    samples = raw["samples"]
    if type(samples) is not int or not 1 <= samples <= _MAX_GRID_SAMPLES:
        raise hs.StackError(f"{path}.samples: expected an integer from 1 to {_MAX_GRID_SAMPLES}")
    grid = raw.get("grid_short_side")
    if "grid_short_side" in raw and (type(grid) is not int or grid < 2 or grid & (grid - 1)):
        raise hs.StackError(f"{path}.grid_short_side: expected a power-of-two mesh size of at least two")
    links = raw.get("copper_links", [])
    if (not isinstance(links, (list, tuple)) or any(not isinstance(link, str) or not link for link in links)
            or len(set(links)) != len(links)):
        raise hs.StackError(f"{path}.copper_links: expected distinct link names")
    solder = raw.get("solder_resistance")
    if "solder_resistance" in raw and (
            not isinstance(solder, Mapping) or set(solder) != {"tcr_per_k", "reference_c", "source"}
            or any(type(solder[key]) not in (int, float) or not math.isfinite(solder[key])
                   for key in ("tcr_per_k", "reference_c"))
            or not isinstance(solder["source"], str) or not solder["source"].strip()):
        raise hs.StackError(f"{path}.solder_resistance: give finite tcr_per_k, reference_c and a source")
    materials = raw["materials"]
    if not isinstance(materials, Mapping) or not materials:
        raise hs.StackError(f"{path}.materials: expected named material records")
    for name, row in materials.items():
        if not isinstance(name, str) or not name:
            raise hs.StackError(f"{path}.materials: material names must be nonempty strings")
        field = f"{path}.materials.{name}"
        if not isinstance(row, Mapping) or set(row) != {"vhc_j_per_m3k", "k_by_c", "source"}:
            raise hs.StackError(f"{field}: give vhc_j_per_m3k, k_by_c and source")
        capacity, points, source = row["vhc_j_per_m3k"], row["k_by_c"], row["source"]
        if type(capacity) not in (int, float) or not 0 < capacity < math.inf:
            raise hs.StackError(f"{field}.vhc_j_per_m3k: expected a finite positive number")
        if not isinstance(source, str) or not source.strip():
            raise hs.StackError(f"{field}.source: cite the heat capacity and conductivity data")
        if (not isinstance(points, (list, tuple)) or len(points) < 2
                or any(not isinstance(point, (list, tuple)) or len(point) != 2
                       or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
                       or point[0] <= -hs._ZERO_C_K or point[1] <= 0 for point in points)
                or any(left[0] >= right[0] for left, right in zip(points, points[1:]))):
            raise hs.StackError(f"{field}.k_by_c: give ascending [temperature C, positive W/(m K)] pairs")
    return raw


def conductivity(points, temperature, name):
    if not points[0][0] - hs._PRINT_K <= temperature <= points[-1][0] + hs._PRINT_K:
        raise hs.HotSpotRunError(f"thermal.transient.materials.{name}.k_by_c: {temperature:g} C falls outside the data")
    temperature = min(points[-1][0], max(points[0][0], temperature))
    for (low, a), (high, b) in zip(points, points[1:]):
        if temperature <= high:
            return a + (b - a) * (temperature - low) / (high - low)


def layer_materials(stack):
    pairs = {(layer.name, name) for layer in stack.layers
             for name in {layer.material, *(r.material for r in layer.regions if r.material)}}
    pairs.update({("spreader", stack.cooling.spreader_material), ("sink", stack.cooling.sink_material)})
    return sorted(pairs)


def with_conductivities(stack, materials, values):
    """Bind a separate conductivity and sourced heat capacity to each layer/material pair."""
    names = {pair: f"thermal_material_{index}" for index, pair in enumerate(layer_materials(stack))}
    properties = dict(stack.materials)
    for (layer, material), name in names.items():
        row = materials[material]
        properties[name] = hs.Material(name, values[f"{layer}/{material}"], row["vhc_j_per_m3k"], row["source"])
    layers = tuple(replace(layer, material=names[layer.name, layer.material],
                           regions=tuple(replace(r, material=names[layer.name, r.material or layer.material])
                                         for r in layer.regions)) for layer in stack.layers)
    cooling = replace(stack.cooling, spreader_material=names["spreader", stack.cooling.spreader_material],
                      sink_material=names["sink", stack.cooling.sink_material])
    return replace(stack, layers=layers, cooling=cooling, materials=properties)


def coupled(stack, materials, solve, average):
    """Picard iteration with a separate conductivity for each layer/material pair."""
    pairs = layer_materials(stack)
    missing = sorted({name for _, name in pairs} - materials.keys())
    if missing:
        raise hs.StackError(f"thermal.transient.materials: missing data for {', '.join(missing)}")
    surplus = materials.keys() - stack.materials.keys()
    if surplus:
        raise hs.StackError(f"thermal.transient.materials: unknown materials {sorted(surplus)}")

    keys = {f"{layer}/{name}": name for layer, name in pairs}

    def conductivities(temperatures):
        return {key: conductivity(materials[name]["k_by_c"], temperatures[key], name)
                for key, name in keys.items()}

    values = conductivities(dict.fromkeys(keys, stack.cooling.ambient_c))
    residuals = []
    constant = None
    for _ in range(_MAX_ITERATIONS):
        result = solve(with_conductivities(stack, materials, values))
        temperatures = average(result)
        if constant is None:
            constant = dict(temperatures)
        updated = conductivities(temperatures)
        residual = max(abs(updated[key] / previous - 1) for key, previous in values.items())
        residuals.append(residual)
        if residual <= _K_REL_TOL:
            return result, {"iterations": len(residuals), "relative_residuals": residuals,
                            "relative_tolerance": _K_REL_TOL, "materials": materials,
                            "material_temperature_c": temperatures, "conductivity_w_per_mk": values,
                            "constant_conductivity": {
                                "scope": "First solve with every conductivity held at its ambient table value",
                                "material_temperature_c": constant,
                                "temperature_change_c": {key: temperatures[key] - constant[key] for key in keys}}}
        values = updated
    raise hs.HotSpotRunError(f"thermal.transient.materials: conductivity did not converge after {_MAX_ITERATIONS} solves"
                              f" (relative residual {residuals[-1]:g})")


def _overlaps(stack, x, y, width, height):
    yield from _cell_overlaps(stack.grid_rows, stack.grid_cols, stack.width_m / stack.grid_cols,
                              stack.height_m / stack.grid_rows, x, y, width, height)


def _cell_overlaps(rows, cols, dx, dy, x, y, width, height):
    right, top = x + width, y + height
    for row in range(max(0, int(y / dy)), min(rows, math.ceil(top / dy))):
        overlap_y = min(top, (row + 1) * dy) - max(y, row * dy)
        for col in range(max(0, int(x / dx)), min(cols, math.ceil(right / dx))):
            overlap_x = min(right, (col + 1) * dx) - max(x, col * dx)
            area = max(0.0, overlap_x) * max(0.0, overlap_y)
            if area:
                yield row, col, area


def material_means(stack, grid):
    """Average cell temperatures over the volume occupied by each material."""
    cell_count = stack.grid_rows * stack.grid_cols
    means = {}
    for li, layer in enumerate(stack.layers):
        integrals, areas = defaultdict(float), defaultdict(float)
        for _, x, y, width, height, material in hs._layer_blocks(stack, li):
            for row, col, area in _overlaps(stack, x, y, width, height):
                integrals[material] += area * grid[li][stack.grid_rows - row - 1][col]
                areas[material] += area
        for material, area in areas.items():
            means[f"{layer.name}/{material}"] = integrals[material] / area
        if layer.material not in areas:
            means[f"{layer.name}/{layer.material}"] = math.fsum(t for row in grid[li] for t in row) / cell_count
    for (label, material), cells in zip((("spreader", stack.cooling.spreader_material),
                                         ("sink", stack.cooling.sink_material)), grid[-2:]):
        means[f"{label}/{material}"] = math.fsum(t for row in cells for t in row) / cell_count
    return means


def check_grid_budget(stack, samples):
    if samples * stack.grid_rows * stack.grid_cols * (len(stack.layers) + 2) > _MAX_GRID_SAMPLES:
        raise hs.HotSpotBudgetError("thermal.transient.samples: trace exceeds the HotSpot grid output budget")


def _raster_geometry(width, height, rows, cols, layers, power_split):
    dx, dy = width / cols, height / rows
    cell_area = dx * dy
    geometry = {}
    for key, parts in power_split:
        for li, block, fraction in parts:
            geometry.setdefault((li, block), {})[key] = fraction

    header, transfer, fractions_by_layer = [], [], []
    for li, layer in enumerate(layers):
        fractions = [defaultdict(float) for _ in range(rows * cols)]
        power = [defaultdict(float) for _ in range(rows * cols)]
        for name, x, y, w, h, material in hs._footprint_blocks(width, height, layer):
            weights = geometry.get((li, name), {})
            for row, col, area in _cell_overlaps(rows, cols, dx, dy, x, y, w, h):
                cell = row * cols + col
                fractions[cell][material] += area / cell_area
                for key, fraction in weights.items():
                    power[cell][key] += fraction * area / (w * h)
        if layer.dissipates:
            header.extend(f"c{cell:x}" for cell in range(rows * cols))
            transfer.extend(tuple(weights.items()) for weights in power)
        fractions_by_layer.append(tuple(tuple(local.items()) for local in fractions))
    return "\t".join(header), tuple(transfer), tuple(fractions_by_layer)


def _raster_floorplans(geometry_key, properties, cap_factor, fractions):
    width, height, rows, cols, layers, _ = geometry_key
    dx, dy = width / cols, height / rows
    materials = dict(properties)
    floorplans = []
    for li, (layer, cells) in enumerate(zip(layers, fractions)):
        floorplan = []
        for cell, local in enumerate(cells):
            row, col = divmod(cell, cols)
            material_volume = math.fsum(share for _, share in local)
            if not math.isclose(material_volume, 1.0, rel_tol=1e-8):
                raise hs.StackError(f"thermal.transient: layer {layer.name} has incomplete material at cell c{cell:x}")
            capacity = math.fsum(materials[key][0] * share for key, share in local)
            k = math.fsum(materials[key][1] * share for key, share in local)
            cell_values = (dx, dy, col * dx, row * dy, capacity / material_volume / cap_factor, material_volume / k)
            floorplan.append("\t".join((f"c{cell:x}", *(hs._fmt(value) for value in cell_values))))
        floorplans.append((f"layer{li:02d}_{layer.name}.flp", "\n".join(floorplan) + "\n"))
    return tuple(floorplans)


_cached_raster = lru_cache(maxsize=4)(_raster_geometry)


@lru_cache(maxsize=16)
def _cached_floorplans(geometry_key, properties, cap_factor):
    return _raster_floorplans(geometry_key, properties, cap_factor, _cached_raster(*geometry_key)[2])


def grid_inputs(stack, maps, *, interval_s=None):
    """Render full-cell materials and transfer the physical block power by area."""
    cell_count = stack.grid_rows * stack.grid_cols
    columns = cell_count * sum(layer.dissipates for layer in stack.layers)
    if columns > _HOTSPOT_MAX_UNITS:
        raise hs.HotSpotBudgetError(f"thermal.transient.grid_short_side: {columns} powered cells exceed "
                                    f"HotSpot's {_HOTSPOT_MAX_UNITS} power trace columns")
    files = hs.render_inputs(stack, maps[0])
    geometry_key = (stack.width_m, stack.height_m, stack.grid_rows, stack.grid_cols, stack.layers,
                    tuple((key, tuple(parts)) for key, parts in stack.power_split().items()))
    names = {layer.material for layer in stack.layers}
    names.update(region.material for layer in stack.layers for region in layer.regions if region.material)
    properties = tuple((name, (stack.materials[name].vhc_j_per_m3k, stack.materials[name].k_w_per_mk))
                       for name in sorted(names))
    cap_factor = _HOTSPOT_C_FACTOR if interval_s is not None else 1
    cacheable = cell_count * len(stack.layers) <= _MAX_CACHED_RASTER_CELLS
    raster = _cached_raster if cacheable else _raster_geometry
    header, transfer, fractions = raster(*geometry_key)
    floorplans = (_cached_floorplans(geometry_key, properties, cap_factor) if cacheable
                  else _raster_floorplans(geometry_key, properties, cap_factor, fractions))
    files.update(floorplans)

    # HotSpot adds its own package layers from stack.config. Invert the
    # internal multiplier for their volumetric capacities as well.
    if interval_s is not None:
        cooling = stack.cooling
        cfg = [line for line in files["stack.config"].splitlines()
               if not line.startswith(("-p_spreader ", "-p_sink "))]
        for field, name in (("spreader", cooling.spreader_material), ("sink", cooling.sink_material)):
            physical = stack.materials[name].vhc_j_per_m3k
            cfg.append(f"-p_{field} {physical / cap_factor:.17g}")
        cfg.extend((f"-sampling_intvl {interval_s:.17g}", "-c_convec 0"))
        files["stack.config"] = "\n".join(cfg) + "\n"
    rows = [header]
    for watts in maps:
        on, _ = hs.resolve_power(stack, watts)
        values = [math.fsum(on.get(key, 0.0) * share for key, share in weights) for weights in transfer]
        if not math.isclose(math.fsum(values), math.fsum(on.values()), rel_tol=1e-12):
            raise hs.StackError("thermal.power: rasterized cell heat disagrees with the stack map")
        rows.append("\t".join(hs._fmt(value) for value in values))
    if any(len(row) + 1 >= _HOTSPOT_LINE_SIZE for row in rows):
        raise hs.HotSpotBudgetError("thermal.transient.grid_short_side: spatial power map exceeds the HotSpot row limit")
    files["power.ptrace"] = "\n".join(rows) + "\n"
    return files


def run(stack, maps, interval_s, *, budget, workdir=None):
    """Advance one consecutive, equal-step trace from an initially ambient package."""
    count = len(maps)
    if not count or not math.isfinite(interval_s) or interval_s <= 0:
        raise hs.StackError("thermal.transient: supply a nonempty power trace with a finite positive interval")
    used = {stack.cooling.spreader_material, stack.cooling.sink_material}
    for layer in stack.layers:
        used.add(layer.material)
        used.update(region.material for region in layer.regions if region.material)
    for name in used:
        material = stack.materials[name]
        capacity = material.vhc_j_per_m3k
        if capacity is None or not math.isfinite(capacity) or capacity <= 0 or not material.source:
            raise hs.StackError(f"thermal.transient.materials.{name}.vhc_j_per_m3k: require sourced positive heat capacity")
    check_grid_budget(stack, count)
    files = grid_inputs(stack, maps, interval_s=interval_s)
    budget.charge(stack.grid_rows * stack.grid_cols * (len(stack.layers) + 2), steps=count,
                  what="thermal.transient")

    def parse(grid_trace):
        frames = grid_trace.split("\nt = ")
        if len(frames) != count or not frames[0].startswith("t = "):
            raise hs.HotSpotRunError(f"HotSpot transient grid: expected {count} samples, got {len(frames)}")
        grids = []
        for index, frame in enumerate(frames):
            header, _, body = frame.partition("\n")
            try:
                timestamp = float(header.removeprefix("t = "))
            except ValueError as err:
                raise hs.HotSpotRunError("HotSpot transient grid: invalid sample time") from err
            if not math.isfinite(timestamp):
                raise hs.HotSpotRunError("HotSpot transient grid: invalid sample time")
            # HotSpot prints the zero-based interval start with six decimal places.
            expected = f"{index * interval_s:.6f}"
            if timestamp != float(expected):
                raise hs.HotSpotRunError(f"HotSpot transient grid: sample {index + 1} time {timestamp:g} s"
                                         f" does not match expected {expected} s")
            kelvin = hs._check_field(stack, hs.parse_grid_steady(body, len(stack.layers) + 2,
                                                                stack.grid_rows, stack.grid_cols))
            grids.append([[[value - hs._ZERO_C_K for value in row] for row in layer] for layer in kelvin])
        return grids

    grids, source = hs.run_hotspot(files, workdir, transient=True, parse_grid=parse)
    source.pop("date_utc", None)
    source.update(capacity_source=_CAPACITY_SOURCE, hotspot_capacity_factor=_HOTSPOT_C_FACTOR)
    return grids, source


def _checked_visits(span, visits):
    for start, duration, energy in visits:
        if not duration:
            if any(energy.values()):
                raise hs.StackError("thermal.power: a zero-duration operation has nonzero energy")
            continue
        stop = start + duration
        if start < 0 or stop > span + 8 * math.ulp(span):
            raise hs.StackError("thermal.power: scheduled operation falls outside the trace")
        yield start, duration, min(stop, span), energy


def power_phases(span, visits):
    """Sum coincident rectangular loads between schedule boundaries."""
    events = defaultdict(list, {0.0: [], span: []})
    for index, (start, duration, stop, energy) in enumerate(_checked_visits(span, visits)):
        if start < stop and any(energy.values()):
            events[start].append((index, {key: joules / duration for key, joules in energy.items()}))
            events[stop].append((index, None))
    active = {}
    bounds = sorted(events)
    for start, stop in zip(bounds, bounds[1:]):
        for index, power in events[start]:
            if power is None:
                del active[index]
            else:
                active[index] = power
        terms = defaultdict(list)
        for power in active.values():
            for key, watts in power.items():
                terms[key].append(watts)
        yield start, stop - start, {key: math.fsum(watts) for key, watts in terms.items()}


def power_bins(span, samples, visits, baseline):
    """Integrate rectangular operation power over equal HotSpot intervals."""
    interval = span / samples
    bins = [dict(baseline) for _ in range(samples)]
    for start, duration, stop, energy in _checked_visits(span, visits):
        for index in range(int(start / interval), min(samples, math.ceil(stop / interval))):
            overlap = max(0.0, min(stop, (index + 1) * interval) - max(start, index * interval))
            for key, joules in energy.items():
                bins[index][key] = bins[index].get(key, 0.0) + joules * (overlap / duration) / interval
    return interval, bins


def activity_weights(thermal, kernel, bank_energy):
    """Relative heat of each placed array slot and SRAM bank that one operation used.

    Compute joules follow the mapped work issued to each array slot. SRAM joules follow
    the access energy charged to each bank region by the scheduled waves or by the
    address-qualified regions. Terms without placed blocks keep their area spread.
    """
    from noblewoods.floorplan_traffic import wave_runs

    hw = thermal.hw
    logic = next((host["name"] for host in hw.meta.get("fabric", {}).get("dies", ()) if host["role"] == "logic"), None)
    if logic is None:
        return []
    rows = []
    for unit, work in kernel.thermal_array_work.items():
        keys = {f"endpoint:{logic}:array/{slot}": weight for slot, weight in work.items() if weight}
        if keys and keys.keys() <= thermal.targets.keys():
            rows.append((f"compute:{unit}", keys))
    banked = kernel.banked_memory_accesses
    addressed = kernel.addressed_access
    for level in dict.fromkeys((*banked, *addressed)):
        term = f"memory:{level}"
        if term not in kernel.energy or level in kernel.cache_rewritten_levels:
            continue
        layout = hw.meta["fabric"]["memory"].get(level, {})
        host = layout.get("host")
        weights = defaultdict(float)

        def bank(region, count):
            instance, bank_region = divmod(region, layout.get("bank_regions") or count)
            return f"endpoint:{host}:sram/{level}/{instance}/{bank_region}"

        if level in addressed:
            # Address-qualified region demand already follows the scheduler's
            # physical address placement. Divide repeated unbound traffic
            # among regions for energy accounting (service uses a bound).
            regions = addressed[level]
            original = kernel.access[level]
            for region, accesses in enumerate(regions):
                key = bank(region, len(regions))
                for name, access in accesses.items():
                    if access.bytes:
                        share = 1 / len(regions) if access is original.get(name) else 1.0
                        weights[key] += share * bank_energy(level, access)
        else:
            banks, regions, phases = banked[level]
            for phase in phases:
                for wave, repeats in wave_runs(phase, banks):
                    for slot, accesses in enumerate(wave, kernel.array_slot or 0):
                        for access in accesses.values():
                            if access.bytes:
                                key = bank(slot % regions, regions)
                                weights[key] += bank_energy(level, access) * repeats
        weights = {key: weight for key, weight in weights.items() if weight}
        if weights and weights.keys() <= thermal.targets.keys():
            rows.append((term, weights))
    return rows


def scheduled_heat(thermal, schedule, kernels, static, *, clock_for, energy_scale, bank_energy, continuous_w=None):
    """Move charged operation joules to the locations used by its mapped visits."""
    from noblewoods.thermal_leakage import POWER_ACCOUNTING_TOL

    seconds, durations, _, _, begins = schedule
    visits = []
    total = defaultdict(float)
    for index, (kernel, begin, duration) in enumerate(zip(kernels, begins, durations)):
        scale = clock_for(index)
        dynamic = {key: joules * energy_scale(key, scale) for key, joules in kernel.energy.items()}
        placed = defaultdict(float)

        def assign(term, destination, value):
            dynamic[term] -= value
            placed[destination] += value

        def distribute(term, weights):
            denominator = math.fsum(weights.values())
            if denominator and term in dynamic:
                # Save the charged term before moving it to the physical destinations.
                energy = dynamic[term]
                for key, weight in weights.items():
                    assign(term, key, energy * (weight / denominator))

        for (link, host, port), joules in kernel.placed_energy_by_endpoint.items():
            assign(f"link:{link}", thermal.endpoint(host, port), joules)
        for (term, destination), joules in kernel.thermal_dram_j.items():
            assign(term, destination, joules * energy_scale(term, scale))
        for term, weights in activity_weights(thermal, kernel, bank_energy):
            distribute(term, weights)
        for term, joules in dynamic.items():
            if joules > 0:
                placed[term] += joules
            elif joules < -1e-12 * kernel.energy.get(term, 0):
                raise hs.StackError(f"thermal.power.{term}: placed heat exceeds the operation ledger")
        ledger = math.fsum(joules * energy_scale(term, scale) for term, joules in kernel.energy.items())
        if not math.isclose(math.fsum(placed.values()), ledger, rel_tol=POWER_ACCOUNTING_TOL):
            raise hs.StackError(f"thermal.power: {kernel.name} placement disagrees with the operation ledger")
        visits.append((begin, duration, dict(placed)))
        for key, joules in placed.items():
            total[key] += joules
    if continuous_w:
        # Explicit unit-clock costs are paid throughout the active interval, including gaps between visits.
        continuous = {key: watts * seconds for key, watts in continuous_w.items() if watts}
        visits.append((0.0, seconds, continuous))
        for key, joules in continuous.items():
            total[key] += joules
    power = {**static, **{key: joules / seconds for key, joules in total.items()}}
    return power, (seconds, visits, static)

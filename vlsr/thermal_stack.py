"""Translate the compiled package and placement into steady-state HotSpot layers."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import math

from vlsr.backends import hotspot as hs
from vlsr.floorplan import EPS, Rect, PlacedDie
from vlsr.presets import HW_DIR
from vlsr.spec import load_yaml


_model_inputs = load_yaml(HW_DIR.parent / "fabric" / "thermal.yaml")
DEFAULTS = {k: (row["value"], row["source"]) for k, row in _model_inputs["defaults"].items()}
MATERIALS = _model_inputs["materials"]
COPPER_TEMPERATURE = _model_inputs["copper_temperature"]


@dataclass
class Die:
    label: str
    z: int
    box: Rect
    # Positive heat goes to disjoint, named blocks on the active face.
    blocks: list[tuple[Rect, tuple[str, ...]]]
    rank: int
    stack_dice: int = 1
    base: bool = False
    lateral: bool = False


def _box(row):
    return Rect(*(row[k] for k in ("x_mm", "y_mm", "width_mm", "height_mm")))


def _intersection(a, b):
    x, y = max(a.x, b.x), max(a.y, b.y)
    w, h = min(a.right, b.right) - x, min(a.top, b.top) - y
    return Rect(x, y, w, h) if w > 1e-6 and h > 1e-6 else None


def _uncovered(box, cover):
    intersections = [clip for r in cover if (clip := _intersection(box, r)) is not None]
    # Subtract one rectangle at a time. This also accepts overlapping projections.
    pieces = [box]
    for occupied in intersections:
        kept = []
        for item in pieces:
            hit = _intersection(item, occupied)
            if hit is None:
                kept.append(item)
                continue
            candidates = (Rect(item.x, item.y, hit.x - item.x, item.height),
                          Rect(hit.right, item.y, item.right - hit.right, item.height),
                          Rect(hit.x, item.y, hit.width, hit.y - item.y),
                          Rect(hit.x, hit.top, hit.width, item.top - hit.top))
            kept.extend(p for p in candidates if min(p.width, p.height) > 1e-6)
        pieces = kept
    return pieces


def _host_blocks(hw, host, box, *, placed=None, declared=None):
    fabric = hw.meta.get("fabric", {})
    tiers = fabric.get("memory", {})
    units = [(u.name, u.area_mm2 or 0) for u in hw.compute if host["role"] == "logic"]
    levels = [(m.name, m.area_mm2 or 0) for m in hw.memory
              if (m.name in tiers and tiers[m.name]["host"] == host["name"] and tiers[m.name]["attachment"] == "on_die")
              or (m.name not in tiers and m.location == "on_die")]
    common = f"host:{host['name']}"
    blocks = []
    if declared:
        for key, raw in declared["blocks"].items():
            kind, _, suffix = key.partition("/")
            label = suffix.split("/", 1)[0]
            by_kind = {
                "array": tuple(f"compute:{name}" for name, _ in units),
                "sram": (f"memory:{label}",), "phy": (f"port:{label}", f"port:{suffix}") if suffix != label else (f"port:{label}",),
                "bond": ("bond",), "collective": (f"network:{label}",),
                "serving": (f"adapter:{suffix}",),
            }
            blocks.append((placed.project(_box(raw)), (*by_kind[kind], common, f"endpoint:{host['name']}:{key}")))
    else:
        x = box.x
        for quantities, kind in ((units, "compute"), (levels, "memory")):
            for name, area in quantities:
                if area <= 0:
                    continue
                width = area / box.height
                blocks.append((Rect(x, box.y, width, box.height), (f"{kind}:{name}", common)))
                x += width
        if x > box.right + hs._GEOM_TOL_M * 1000:
            raise hs.StackError(f"package die {host['name']}: on-die compute and SRAM do not fit its area")
    extra = tuple(f"{kind}:{name}" for pairs, kind in ((units, "compute"), (levels, "memory"))
                  for name, _ in pairs if not any(f"{kind}:{name}" in keys for _, keys in blocks))
    remainder = _uncovered(box, [r for r, _ in blocks])
    if not remainder and extra:
        blocks = [(r, (*keys, *extra)) for r, keys in blocks]
    return blocks + [(r, (common, *extra)) for r in remainder]


def _ring_slots(fabric, logic, gap, placed):
    if fabric.get("ranks_per_package") != 4:
        return ()
    ring = next((level for level in fabric.get("network_levels", {}).values()
                 if level["scope"] == "package" and level["topology"] == "ring"
                 and level["children"] == 4 and level["host"] == logic["name"]), None)
    if ring is None:
        return ()
    length = ring["length_mm"]
    if length < gap:
        raise hs.StackError("the ring route is shorter than the package die clearance")
    side = math.sqrt(logic["area_mm2"])
    outline = placed.get("dies", {}).get(logic["name"])
    width, height = (outline["width_mm"], outline["height_mm"]) if outline else (side, side)
    return ((0, 0), (width + length, 0), (width + length, height + length), (0, height + length))


def _lateral_device(host, outline, gap, length, instance, count, *, ring_y=None):
    width, height = outline
    if ring_y is not None:
        side, index, columns = ring_y > 0, instance, count
    else:
        side, index = divmod(instance, (count + 1) // 2)
        columns = (count + 1) // 2 if side == 0 else count // 2
    span = columns * width + (columns - 1) * gap
    if span > host.width or length < gap:
        raise hs.StackError("the lateral device footprints do not fit the host shoreline and route")
    x = host.x + (host.width - span) / 2 + index * (width + gap)
    y = host.top + length if side else host.y - length - height
    return Rect(x, y, width, height)


def _bonded_device(host, outline, occupied, gap):
    width, height = outline
    # Explore the host origin and the cleared edges of already placed devices.
    xs = sorted({host.x, *(box.right + gap for box in occupied)})
    ys = sorted({host.y, *(box.top + gap for box in occupied)})
    for y in ys:
        for x in xs:
            box = Rect(x, y, width, height)
            if host.contains(box) and all(box.clearance(other) >= gap - 1e-6 and not _intersection(box, other)
                                          for other in occupied):
                return box
    raise hs.StackError("the bonded device footprints do not fit on their host plane")


def _assign_bond_window(die, rect, tier, label):
    blocks = []
    for block, keys in die.blocks:
        if window := _intersection(block, rect):
            blocks.append((window, (*keys, f"port:{tier}", f"port:{label}")))
            blocks.extend((part, keys) for part in _uncovered(block, [window]))
        else:
            blocks.append((block, keys))
    die.blocks = blocks


def _package_dies(hw, values):
    fabric = hw.meta.get("fabric", {})
    placed = fabric.get("floorplan") or {}
    package = placed.get("package") or {}
    tiers = fabric.get("memory", {})
    hosts = fabric.get("dies") or [{"name": "compute", "role": "logic", "area_mm2": hw.package.area_mm2}]
    logic = next(row for row in hosts if row["role"] == "logic")
    if type(logic["area_mm2"]) not in (int, float) or not 0 < logic["area_mm2"] < math.inf:
        raise hs.StackError("package.area_mm2: state the compute die area for generated HotSpot geometry")
    interposer = bool(fabric.get("interposer_outline_mm2") or any(m.location == "package_25d" for m in hw.memory))
    gap = fabric.get("layout_clearance_mm", values["layout_clearance_mm"])
    ranks = fabric.get("ranks_per_package") or 1
    placements = package["chips" if "chips" in package else "ranks"] if package else None
    ring_slots = _ring_slots(fabric, logic, gap, placed) if placements is None else ()
    dies, x_rank = [], 0.0
    for rank in range(ranks):
        declared = placements[rank] if placements is not None else {}
        prefix = f"rank/{rank}/" if ranks > 1 else ""
        host_places, host_dies = {}, {}
        x, y = ring_slots[rank] if ring_slots else (x_rank, 0.0)
        x_next = x
        for host in hosts:
            name = host["name"]
            side = math.sqrt(host["area_mm2"])
            z = int(host["role"] == "io")
            row = declared.get("dies", {}).get(name)
            if row:
                place = PlacedDie(_box(row), row["orientation"], tuple(row["origin_mm"]), row["layer"])
            else:
                outline = placed.get("dies", {}).get(name)
                w, h = (outline["width_mm"], outline["height_mm"]) if outline else (side, side)
                place = PlacedDie(Rect(x, y, w, h), "N", (x, y), z)
            host_places[name] = place
            blocks = _host_blocks(hw, host, place.rect, placed=place, declared=placed.get("dies", {}).get(name))
            host_dies[name] = Die(prefix + name, place.z, place.rect, blocks, rank)
            dies.append(host_dies[name])
            x_next = max(x_next, place.rect.right + gap)
        for m in hw.memory:
            info = tiers.get(m.name, {})
            host_name = info.get("host", logic["name"])
            host = host_places[host_name]
            if m.location not in ("package_25d", "stacked_3d") or info.get("attachment") == "on_die":
                continue
            count = info.get("instances", (m.dram_timing or {}).get("instances", 1))
            outline = info.get("device_outline_mm")
            for i in range(count):
                label = f"{m.name}/{i}"
                if row := declared.get("devices", {}).get(label):
                    rect, z = _box(row), 0 if m.location == "package_25d" else row["layer"]
                elif m.location == "package_25d" and outline:
                    rect = _lateral_device(host.rect, outline, gap, info["route_mm"], i, count,
                                           ring_y=y if ring_slots else None)
                    z = 0
                elif m.location == "package_25d":
                    if ring_slots:
                        raise hs.StackError(f"memory.{m.name}.device_outline_mm: declare the footprint beside the ring")
                    if not m.area_mm2:
                        raise hs.StackError(f"memory.{m.name}.area_mm2: state the outline of the thermally coupled tier")
                    side = math.sqrt(m.area_mm2 / count)
                    rect, z = Rect(x_next, 0, side, side), 0
                    x_next = rect.right + gap
                else:
                    if outline is None and count == 1:
                        area = m.area_mm2 or host.rect.area
                        outline = (host.rect.width, area / host.rect.width)
                    if outline is None:
                        raise hs.StackError(f"memory.{m.name}.device_outline_mm: declare the footprints sharing a bond plane")
                    z = host.z + 1
                    occupied = [d.box for d in dies if d.z == z and d.rank == rank]
                    rect = _bonded_device(host.rect, outline, occupied, gap)
                    _assign_bond_window(host_dies[host_name], rect, m.name, label)
                hbm = (m.technology or "").lower().startswith("hbm")
                population = info.get("device_organization", {})
                slices = (info.get("stack_dice") or (population.get("components_per_instance") if hbm else None)
                          or m.tiers)
                if hbm and slices is None:
                    raise hs.StackError(
                        f"memory.{m.name}: declare the HBM stack die count with stack_dice "
                        "or supply a device organization with a die count"
                    )
                if slices is None:
                    slices = 1
                dies.append(Die(prefix + label, z, rect, [(rect, (f"memory:{m.name}", f"memory:{label}"))],
                                rank, slices, hbm, lateral=m.location == "package_25d"))
        x_rank = x_next
    if package:
        return dies, package["width_mm"], package["height_mm"], interposer, ranks
    for die, peer in combinations(dies, 2):
        same_plane = die.z == peer.z
        if same_plane and min(die.box.overlap(peer.box)) > EPS:
            raise hs.StackError(f"generated package dies {die.label} and {peer.label} overlap on their plane")
        needs_clearance = (die.lateral or peer.lateral) if same_plane else die.rank != peer.rank
        if needs_clearance and die.box.clearance(peer.box) < gap - EPS:
            raise hs.StackError(f"generated package dies {die.label} and {peer.label} need {gap:g} mm clearance")
    dx, dy = -min(d.box.x for d in dies), -min(d.box.y for d in dies)
    for die in dies:
        die.box = replace(die.box, x=die.box.x + dx, y=die.box.y + dy)
        die.blocks = [(replace(box, x=box.x + dx, y=box.y + dy), keys) for box, keys in die.blocks]
    return dies, max(d.box.right for d in dies), max(d.box.top for d in dies), interposer, ranks


def _regions(boxes, material):
    return [{"rect_mm": hs._rect6(r.x, r.y, r.width, r.height), "material": material} for r in boxes]


def _layer(name, thickness, material, regions=(), junction=False):
    return {"layer": {"name": name, "thickness_um": thickness, "material": material, "regions": list(regions),
                      "junction": junction, "source": "Declared package geometry and thermal design assumptions."}}


def explicit_package_plates(stack):
    """Resolve physical lid and sink as grid layers on a centered sink footprint."""
    cooling = stack.cooling
    side = cooling.sink_side_m
    dx, dy = (side - stack.width_m) / 2, (side - stack.height_m) / 2
    footprint = Rect(dx, dy, stack.width_m, stack.height_m)

    def millimeter_box(rect):
        return Rect(rect.x * 1000, rect.y * 1000, rect.width * 1000, rect.height * 1000)

    layers = []
    for layer in stack.layers:
        if dx == dy == 0:
            layers.append(layer)
            continue
        regions = tuple(replace(row, x_m=row.x_m + dx, y_m=row.y_m + dy) for row in layer.regions)
        if layer.material != "fill":
            covered = [Rect(row.x_m, row.y_m, row.w_m, row.h_m) for row in regions]
            # The geometry helpers use mm for their overlap tolerance.
            pieces = _uncovered(millimeter_box(footprint), [millimeter_box(rect) for rect in covered])
            regions += tuple(hs.Region(f"package_background_{i}", rect.x / 1000, rect.y / 1000,
                                       rect.width / 1000, rect.height / 1000, layer.material)
                             for i, rect in enumerate(pieces))
        layers.append(replace(layer, material="fill", regions=regions))
    lid_side = cooling.spreader_side_m
    inset = (side - lid_side) / 2
    lid = hs.Region("physical_lid", inset, inset, lid_side, lid_side, cooling.spreader_material)
    lid_layer = (hs.Layer("package_lid", cooling.spreader_thickness_m, cooling.spreader_material)
                 if inset == 0 else hs.Layer("package_lid", cooling.spreader_thickness_m, "fill", (lid,)))
    layers.extend((lid_layer,
                   hs.Layer("package_sink", cooling.sink_thickness_m, cooling.sink_material)))
    # Only the numerical convection adapter uses HotSpot's built-in plates.
    # Their combined through-thickness resistance is below that of the copper mesh.
    shim = hs._PACKAGE_MIN_MARGIN_M
    robin = replace(cooling, spreader_side_m=side + 2 * shim, sink_side_m=side + 4 * shim,
                    spreader_thickness_m=shim, sink_thickness_m=shim)
    # Keep the original cell count as a lower bound. Preserve square cells
    # without multiplying the solver size by the package aspect ratio.
    cells = 2 ** math.ceil(math.log2(stack.grid_cols * stack.grid_rows) / 2)
    return replace(stack, width_m=side, height_m=side, grid_rows=cells, grid_cols=cells,
                   layers=tuple(layers), cooling=robin).validate(), (dx, dy)


def stack_from_design(hw, values):
    dies, width, height, interposer, ranks = _package_dies(hw, values)
    segments = []
    junctions = {}
    bounds = {}
    datum = values["interposer_um"] + values["bond_um"] if interposer else 0.0
    at_datum = []
    for z in sorted({d.z for d in dies}):
        plane = [d for d in dies if d.z == z]
        for die in plane:
            supports = [(bounds[other.label], overlap) for other in dies if other.z < z
                        and (overlap := _intersection(die.box, other.box)) is not None]
            bottom = max((height for height, _ in supports), default=datum)
            if supports:
                contacts = [overlap for height, overlap in supports if height == bottom]
                bond_boxes = [part for i, box in enumerate(contacts) for part in _uncovered(box, contacts[:i])]
                # The sourced dielectric gap budget covers the contacting footprint.
                # Parallel metal conduction needs the actual bonded pad geometry.
                segments.append((bottom, bottom + values["bond_um"],
                                 _regions(bond_boxes, "bonded" if "bonded_area_k_mm2_per_w" in values else "oxide")))
                bottom += values["bond_um"]
            else:
                at_datum.append(die.box)
            thinned = die.stack_dice > 1 or any(d.z != z and _intersection(die.box, d.box) for d in dies)
            thickness = values["thinned_die_um" if thinned else "die_um"]
            beol, device = values["beol_um"], values["device_um"]
            for index in range(die.stack_dice + int(die.base)):
                if index:
                    segments.append((bottom, bottom + values["bond_um"], _regions([die.box], "oxide")))
                    bottom += values["bond_um"]
                base = die.base and index == 0
                source_id = (f"{die.label}/base" if base else f"{die.label}/die/{index - int(die.base)}"
                             if die.stack_dice > 1 else die.label)
                blocks = []
                for rect, keys in die.blocks:
                    if base:
                        keys = tuple(f"base:{key}" for key in keys)
                    name = f"block{len(junctions)}"
                    junctions[name] = {"die": source_id, "rank": die.rank, "inputs": keys, "area_mm2": rect.area}
                    blocks.append({**_regions([rect], "silicon")[0], "name": name, "power": name})
                faces_up = not die.base and any(d.z > die.z and _intersection(d.box, die.box) for d in dies)
                if faces_up:
                    bulk_top = bottom + thickness - device - beol
                    films = ((bottom, bulk_top, _regions([die.box], "silicon")),
                             (bulk_top, bulk_top + device, blocks),
                             (bulk_top + device, bottom + thickness, _regions([die.box], "oxide")))
                else:
                    films = ((bottom, bottom + beol, _regions([die.box], "oxide")),
                             (bottom + beol, bottom + beol + device, blocks),
                             (bottom + beol + device, bottom + thickness, _regions([die.box], "silicon")))
                segments.extend(films)
                bottom += thickness
            bounds[die.label] = bottom
    z_um = max(bounds.values())
    for die in dies:
        top = bounds[die.label]
        exposed = _uncovered(die.box, [other.box for other in dies if bounds[other.label] > top])
        if exposed and top < z_um:
            segments.append((top, z_um, _regions(exposed, "copper")))
    for _, _, regions in segments:
        for row in regions:
            if "name" not in row:
                row["name"] = f"passive{len(junctions)}"
                junctions[row["name"]] = None
    cuts = sorted({z for lo, hi, _ in segments for z in (lo, hi)})
    layers = []
    if interposer:
        layers.extend((_layer("interposer", values["interposer_um"], "silicon"),
                       _layer("interposer_attach", values["bond_um"], "fill",
                              [{**r, "name": f"interposer{i}"} for i, r in enumerate(_regions(at_datum, "oxide"))])))
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        regions = [{**r, "name": f"{r['name']}_{i}"} for start, end, entries in segments
                   if start <= lo and hi <= end for r in entries]
        layers.append(_layer(f"slice{i}", hi - lo, "fill", regions, any("power" in r for r in regions)))
    layers.append(_layer("tim", values["tim_um"], "tim"))
    lid_side = max(width, height) * values["package_overhang"]
    sink_side = lid_side * values["package_overhang"]
    rows, cols = hs._grid_for(width, height, values["grid_short_side"])
    # Restrict cell aspect ratio while keeping cost proportional to the package area.
    cooling = {"name": "heat removal budget", "spreader": {"side_mm": lid_side, "thickness_mm": values["spreader_um"] / 1000, "material": "copper"},
               "sink": {"side_mm": sink_side, "thickness_mm": values["sink_um"] / 1000, "material": "copper"},
               "r_convec_k_per_w": values["sink_area_k_mm2_per_w"] / sink_side**2, "ambient_c": values["ambient_c"],
               "source": "Design heat-removal budget scaled by heat-sink base area, with copper base conduction modelled explicitly."}
    if hw.package.cooler:
        cooling = hs.with_cooler(hw.package.cooler)["cooling"]
        if hw.thermal.ambient_c is not None:
            cooling = {**cooling, "ambient_c": hw.thermal.ambient_c}
    bonded = {}
    if "bonded_area_k_mm2_per_w" in values:       # accuracy.bond_heat: the same layer with its measured resistance
        bonded = {"bonded": {**MATERIALS["oxide"], "k_w_per_mk": values["bond_um"] / values["bonded_area_k_mm2_per_w"],
                             "source": "Measured resistance of the bond over the layer's thickness (vlsr/bond_heat.py)."}}
    materials = {**bonded, **{key: {**row, "k_w_per_mk": values.get(f"material.{key}", row["k_w_per_mk"])}
                    for key, row in MATERIALS.items()}, "tim": {"k_w_per_mk": values["tim_um"] / values["tim_area_k_mm2_per_w"],
                                    "source": "Equivalent conductivity from the design areal resistance and thickness."}}
    stack = hs.stack_from_dict({"name": "declared package", "footprint_mm": [width, height], "grid": {"rows": rows, "cols": cols},
                                "source": "Package geometry and steady-state thermal design budgets.", "materials": materials,
                                "cooling": cooling, "stack": layers})
    return stack, {name: info for name, info in junctions.items() if info}, ranks

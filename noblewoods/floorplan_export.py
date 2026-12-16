"""Generate or draw a validated rectangular placement."""

from copy import deepcopy
from math import sqrt
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree

import yaml

from noblewoods.floorplan import EPS, FIELD, Rect, mapping, number, reticle_dimensions

_SVG_WIDTH_PX = 960
_SVG_PLOT_HEIGHT_PX = 540
_SVG_LINE_PX = 18


def _block(x, y, width, height, **details):
    return dict(x_mm=x, y_mm=y, width_mm=width, height_mm=height, **details)


def _depth(inputs, host, key):
    field = f"phy-depths.{host}.{key}"
    die = mapping(inputs.get(host, {}), f"phy-depths.{host}")
    row = mapping(die.get(key, {}), field, ("depth_mm", "source"))
    depth = number(row["depth_mm"], f"{field}.depth_mm", positive=True)
    if not isinstance(row["source"], str) or not row["source"].strip():
        raise ValueError(f"{field}.source: state the PHY depth assumption or drawing reference")
    return depth, row["source"]


def _inventory(raw, fabric, depths):
    from noblewoods.fabric import _port_rate, _sku, attachment_shoreline_mm, catalog

    field_width, _ = reticle_dimensions(catalog()["layout"])
    outlines, blocks, lateral = {}, {}, {}
    count = fabric["logic"]["array_count"]
    for die in fabric["dies"]:
        host = die["name"]
        height = min(sqrt(die["area_mm2"]), field_width)
        outlines[host] = die["area_mm2"] / height, height
        specs = {}
        if die["role"] == "logic":
            area = fabric["logic"]["logic_area_estimate_mm2"] / count
            specs.update({f"array/{i}": (area, "Characterized matrix and vector bank area.") for i in range(count)})
        ports = []
        for name, tier in fabric["memory"].items():
            if tier["host"] != host:
                continue
            if tier.get("cache"):
                specs[f"sram/{name}/0/0"] = (tier["area_mm2"], "Characterized tag, data and control area of the cache.")
                continue
            if tier["bank_regions"]:
                for index in range(tier["instances"]):
                    for region in range(tier["bank_regions"]):
                        specs[f"sram/{name}/{index}/{region}"] = (
                            tier["area_mm2"] / tier["bank_regions"] / tier["instances"], "Characterized OpenRAM macro area.")
                continue
            medium = _sku(tier["attachment"], "attachments")
            for index in range(tier["instances"]):
                key = f"phy/{name}/{index}"
                if medium["geometry"] == "edge":
                    depth, source = _depth(depths, host, key)
                    ports.append((key, tier["edge_mm_per_host"] / tier["instances"], depth, source))
                    if medium["kind"] == "interposer_25d":
                        lateral[f"{name}/{index}"] = (key, tier["area_mm2"] / tier["instances"])
                else:
                    specs[key] = (tier["bond_area_mm2_per_host"] / tier["instances"], "Allocated bond window area.")
        networks = []
        for name, row in raw["system"].items():
            if name not in {"within", "between"} or not row or row["host"] != host:
                continue
            medium = _sku(row["attachment"], "attachments")
            shore = attachment_shoreline_mm(medium, _port_rate(row["lanes"], row["lane_gbps"]), row["lanes"])
            for index in range(row["links_per_chip"]):
                key = f"collective/{name}/{index}"
                depth, source = _depth(depths, host, key)
                networks.append((key, shore, depth, source))
        blocks[host] = (specs, ports, networks)
    return outlines, blocks, lateral


def _pack(outline, content, *, rows_first=False, columns=False):
    die_width, die_height = outline
    specs, ports, networks = content
    blocks = {}
    origin = sum(width for _, width, _, _ in ports) / 2
    start = die_height / 2 - origin
    for key, width, depth, source in ports:
        blocks[key] = _block(0, start, depth, width, side="west", source=source)
        start += width
    left = max((depth for _, _, depth, _ in ports), default=float())
    right = die_width - max((depth for _, _, depth, _ in networks), default=float())
    if columns:
        # Standard-cell array regions take any outline: each spans the die height so the
        # remaining strip keeps room for the fixed square SRAM macros.
        for key in sorted(name for name in specs if name.startswith("array/")):
            area, source = specs.pop(key)
            width = area / die_height
            if left + width > right + EPS:
                raise ValueError(f"{FIELD}.blocks.{key}: generator found no vacant {width:g} mm full-height column")
            blocks[key] = _block(left, 0.0, width, die_height, source=source)
            left += width
    x, y, height = left, 0.0, 0.0
    order = sorted(specs, key=lambda name: (-specs[name][0], name) if not rows_first else (name,))
    for key in order:
        area, source = specs[key]
        dimension = sqrt(area)
        if x + dimension > right + EPS:
            x, y, height = left, y + height, 0.0
        if x + dimension > right + EPS or y + dimension > die_height + EPS:
            raise ValueError(f"{FIELD}.blocks.{key}: generator found no vacant {dimension:g} mm square")
        if key.startswith("phy/"):
            raise ValueError(f"{FIELD}.blocks.{key}: generator needs projected stack coordinates; supply explicit geometry")
        blocks[key] = _block(x, y, dimension, dimension, source=source)
        x, height = x + dimension, max(height, dimension)
    if networks:
        arrays = [Rect(*(row[f"{key}_mm"] for key in ("x", "y", "width", "height"))).center
                  for key, row in blocks.items() if key.startswith("array/")]
        center_y = sum(y for _, y in arrays) / len(arrays)
        if len(networks) > 2 or len({depth for _, _, depth, _ in networks}) > 1:
            raise ValueError(f"{FIELD}: generator needs at most two equal-depth collective ports per die")
        height = max(width for _, width, _, _ in networks)
        if len(networks) == 1:
            start = min(die_height - height, max(0, center_y - height / 2))
        else:
            start = center_y - height
            if start < 0 or start + 2 * height > die_height:
                raise ValueError(f"{FIELD}: generator cannot place collective ports near the bank center")
        for key, _, depth, source in networks:
            blocks[key] = _block(die_width - depth, start, depth, height, side="east", source=source)
            start += height
    return {"width_mm": die_width, "height_mm": die_height, "blocks": blocks}


def _lateral_package(plan, lateral, raw):
    from noblewoods.fabric import _sku, catalog

    policy = catalog()["layout"]
    gap = policy["interposer_device_clearance_mm"]
    host = next(iter(plan["dies"]))
    die = plan["dies"][host]
    width, height = die["width_mm"], die["height_mm"]
    if raw["system"]["chips_per_package"] != 1:
        raise ValueError(f"{FIELD}.package: generator needs explicit peer chip and bond transforms for this assembly")
    start = max(sqrt(area) for _, area in lateral.values())
    devices = {}
    top = 0.0
    for key, (port, area) in sorted(lateral.items()):
        side = sqrt(area)
        phy = die["blocks"][port]
        pin_y = phy["y_mm"] + phy["height_mm"] / 2
        y = max(top, pin_y - side / 2)
        if pin_y < y - EPS:
            raise ValueError(f"{FIELD}.package.devices.{key}: generator found no stack rail at its PHY pin")
        devices[key] = _block(start - side, y, side, side, side="east", pins={"external": [side, pin_y - y]},
                              source="Square envelope of the catalog memory footprint.")
        top = y + side + gap
    medium = _sku(next(tier["attachment"] for tier in raw["tiers"] if tier["name"]
                      == next(iter(lateral)).rsplit("/", 1)[0]), "attachments")
    extension = medium["reference_route_mm"]
    plan["package"] = {"width_mm": width + start + extension, "height_mm": max(height, top - gap),
                       "chips": [{"dies": {host: {"x_mm": start + extension, "y_mm": float()}}, "devices": devices}]}


def derived_floorplan_reference(raw):
    from noblewoods.fabric import compile_fabric

    try:
        return compile_fabric({key: value for key, value in raw.items() if key != "floorplan"}).meta["fabric"]
    except ValueError as exc:
        return {"unavailable": str(exc), "controller_routes": {}, "memory": {}}


def generate_floorplan(raw, depths):
    """Declared attachments stay visible to the inventory while the generator places their ports."""
    from noblewoods.chip_names import normalize_hardware
    from noblewoods.design_attachments import declared

    raw = normalize_hardware(raw)
    derived = derived_floorplan_reference(raw)
    with declared(derived.get("attachments")):
        return _generate_floorplan(raw, depths, derived)


def _generate_floorplan(raw, depths, derived):
    from noblewoods.fabric import compile_fabric

    if "floorplan" in raw:
        plan = deepcopy(raw["floorplan"])
        return plan, compile_fabric(raw).meta["fabric"], derived
    if "unavailable" in derived:
        raise ValueError(f"{FIELD}: generator needs an accepted scalar inventory; {derived['unavailable']}")
    if raw.get("carrier_link") or derived["wafer_stitch"]:
        raise ValueError(f"{FIELD}: generator needs explicit carrier or reticle geometry for this assembly")
    outlines, blocks, lateral = _inventory(raw, derived, depths)
    error = None
    for rows_first, columns in ((False, False), (True, False), (False, True)):
        try:
            plan = {"dies": {host: _pack(side, deepcopy(blocks[host]), rows_first=rows_first, columns=columns)
                             for host, side in outlines.items()}}
            if lateral:
                _lateral_package(plan, lateral, raw)
            compiled = compile_fabric({**raw, "floorplan": plan}).meta["fabric"]
        except ValueError as exc:
            error = exc
        else:
            return plan, compiled, derived
    raise ValueError(f"{FIELD}: generator found no validated placement; {error}")


def write_yaml(path, plan):
    Path(path).write_text(yaml.safe_dump(plan, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_svg(path, fabrics):
    """Draw the exact die-local paths and package geometry at their own scales."""
    root = Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(_SVG_WIDTH_PX))
    SubElement(root, "title").text = "Floorplan placement distances"
    y = _SVG_LINE_PX
    margin = 2 * _SVG_LINE_PX
    for title, fabric in fabrics:
        plan = fabric.get("floorplan")
        if not plan:
            continue
        panels = [(f"{title}{host}", box, box["blocks"].items(), [route for route in plan["routes"]
                   if route["host"] == host and "from_mm" in route and not route.get("package")])
                  for host, box in plan["dies"].items()]
        if plan["package"]:
            package = plan["package"]
            devices = [(f"chip {rank}/{kind}/{name}", entry)
                       for rank, row in enumerate(package["chips"])
                       for kind in ("dies", "devices") for name, entry in row[kind].items()]
            panels.append((f"{title}package", package, devices,
                           [r for r in plan["routes"] if r.get("package")]))
        for label, box, blocks, routes in panels:
            width, height = box["width_mm"], box["height_mm"]
            scale = min((_SVG_WIDTH_PX - 2 * margin) / width, _SVG_PLOT_HEIGHT_PX / height)
            group = SubElement(root, "g", transform=f"translate({margin} {y})")
            SubElement(group, "text", x="0", y="0", fill="#172938", **{"font-size": "15"}).text = label
            def rect(row, fill):
                return SubElement(group, "rect", x=f'{row["x_mm"] * scale:g}',
                                  y=f'{_SVG_LINE_PX + (height - row["y_mm"] - row["height_mm"]) * scale:g}',
                                  width=f'{row["width_mm"] * scale:g}', height=f'{row["height_mm"] * scale:g}',
                                  fill=fill, stroke="#405b70", opacity=".75")
            rect(box, "#f8fafc")
            for name, block in blocks:
                item = rect(block, "#c0d9e7" if block.get("side") else "#e2edf2")
                SubElement(item, "title").text = name
                SubElement(group, "text", x=f'{(block["x_mm"] * scale + 2):g}',
                           y=f'{((_SVG_LINE_PX + margin) / 2 + (height - block["y_mm"] - block["height_mm"]) * scale):g}',
                           fill="#172938", **{"font-size": "8"}).text = name
            for route in routes:
                a, b = route["from_mm"], route["to_mm"]
                x0, x1 = a[0] * scale, b[0] * scale
                y0, y1 = _SVG_LINE_PX + (height - a[1]) * scale, _SVG_LINE_PX + (height - b[1]) * scale
                waypoints = [a, *route.get("via_mm", []), b]
                pixels = [(a[0] * scale, _SVG_LINE_PX + (height - a[1]) * scale)]
                for xx, yy in waypoints[1:]:
                    pixels.extend([(xx * scale, pixels[-1][1]), (xx * scale, _SVG_LINE_PX + (height - yy) * scale)])
                wire = SubElement(group, "polyline", points=" ".join(f"{x:g},{y:g}" for x, y in pixels),
                                  fill="none", stroke="#ad4526", opacity=".65")
                length = f'{route["length_mm"]:.1f} mm'
                SubElement(wire, "title").text = f'{route["from"]} → {route["to"]} · {length}'
                if "pseudochannel_slots" not in route:
                    SubElement(group, "text", x=f"{(x0 + x1) / 2:g}", y=f"{(y0 + y1) / 2:g}",
                               fill="#8e3525", **{"font-size": "8"}).text = length
            y += _SVG_LINE_PX + margin + height * scale
    root.set("height", f"{y:g}")
    ElementTree(root).write(path, encoding="unicode")

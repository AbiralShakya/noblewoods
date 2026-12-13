"""Resolve serving port geometry once the graph's installed links are known."""

from collections import defaultdict
from itertools import combinations


from noblewoods.floorplan import EPS, FIELD, Floorplan, Rect, distance, transform


def _layout(pool):
    return pool.hardware.meta.get("fabric", {}).get("floorplan")


def _rect(row):
    return Rect(*(row[f"{key}_mm"] for key in ("x", "y", "width", "height")))


def _compute(pool):
    return next(die for die in pool.hardware.meta["fabric"]["dies"] if die["role"] == "logic")


def package_groups(pools):
    from noblewoods.fabric import layout_default

    groups = defaultdict(dict)
    for name, pool in pools.items():
        if pool.package:
            groups[pool.package][name] = pool
    for label, members in groups.items():
        layouts = {name: _layout(pool) for name, pool in members.items()}
        if len(members) < 2 or not any(layouts.values()):
            continue
        gap = layout_default("interposer_device_clearance_mm", "mm")
        packages = {name: layout.get("package") if layout else None for name, layout in layouts.items()}
        common = [p for p in packages.values() if p]
        if len(common) != len(packages) or not common[0]["frame"] or any(
                (p["frame"], p["width_mm"], p["height_mm"]) !=
                (common[0]["frame"], common[0]["width_mm"], common[0]["height_mm"]) for p in common):
            raise ValueError(f"shared package {label!r}: floorplans need one common package.frame and identical outlines")
        items = [(name, f"{kind}/{key}", _rect(row))
                 for name, package in packages.items() for chip in package["chips"]
                 for kind in ("dies", "devices") for key, row in chip[kind].items()]
        active = []
        for name, item, rect in sorted(items, key=lambda item: item[2].x):
            active = [(peer, other, box) for peer, other, box in active if box.right + gap >= rect.x]
            for peer, other, box in active:
                if name == peer or box.top + gap < rect.y or rect.top + gap < box.y:
                    continue
                dx, dy = box.overlap(rect)
                if dx > EPS and dy > EPS:
                    raise ValueError(f"shared package {label!r}: {peer}/{other} and {name}/{item} overlap "
                                     f"by {dx * dy:g} mm² in the common frame")
                if box.clearance(rect) < gap - EPS:
                    raise ValueError(f"shared package {label!r}: {peer}/{other} and {name}/{item} need {gap:g} mm clearance")
            active.append((name, item, rect))


def endpoint(pool, pool_name, link, *, derive=False):
    layout = _layout(pool)
    if layout is None:
        return None
    die = _compute(pool)["name"]
    record = layout["dies"][die]
    key = f"serving/{link}"
    field = f"pools.{pool_name}.{FIELD}.dies.{die}.blocks.{key}"
    block = record["blocks"].get(key)
    if block is None:
        raise ValueError(f"{field}: unplaced serving port")
    start = block["pins"]["bus"]
    destinations = [block["attach_to"]] if block.get("attach_to") else [
        f"array/{slot}" for slot in range(layout["bank_count"])]
    paths = []
    for target in destinations:
        end = record["blocks"][target]["pins"].get("network", record["blocks"][target]["pins"]["bus"])
        paths.append({"to": target, "from_mm": start, "to_mm": end, "length_mm": distance(start, end)})
    return {"paths": paths, "length_mm": max(path["length_mm"] for path in paths), "block": key, "host": die,
            "external_mm": block["pins"]["external"], "length_source": "placement",
            **({"block_area_mm2": _rect(block).area} if derive else {})}


def shared_traces(pools, endpoints):
    """Locate matching chip-owned ports in the shared package frame."""
    if len(endpoints) != 2 or any(value is None for value in endpoints.values()):
        return (None,)
    left, right = endpoints
    if not pools[left].package or pools[left].package != pools[right].package:
        return (None,)
    placements = [_layout(pools[name])["package"]["chips"] for name in endpoints]
    if len(placements[0]) != len(placements[1]):
        raise ValueError(f"shared package {pools[left].package!r}: serving link needs equal placed chip counts")
    traces = []
    for chip, chips in enumerate(zip(*placements, strict=True)):
        pins = {}
        layers = set()
        for (pool, entry), placed in zip(endpoints.items(), chips, strict=True):
            die = placed["dies"][entry["host"]]
            layers.add(die["layer"])
            xy = transform(die["orientation"], entry["external_mm"])
            pins[pool] = tuple(a + b for a, b in zip(xy, die["origin_mm"]))
        if len(layers) != 1:
            raise ValueError(f"shared package {pools[left].package!r}: lateral serving link endpoints need a common layer "
                             f"on chip {chip}")
        traces.append(pins)
    return tuple(traces)


def shorelines(pools, adapter_inputs, policy):
    for name, pool in pools.items():
        layout = _layout(pool)
        if layout is None:
            continue
        compute = _compute(pool)
        box = layout["dies"][compute["name"]]
        blocks = box["blocks"]
        ports = adapter_inputs.get(name, {})
        expected = {f"serving/{link}": True for link in ports}
        Floorplan.inventory(expected, {key: box for key, box in blocks.items() if key.startswith("serving/")},
                            f"pools.{name}.{FIELD}.dies.{compute['name']}.blocks")
        sides = {side: list(rows) for side, rows in compute["placement_budget"]["sides"].items()}
        fraction = compute.get("edge_fraction", policy["edge_fraction"])
        for link, row in ports.items():
            key = f"serving/{link}"
            block = blocks[key]
            b = _rect(block)
            side = block["side"]
            start, end = (b.x, b.right) if side in ("north", "south") else (b.y, b.top)
            required = row["shoreline_mm"]
            if end - start + EPS < required:
                raise ValueError(f"pools.{name}.{FIELD}.blocks.{key}: needs {required:g} mm contiguous shoreline, "
                                 f"has {end - start:g} mm")
            sides[side].append({"block": key, "start_mm": start, "end_mm": end})
        for side, rows in sides.items():
            used = sum(row["end_mm"] - row["start_mm"] for row in rows)
            available = box["width_mm" if side in ("north", "south") else "height_mm"] * fraction
            if used > available + EPS:
                raise ValueError(f"pools.{name}.{FIELD}: {side} shoreline needs {used:g} mm, only {available:g} mm available")
            for a, b in combinations(rows, 2):
                if min(a["end_mm"], b["end_mm"]) - max(a["start_mm"], b["start_mm"]) > EPS:
                    raise ValueError(f"pools.{name}.{FIELD}: {a['block']} and {b['block']} overlap on {side} shoreline")

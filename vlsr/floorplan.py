"""Normalized rectangular placement and the physical inventory compiler."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isclose, isfinite, sqrt
from numbers import Real

FIELD = "hardware.floorplan"
EPS = 1e-9  # mm, for coordinate arithmetic and abutting edges
MAX_PLACED_BLOCKS = 20_000  # numerical: a full 850 mm² die of 4 KB SRAM macros holds about 17,000
SIDES = ("north", "east", "south", "west")



def mapping(value, field, required=(), optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{field}: expected a mapping")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional) if required or optional else set()
    if missing or unknown:
        raise ValueError(f"{field}: missing {sorted(missing)}, unknown {sorted(unknown, key=str)}")
    return value


def number(value, field, *, positive=False):
    requirement = f"{field}: give a finite {'positive' if positive else 'nonnegative'} number"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(requirement)
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise ValueError(requirement) from None
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(requirement)
    return value


def _plain(count):
    return f"{count:,}" if count < 10**15 else "over 10^15"


def integer(value, field, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{field}: give a {'positive' if positive else 'nonnegative'} integer")
    return value


def point(value, field):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{field}: give an [x, y] pair in mm")
    return tuple(number(v, field) for v in value)


def distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def reticle_dimensions(policy):
    from vlsr.default_assumptions import use_default

    area = use_default("fabric.layout.reticle_budget_mm2", policy["reticle_budget_mm2"], "mm²",
                       policy["assumptions"]["reticle_budget_mm2"], relative_sensitivity=True)
    field = policy["reticle_field"]
    ratio = use_default("fabric.layout.reticle_field.aspect_ratio", field["aspect_ratio"], "dimensionless",
                        field["source"], relative_sensitivity=True)
    return sqrt(area / ratio), sqrt(area * ratio)


def equal(values, field):
    if any(not isclose(value, values[0], rel_tol=float(), abs_tol=EPS) for value in values[1:]):
        raise ValueError(f"{field}: heterogeneous lengths {values} mm require per-instance or per-edge transport")
    return values[0]


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self):
        return self.x + self.width

    @property
    def top(self):
        return self.y + self.height

    @property
    def area(self):
        return self.width * self.height

    @property
    def center(self):
        return self.x + self.width / 2, self.y + self.height / 2

    def contains(self, other, margin=float()):
        return (other.x >= self.x + margin - EPS and other.y >= self.y + margin - EPS
                and other.right <= self.right - margin + EPS and other.top <= self.top - margin + EPS)

    def overlap(self, other):
        return (min(self.right, other.right) - max(self.x, other.x),
                min(self.top, other.top) - max(self.y, other.y))

    def clearance(self, other):
        return max(0, *(-gap for gap in self.overlap(other)))

    def record(self):
        return dict(x_mm=self.x, y_mm=self.y, width_mm=self.width, height_mm=self.height)


@dataclass(frozen=True)
class Block:
    rect: Rect
    pins: dict
    side: str | None
    source: str
    channel_groups: tuple = ()
    attach_to: str | None = None

    def pin(self, role):
        return self.pins.get(role, self.pins.get("bus", self.rect.center))

    def edge_pin(self):
        box = self.rect
        x, y = box.center
        return self.pins.get("external", {
            "west": (box.x, y), "east": (box.right, y), "south": (x, box.y), "north": (x, box.top),
        }.get(self.side, self.pin("bus")))

    def record(self):
        return {**self.rect.record(), "side": self.side, "pins": {**self.pins, "bus": self.pin("bus"),
                                                                 "external": self.edge_pin()},
                "source": self.source,
                **({"channel_groups": [{"channels": count, "pin_mm": pin} for count, pin in self.channel_groups]}
                   if self.channel_groups else {}),
                **({"attach_to": self.attach_to} if self.attach_to else {})}


def read_block(raw, field):
    keys = ("x_mm", "y_mm", "width_mm", "height_mm")
    mapping(raw, field, keys, ("pins", "side", "source", "array", "channel_groups", "attach_to"))
    rect = Rect(*(number(raw[key], f"{field}.{key}", positive=index >= 2) for index, key in enumerate(keys)))
    pins = {}
    for name, value in mapping(raw.get("pins", {}), f"{field}.pins").items():
        if name not in ("bus", "external", "network"):
            raise ValueError(f"{field}.pins: unknown pin role {name!r}")
        x, y = point(value, f"{field}.pins.{name}")
        if x > rect.width + EPS or y > rect.height + EPS:
            raise ValueError(f"{field}.pins.{name}: outside block")
        pins[name] = (rect.x + x, rect.y + y)
    side = raw.get("side")
    if side is not None and side not in SIDES:
        raise ValueError(f"{field}.side: choose north, east, south or west")
    source = raw.get("source", "")
    if not isinstance(source, str):
        raise ValueError(f"{field}.source: give a source or design assumption")
    groups = raw.get("channel_groups")
    channel_groups = []
    if groups is not None:
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{field}.channel_groups: give a nonempty list of channel counts and pin offsets")
        for i, group in enumerate(groups):
            path = f"{field}.channel_groups[{i}]"
            mapping(group, path, ("channels", "pin_mm"))
            count = integer(group["channels"], f"{path}.channels", positive=True)
            x, y = point(group["pin_mm"], f"{path}.pin_mm")
            if x > rect.width + EPS or y > rect.height + EPS:
                raise ValueError(f"{path}.pin_mm: outside block")
            channel_groups.append((count, (rect.x + x, rect.y + y)))
    attach_to = raw.get("attach_to")
    if attach_to is not None and (not isinstance(attach_to, str) or not attach_to):
        raise ValueError(f"{field}.attach_to: give a bank block ID")
    return Block(rect, pins, side, source, tuple(channel_groups), attach_to)


def expand_blocks(blocks, field, max_blocks):
    result = {}
    for name, raw in mapping(blocks, field).items():
        path = f"{field}.{name}"
        if not isinstance(name, str) or not name:
            raise ValueError(f"{field}: block IDs must be nonempty strings")
        mapping(raw, path, ("x_mm", "y_mm", "width_mm", "height_mm"), ("pins", "side", "source", "array", "channel_groups", "attach_to"))
        if "array" in raw:
            prefix, _, start = name.rpartition("/")
            if not prefix or not start.isascii() or not start.isdecimal():
                raise ValueError(f"{path}.array: use a block ID ending in a nonnegative slot number")
            array = mapping(raw["array"], f"{path}.array", ("columns", "rows", "pitch_mm"))
            columns = integer(array["columns"], f"{path}.array.columns", positive=True)
            rows = integer(array["rows"], f"{path}.array.rows", positive=True)
            px, py = point(array["pitch_mm"], f"{path}.array.pitch_mm")
            if rows * columns > max_blocks:
                raise ValueError(f"{path}.array: expands to more than the {max_blocks} installed blocks")
            base = read_block(raw, path)
            expanded = ((f"{prefix}/{int(start) + row * columns + col}", col * px, row * py)
                        for row in range(rows) for col in range(columns))
        else:
            base = read_block(raw, path)
            expanded = ((name, 0, 0),)
        for key, dx, dy in expanded:
            if key in result:
                raise ValueError(f"{field}.{key}: duplicate block")
            box = base.rect
            result[key] = Block(Rect(box.x + dx, box.y + dy, box.width, box.height),
                                {role: (x + dx, y + dy) for role, (x, y) in base.pins.items()},
                                base.side, base.source,
                                tuple((n, (x + dx, y + dy)) for n, (x, y) in base.channel_groups),
                                base.attach_to)
    return dict(sorted(result.items()))


def no_overlap(items, field, clearance=float()):
    # Sweep in x: only blocks whose x extents come within the clearance can overlap or crowd each other, so a die of
    # thousands of blocks is not a check of every pair. Pairs are reported in declaration order.
    order = {name: i for i, name in enumerate(items)}
    near, active = [], []
    for name in sorted(items, key=lambda n: items[n].x):
        active = [other for other in active if items[other].right + clearance > items[name].x - EPS]
        near.extend(sorted((name, other), key=order.__getitem__) for other in active)
        active.append(name)
    for left, right in sorted(near, key=lambda pair: (order[pair[0]], order[pair[1]])):
        a, b = items[left], items[right]
        dx, dy = a.overlap(b)
        if dx > EPS and dy > EPS:
            raise ValueError(f"{field}: blocks {left} and {right} overlap by {dx * dy:g} mm²")
        if a.clearance(b) < clearance - EPS:
            raise ValueError(f"{field}: {left} and {right} need {clearance:g} mm clearance")


ORIENTATIONS = {
    "N": (1, 0, 0, 1), "W": (0, -1, 1, 0), "S": (-1, 0, 0, -1), "E": (0, 1, -1, 0),
    "FN": (-1, 0, 0, 1), "FW": (0, 1, 1, 0), "FS": (1, 0, 0, -1), "FE": (0, -1, -1, 0),
}


def transform(orientation, xy):
    a, b, c, d = ORIENTATIONS[orientation]
    x, y = xy
    return a * x + b * y, c * x + d * y


@dataclass(frozen=True)
class PlacedDie:
    rect: Rect
    orientation: str
    origin: tuple
    z: int

    def pin(self, local):
        x, y = transform(self.orientation, local)
        return x + self.origin[0], y + self.origin[1]

    def project(self, rect):
        a, b = self.pin((rect.x, rect.y)), self.pin((rect.right, rect.top))
        return Rect(min(a[0], b[0]), min(a[1], b[1]), abs(a[0] - b[0]), abs(a[1] - b[1]))


def outline(raw, field, optional):
    mapping(raw, field, ("width_mm", "height_mm"), optional)
    return Rect(0, 0, number(raw["width_mm"], f"{field}.width_mm", positive=True),
                number(raw["height_mm"], f"{field}.height_mm", positive=True))


def placed_die(raw, width, height, field):
    mapping(raw, field, ("x_mm", "y_mm"), ("orientation", "layer"))
    x, y = (number(raw[f"{axis}_mm"], f"{field}.{axis}_mm") for axis in ("x", "y"))
    orient = raw.get("orientation", "N")
    if not isinstance(orient, str) or orient not in ORIENTATIONS:
        raise ValueError(f"{field}.orientation: choose {', '.join(ORIENTATIONS)}")
    a, b = transform(orient, (width, height))
    return PlacedDie(Rect(x, y, abs(a), abs(b)), orient, (x - min(a, 0), y - min(b, 0)),
                     integer(raw.get("layer", int()), f"{field}.layer"))


class Floorplan:
    def __init__(self, data, dies, compute, carrier, profile, *, serving=False):
        from vlsr.fabric import _catalog_default, _named, _sku, catalog, layout_default
        from vlsr.process_nodes import process_node

        self.data = data
        self.serving = serving
        self.compute = compute["name"]
        self.carrier = carrier["name"] if carrier else None
        self.wire_technologies = {
            name: process_node(die["node"], f"hardware.dies.{name}.node").wiring_technology
            for name, die in dies.items()
        }
        self.banks = profile["array_count"]
        self.placeable(self.banks, "logic.array_count")
        self.tiers = _named(data["tiers"], "memory level")
        self.policy = catalog()["layout"]
        self.records = []
        self.track_limits = []
        self.track_trees = {}
        self.track_reservations = []
        self.cell_area = defaultdict(float)
        self.length_sources = {}
        self.expect = defaultdict(dict)
        for bank in range(self.banks):
            self.expect[self.compute][f"array/{bank}"] = ("interior", profile["logic_area_estimate_mm2"] / self.banks)
        self.devices = {}
        self.connectors = {}
        for name, tier in self.tiers.items():
            if tier.get("kind") == "cache":
                if tier.get("host") != self.compute:
                    raise ValueError(f"tiers.{name}.host: a placed cache must share its consuming logic die")
                self.expect[self.compute][f"sram/{name}/0/0"] = ("interior", 0)
                continue
            for key in ("technology", "attachment", "host"):
                if not isinstance(tier.get(key), str) or not tier[key]:
                    raise ValueError(f"tiers.{name}.{key}: give a named physical {key}")
            sku = _sku(tier["technology"], "memory")
            medium = _sku(tier["attachment"], "attachments")
            host = tier["host"]
            if host not in dies:
                raise ValueError(f"tiers.{name}.host: unknown die {host!r}")
            instances = integer(tier.get("instances", self.policy["default_instances"]),
                                f"tiers.{name}.instances", positive=True)
            self.placeable(instances, f"tiers.{name}.instances")
            if sku["backend"] == "openram":
                if tier["attachment"] != "on_die":
                    raise ValueError(f"tiers.{name}.attachment: a placed SRAM region needs on_die on its host; "
                                     "use a placed carrier for separate SRAM or omit the floorplan")
                regions = integer(tier.get("regions", sku["regions"]), f"tiers.{name}.regions", positive=True)
                self.placeable(instances * regions, f"tiers.{name}.regions")
                for instance in range(instances):
                    for region in range(regions):
                        self.expect[host][f"sram/{name}/{instance}/{region}"] = ("interior", 0)
                continue
            self.connectors[name] = tuple(f"phy/{name}/{i}" for i in range(instances))
            for i, port in enumerate(self.connectors[name]):
                self.expect[host][port] = (medium["geometry"], 0)
                if medium["kind"] == "interposer_25d" or medium["geometry"] == "area":
                    from vlsr.link_endpoint import hbm_geometry, hbm_placement_minimum_mm

                    geometry = hbm_geometry(sku)
                    dimensions = hbm_placement_minimum_mm(geometry) if geometry else None
                    if dimensions:
                        footprint = dimensions[0] * dimensions[1]
                    elif "footprint_mm2" in sku:
                        footprint = _catalog_default(f"memory.{sku['catalog_name']}", sku, "footprint_mm2", "mm²")
                    else:
                        footprint = float()
                    self.devices[f"{name}/{i}"] = (host, port, medium["geometry"], footprint, dimensions)
        if carrier:
            for host in (self.compute, self.carrier):
                self.expect[host]["bond/carrier"] = ("area", data["carrier_link"]["window_mm2"])
        for name in ("within", "between"):
            if network := data["system"].get(name):
                host = network["host"]
                if host not in dies:
                    raise ValueError(f"system.{name}.host: unknown die {host!r}")
                ports = integer(network["links_per_chip"], f"system.{name}.links_per_chip", positive=True)
                self.placeable(ports, f"system.{name}.links_per_chip")
                for i in range(ports):
                    self.expect[host][f"collective/{name}/{i}"] = ("edge", 0)

        raw = mapping(data["floorplan"], FIELD, ("dies",), ("package", "routes", "bus"))
        from vlsr.floorplan_routes import bus_organization

        self.bus = bus_organization(raw.get("bus", {}), self.wire_technologies[self.compute])
        self.bus_layers_declared = "layers" in raw.get("bus", {})
        self.route_overrides = {}
        overrides = raw.get("routes", [])
        if not isinstance(overrides, list):
            raise ValueError(f"{FIELD}.routes: give a list of route allocations")
        for index, override in enumerate(overrides):
            path = f"{FIELD}.routes[{index}]"
            mapping(override, path, ("host", "from", "to"),
                    ("lanes", "rate_gbps", "via_mm", "plane", "separate_directions"))
            key = tuple(override[k] for k in ("host", "from", "to"))
            if any(not isinstance(part, str) or not part for part in key):
                raise ValueError(f"{path}: host, from and to must be nonempty strings")
            if key in self.route_overrides:
                raise ValueError(f"{path}: duplicate allocation for {key}")
            if ("lanes" in override and "rate_gbps" in override) or len(override) == len(key):
                raise ValueError(f"{path}: give lanes or rate_gbps, via_mm, or both an allocation and waypoints")
            lanes = None
            if "lanes" in override:
                lanes = integer(override["lanes"], f"{path}.lanes", positive=True)
                number(lanes, f"{path}.lanes", positive=True)
            rate = number(override["rate_gbps"], f"{path}.rate_gbps", positive=True) if "rate_gbps" in override else None
            waypoints = override.get("via_mm", [])
            if not isinstance(waypoints, list):
                raise ValueError(f"{path}.via_mm: give a list of die-local waypoints")
            plane = override.get("plane")
            if "plane" in override and (not isinstance(plane, str) or not plane):
                raise ValueError(f"{path}.plane: name a routing plane available to this wire")
            separate = override.get("separate_directions", False)
            if type(separate) is not bool:
                raise ValueError(f"{path}.separate_directions: expected true or false")
            self.route_overrides[key] = (path, lanes, rate,
                                         tuple(point(xy, f"{path}.via_mm[{i}]") for i, xy in enumerate(waypoints)),
                                         plane, separate)
        declared = mapping(raw["dies"], f"{FIELD}.dies")
        self.inventory(dies, declared, f"{FIELD}.dies")
        self.outlines, self.blocks = {}, {}
        for name, die in dies.items():
            field = f"{FIELD}.dies.{name}"
            entry = mapping(declared[name], field, ("width_mm", "height_mm", "blocks"))
            box = outline(entry, field, ("blocks",))
            if not isclose(box.area, die["area_mm2"], rel_tol=EPS):
                raise ValueError(f"{field}: width × height is {box.area:g} mm², die declares {die['area_mm2']:g} mm²")
            field_width, field_height = reticle_dimensions(self.policy)
            if min(box.width, box.height) > field_width + EPS or max(box.width, box.height) > field_height + EPS:
                raise ValueError(f"{field}: {box.width:g} × {box.height:g} mm exceeds the "
                                 f"{field_width:g} × {field_height:g} mm reticle field")
            blocks = expand_blocks(entry["blocks"], f"{field}.blocks", len(self.expect[name]) +
                                   sum(str(key).startswith("serving/") for key in mapping(entry["blocks"], field)))
            self.inventory(self.expect[name], {k: v for k, v in blocks.items() if not k.startswith("serving/")},
                           f"{field}.blocks")
            for key, block in blocks.items():
                path = f"{field}.blocks.{key}"
                kind, minimum = self.expect[name].get(key, ("edge", 0))
                if key.startswith("serving/"):
                    if not serving:
                        raise ValueError(f"{path}: unknown serving port outside a serving graph")
                    if name != self.compute:
                        raise ValueError(f"{path}: serving port must be on the compute die")
                if block.channel_groups and not key.startswith("phy/"):
                    raise ValueError(f"{path}.channel_groups: only memory PHY blocks have channel groups")
                if block.attach_to and (not key.startswith(("collective/", "serving/"))
                                        or block.attach_to not in blocks or not block.attach_to.startswith("array/")):
                    raise ValueError(f"{path}.attach_to: name an array block on the port's die")
                if not box.contains(block.rect):
                    raise ValueError(f"{path}: outside die")
                self.minimum(block, minimum, path)
                if kind == "edge":
                    self.shoreline(block, box, path)
                if kind == "area" and not box.contains(block.rect, layout_default("bond_edge_keepout_mm", "mm")):
                    raise ValueError(f"{path}: bond window crosses the peripheral keep-out")
            no_overlap({key: block.rect for key, block in blocks.items()}, f"{field}.blocks")
            self.outlines[name], self.blocks[name] = box, blocks

        self.package, self.frame, self.ranks = None, None, {}
        if "package" in raw:
            self.parse_package(raw["package"])
        elif self.devices or carrier or data["system"]["chips_per_package"] > 1:
            raise ValueError(f"{FIELD}.package: place every chip, die and attached stack in a common package outline")

    @staticmethod
    def placeable(count, field):
        if count > MAX_PLACED_BLOCKS:
            raise ValueError(f"{field}: {_plain(count)} installed blocks; a floorplan places at most "
                             f"{MAX_PLACED_BLOCKS} of a kind")

    @staticmethod
    def inventory(expected, actual, field):
        missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"{field}: unplaced {sorted(missing, key=str)}, unknown {sorted(extra, key=str)}")

    @staticmethod
    def minimum(block, area, field):
        if block.rect.area + EPS < area:
            raise ValueError(f"{field}: block provides {block.rect.area:g} mm², requires {area:g} mm²")

    @staticmethod
    def shoreline(block, die, field):
        if not block.source.strip():
            raise ValueError(f"{field}.source: state the source or design assumption for the PHY block depth")
        box = block.rect
        x, y = block.edge_pin()
        side = block.side
        if side == "west" and abs(box.x - die.x) <= EPS and abs(x - die.x) <= EPS:
            return box.y, box.top
        if side == "east" and abs(box.right - die.right) <= EPS and abs(x - die.right) <= EPS:
            return box.y, box.top
        if side == "south" and abs(box.y - die.y) <= EPS and abs(y - die.y) <= EPS:
            return box.x, box.right
        if side == "north" and abs(box.top - die.top) <= EPS and abs(y - die.top) <= EPS:
            return box.x, box.right
        raise ValueError(f"{field}.side: PHY block and external pin must touch the declared die edge")

    def parse_package(self, raw):
        from vlsr.fabric import interposer_budget, layout_default

        field = f"{FIELD}.package"
        package = outline(raw, field, ("frame", "chips"))
        self.frame = raw.get("frame")
        if self.frame is not None and (not isinstance(self.frame, str) or not self.frame.strip()):
            raise ValueError(f"{field}.frame: give a nonempty common placement frame name")
        if package.area > interposer_budget() + EPS:
            raise ValueError(f"{field}: outline {package.area:g} mm² exceeds the package budget")
        self.package = package
        count = integer(self.data["system"]["chips_per_package"], "system.chips_per_package", positive=True)
        rank_rows = raw.get("chips")
        if not isinstance(rank_rows, list) or len(rank_rows) != count:
            raise ValueError(f"{field}.chips: place exactly {count} chips in slot order")
        occupied = defaultdict(dict)
        lateral = defaultdict(set)
        gap = layout_default("interposer_device_clearance_mm", "mm")
        for index, rank in enumerate(rank_rows):
            path = f"{field}.chips[{index}]"
            mapping(rank, path, ("dies",), ("devices",))
            dies = mapping(rank["dies"], f"{path}.dies")
            devices = mapping(rank.get("devices", {}), f"{path}.devices")
            self.inventory(self.outlines, dies, f"{path}.dies")
            self.inventory(self.devices, devices, f"{path}.devices")
            places = {name: placed_die(dies[name], box.width, box.height, f"{path}.dies.{name}")
                      for name, box in self.outlines.items()}
            stack_blocks = {}
            for name, (host, port, kind, area, dimensions) in self.devices.items():
                bpath = f"{path}.devices.{name}"
                entry = mapping(devices[name], bpath, ("x_mm", "y_mm", "width_mm", "height_mm"),
                                ("pins", "side", "source", "layer"))
                layer = integer(entry.get("layer", int()), f"{bpath}.layer")
                block = read_block({k: v for k, v in entry.items() if k != "layer"}, bpath)
                self.minimum(block, area, bpath)
                if dimensions:
                    short, long = sorted(dimensions)
                    width, length = sorted((block.rect.width, block.rect.height))
                    if width + EPS < short or length + EPS < long:
                        raise ValueError(f"{bpath}: needs a {short:g} × {long:g} mm device landing in either orientation")
                if kind == "area":
                    self.projected_window(places[host].project(self.blocks[host][port].rect), places[host].z,
                                          block.rect, layer, area, bpath)
                else:
                    if layer != places[host].z:
                        raise ValueError(f"{bpath}.layer: lateral device and PHY must share a package layer")
                    self.outward_stack(places[host], self.blocks[host][port], block.rect, gap, bpath)
                    lateral[layer].add((index, "devices", name))
                stack_blocks[name] = block
                occupied[layer][(index, "devices", name)] = block.rect
            for name, place in places.items():
                occupied[place.z][(index, "dies", name)] = place.rect
            if self.carrier:
                a, b = (places[name] for name in (self.carrier, self.compute))
                self.projected_window(a.project(self.blocks[self.carrier]["bond/carrier"].rect), a.z,
                                      b.project(self.blocks[self.compute]["bond/carrier"].rect), b.z,
                                      self.data["carrier_link"]["window_mm2"], f"{path}.dies")
            self.ranks[index] = places, stack_blocks
        for layer, items in occupied.items():
            for name, box in items.items():
                if not package.contains(box):
                    raise ValueError(f"{field}.chips[{name[0]}].{name[1]}.{name[2]}: outside package")
            no_overlap(items, f"{field} layer {layer}")
            for name in lateral[layer]:
                others = {key: box for key, box in items.items() if key != name}
                for other, box in others.items():
                    if items[name].clearance(box) < gap - EPS:
                        raise ValueError(f"{field}: {name} and {other} need {gap:g} mm stack clearance")
        for (za, a), (zb, b) in combinations(occupied.items(), 2):
            for (left_rank, left_kind, left), first in a.items():
                for (right_rank, right_kind, right), second in b.items():
                    if left_rank != right_rank and first.clearance(second) < gap - EPS:
                        raise ValueError(f"{field}: chip/{left_rank}/{left_kind}/{left} layer {za} and "
                                         f"chip/{right_rank}/{right_kind}/{right} "
                                         f"layer {zb} need {gap:g} mm lateral chip clearance")
        self.occupied = occupied
        self.lateral = lateral

    @staticmethod
    def outward_stack(place, phy, stack, gap, field):
        normals = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
        x, y = transform(place.orientation, normals[phy.side])
        edge = place.pin(phy.edge_pin())
        plane = edge[0] * x + edge[1] * y
        facing = min(dx * x + dy * y for dx in (stack.x, stack.right) for dy in (stack.y, stack.top))
        if facing < plane + gap - EPS:
            raise ValueError(f"{field}: stack must face its PHY across {gap:g} mm of die clearance")

    @staticmethod
    def projected_window(a, za, b, zb, required, field):
        dx, dy = a.overlap(b)
        area = max(0, dx) * max(0, dy)
        if abs(za - zb) != 1 or area + EPS < required:
            raise ValueError(f"{field}: bond needs adjacent layers and {required:g} mm² projected overlap, got {area:g} mm²")

    def use_length(self, row, key, path, length, *, geometry=True):
        inherited = self.data.get("_catalog_floorplan_lengths", {})
        source = "declared scalar" if key in row else "catalog scalar"
        if geometry:
            if key in row and inherited.get(path) != row[key]:
                raise ValueError(f"{path}: conflicts with geometry in {FIELD}")
            source = "placement overrides inherited catalog scalar" if key in row else "placement"
        self.length_sources[path] = source
        return source

    def attachment(self, tier, medium):
        from vlsr.fabric import attachment_length

        name, host = tier["name"], tier["host"]
        path = f"tiers.{name}.length_mm"
        if name not in self.connectors:
            return tier
        pairs = []
        for rank, (dies, devices) in self.ranks.items():
            for index, port in enumerate(self.connectors[name]):
                instance = f"{name}/{index}"
                if instance in devices:
                    start = dies[host].pin(self.blocks[host][port].edge_pin())
                    end = devices[instance].edge_pin()
                    pairs.append((rank, port, instance, start, end))
        lengths = [distance(a, b) for _, _, _, a, b in pairs]
        length = equal(lengths, path) if pairs else attachment_length(medium, tier, f"tiers.{name}")[0]
        source = self.use_length(tier, "length_mm", path, length, geometry=bool(pairs))
        if pairs:
            for rank, port, device, start, end in pairs:
                self.records.append({"family": "memory attachment", "host": host, "from": f"rank/{rank}/{port}",
                                     "to": f"rank/{rank}/{device}", "from_mm": start, "to_mm": end, "package": True,
                                     "length_mm": distance(start, end), "length_source": source,
                                     "link": f"{name}_attachment", "tier": name,
                                     "instance": int(device.rsplit("/", 1)[1])})
        else:
            for index, port in enumerate(self.connectors[name]):
                self.records.append({"family": "memory attachment", "host": host, "from": port, "to": f"{name}/{index}",
                                     "length_mm": length, "length_source": source, "link": f"{name}_attachment",
                                     "tier": name, "instance": index})
        return {**tier, "length_mm": length}

    def device_footprint_mm2(self, tier):
        """Largest installed device rectangle in the per-instance tier ledger."""
        return max(box.rect.area for _, devices in self.ranks.values() for name, box in devices.items()
                   if name.rsplit("/", 1)[0] == tier)

    def carrier_length(self):
        row = self.data["carrier_link"]
        path = "carrier_link.length_mm"
        endpoints = [(dies[self.carrier].pin(self.blocks[self.carrier]["bond/carrier"].edge_pin()),
                      dies[self.compute].pin(self.blocks[self.compute]["bond/carrier"].edge_pin()))
                     for dies, _ in self.ranks.values()]
        lengths = [distance(a, b) for a, b in endpoints]
        length = equal(lengths, path)
        source = self.use_length(row, "length_mm", path, length)
        for rank, (a, b) in enumerate(endpoints):
            self.records.append({"family": "carrier bond", "host": self.carrier,
                                 "from": f"rank/{rank}/{self.carrier}/bond/carrier",
                                 "to": f"rank/{rank}/{self.compute}/bond/carrier", "length_mm": length,
                                 "from_mm": a, "to_mm": b, "package": True,
                                 "length_source": source, "link": "carrier_bond"})
        return length

    def check_tier(self, tier, detail):
        host, name = detail["host"], tier["name"]
        if detail["bank_regions"]:
            total = detail["bank_regions"] * detail["instances"]
            for index in range(detail["instances"]):
                for region in range(detail["bank_regions"]):
                    key = f"sram/{name}/{index}/{region}"
                    self.minimum(self.blocks[host][key], detail["area_mm2"] / total,
                                 f"{FIELD}.dies.{host}.blocks.{key}")

    def check_ports(self, host, edges, windows, edge_fraction, bond_fraction):
        box, blocks = self.outlines[host], self.blocks[host]
        sides = {side: [] for side in SIDES}
        field = f"{FIELD}.dies.{host}.blocks"
        for key, port in edges.items():
            block = blocks[key]
            start, end = self.shoreline(block, box, f"{field}.{key}")
            if end - start + EPS < port["mm"]:
                raise ValueError(f"{field}.{key}: needs {port['mm']:g} mm contiguous shoreline, has {end - start:g} mm")
            if minimum := port.get("minimum_landing_mm2"):
                self.minimum(block, minimum, f"{field}.{key}")
            sides[block.side].append({**port, "block": key, "start_mm": start, "end_mm": end})
        for side, intervals in sides.items():
            available = (box.width if side in ("north", "south") else box.height) * edge_fraction
            used = sum(v["end_mm"] - v["start_mm"] for v in intervals)
            if used > available + EPS:
                raise ValueError(f"{field}: {side} shoreline occupies {used:g} mm, only {available:g} mm available")
            for a, b in combinations(intervals, 2):
                if min(a["end_mm"], b["end_mm"]) - max(a["start_mm"], b["start_mm"]) > EPS:
                    raise ValueError(f"{field}: {a['block']} and {b['block']} overlap on the {side} shoreline")
        area = sum(blocks[key].rect.area for key in windows)
        available = box.area * bond_fraction
        for key, window in windows.items():
            self.minimum(blocks[key], window["area_mm2"], f"{field}.{key}")
        if area > available + EPS:
            raise ValueError(f"{field}: bond windows occupy {area:g} mm², only {available:g} mm² available")
        return sides, available

    def record(self):
        return {
            "model": "placement-distance estimate", "bank_count": self.banks,
            "dies": {die: {**box.record(), "blocks": {key: block.record() for key, block in self.blocks[die].items()}}
                     for die, box in self.outlines.items()},
            "package": self.package_record(),
            "routes": self.records, "length_sources": self.length_sources, "track_limits": self.track_limits,
            "track_reservations": self.track_reservations,
            "default_assumptions": self.default_assumptions,
            "bus": self.bus,
        }

    def package_record(self):
        if self.package is None:
            return None
        chips = [{"dies": {name: {**p.rect.record(), "layer": p.z, "orientation": p.orientation,
                                  "origin_mm": p.origin} for name, p in dies.items()},
                  "devices": {name: {**block.record(), "layer": next(
                      layer for layer, boxes in self.occupied.items() if (index, "devices", name) in boxes)}
                              for name, block in devices.items()}}
                 for index, (dies, devices) in self.ranks.items()]
        return {**self.package.record(), "frame": self.frame, "chips": chips, "ranks": chips}

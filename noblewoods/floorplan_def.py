"""Read rectangular LEF/DEF placement into the ordinary floorplan schema."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

from noblewoods.floorplan import ORIENTATIONS, mapping, point, transform


_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|#[^\n]*|[();+]|[^\s();+#"]+|[^\s]')
_METADATA = {"VERSION", "BUSBITCHARS", "DIVIDERCHAR", "MANUFACTURINGGRID", "NAMESCASESENSITIVE"}


class Reader:
    def __init__(self, path):
        self.path = Path(path)
        self.tokens = [(match.group(), line) for line, source in enumerate(self.path.read_text().splitlines(), 1)
                       for match in _TOKEN.finditer(source) if not match.group().startswith("#")]
        self.index = 0

    def peek(self):
        return self.tokens[self.index][0] if self.index < len(self.tokens) else ""

    def error(self, detail, *, line=None):
        if line is None:
            line = self.tokens[min(self.index, len(self.tokens) - 1)][1] if self.tokens else 1
        raise ValueError(f"{self.path}:{line}: {detail}")

    def pop(self, expected=None):
        value = self.peek()
        if not value or (expected is not None and value != expected):
            self.error(f"expected {expected or 'a token'}, found {value or 'end of file'}")
        self.index += 1
        return value

    def statement(self):
        values = []
        while self.peek() != ";":
            values.append(self.pop())
        self.pop(";")
        return values

    def line(self):
        return self.tokens[self.index][1] if self.peek() else (self.tokens[-1][1] if self.tokens else 1)

    def scalar(self, *, discrete=False):
        line = self.line()
        token = self.pop()
        try:
            value = int(token) if discrete else float(token)
            if not isfinite(value):
                raise ValueError
        except (ValueError, OverflowError):
            self.error(f"expected a finite {'integer' if discrete else 'number'}, found {token!r}", line=line)
        return value

    def xy(self, *, discrete=False):
        if discrete:
            self.pop("(")
        result = self.scalar(discrete=discrete), self.scalar(discrete=discrete)
        if discrete:
            self.pop(")")
        return result


@dataclass
class Macro:
    size: tuple
    origin: tuple
    pins: dict


def _rectangles(reader, *, named_end=None):
    rects = []
    layer = None
    while reader.peek() != "END":
        line = reader.line()
        tag = reader.pop()
        if tag == "LAYER":
            layer = reader.pop()
            reader.pop(";")
        elif tag == "RECT" and layer:
            a, b = reader.xy(), reader.xy()
            reader.pop(";")
            if a[0] > b[0] or a[1] > b[1]:
                reader.error("RECT corners must be ordered", line=line)
            rects.append((a, b))
        elif tag == "CLASS" and named_end is None:
            reader.statement()
        else:
            reader.error(f"unsupported LEF geometry statement {tag}", line=line)
    reader.pop("END")
    if named_end is not None:
        reader.pop(named_end)
    return rects


def _pin(reader, name):
    rectangles = []
    allowed = {"DIRECTION", "USE", "SHAPE", "ANTENNAGATEAREA", "ANTENNADIFFAREA", "ANTENNAPARTIALMETALAREA",
               "ANTENNAPARTIALMETALSIDEAREA", "ANTENNAPARTIALCUTAREA", "ANTENNAMODEL", "NETEXPR"}
    while reader.peek() != "END":
        line = reader.line()
        tag = reader.pop()
        if tag == "PORT":
            rectangles.extend(_rectangles(reader))
        elif tag in allowed:
            reader.statement()
        else:
            reader.error(f"unsupported LEF PIN statement {tag}", line=line)
    reader.pop("END")
    reader.pop(name)
    return rectangles


def _macro(reader, name):
    size, origin, pins = None, None, {}
    while reader.peek() != "END":
        line = reader.line()
        tag = reader.pop()
        if tag == "SIZE" and size is None:
            width = reader.scalar()
            reader.pop("BY")
            size = width, reader.scalar()
            reader.pop(";")
            if min(size) <= 0:
                reader.error(f"MACRO {name} SIZE must be positive", line=line)
        elif tag == "ORIGIN" and origin is None:
            origin = reader.xy()
            reader.pop(";")
        elif tag == "PIN":
            pin = reader.pop()
            if pin in pins:
                reader.error(f"duplicate pin {pin!r} for MACRO {name}", line=line)
            pins[pin] = _pin(reader, pin)
        elif tag == "OBS":
            _rectangles(reader)
        elif tag in {"CLASS", "SITE", "SYMMETRY", "FOREIGN", "EEQ", "LEQ", "SOURCE", "PROPERTY"}:
            reader.statement()
        else:
            reader.error(f"unsupported or duplicate LEF MACRO statement {tag}", line=line)
    reader.pop("END")
    reader.pop(name)
    if size is None:
        reader.error(f"MACRO {name} needs SIZE")
    return Macro(size, origin or (0, 0), pins)


def read_lef(path):
    reader = Reader(path)
    macros = {}
    while reader.peek():
        line = reader.line()
        tag = reader.pop()
        if tag == "MACRO":
            name = reader.pop()
            if name in macros:
                reader.error(f"duplicate LEF MACRO {name!r}", line=line)
            macros[name] = _macro(reader, name)
        elif tag in _METADATA:
            reader.statement()
        elif tag == "UNITS":
            reader.pop("DATABASE")
            reader.pop("MICRONS")
            if reader.scalar(discrete=True) < 1:
                reader.error("LEF database units must be positive", line=line)
            reader.pop(";")
            reader.pop("END")
            reader.pop("UNITS")
        elif tag == "END":
            reader.pop("LIBRARY")
            if reader.peek():
                reader.error("unexpected statement after END LIBRARY")
        else:
            reader.error(f"unsupported LEF statement {tag}; supply the macro-only LEF extract", line=line)
    return macros


def _components(reader):
    expected = reader.scalar(discrete=True)
    reader.pop(";")
    components = {}
    while reader.peek() == "-":
        line = reader.line()
        reader.pop("-")
        name, macro = reader.pop(), reader.pop()
        position = None
        if name in components:
            reader.error(f"duplicate DEF component {name!r}", line=line)
        while reader.peek() == "+":
            reader.pop("+")
            option = reader.pop()
            if option in {"PLACED", "FIXED"} and position is None:
                xy, orient = reader.xy(discrete=True), reader.pop()
                if orient not in ORIENTATIONS:
                    reader.error(f"unsupported component orientation {orient!r}", line=line)
                position = xy, orient
            elif option in {"SOURCE", "WEIGHT"}:
                reader.pop()
            elif option == "UNPLACED":
                reader.error(f"unplaced DEF component {name!r}; use PLACED or FIXED", line=line)
            else:
                reader.error(f"unsupported or duplicate COMPONENT option {option}", line=line)
        reader.pop(";")
        if position is None:
            reader.error(f"unplaced DEF component {name!r}; use PLACED or FIXED", line=line)
        components[name] = macro, *position, line
    reader.pop("END")
    reader.pop("COMPONENTS")
    if len(components) != expected:
        reader.error(f"COMPONENTS declares {expected} instances, found {len(components)}")
    return components


def read_def(path):
    reader = Reader(path)
    units, die, components, ended = None, None, None, False
    while reader.peek():
        line = reader.line()
        tag = reader.pop()
        if tag in _METADATA | {"DESIGN", "ROW", "TRACKS", "GCELLGRID"}:
            reader.statement()
        elif tag == "UNITS" and units is None:
            reader.pop("DISTANCE")
            reader.pop("MICRONS")
            units = reader.scalar(discrete=True)
            if units <= 0:
                reader.error("DEF database units must be positive", line=line)
            reader.pop(";")
        elif tag == "DIEAREA" and die is None:
            die = reader.xy(discrete=True), reader.xy(discrete=True)
            if reader.peek() != ";" or any(a >= b for a, b in zip(*die)):
                reader.error("DIEAREA needs two strictly ordered rectangle corners", line=line)
            reader.pop(";")
        elif tag == "COMPONENTS" and components is None:
            components = _components(reader)
        elif tag == "END":
            reader.pop("DESIGN")
            ended = True
            if reader.peek():
                reader.error("unexpected statement after END DESIGN")
        else:
            reader.error(f"unsupported or duplicate DEF statement {tag}; supply a placement extract", line=line)
    if any(value is None for value in (units, die, components)) or not ended:
        reader.error("DEF needs UNITS, rectangular DIEAREA, COMPONENTS and END DESIGN")
    return units, die, components


def _offset(orient, size, xy):
    corner = transform(orient, size)
    pin = transform(orient, xy)
    return tuple(value - min(0, bound) for value, bound in zip(pin, corner))


def import_floorplan(def_path, lef_path, map_path):
    from noblewoods.design import _read_mapping

    macros = read_lef(lef_path)
    units, (lower, upper), components = read_def(def_path)
    field = str(map_path)
    raw = mapping(_read_mapping(Path(map_path)), field, ("die", "components"), ("floorplan",))
    plan = mapping(raw.get("floorplan", {"dies": {}}), f"{field}.floorplan", ("dies",), ("package",))
    dies = mapping(plan["dies"], f"{field}.floorplan.dies")
    name = raw["die"]
    if not isinstance(name, str) or not name or name in dies:
        raise ValueError(f"{field}.die: name a die distinct from the other supplied floorplan dies")
    block_map = mapping(raw["components"], f"{field}.components")
    scale = units * 1000  # DEF database units/µm, 1000 µm/mm
    blocks = {}
    for instance, (master, (x, y), orient, line) in components.items():
        where = f"{def_path}:{line}"
        if master not in macros:
            raise ValueError(f"{where}: unknown LEF macro {master!r} for {instance}")
        if instance not in block_map:
            raise ValueError(f"{where}: unmapped DEF component {instance!r}")
        spec = mapping(block_map[instance], f"{field}.components.{instance}", ("block", "pins"), ("side", "source"))
        block_id = spec["block"]
        if not isinstance(block_id, str) or not block_id or block_id in blocks:
            raise ValueError(f"{where}: invalid or duplicate floorplan block {block_id!r}")
        macro = macros[master]
        width, height = map(abs, transform(orient, macro.size))
        pins = {}
        for role, pin in mapping(spec["pins"], f"{field}.components.{instance}.pins").items():
            if isinstance(pin, str):
                rects = macro.pins.get(pin)
                if not rects:
                    raise ValueError(f"{where}: LEF pin {master}.{pin} needs at least one rectangular PORT shape")
                a, b = rects[0]
                xy = tuple((low + high) / 2 + origin for low, high, origin in zip(a, b, macro.origin))
            else:
                representative = mapping(pin, f"{field}.components.{instance}.pins.{role}", ("representative_um",))
                xy = point(representative["representative_um"], f"{field}.components.{instance}.pins.{role}")
            pins[role] = [value / 1000 for value in _offset(orient, macro.size, xy)]
        blocks[block_id] = {"x_mm": (x - lower[0]) / scale, "y_mm": (y - lower[1]) / scale,
                            "width_mm": width / 1000, "height_mm": height / 1000, "pins": pins,
                            **{key: spec[key] for key in ("side", "source") if key in spec}}
    if block_map.keys() - components.keys():
        raise ValueError(f"{def_path}:1: mapped components absent from DEF: {sorted(block_map.keys() - components.keys())}")
    dies[name] = {"width_mm": (upper[0] - lower[0]) / scale, "height_mm": (upper[1] - lower[1]) / scale,
                  "blocks": blocks}
    return plan

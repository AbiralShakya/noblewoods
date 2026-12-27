"""Somebody's circuit in place of one of ours: the ``circuits:`` section of a chip file, off unless it is there.

    circuits:
      die: fixed                    # or fit: the outline follows what the blocks take, and the route across it with the side
      parts:
        mac:bf16: {name: ..., node: 45, library: nangate45, source: ..., period_ns: {typical: 2.5}, energy_pj: 7.1, idle_pj: 3.6,
                   leakage_w: 2.0e-4, area_um2: 10200, registers: 2, error: {energy_pj: 0.1}}

Each number is for one copy of the block (``BLOCKS``) and replaces the engine's own; what is left out stays as it was. Nothing here is a speedup: the clock, the
die, the route, leakage and clock power are compiled again from the parts. ``vlsr.ideas.circuits`` builds these sections (``swap``) and reads the blocks a chip has
(``installed``). A section with no parts changes no number except one: a chip whose arrays and lanes would outrun its own bus is clocked at the bus.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, List, Optional

# block: (one copy is, library its engine record was characterized in, what it may state)
_LOGIC = ("period_ns", "energy_pj", "idle_pj", "leakage_w", "area_um2", "registers")
_LINK = ("fixed_pj", "toggle_pj", "coupling_pj", "activity", "gbps", "leakage_w", "area_um2", "latency_ns")
BLOCKS: Dict[str, tuple] = {
    "mac:int8": ("one cell of the INT8 mesh with its share of the mesh's clock tree, edge registers and wires", "nangate45", (*_LOGIC, "write_pj")),
    "mac:bf16": ("one cell of the BF16 mesh with its share of the mesh's clock tree, edge registers and wires", "nangate45", (*_LOGIC, "write_pj")),
    "lane": ("one FP32 vector lane: multiply-add, casts, integer unit, half a divider, registers", "nangate45", _LOGIC),
    "sram": ("one bit of SRAM macro, periphery included; energies are for one bit read or written", "freepdk45_vtg", ("period_ns", "energy_pj", "write_pj", "leakage_w", "area_um2")),
    "bus": ("one data lane from the HBM controllers to the SRAM banks, registers at both ends included", "freepdk45_vtl", (*_LINK, "bits_a_clock", "pitch_um", "length_mm", "repeated")),
    "hbm_phy": ("one data lane of the HBM interface on the compute die: serializer, clock, driver, wire, receiver", "any", _LINK),
    "bond": ("one data lane through the bond between a compute die and the die it is stacked on: driver, pad and bond, receiver", "any", (*_LINK, "pitch_um")),
}
QUANTITIES = ("period_ns", "energy_pj", "write_pj", "idle_pj", "leakage_w", "area_um2", "registers", "fixed_pj", "toggle_pj", "coupling_pj", "activity", "gbps", "bits_a_clock", "latency_ns", "pitch_um",
              "length_mm", "repeated")
_ABOUT = ("name", "node", "library", "source", "assumes", "error", "volts", "celsius")
CORNERS = ("typical", "slow")
LIBRARY_AT = {45: "nangate45", 7: "asap7"}
# Lane operations that run in the multiply-add: a part that states one energy states the multiply-add's, and these move with it.
FMA_OPS = ("fma", "fmsub", "add", "sub", "mul", "reduce")
# Parts of the lane routed on their own against the slow library (docs/results/one_corner.md). The engine's clock is set by the multiply-add's period alone.
LANE_PARTS_NS = {"library": {"lane: casts": 7.96, "lane: divider": 6.40}, "library_deeper": {"lane: casts": 6.21, "lane: divider": 6.40}}
# What a clock of the bus must hold at the slow corner, ns: wire for 7.25 mm, and flop, skew and jitter (vlsr/bus_clock.py).
BUS_STUDY_MM, BUS_FLOP_NS, BUS_COUPLED_NS = 7.25, 0.282, {2: 1.178, 3: 0.553}

_active: ContextVar[Optional["State"]] = ContextVar("circuit_parts", default=None)
_last: ContextVar[Optional["State"]] = ContextVar("last_circuit_parts", default=None)


class PartError(ValueError):
    """A circuits: section that is malformed, or a part that cannot stand where it is put."""


def _number(value, where, *, zero=True, most=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (value == 0 and not zero) or value > most:
        raise PartError(f"circuits: {where}: expected a finite {'nonnegative' if zero else 'positive'} number{'' if most == math.inf else f' up to {most:g}'}, got {value!r}")
    return float(value)


def check(section: Any) -> Dict[str, Any]:
    """The section with every name and number checked."""
    if not isinstance(section, Mapping) or set(section) - {"die", "parts"}:
        raise PartError("circuits: expected die: fixed | fit and parts: {block: part}")
    if section.get("die", "fixed") not in ("fixed", "fit"):
        raise PartError(f"circuits.die: {section['die']!r} (fixed: the outline stays and the blocks must fit; fit: the outline follows the blocks)")
    parts = section.get("parts") or {}
    if not isinstance(parts, Mapping):
        raise PartError("circuits.parts: expected {block: part}")
    out = {}
    for block, part in parts.items():
        if block not in BLOCKS:
            raise PartError(f"circuits.parts: no block {block!r} (have {', '.join(BLOCKS)})")
        out[block] = _check_part(block, part)
    return {"die": section.get("die", "fixed"), "parts": out}


def _check_part(block, part):
    where = f"{block}"
    if not isinstance(part, Mapping):
        raise PartError(f"circuits: {where}: expected a mapping")
    allowed = BLOCKS[block][2]
    if extra := sorted(set(part) - set(allowed) - set(_ABOUT)):
        raise PartError(f"circuits: {where}.{extra[0]}: {BLOCKS[block][0]} has no such quantity (have {', '.join(allowed)})")
    for key in ("name", "library", "source"):
        if not isinstance(part.get(key), str) or not part[key].strip():
            raise PartError(f"circuits: {where}.{key}: required")
    if isinstance(part.get("node"), bool) or not isinstance(part.get("node"), (int, float)):
        raise PartError(f"circuits: {where}.node: the process node of these numbers in nm")
    if not set(allowed) & set(part):
        raise PartError(f"circuits: {where}: states no quantity (have {', '.join(allowed)})")
    row = dict(part)
    for key in allowed:
        if row.get(key) is None:
            row.pop(key, None)
            continue
        value = row[key]
        if key in ("period_ns", "gbps"):
            if not isinstance(value, Mapping) or not value or set(value) - set(CORNERS):
                raise PartError(f"circuits: {where}.{key}: give {{typical: ..., slow: ...}} or one of them")
            row[key] = {c: _number(v, f"{where}.{key}.{c}", zero=False) for c, v in value.items()}
        elif key == "energy_pj" and isinstance(value, Mapping):
            if block != "lane":
                raise PartError(f"circuits: {where}.energy_pj: one number; only the lane has operations")
            row[key] = {op: _number(v, f"{where}.energy_pj.{op}") for op, v in value.items()}
        elif key in ("registers", "bits_a_clock"):
            if type(value) is not int or not (key == "bits_a_clock") <= value <= 64:
                raise PartError(f"circuits: {where}.{key}: a whole number, " + ("of pipeline registers inside the block" if key == "registers" else "at least 1, of bits a lane carries in a clock of the arrays"))
        elif key == "repeated":
            if type(value) is not bool:
                raise PartError(f"circuits: {where}.repeated: true or false")
        else:
            row[key] = _number(value, f"{where}.{key}", zero=key not in ("length_mm", "pitch_um"), most=1.0 if key == "activity" else math.inf)
    if ("fixed_pj" in row or "toggle_pj" in row) and not {"fixed_pj", "toggle_pj", "activity"} <= set(row):
        raise PartError(f"circuits: {where}: give fixed_pj (every bit), toggle_pj (a transition) and the activity they were characterized at together")
    if row.get("coupling_pj", 0.0) > row.get("toggle_pj", 0.0):
        raise PartError(f"circuits: {where}.coupling_pj: the part of toggle_pj that goes to the neighbours cannot exceed it")
    error = row.get("error") or {}
    if not isinstance(error, Mapping) or set(error) - set(allowed):
        raise PartError(f"circuits: {where}.error: one-sigma relative errors of {', '.join(allowed)}")
    row["error"] = {k: _number(v, f"{where}.error.{k}") for k, v in error.items()}
    row["assumes"] = list(row.get("assumes") or ())
    return row


class State:
    """One compile: the parts asked for, and what the blocks were and are."""

    def __init__(self, section, corner, bus):
        self.die, self.parts, self.corner, self.bus = section["die"], section["parts"], corner, bus
        self.blocks: Dict[str, Dict[str, Any]] = {}       # block -> per-copy numbers of the engine's own record, as compiled
        self.domain: Dict[str, float] = {}                # what must fit in one clock of the arrays, ns at the chip's corner
        self.node = 45                                    # known while the chip compiles
        self.route = 1.0                                  # on-die route over the one the chip file states
        self.grown_mm2 = 0.0                              # what the parts add to (or take from) the die
        self.outline_mm2 = None
        self.sram_bits = 0.0
        self.sram_macros: Dict[str, Any] = {}
        self.hbm_lanes = 0

    def part(self, block):
        return self.parts.get(block)

    def rate(self, block, part):
        """Gb/s of a link. Our own bus is sized for the slow corner whatever the arrays are clocked at, so a part's slow rate is the one that counts; without it, its typical one derated."""
        return part["gbps"]["slow"] if "slow" in part["gbps"] else self.period(block, part, "gbps", invert=True)

    def period(self, block, part, key="period_ns", invert=False):
        """The part's period at the corner the chip is clocked at: the chip's own derating of a typical number, as for every other block, or the slow number where the chip
        uses the library's slow corner."""
        from vlsr.array_corrections import CORNER, LIBRARY_NS
        given = part[key]
        if self.corner in LIBRARY_NS:
            if "slow" not in given:
                raise PartError(f"circuits: {block}.{key}: the chip is clocked at the library's slow corner (accuracy.corner: {self.corner}); give the part's slow value")
            return given["slow"]
        if "typical" not in given:
            raise PartError(f"circuits: {block}.{key}: the chip is clocked from typical values{f' times {CORNER[self.corner]:.3g}' if self.corner else ''}; give the part's typical value")
        factor = CORNER.get(self.corner, 1.0)
        return given["typical"] / factor if invert else given["typical"] * factor

    def bus_limit_ns(self, scale=1.0):
        """Shortest array clock the installed controller-to-bank bus allows, route ``scale`` times as long. It was sized for the slow corner, whatever the arrays are clocked at."""
        ratio, coupled = self.bus
        part = self.parts.get("bus", {})
        if "bits_a_clock" in part and "gbps" in part:
            return part["bits_a_clock"] / self.rate("bus", part) * (scale if part.get("repeated") else 1.0)
        # One bit a clock: sized for the clock it is given. A part that states no bits_a_clock: its rate sets them. Another node: the study is of 45 nm wires, and no other has been made.
        if ratio == 1 or "gbps" in part or node_nm() != 45:
            return None
        from vlsr.bus_clock import option
        wire = BUS_COUPLED_NS[ratio] if coupled else 1 / option(ratio)["design_clock_ghz"] - BUS_FLOP_NS
        return ratio * (wire * scale + BUS_FLOP_NS)


    # What the fabric compiler asks for -----------------------------------------------------------------------------------------------------------------
    def tiers(self, data, die, sku, bytes_of):
        """How much SRAM and how many HBM lanes the die will have, before anything is placed."""
        self.outline_mm2, self.sram_bits, self.hbm_lanes = float(die["area_mm2"]), 0.0, 0
        for tier in data["tiers"]:
            record = sku(tier["technology"], "memory")
            if record.get("backend") == "openram" and "rates" not in tier:
                self.sram_bits += 8 * bytes_of(tier, record)
            elif record.get("backend") == "hbm":
                self.hbm_lanes += tier.get("instances", 1) * int((tier.get("rates") or {}).get("data_io_bits") or 1024)

    def grow(self, arrays, banks):
        """Area the parts add, from the per-copy areas and the number of copies."""
        added = 0.0
        for block, own in self.blocks.items():
            part = self.part(block) or {}
            if "area_um2" in part and block != "sram":
                copies = own["copies"] * (banks if block == "lane" else arrays)
                added += copies * (part["area_um2"] - own["area_um2"]) / own["density"] / 1e6
        if (part := self.part("sram")) and "area_um2" in part:
            _belongs("sram", part)
            added += self.sram_bits * (part["area_um2"] - sram_own()["area_um2"]) / 1e6
        if (part := self.part("hbm_phy")) and "area_um2" in part:
            from vlsr import accuracy, hbm_phy
            added += self.hbm_lanes * (part["area_um2"] / 1e6 - (hbm_phy.LANE_MM2 if accuracy.choice("hbm_phy") else 0.0))
        return added

    def outline(self, die):
        """die: fit. The outline takes what the parts add, at an unchanged amount of free area, and the route to the banks grows with its side."""
        if self.die != "fit":
            return
        if die.get("outline_mm"):
            raise PartError("circuits.die: fit moves the outline and the chip states one (floorplan.outline_mm); use fixed")
        die["area_mm2"] = self.outline_mm2 + self.grown_mm2
        if die["area_mm2"] <= 0:
            raise PartError("circuits: the parts take more area away than the die has")
        if die.get("controller_length_mm"):
            die["controller_length_mm"] *= self.route

    def sram_scale(self):
        part = self.part("sram") or {}
        return part["area_um2"] / sram_own()["area_um2"] if "area_um2" in part else 1.0

    def sram(self, m, name, own_ghz, array_ghz):
        """The macros of one tier. Their wires outside, the H-tree, stay ours and have already followed the macros' area."""
        from vlsr.accuracy import choice
        from vlsr.array_corrections import corner_factor
        derivation = self.sram_macros[name]
        macro, bits = derivation["macro_pj_per_bit"], derivation["n_macros"] * derivation["macro_bits"]
        tree = derivation["fields"]["energy_pj_per_bit"] - macro["read"]
        own = {"period_ns": corner_factor() / own_ghz, "energy_pj": m["energy_pj_per_bit"] - tree, "write_pj": m["write_energy_pj_per_bit"] - tree,
               "leakage_w": m["leakage_w"] / bits, "area_um2": sram_own()["area_um2"]}
        seen = self.blocks.setdefault("sram", {**own, "copies": 0.0, "wires_pj": {}})
        seen["copies"] += bits
        seen["wires_pj"][name] = tree
        part = self.part("sram")
        if not part:
            return
        _belongs("sram", part)
        if "energy_pj" in part:
            if "write_pj" not in part:                          # writes keep their ratio to reads
                m["write_energy_pj_per_bit"] = own["write_pj"] * part["energy_pj"] / own["energy_pj"] + tree
            m["energy_pj_per_bit"] = part["energy_pj"] + tree
        if "write_pj" in part:
            m["write_energy_pj_per_bit"] = part["write_pj"] + tree
        if "leakage_w" in part:
            m["leakage_w"] = part["leakage_w"] * bits
        if "period_ns" in part:                                 # the ports' rate: the macros' own, or the arrays' clock where the chip ties them together
            was = min(own_ghz / corner_factor(), array_ghz) if choice("sram_clock") and array_ghz else own_ghz / corner_factor()
            now = 1 / self.period("sram", part)
            now = min(now, array_ghz) if choice("sram_clock") and array_ghz else now
            for key in ("bandwidth_bytes_per_s", "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s"):
                if m.get(key) is not None:
                    m[key] *= now / was
        m["source"] = f"{part['name']} ({part['source']}) in place of the macros of: {m.get('source', '')}"

    def bus_link(self, link, detail, clock_ghz):
        """A lane of the controller-to-bank bus replaced: its pitch sets how many cross the die edge, its rate how many bits a clock each carries."""
        part = self.part("bus")
        if not part:
            self.blocks["bus"] = _bus_record(detail)
            return link, detail
        _belongs("bus", part)
        if missing := [k for k in ("fixed_pj", "gbps", "pitch_um", "length_mm") if k not in part]:
            raise PartError(f"circuits: bus.{missing[0]}: a bus lane needs its energies, rate, pitch and the length they hold at")
        length, stretch = detail["route_length_mm"], 1.0
        if part.get("repeated"):
            stretch = length / part["length_mm"]
        elif length > part["length_mm"] * (1 + 1e-9):
            raise PartError(f"circuits: bus: {part['name']} was solved at {part['length_mm']:g} mm and the route is {length:.4g} mm. Solve it at that length (links.link), or mark a "
                            "repeated wire as repeated: true")
        most = self.rate("bus", part)
        per_clock = part.get("bits_a_clock") or math.floor(most / clock_ghz + 1e-9)        # with bits_a_clock the clock already waits for the lane (bus_limit_ns)
        rate = clock_ghz * per_clock if per_clock else clock_ghz / math.ceil(clock_ghz / most)
        banks = detail["lane_count"] // detail["lanes_per_bank"]
        corridor = round(detail["routing_capacity_bytes_per_s"] / (banks * detail["lane_rate_gbps"] * 1e9 / 8))
        room = math.floor(corridor * detail["lane_pitch_um"] / part["pitch_um"] + 1e-9)
        each = min(math.ceil(detail["requested_bytes_per_s"] / (banks * rate * 1e9 / 8)), room)
        if each < 1:
            raise PartError(f"circuits: bus: no lane of {part['pitch_um']:g} um pitch fits beside each of {banks} banks")
        lanes, toggle = banks * each, part["toggle_pj"] * stretch
        energy = part["fixed_pj"] + part["activity"] * toggle
        ours = _bus_record(detail)
        leak, area = part.get("leakage_w", ours["leakage_w"]), part.get("area_um2", ours["area_um2"])
        latency = part["latency_ns"] * stretch if "latency_ns" in part else ours["latency_ns"]
        source = f"{part['name']} ({part['source']})"
        typed = {"kind": "wire_2d", "lanes": lanes, "lane_rate_gbps": rate, "wires_per_bit": 1, "lane_pitch_um": part["pitch_um"], "lane_area_um2": area,
                 "energy_pj_per_bit": energy, "fixed_pj_per_bit": part["fixed_pj"], "switching_pj_per_toggle": toggle, "activity": part["activity"], "leakage_w_per_lane": leak,
                 "coupling_pj_per_toggle": part["coupling_pj"] * stretch if "coupling_pj" in part else None, "miller": 1.0, "coupling_topology": "line",
                 **({"transfer_clock_ghz": rate, "transfer_stripes": link["transfer_stripes"]} if "transfer_stripes" in link else {}), "latency_ns": latency, "shared_directions": True, "source": source, "assumptions": dict(link.get("assumptions") or {})}
        detail = {**detail, "lane_count": lanes, "lanes_per_bank": each, "lane_rate_gbps": rate, "lane_pitch_um": part["pitch_um"], "capacity_bytes_per_s": lanes * rate * 1e9 / 8,
                  "routing_capacity_bytes_per_s": banks * room * rate * 1e9 / 8, "energy_pj_per_bit": energy, "idle_w": lanes * leak, "area_mm2": lanes * area / 1e6,
                  "track_area_mm2": lanes * part["pitch_um"] * length / 1e3, "latency_ns": latency, "source": source, "bits_per_clock": per_clock or rate / clock_ghz}
        self.blocks["bus"] = {**_bus_record(detail), "bits_per_clock": detail["bits_per_clock"]}
        return typed, detail

    def phy_link(self, link, lanes, used):
        """One lane of the HBM interface on our side: ``used`` is the area ledger of the die it sits on."""
        from vlsr import accuracy, hbm_phy
        pin_gbps = link.get("lane_rate_gbps") or 0.0
        area = hbm_phy.LANE_MM2 if accuracy.choice("hbm_phy") else 0.0
        self.blocks["hbm_phy"] = {**self._lane(link, lanes), "area_um2": area * 1e6}
        part = self.part("hbm_phy")
        if not part:
            return
        _belongs("hbm_phy", part)
        if "gbps" in part and (most := self.rate("hbm_phy", part)) < pin_gbps * (1 - 1e-9):
            raise PartError(f"circuits: hbm_phy: {part['name']} carries {most:.3g} Gb/s at the chip's corner and the memory's pins run at {pin_gbps:g}")
        if "fixed_pj" in part:
            self._energies(link, part, "hbm_phy")
        if "area_um2" in part:
            used["additional_phy_mm2"] += lanes * (part["area_um2"] / 1e6 - area)

    def bond_medium(self, pitch_mm, medium):
        part = self.part("bond")
        _belongs("bond", part)
        if "gbps" in part:
            medium = {**medium, "gbps_per_lane": self.rate("bond", part)}
        return part["pitch_um"] / 1e3 if "pitch_um" in part else pitch_mm, medium

    def bond_link(self, link, lanes, pitch_mm):
        part = self.part("bond")
        if part and "fixed_pj" in part:
            self._energies(link, part, "bond")
        self.blocks["bond"] = {**self._lane(link, lanes), "pitch_um": pitch_mm * 1e3, "area_um2": link.get("lane_area_um2") or 0.0}

    @staticmethod
    def _lane(link, lanes):
        return {"copies": lanes, "energy_pj_per_bit": link.get("energy_pj_per_bit"), "fixed_pj": link.get("fixed_pj_per_bit"), "toggle_pj": link.get("switching_pj_per_toggle"),
                "coupling_pj": link.get("coupling_pj_per_toggle"), "activity": link.get("activity"), "gbps": link.get("lane_rate_gbps"), "leakage_w": link.get("leakage_w_per_lane"),
                "latency_ns": link.get("latency_ns")}

    @staticmethod
    def _energies(link, part, block):
        link.update(energy_pj_per_bit=part["fixed_pj"] + part["activity"] * part["toggle_pj"], fixed_pj_per_bit=part["fixed_pj"], switching_pj_per_toggle=part["toggle_pj"],
                    activity=part["activity"], coupling_pj_per_toggle=part.get("coupling_pj"), miller=1.0, coupling_topology="line", derived_from=None)
        for key, field in (("leakage_w", "leakage_w_per_lane"), ("latency_ns", "latency_ns")):
            if key in part:
                link[field] = part[key]
        link["assumptions"] = {**(link.get("assumptions") or {}), "energy_pj_per_bit": f"{part['name']} ({part['source']}), circuits.parts.{block}."}
        link["assumptions"].pop("hbm_phy", None)

    def record(self):
        """What a result keeps: plain numbers."""
        plain = lambda v: {k: plain(x) for k, x in v.items()} if isinstance(v, Mapping) else v
        return {"die": self.die, "node": self.node, "corner": self.corner or "typical", "domain_ns": dict(self.domain), "clock_set_by": max(self.domain, key=self.domain.get) if self.domain else None,
                "route_scale": self.route, "area_added_mm2": self.grown_mm2, "blocks": plain(self.blocks), "parts": plain(self.parts)}


def _bus_record(detail):
    n = detail["lane_count"]
    return {"copies": n, "gbps": detail["lane_rate_gbps"], "pitch_um": detail["lane_pitch_um"], "length_mm": detail["route_length_mm"], "area_um2": detail["area_mm2"] / n * 1e6,
            "leakage_w": detail["idle_w"] / n, "energy_pj_per_bit": detail["energy_pj_per_bit"], "latency_ns": detail["latency_ns"], "bytes_per_s": detail["capacity_bytes_per_s"]}


def sram_own():
    """Area of a bit of our own macro, periphery included."""
    from vlsr.presets import tile_derivations as td
    bits = 1 << 25
    return {"area_um2": td.sram(False, capacity_bytes=bits // 8)["fields"]["area_mm2"] * 1e6 / bits}


def _factors(unit):
    """What the engine will multiply a 45 nm record by at the active node, so that a part given at that node comes out as given."""
    from vlsr import node_scaling
    scaling = node_scaling.active()
    if scaling is None:
        return {"energy": 1.0, "idle": 1.0, "leakage": 1.0, "area": 1.0}, {}
    s = scaling.unit(unit)
    return ({"energy": s.f("logic_energy"), "idle": s.f("logic_idle"), "leakage": s.f("leakage"), "area": s.f("logic_area")},
            scaling.period_ratio if scaling.clock_basis == "asap7_signoff" else {})


def node_nm():
    from vlsr import node_scaling
    scaling = node_scaling.active()
    return 45 if scaling is None else scaling.node


def _belongs(block, part):
    """A part stands beside blocks of its own node and library only."""
    here = node_nm()
    if float(part["node"]) != here:
        raise PartError(f"circuits: {block}: {part['name']} was characterized at {part['node']:g} nm and the chip is at {here} nm. Carry it over with a yardstick circuit known in "
                        "both (vlsr.ideas.circuits.carried), or say why it may stand as it is (as_is)")
    want = BLOCKS[block][1] if here == 45 else LIBRARY_AT.get(here, "any")
    if want != "any" and part["library"] != want:
        raise PartError(f"circuits: {block}: {part['name']} was characterized in {part['library']!r} and the blocks beside it in {want!r}. At one corner the two differ by up to 2 times "
                        "in delay (docs/results/one_corner.md). Carry it over with a yardstick circuit known in both (carried), or say why it may stand as it is (as_is)")


def _mesh(state, inner):
    def matrix_mesh(fmt, *args, **kwargs):
        row, block = dict(inner(fmt, *args, **kwargs)), f"mac:{fmt}"
        cells = row["rows"] * row["columns"]
        dense = row["area_mm2"] / row.get("area_mm2_cells", row["area_mm2"])
        f, signoff = _factors("mxu")
        slow = signoff.get(fmt, 1.0)
        own = {"copies": cells, "period_ns": slow / row["fmax_ghz"], "energy_pj": row["energy_pj_per_mac"] * f["energy"], "idle_pj": row["idle_pj_per_cycle"] / cells * f["idle"],
               "leakage_w": row["leakage_w"] / cells * f["leakage"], "area_um2": row["area_mm2"] / dense / cells * 1e6 * f["area"], "write_pj": row["weight_shift_pj_per_write"] * f["energy"],
               "registers": row["mac_pipeline_stages"], "density": 1 / dense}
        state.blocks[block] = own
        state.domain[block] = own["period_ns"]
        part = state.part(block)
        if part:
            _belongs(block, part)
            if "period_ns" in part:
                state.domain[block] = state.period(block, part)
                row["fmax_ghz"] = slow / state.domain[block]
            if "energy_pj" in part:
                row["internal_pj_per_mac"] = (row.get("internal_pj_per_mac") or 0.0) * part["energy_pj"] / own["energy_pj"]
                row["energy_pj_per_mac"] = part["energy_pj"] / f["energy"]
            if "write_pj" in part:
                row["weight_shift_internal_pj_per_write"] = (row.get("weight_shift_internal_pj_per_write") or 0.0) * part["write_pj"] / own["write_pj"]
                row["weight_shift_pj_per_write"] = part["write_pj"] / f["energy"]
            if "idle_pj" in part:
                row["idle_internal_pj_per_cycle"] = (row.get("idle_internal_pj_per_cycle") or 0.0) * part["idle_pj"] / own["idle_pj"]
                row["idle_pj_per_cycle"] = part["idle_pj"] * cells / f["idle"]
            if "leakage_w" in part:
                row["leakage_w"] = part["leakage_w"] * cells / f["leakage"]
            if "area_um2" in part:
                row["area_mm2_cells"] = part["area_um2"] * cells / 1e6 / f["area"]
                row["area_mm2"] = row["area_mm2_cells"] * dense
            if "registers" in part and part["registers"] != own["registers"]:
                more = part["registers"] - own["registers"]             # each register inside a cell delays the sums by a clock a row
                row["fill_drain_cycles"] += more * (row["rows"] + 1)
                row["mac_pipeline_stages"] = part["registers"]
            row["source"] = f"{part['name']} ({part['source']}) in place of the cell of: {row['source']}"
        if (limit := state.bus_limit_ns(state.route)) is not None:
            state.domain["bus"] = limit
            row["fmax_ghz"] = min(row["fmax_ghz"], slow / limit)
        return row
    return matrix_mesh


def _bank(state, inner):
    def vector_bank(*args, **kwargs):
        row, source = inner(*args, **kwargs)
        n, dense = row["vector_lanes"], row["core_area_um2"] / row["cell_area_um2"]
        f, signoff = _factors("vpu")
        slow = signoff.get("fpnew", 1.0)
        ops = row["instructions"]
        own = {"copies": n, "period_ns": row["certified_period_ps"] / 1e3 * slow, "energy_pj": {op: e["dynamic_pj"] * f["energy"] for op, e in ops.items()},
               "idle_pj": row["idle_pj_per_cycle"] / n * f["idle"], "leakage_w": row["leakage_w"] / n * f["leakage"], "area_um2": row["cell_area_um2"] / n * f["area"],
               "registers": row["vector_pipeline_registers"], "density": 1 / dense}
        state.blocks["lane"] = own
        state.domain["lane"] = own["period_ns"]
        extra = LANE_PARTS_NS.get(state.corner, {})
        part = state.part("lane")
        if part:
            _belongs("lane", part)
            row = {**row, "instructions": {op: dict(e) for op, e in ops.items()}}
            if "period_ns" in part:
                state.domain["lane"] = state.period("lane", part)
                row["certified_period_ps"] = state.domain["lane"] * 1e3 / slow
                extra = {}                                              # the part's period is the whole lane's
            if "energy_pj" in part:
                new = part["energy_pj"]
                if isinstance(new, Mapping):
                    if unknown := sorted(set(new) - set(ops)):
                        raise PartError(f"circuits: lane.energy_pj: no operation {unknown[0]!r} (have {', '.join(ops)})")
                else:
                    new = {op: own["energy_pj"][op] * new / own["energy_pj"]["fma"] for op in FMA_OPS if op in ops}
                for op, pj in new.items():
                    e = row["instructions"][op]
                    if e["dynamic_pj"] and "internal_pj" in e:
                        e["internal_pj"] *= pj / f["energy"] / e["dynamic_pj"]
                    e["dynamic_pj"] = pj / f["energy"]
            for key, field in (("idle_pj", "idle_pj_per_cycle"), ("leakage_w", "leakage_w")):
                if key in part:
                    new = part[key] * n / f["idle" if key == "idle_pj" else "leakage"]
                    if key == "idle_pj" and row.get("idle_internal_pj_per_cycle"):
                        row["idle_internal_pj_per_cycle"] *= new / row[field]
                    row[field] = new
            if "area_um2" in part:
                row["cell_area_um2"] = part["area_um2"] * n / f["area"]
                row["core_area_um2"] = row["cell_area_um2"] * dense
            if "registers" in part:
                more = part["registers"] - own["registers"]
                for op, e in row["instructions"].items():
                    if e["resource"] == "lanes":
                        e["result_latency_cycles"] += more
                row["vector_pipeline_registers"] = part["registers"]
            source = f"{part['name']} ({part['source']}) in place of the lane of: {source}"
        for name, ns in extra.items():
            state.domain[name] = ns
            row = {**row, "certified_period_ps": max(row["certified_period_ps"], ns * 1e3)} if state.parts else row
        return row, source
    return vector_bank


def _profile(state, inner):
    def logic_profile(*args, **kwargs):
        p, state.node = inner(*args, **kwargs), node_nm()
        state.grown_mm2 = state.grow(p["compute"][0]["count"], p["compute"][1]["count"])
        if state.die == "fit" and state.grown_mm2 and state.outline_mm2:
            state.route = math.sqrt(max(state.outline_mm2 + state.grown_mm2, 1e-9) / state.outline_mm2)
            if state.bus_limit_ns() is not None:                # a longer bus may set the clock
                p = inner(*args, **kwargs)
        m, f = p["compute"][0], _factors("mxu")[0]
        for fmt, pj in m["energy_pj_per_mac"].items():
            own = state.blocks.get(f"mac:{fmt}")
            if own is None:
                continue
            own["energy_pj"] = pj * f["energy"]                 # glitches included, as the engine charges it
            own["write_pj"] = m["stationary_write_energy_pj"][fmt] * f["energy"]
            own["copies"] = m["count"] * own["copies"]
            part = state.part(f"mac:{fmt}") or {}
            if "energy_pj" in part:                             # the part's own number is the whole energy: no glitches of another cell on top
                m["energy_pj_per_mac"] = {**m["energy_pj_per_mac"], fmt: part["energy_pj"] / f["energy"]}
            if "write_pj" in part:
                for field in ("stationary_write_energy_pj", "weight_load_pj_per_pe"):
                    m[field] = {**m[field], fmt: part["write_pj"] / f["energy"]}
        state.blocks["lane"]["copies"] *= p["compute"][1]["count"]
        return p
    return logic_profile


@contextmanager
def installed(section, accuracy_options=None, bus_ratio=1):
    """Compile with the parts of ``section``. None does nothing."""
    if section is None:
        yield None
        return
    import vlsr.logic as logic
    from vlsr.accuracy import TURN
    from vlsr.backends import openroad
    options = accuracy_options or {}
    state = State(section, options.get("corner"), (bus_ratio or 1, options.get("bus_repeaters") == "coupled"))
    TURN.acquire()
    saved = openroad.matrix_mesh, logic.vector_bank, logic.logic_profile
    openroad.matrix_mesh, logic.vector_bank, logic.logic_profile = _mesh(state, saved[0]), _bank(state, saved[1]), _profile(state, saved[2])
    token = _active.set(state)
    try:
        yield state
    finally:
        if state.domain:
            _last.set(state)
        _active.reset(token)
        openroad.matrix_mesh, logic.vector_bank, logic.logic_profile = saved
        TURN.release()


def active() -> Optional[State]:
    return _active.get()


def last() -> Optional[Dict[str, Any]]:
    """What the latest compile of a chip with a circuits: section had: blocks, clock domain, area."""
    state = _last.get()
    return None if state is None else state.record()


def on_a_published_chip(hw: Dict[str, Any], section) -> List[str]:
    """Parts in a measured preset. Nobody publishes which path sets a product's clock, so there a part may change what an operation costs and may not change the clock: one that
    could not keep up with it is refused. ``section`` names blocks as the preset does: mac:<format>, hbm_phy."""
    notes = []
    if section["die"] != "fixed":
        raise PartError("circuits.die: a published chip has no floorplan to grow; use fixed")
    for block, part in section["parts"].items():
        if block.startswith("mac:"):
            fmt = block[4:]
            units = [u for u in hw["compute"] if isinstance(u.get("energy_pj_per_mac"), Mapping) and fmt in u["energy_pj_per_mac"]]
            if not units:
                raise PartError(f"circuits: {block}: {hw.get('name')} states no energy for a {fmt} multiply-add")
            if extra := sorted(set(part) - {"energy_pj", "period_ns", "error", *_ABOUT}):
                raise PartError(f"circuits: {block}.{extra[0]}: {hw.get('name')} does not say what its own cell has, so the difference is not known; give energy_pj and period_ns")
            for u in units:
                slowest = max(part.get("period_ns", {}).values(), default=0.0)
                if slowest * u["freq_ghz"] > 1 + 1e-9:
                    raise PartError(f"circuits: {block}: {part['name']} needs {slowest:.4g} ns and {hw.get('name')} runs at {1 / u['freq_ghz']:.4g} ns. Which path sets a product's clock is not "
                                    "published, so the clock is not re-derived: pipeline the part, or lower die.clock_ghz yourself")
                if "energy_pj" in part:
                    u["energy_pj_per_mac"] = {**u["energy_pj_per_mac"], fmt: part["energy_pj"]}
                notes.append(f"circuit {part['name']} in {u['name']} ({fmt}): {part['source']}")
        elif block == "hbm_phy":
            link = (hw.get("links") or {}).get("hbm_phy")
            if not link or link.get("energy_pj_per_bit") is None:
                raise PartError(f"circuits: hbm_phy: {hw.get('name')} states no energy for its HBM interface")
            if extra := sorted(set(part) - {"fixed_pj", "toggle_pj", "activity", "gbps", "error", *_ABOUT}):
                raise PartError(f"circuits: hbm_phy.{extra[0]}: {hw.get('name')} does not say what its own interface has, so the difference is not known")
            if "fixed_pj" in part:
                link["energy_pj_per_bit"] = part["fixed_pj"] + part["activity"] * part["toggle_pj"]
            notes.append(f"circuit {part['name']} as the HBM interface: {part['source']}")
        else:
            raise PartError(f"circuits: {block}: {hw.get('name')} is a published chip that states no such block (mac:<format>, hbm_phy)")
    return notes

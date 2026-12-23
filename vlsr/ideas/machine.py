"""A machine of your own: units, memories and wires, with area, energy, leakage and latency from the process pack.

    chip = machine("cores", node=7, clock_ghz=1.0, parts=[
        simd("core", lanes=8, count=4096),
        sram("local", "256KiB", count=4096, bytes_per_clock=64, resident=EVERYTHING),
        mesh("noc", 64, 64, bytes_per_clock=32, stop_mm=0.5)])
    chip = resize(chip, "local", size="512KiB")
    chip = add(chip, dram("hbm", "48GiB", "1.6TB/s", pj_per_bit=3.9, source="..."), through=["local"])

``machine`` returns a plain dict, the same input a chip file gives, so ``compare``, ``vlsr.run`` and a YAML dump all take it. The recipe of every part
stays in ``meta.parts``; ``resize``, ``add`` and ``remove`` edit the recipe and derive the part again. ``parts_table`` shows what each came out as.

What the pack knows (FreePDK45 and NanGate45, routed or simulated; 7, 5 and 3 nm by ``vlsr.node_scaling``): systolic meshes, four-lane FP32 banks,
OpenRAM macros and their distribution tree, repeated wires, one mesh router. DRAM and package links are not in it: they are stated, with a source.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from vlsr.ideas.memory import CLASSES, hardware, row, with_hardware
from vlsr.ideas.nest import NestError

EVERYTHING = CLASSES
MACRO_BYTES, WORD_BYTES = 4096, 8
FLOP_UM2, FLOP_LEAK_W, PLACED = 4.522, 79.112308e-9, 0.7        # DFF_X1: vlsr/stack/steps/mac.py, vlsr/link_endpoint.py; share of a block that is cells
OVERLAP = ("softmax", "norm", "activation", "elementwise")


class MachineError(NestError):
    """The parts do not make a machine the pack can build."""


# ---- parts ---------------------------------------------------------------------------

def _part(kind: str, name: str, **fields: Any) -> Dict[str, Any]:
    if not isinstance(name, str) or not name.isidentifier():
        raise MachineError(f"part name {name!r}: letters, digits and underscores")
    return {"part": kind, "name": name, **{k: v for k, v in fields.items() if v is not None}}


def array(name: str, rows: int, columns: int, *, count: int = 1, format: str = "int8", dataflow: str = "weight_stationary", load_rows: int = 1,
          folds: str = "pipelined", beside: Sequence[str] = (), at: Optional[str] = None) -> Dict[str, Any]:
    """Systolic arrays of ``rows`` x ``columns`` multipliers for one format, int8 or bf16. ``beside``: units that may run at the same time."""
    return _part("array", name, rows=rows, columns=columns, count=count, format=format, dataflow=dataflow, load_rows=load_rows, folds=folds, beside=list(beside), at=at)


def simd(name: str, lanes: int, *, count: int = 1, runs: Sequence[str] = ("matmul", "vector", "gather"), packed: Optional[Mapping[str, int]] = None,
         beside: Sequence[str] = (), at: Optional[str] = None) -> Dict[str, Any]:
    """``count`` cores of ``lanes`` FP32 lanes. ``packed``: values of a narrower format one lane takes a clock, such as {"bf16": 2}; the lane's energy is shared
    between them, which is an assumption (the bank was routed for FP32). ``at``: a memory it sits beside, such as the base die of an HBM stack, so that its bytes
    do not cross that memory's wires."""
    return _part("simd", name, lanes=lanes, count=count, runs=list(runs), packed=dict(packed or {}), beside=list(beside), at=at)


def sram(name: str, size: Union[str, int], *, count: int = 1, bytes_per_clock: float, resident: Sequence[str] = (), workspace: Optional[Union[str, int]] = None,
         through: Sequence[str] = (), overlap: str = "tile", at: Optional[str] = None, macro: Any = None) -> Dict[str, Any]:
    """``count`` memories of ``size`` each. ``resident``: tensor classes that may live here. ``workspace``: bytes of each kept free for a nest's tiles (needed
    when tensors also live here). ``macro``: a ``Part`` in place of our 4 KiB OpenRAM macro (``from_points`` makes one of measured rows): ``energy_pj``, ``write_pj``, ``leakage_w`` and
    ``area_um2`` for a bit, ``period_ns``. It gives 64 bits an access. What it does not state stays ours, and our tree of wires follows its area."""
    if macro is not None:
        macro = macro.section() if hasattr(macro, "section") else dict(macro)
    return _part("sram", name, size=size, count=count, bytes_per_clock=bytes_per_clock, resident=list(resident), workspace=workspace, through=list(through), overlap=overlap, at=at, macro=macro)


def registers(name: str, bytes_each: float, *, count: int, bytes_per_clock: float, overlap: str = "tile") -> Dict[str, Any]:
    """Flip-flops beside a multiplier: ``count`` banks of ``bytes_each``."""
    return _part("registers", name, size=bytes_each, count=count, bytes_per_clock=bytes_per_clock, overlap=overlap)


def dram(name: str, size: Union[str, int], bandwidth: Union[str, float], *, pj_per_bit: float, source: str, standby_w: float = 0.0, streaming: float = 0.9,
         random: float = 0.4, granule: int = 32, latency_ns: float = 50.0, resident: Sequence[str] = EVERYTHING, through: Sequence[str] = ()) -> Dict[str, Any]:
    """A memory the pack cannot derive. ``pj_per_bit`` goes up to the first wire; the wires after it are parts of their own."""
    if not source or not source.strip():
        raise MachineError(f"{name}: a stated part needs its source")
    return _part("dram", name, size=size, bandwidth=bandwidth, pj_per_bit=pj_per_bit, source=source, standby_w=standby_w, streaming=streaming, random=random,
                 granule=granule, latency_ns=latency_ns, resident=list(resident), through=list(through))


def mesh(name: str, x: int, y: int, *, bytes_per_clock: float, stop_mm: float, ramp: float = 2.0, hop: float = 1.0, add: float = 1.0, multicast: bool = True,
         reduce: str = "chain", router: bool = True) -> Dict[str, Any]:
    """``x`` by ``y`` stops, ``stop_mm`` apart, one lane of ``bytes_per_clock`` each way between neighbours. ``ramp``: clocks from a router into its unit;
    ``add``: clocks a unit takes to add a passing sum."""
    return _part("mesh", name, x=x, y=y, bytes_per_clock=bytes_per_clock, stop_mm=stop_mm, ramp=ramp, hop=hop, add=add, multicast=multicast, reduce=reduce, router=router)


def bus(name: str, stops: int, *, bytes_per_clock: Union[float, Mapping[str, float]], length_mm: float, multicast: bool = True, latency: float = 1.0) -> Dict[str, Any]:
    """One set of wires every stop hears."""
    return _part("bus", name, stops=stops, bytes_per_clock=bytes_per_clock if isinstance(bytes_per_clock, (int, float)) else dict(bytes_per_clock), length_mm=length_mm,
                 multicast=multicast, latency=latency)


def link(name: str, bandwidth: Union[str, float], *, pj_per_bit: float, source: str, latency_ns: float = 0.0) -> Dict[str, Any]:
    """A boundary the pack cannot derive: a PHY, a bond, a TSV field. Everything that is staged through it pays its energy and shares its rate."""
    if not source or not source.strip():
        raise MachineError(f"{name}: a stated part needs its source")
    return _part("link", name, bandwidth=bandwidth, pj_per_bit=pj_per_bit, source=source, latency_ns=latency_ns)


# ---- deriving a part -----------------------------------------------------------------

def _scaling(node: int, unit: str = ""):
    """The routed 7 nm blocks where they exist, and 5 and 3 nm from them. ``unit``: mxu or vpu for that block's own ratios."""
    from vlsr import node_scaling
    try:
        plain = node_scaling.scaling(node)
    except ValueError as error:
        raise MachineError(str(error)) from None
    return plain if node == 45 else node_scaling.chained(node).unit(unit)


def _number(value, what, *, least=0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= least:
        raise MachineError(f"{what}: expected a number above {least:g}, got {value!r}")
    return float(value)


def _whole(value, what) -> int:
    if type(value) is not int or value < 1:
        raise MachineError(f"{what}: expected a positive whole number, got {value!r}")
    return value


def _bytes(value, what) -> float:
    from vlsr.spec import parse_bytes
    try:
        return _number(parse_bytes(value), what)
    except ValueError as error:
        raise MachineError(f"{what}: {error}") from None


TICKING = "Clock tree and flip-flops of the routed block with still data, charged every clock whether it works or not: nothing is gated."


def _clock_pj(profile, unit: int) -> float:
    """pJ a clock of one copy of the profile's matrix (0) or vector (1) unit with nothing to do."""
    u = profile["compute"][unit]
    return profile["powered_idle_w"][u["name"]] / (u["count"] * u["freq_ghz"]) * 1e3


def _derive_array(p, node, clock):
    from vlsr import node_scaling
    from vlsr.logic import logic_profile
    s = _scaling(node, "mxu")
    fmt = p["format"]
    if fmt not in ("int8", "bf16"):
        raise MachineError(f"{p['name']}: the pack has int8 and bf16 meshes, not {fmt!r}")
    if p["dataflow"] not in ("weight_stationary", "output_stationary", "input_stationary"):
        raise MachineError(f"{p['name']}: unknown dataflow {p['dataflow']!r}")
    rows, columns, count = _whole(p["rows"], f"{p['name']}.rows"), _whole(p["columns"], f"{p['name']}.columns"), _whole(p["count"], f"{p['name']}.count")
    try:
        profile = logic_profile("banked_45nm", array_count=1, matrix_rows=rows, matrix_columns={fmt: columns}, formats=(fmt,))
    except ValueError as error:
        raise MachineError(f"{p['name']}: {error}") from None
    got, ticking = profile["compute"][0], _clock_pj(profile, 0) * s.f("logic_idle")
    got = node_scaling.scale_logic(copy.deepcopy(got), s)
    routed = got["freq_ghz"]
    return {"name": p["name"], "kind": "systolic", "count": count, "shape": [rows, columns], "freq_ghz": clock, "clock_pj_per_cycle": ticking, "macs_per_pe_per_cycle": {fmt: 1}, "energy_pj_per_mac": {fmt: got["energy_pj_per_mac"][fmt]},
            "weight_load_pj_per_pe": {fmt: got["weight_load_pj_per_pe"][fmt]}, "accumulator_fmt": {fmt: "int32" if fmt == "int8" else "fp32"}, "dataflow": p["dataflow"],
            "fold_pipelining": p["folds"], "weight_load_rows_per_cycle": p["load_rows"], "weight_load_mode": "broadcast" if p["load_rows"] > 1 else "shift_chain",
            "wave_row_cycles_by_format": {"bf16": 3} if fmt == "bf16" else {}, "area_mm2": got["area_mm2"] * count, "leakage_w": got["leakage_w"] * count, "concurrent_with": p["beside"],
            "source": f"Gemmini mesh routed in NanGate45, composed to {rows} x {columns} (vlsr.logic), {node} nm by vlsr.node_scaling",
            "assumptions": {"freq_ghz": f"The clock is the user's: {clock:g} GHz. The routed 45 nm mesh closes at {routed:.3g} GHz.", "clock_pj_per_cycle": TICKING}}


def _derive_simd(p, node, clock):
    from vlsr import node_scaling
    from vlsr.logic import logic_profile
    s = _scaling(node, "vpu")
    profile = logic_profile("banked_45nm", array_count=1, matrix_rows=16)
    got = node_scaling.scale_logic(copy.deepcopy(profile["compute"][1]), s)
    bank = got["vector_rates"]["fma"]
    ticking = _clock_pj(profile, 1) * s.f("logic_idle") / bank
    lanes, count = _whole(p["lanes"], f"{p['name']}.lanes"), _whole(p["count"], f"{p['name']}.count")
    # The routed bank's instructions under the names the operations use. exp and rsqrt have no circuit in this bank: a polynomial of 8 FMAs (degree 7) and 4 Newton FMAs.
    energy, rate = got["energy_pj_per_vector_op"], got["vector_rates"]
    cost = {c: (energy[c], rate[c] / bank) for c in ("fma", "add", "mul", "compare", "div", "reduce", "max")}
    cost["convert"] = (energy["bf16_to_float"] + energy["float_to_bf16"]) / 2, 1.0
    cost["rotate"] = energy["mul"] + energy["fma"], 0.5
    cost["exp"] = 8 * energy["fma"], 1 / 8
    cost["rsqrt"] = 4 * energy["fma"], 1 / 4
    rates, pj = {}, {}
    for c, (e, r) in cost.items():
        rates[c], pj[c] = r * lanes, e
        for fmt, wide in p["packed"].items():
            rates[f"{c}:{fmt}"], pj[f"{c}:{fmt}"] = r * lanes * wide, e / wide
    return {"name": p["name"], "kind": "vector", "count": count, "freq_ghz": clock, "clock_pj_per_cycle": ticking * lanes, "flops_per_cycle": 2 * lanes, "vector_rates": rates, "energy_pj_per_vector_op": pj,
            "energy_pj_per_flop": energy["fma"] / 2, "executes": p["runs"], "area_mm2": got["area_mm2"] / bank * lanes * count, "leakage_w": got["leakage_w"] / bank * lanes * count,
            "concurrent_with": p["beside"], "source": f"Four-lane FP32 FPnew bank routed in NanGate45, {node} nm by vlsr.node_scaling",
            "assumptions": {"freq_ghz": f"The clock is the user's: {clock:g} GHz.", "clock_pj_per_cycle": TICKING, "vector_rates": "exp is eight FMAs and rsqrt four; the bank has no circuit for them.",
                            **({"energy_pj_per_vector_op": "Narrow formats share an FP32 lane's energy."} if p["packed"] else {})}}


def _macro(p, node) -> Dict[str, Any]:
    """The macro a memory was given, checked as a chip file's is, its period at the typical corner."""
    from vlsr.circuit_parts import BLOCKS, PartError, check
    if not p.get("macro"):
        return {}
    try:
        given = check({"parts": {"sram": p["macro"]}})["parts"]["sram"]
    except PartError as error:
        raise MachineError(f"{p['name']}.macro: {error}") from None
    if given["node"] != node:
        raise MachineError(f"{p['name']}.macro: {given['name']} is a {given['node']:g} nm part in a {node} nm machine. Move it with circuits.by_pitch or say why it may stay with circuits.as_is(..., node={node})")
    period = given.get("period_ns")
    return {**given, **({"period_ns": period["typical"] if isinstance(period, Mapping) else period} if period else {})}


def _derive_sram(p, node, clock):
    from vlsr import node_scaling
    from vlsr.fabric import process_node
    from vlsr.presets import tile_derivations as td
    name, count = p["name"], _whole(p["count"], f"{p['name']}.count")
    size, wanted = _bytes(p["size"], f"{name}.size"), _number(p["bytes_per_clock"], f"{name}.bytes_per_clock")
    macros = size / MACRO_BYTES
    if macros != int(macros):
        raise MachineError(f"{name}: {size:,.0f} B is not a whole number of 4 KiB macros; use registers below 4 KiB")
    given = _macro(p, node)
    macro_ghz = 1 / given["period_ns"] if "period_ns" in given else td.SRAM_CLOCK_GHZ
    word = WORD_BYTES * macro_ghz / clock                              # bytes one macro gives a machine clock
    active = math.ceil(wanted / word - 1e-9)
    if active > macros:
        raise MachineError(f"{name}: {wanted:g} bytes a clock at {clock:g} GHz need {active} macros at once ({WORD_BYTES} B every {1 / macro_ghz:g} ns each), "
                           f"and {size:,.0f} B have {macros:.0f}. Make it larger, slower or split it into more memories" +
                           ("" if given else f". Our macro takes {1 / macro_ghz:g} ns at every node: its timing is not scaled; give macro= a faster one with its source"))
    with node_scaling.use(node, chain=True):
        how = dict(capacity_bytes=int(size), port_bits_per_cycle=active * td.SRAM_WORD_BITS, process=process_node("freepdk45", name))
        denser = given["area_um2"] * size * 8e-6 / td.sram(False, **how)["fields"]["area_mm2"] if "area_um2" in given else 1.0
        got = td.sram(True, macro_area_scale=denser, **how)
    tree = got["htree"]                                                # its wires arrive at the node's energy (vlsr.package_wires)
    f, read, write = got["fields"], got["macro_pj_per_bit"]["read"], got["macro_pj_per_bit"]["write"]
    travel = tree["distribution_pj_per_bit"]
    if given:
        write = given.get("write_pj", write * given.get("energy_pj", read) / read)
        read = given.get("energy_pj", read)
        f = {**f, "leakage_w": given["leakage_w"] * size * 8 if "leakage_w" in given else f["leakage_w"], "latency_ns": given.get("latency_ns", f["latency_ns"])}
    return {"name": name, "capacity": size * count, "bandwidth": wanted * clock * 1e9 * count, "energy_pj_per_bit": read + travel, "write_energy_pj_per_bit": write + travel,
            "latency_ns": f["latency_ns"] + tree["distribution_latency_ns"], "write_latency_ns": tree["distribution_latency_ns"] + 1 / got["clock_ghz"], "area_mm2": f["area_mm2"] * count, "leakage_w": f["leakage_w"] * count,
            "technology": "sram", "stream_efficiency": 1.0, "random_access_efficiency": 1.0, "access_granularity_bytes": WORD_BYTES, "io_included": False, "location": "on_die",
            "source": (f"{given['name']} ({given['source']}), {size:,.0f} B" if given else f"{macros:.0f} OpenRAM macros of 4 KiB") + f" and {tree['length_mm']:.3g} mm of tree, each of {count}; {node} nm by vlsr.node_scaling",
            "assumptions": {**({"macro": "; ".join((*given.get("assumes", ()), "not stated and ours: " + (", ".join(k for k in ("energy_pj", "write_pj", "leakage_w", "area_um2", "period_ns") if k not in given) or "nothing")))} if given else {}), "random_access_efficiency": "Bank conflicts are not modelled."}}


def _derive_registers(p, node, clock):
    from vlsr.logic import logic_profile
    s = _scaling(node)
    name, count, size = p["name"], _whole(p["count"], f"{p['name']}.count"), _number(p["size"], f"{p['name']}.size")
    load = logic_profile("banked_45nm", array_count=1, matrix_rows=16)["compute"][0]["weight_load_pj_per_pe"]["int8"] / 8 * s.f("logic_energy")
    bits = size * 8 * count
    return {"name": name, "capacity": size * count, "bandwidth": _number(p["bytes_per_clock"], f"{name}.bytes_per_clock") * clock * 1e9 * count, "energy_pj_per_bit": load, "write_energy_pj_per_bit": load,
            "latency_ns": 0.0, "write_latency_ns": 0.0, "area_mm2": bits * FLOP_UM2 / PLACED * 1e-6 * s.f("logic_area"), "leakage_w": bits * FLOP_LEAK_W * s.f("leakage"),
            "technology": "registers", "stream_efficiency": 1.0, "random_access_efficiency": 1.0, "access_granularity_bytes": 1, "io_included": False, "location": "on_die",
            "source": f"Weight register of the routed mesh; DFF_X1 area and leakage; {node} nm by vlsr.node_scaling",
            "assumptions": {"energy_pj_per_bit": "A read costs what a write does. The bank's multiplexer is not laid out."}}


def _wire(length_mm: float, node: int):
    """pJ a bit and leakage a lane of a repeated wire of this length."""
    from silicon.links import characterize_link
    s = _scaling(node)
    got = characterize_link("wire", "45nm", "wire_2d", length_mm=length_mm, layer="M7")
    return got.energy_pj_per_bit * s.f("wire_energy"), got.leakage_w_per_lane * s.f("leakage"), got.latency_ns or 0.0


def _derive_mesh(p, node, clock):
    from vlsr.circuit_options import load_library
    s = _scaling(node)
    x, y, wide = _whole(p["x"], f"{p['name']}.x"), _whole(p["y"], f"{p['name']}.y"), _number(p["bytes_per_clock"], f"{p['name']}.bytes_per_clock")
    pj, leak, _ = _wire(_number(p["stop_mm"], f"{p['name']}.stop_mm"), node)
    hop = load_library()["by_id"]["noc.router_hop"]["cost"]
    flits = wide / 8
    routers = x * y if p["router"] else 0
    lanes = 2 * ((x - 1) * y + (y - 1) * x) or 1
    return {"name": p["name"], "capacity": 1, "bandwidth": lanes * wide * clock * 1e9, "energy_pj_per_bit": pj + (hop["gated"]["fj_per_payload_bit"] / 1000 * s.f("logic_energy") if routers else 0.0),
            "latency_ns": 0.0, "write_latency_ns": 0.0, "area_mm2": routers * flits * hop["gated"]["area_um2"] * 1e-6 * s.f("logic_area"),
            "leakage_w": lanes * wide * 8 * leak + routers * flits * hop["ungated"]["leak_uw"] * 1e-6 * s.f("leakage"), "technology": "wires", "stream_efficiency": 1.0, "random_access_efficiency": 1.0,
            "access_granularity_bytes": 1, "io_included": True, "location": "on_die",
            "source": f"{p['stop_mm']:g} mm of repeated M7 a hop (silicon.links)" + (" and the routed five-port router, clock gated, by its width" if routers else "") + f"; {node} nm by vlsr.node_scaling",
            "assumptions": {"bandwidth": "All lanes together; a byte counts once for every hop."}}


def _derive_bus(p, node, clock):
    wide = p["bytes_per_clock"]
    total = sum(wide.values()) if isinstance(wide, Mapping) else _number(wide, f"{p['name']}.bytes_per_clock")
    pj, leak, _ = _wire(_number(p["length_mm"], f"{p['name']}.length_mm"), node)
    return {"name": p["name"], "capacity": 1, "bandwidth": total * clock * 1e9, "energy_pj_per_bit": pj, "latency_ns": 0.0, "write_latency_ns": 0.0, "area_mm2": 0.0,
            "leakage_w": total * 8 * leak, "technology": "wires", "stream_efficiency": 1.0, "random_access_efficiency": 1.0, "access_granularity_bytes": 1, "io_included": True, "location": "on_die",
            "source": f"{p['length_mm']:g} mm of repeated M7 (silicon.links), {node} nm by vlsr.node_scaling", "assumptions": {"area_mm2": "Wires over logic take no cell area."}}


def _derive_dram(p, node, clock):
    from vlsr.spec import parse_bandwidth
    return {"name": p["name"], "capacity": _bytes(p["size"], f"{p['name']}.size"), "bandwidth": _number(parse_bandwidth(p["bandwidth"]), f"{p['name']}.bandwidth"), "energy_pj_per_bit": p["pj_per_bit"],
            "latency_ns": p["latency_ns"], "write_latency_ns": p["latency_ns"], "leakage_w": p["standby_w"], "area_mm2": 0.0, "technology": "dram", "stream_efficiency": p["streaming"],
            "random_access_efficiency": p["random"], "access_granularity_bytes": p["granule"], "io_included": True, "location": "package_25d", "source": p["source"]}


def _derive_link(p, node, clock):
    from vlsr.spec import parse_bandwidth
    return {"name": p["name"], "capacity": 1, "bandwidth": _number(parse_bandwidth(p["bandwidth"]), f"{p['name']}.bandwidth"), "energy_pj_per_bit": p["pj_per_bit"], "latency_ns": p["latency_ns"],
            "write_latency_ns": p["latency_ns"], "leakage_w": 0.0, "area_mm2": 0.0, "technology": "wires", "stream_efficiency": 1.0, "random_access_efficiency": 1.0, "access_granularity_bytes": 1,
            "io_included": True, "location": "on_die", "source": p["source"]}


UNITS = {"array": _derive_array, "simd": _derive_simd}
MEMORIES = {"sram": _derive_sram, "registers": _derive_registers, "dram": _derive_dram}
WIRES = {"mesh": _derive_mesh, "bus": _derive_bus, "link": _derive_link}
ADDITIVE = ("area_mm2", "leakage_w")


# ---- the machine ---------------------------------------------------------------------

def machine(name: str, *, node: int, clock_ghz: float, parts: Sequence[Mapping[str, Any]], area_mm2: Optional[float] = None, operations: str = "in order", source: str = "", _meta: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The parts as a chip dict. ``area_mm2``: the die, checked against what is on it. ``operations``: ``"in order"``, or ``"dataflow"``: an operation starts as
    soon as its tensors are ready, beside others on units that name each other in ``beside``; a shared port's whole load is then a floor under the step."""
    clock = _number(clock_ghz, "clock_ghz")
    seen: Dict[str, Mapping[str, Any]] = {}
    for p in parts:
        if p["name"] in seen:
            raise MachineError(f"two parts are called {p['name']!r}")
        seen[p["name"]] = p
    units = [UNITS[p["part"]](p, node, clock) for p in parts if p["part"] in UNITS]
    if not units:
        raise MachineError("a machine needs a unit: array() or simd()")
    for u in units:
        if missing := set(u["concurrent_with"]) - {v["name"] for v in units}:
            raise MachineError(f"{u['name']}.beside names {', '.join(sorted(missing))}, which is not a unit")
        for other in u["concurrent_with"]:                     # beside is mutual
            peer = next(v for v in units if v["name"] == other)
            if u["name"] not in peer["concurrent_with"]:
                peer["concurrent_with"] = [*peer["concurrent_with"], u["name"]]
    if not any("vector" in (u.get("executes") or ()) for u in units):
        raise MachineError("nothing runs element operations (norms, softmax, additions): add a simd() part")
    meta = copy.deepcopy(dict(_meta or {}))
    book = meta.setdefault("nests", {})
    book.pop("at", None)
    levels, nets, allowed, memory = {}, {}, {}, []
    stores = [p for p in parts if p["part"] in MEMORIES]
    if not any(p.get("resident") for p in stores):
        raise MachineError("no memory lets a tensor live in it: give one resident=[...]")
    for p in sorted(parts, key=lambda p: p["part"] in WIRES):  # stores first, nearest first as they are written; wires carry bytes and hold none
        if p["part"] in UNITS:
            continue
        r = {**MEMORIES, **WIRES}[p["part"]](p, node, clock)
        through = list(p.get("through") or ())
        for t in through:
            if t not in seen or seen[t]["part"] in UNITS:
                raise MachineError(f"{p['name']}.through names {t!r}, which is not a memory or a wire of this machine")
        r["staged_through"] = through
        r["scope"] = "per_chip"
        if p["part"] in WIRES:
            r["staging_access"] = "fill"
        memory.append(r)
        allowed[p["name"]] = list(p.get("resident") or ())
        if p["part"] in MEMORIES:
            levels[p["name"]] = {"instances": p.get("count", 1), "overlap": p.get("overlap", "tile")}
            if p.get("workspace") is not None:
                free = _bytes(p["workspace"], f"{p['name']}.workspace")
                if free > _bytes(p["size"], f"{p['name']}.size"):
                    raise MachineError(f"{p['name']}: a workspace of {free:,.0f} B does not fit in {p['size']}")
                levels[p["name"]]["workspace_bytes"] = free
        elif p["part"] == "mesh":
            nets[p["name"]] = {"kind": "line", "shape": {"x": p["x"], "y": p["y"]}, "width": p["bytes_per_clock"], "hop": p["hop"], "ramp": p["ramp"], "add": p["add"],
                               "multicast": p["multicast"], "reduce": p["reduce"], "level": p["name"]}
        elif p["part"] == "bus":
            nets[p["name"]] = {"kind": "bus", "shape": {"x": p["stops"]}, "width": p["bytes_per_clock"], "multicast": p["multicast"], "latency": p["latency"], "level": p["name"]}
    memory = _nearest_first(memory)
    for p in stores:                                           # the planner leaves a workspace free for tiles
        if p.get("workspace") is None or not p.get("resident"):
            continue
        r, free = next(r for r in memory if r["name"] == p["name"]), int(levels[p["name"]]["workspace_bytes"] * p.get("count", 1))
        outer = next((m for m in reversed(memory) if p["name"] in m["staged_through"]), None)
        if outer is not None:
            outer["staging_buffer_bytes"] = {**outer.get("staging_buffer_bytes", {}), p["name"]: free}
        else:                                                  # nothing is staged through it, so the engine has no reservation to make: tensors see the rest
            r["capacity"] -= free
            r["assumptions"]["capacity"] = f"{free:,} B more are the workspace of the nests."
    book["levels"], book["networks"] = levels, nets
    for p in parts:
        if p.get("at") is not None:
            if p["at"] not in {q["name"] for q in stores}:
                raise MachineError(f"{p['name']}.at names {p['at']!r}, which is not a memory of this machine")
            book.setdefault("at", {})[p["name"]] = p["at"]
    meta.setdefault("residency", {})["allowed_classes"] = {**allowed, **(meta.get("residency", {}).get("allowed_classes") or {})}
    meta["residency"]["allowed_classes"] = {k: v for k, v in meta["residency"]["allowed_classes"].items() if k in allowed}
    used = sum(r["area_mm2"] for r in (*units, *memory))
    if area_mm2 is not None and used > area_mm2:
        big = sorted((*units, *memory), key=lambda r: -r["area_mm2"])[:3]
        largest = ", ".join(f"{r['name']} {r['area_mm2']:,.0f}" for r in big)
        raise MachineError(f"{name}: the parts take {used:,.0f} mm2 and the die has {area_mm2:,.0f} ({largest})")
    if operations not in ("in order", "dataflow"):
        raise MachineError(f"operations: 'in order' or 'dataflow', not {operations!r}")
    meta.pop("kernel_concurrency", None)
    if operations == "dataflow":
        free = [u["name"] for u in units if u["concurrent_with"]]
        if len(free) < 2:
            raise MachineError("operations='dataflow' needs units that may run beside each other: name them in beside=[...]")
        meta["kernel_concurrency"] = {"units": free, "dependencies": "dataflow", "shared_bandwidth": "floor"}
    meta["parts"] = {"node": node, "clock_ghz": clock, "area_mm2": area_mm2, "operations": operations, "source": source, "recipes": [copy.deepcopy(dict(p)) for p in parts]}
    dram_on_package = any(p["part"] == "dram" for p in parts)
    return {"name": name, "tech": "", "compute": units, "memory": memory, "links": {}, "package": {"kind": "2.5d" if dram_on_package else "2d", "area_mm2": area_mm2 or used},
            "fusion": {"patterns": ["split"], "overlap": {**{k: True for k in OVERLAP}, "split": "tiled"}, "source": "Kernels are not fused unless an idea says so; parts of one split product run together."},
            "system": {"chips": 1}, "source": source or "vlsr.ideas.machine", "meta": meta}


def _nearest_first(memory: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The planner fills memories in order. One that others are staged through is nearer than they are; wires hold nothing."""
    depth = {}

    def deep(name, active=()):
        if name in active:
            raise MachineError(f"{' -> '.join((*active, name))}: a memory cannot be staged through itself")
        if name not in depth:
            r = next(r for r in memory if r["name"] == name)
            depth[name] = 1 + max((deep(t, (*active, name)) for t in r["staged_through"]), default=0)
        return depth[name]

    for r in memory:
        deep(r["name"])
    return sorted(memory, key=lambda r: (depth[r["name"]], r["technology"] == "wires"))


def _rebuild(chip: Mapping[str, Any], recipes, **changed) -> Dict[str, Any]:
    hw = hardware(chip)
    known = hw["meta"]["parts"]
    meta = {k: v for k, v in hw["meta"].items() if k != "parts"}
    args = {k: changed.get(k, known[k]) for k in ("node", "clock_ghz", "area_mm2", "operations", "source")}
    out = machine(hw["name"], parts=recipes, _meta=meta, **args)
    for key in ("fusion", "system", "source"):
        out[key] = hw[key]
    return with_hardware(chip, out)


def _recipes(chip) -> Optional[List[Dict[str, Any]]]:
    if "chip" in chip and "base" in chip:
        return None
    known = (hardware(chip).get("meta") or {}).get("parts")
    return copy.deepcopy(known["recipes"]) if known else None


def _bookings(hw, name: str) -> List[str]:
    """What still refers to a part."""
    out = [f"the nest for {r['ops']!r}" for r in hw.get("meta", {}).get("nests", {}).get("rules", ()) if r.get("unit") == name or any(name in (e["level"], e.get("via")) for e in r["nest"])]
    out += [f"{m['name']}.through" for m in hw.get("memory", ()) if name in (m.get("staged_through") or ())]
    return out + [f"{u['name']}.beside" for u in hw.get("compute", ()) if name in (u.get("concurrent_with") or ())]


# ---- verbs ---------------------------------------------------------------------------

def resize(chip: Mapping[str, Any], name: str, **to: Any) -> Dict[str, Any]:
    """Change a part. Of a ``machine``: any field of its recipe (``size``, ``count``, ``bytes_per_clock``, ``rows``, ...), or ``machine`` itself (``node``,
    ``clock_ghz``, ``area_mm2``, ``operations``). Of a chip spec: a field by its path, such as ``resize(chip, "compute.arrays", count=16)``. Of a preset whose numbers are typed:
    ``count``, ``shape``, ``size`` and ``bandwidth``; the rest follows by the pack's own ratio between the two sizes."""
    if not to:
        raise MachineError("say what to change, such as size='64MiB'")
    if "chip" in chip and "base" in chip:
        out = copy.deepcopy(dict(chip))
        at = out
        for key in name.split("."):
            at = at.setdefault(key, {})
            if not isinstance(at, dict):
                at = None
                break
        if at is None:
            raise MachineError(f"{name}: the chip spec states {name!r} as one value; name the field above it")
        at.update(to)
        from vlsr.chipspec import compile_chip
        compile_chip(out)                                      # its own checks, which name the field and what it takes
        return out
    recipes = _recipes(chip)
    if recipes is None:
        return _resize_typed(chip, name, to)
    if name == "machine":
        if extra := set(to) - {"node", "clock_ghz", "area_mm2", "operations"}:
            raise MachineError(f"machine has node, clock_ghz, area_mm2 and operations, not {', '.join(sorted(extra))}")
        return _rebuild(chip, recipes, **to)
    p = row(recipes, name, "part")
    maker = {"array": array, "simd": simd, "sram": sram, "registers": registers, "dram": dram, "mesh": mesh, "bus": bus, "link": link}[p["part"]]
    import inspect
    fields = [f for f in inspect.signature(maker).parameters if f != "name"]
    names = {"bytes_each": "size"} if p["part"] == "registers" else {}
    if extra := set(to) - set(fields) - set(names.values()):
        raise MachineError(f"{name} is made by {p['part']}(), which has {', '.join(fields)}, not {', '.join(sorted(extra))}")
    p.update({names.get(k, k): v for k, v in to.items()})
    return _rebuild(chip, recipes)


def _resize_typed(chip, name, to) -> Dict[str, Any]:
    from vlsr.spec import parse_bandwidth, parse_bytes
    hw = hardware(chip)
    unit = next((u for u in hw.get("compute", ()) if u["name"] == name), None)
    if unit is not None:
        if extra := set(to) - {"count", "shape"}:
            raise MachineError(f"{name} states its own numbers; count and shape can change, not {', '.join(sorted(extra))}")
        before = unit.get("count", 1) * math.prod((unit.get("shape") or [1])[:2])
        unit.update(to)
        ratio = unit.get("count", 1) * math.prod((unit.get("shape") or [1])[:2]) / before
        for key in ADDITIVE:
            if unit.get(key):
                unit[key] *= ratio
        if ratio != 1:
            unit.setdefault("assumptions", {})["count"] = f"Resized by the user, {ratio:g} times the multipliers; area and leakage go with them."
        return with_hardware(chip, hw)
    m = row(hw.get("memory"), name, "memory or unit")
    if extra := set(to) - {"size", "bandwidth"}:
        raise MachineError(f"{name} states its own numbers; size and bandwidth can change, not {', '.join(sorted(extra))}")
    key = "capacity" if "capacity" in m else "capacity_bytes"
    if "bandwidth" in to:
        m["bandwidth" if "bandwidth" in m else "bandwidth_bytes_per_s"] = parse_bandwidth(to["bandwidth"])
    if "size" in to:
        old, new = parse_bytes(m[key]), parse_bytes(to["size"])
        m[key] = to["size"]
        if new != old and m.get("technology") == "sram":
            a, b = (_sram_shape(size) for size in (old, new))
            for field, ratio in (("energy_pj_per_bit", b["pj"] / a["pj"]), ("write_energy_pj_per_bit", b["pj"] / a["pj"]), ("area_mm2", new / old), ("leakage_w", new / old),
                                 ("latency_ns", b["ns"] / a["ns"]), ("write_latency_ns", b["ns"] / a["ns"])):
                if m.get(field):
                    m[field] *= ratio
            m.setdefault("assumptions", {})["capacity"] = (f"Resized by the user from {old:g} B. Energy a bit and latency moved by the ratio of two SRAMs of the process pack "
                                                           f"({b['pj'] / a['pj']:.3f} and {b['ns'] / a['ns']:.3f}), area and leakage by the bytes.")
    return with_hardware(chip, hw)


def _sram_shape(size: float) -> Dict[str, float]:
    whole = max(1, round(size / MACRO_BYTES)) * MACRO_BYTES
    got = _derive_sram({"name": "sram", "count": 1, "size": whole, "bytes_per_clock": WORD_BYTES}, 45, 0.5)
    return {"pj": got["energy_pj_per_bit"], "ns": got["latency_ns"]}


def add(chip: Mapping[str, Any], part: Mapping[str, Any], *, through: Optional[Sequence[str]] = None, inside: Sequence[str] = ()) -> Dict[str, Any]:
    """One more part. ``through``: the memories and wires its bytes pass on the way to a unit. ``inside``: memories that are now staged through it."""
    recipes = _recipes(chip)
    if recipes is None:
        return _add_typed(chip, part, through, inside)
    if any(p["name"] == part["name"] for p in recipes):
        raise MachineError(f"there already is a part {part['name']!r}")
    p = copy.deepcopy(dict(part))
    if through is not None:
        p["through"] = list(through)
    for other in inside:
        q = row(recipes, other, "part")
        q["through"] = [*(q.get("through") or ()), p["name"]]
    return _rebuild(chip, [*recipes, p])


def _add_typed(chip, part, through, inside):
    """On a preset: the part is derived at 45 nm unless the preset names a node of the pack, and says so."""
    hw = hardware(chip)
    if any(r["name"] == part["name"] for r in (*hw.get("compute", ()), *hw.get("memory", ()))):
        raise MachineError(f"there already is a part {part['name']!r}")
    clock = max(u.get("freq_ghz") or 0 for u in hw["compute"])
    node = hw.get("meta", {}).get("node_nm", 45)
    if part["part"] in UNITS:
        hw["compute"].append(UNITS[part["part"]](part, node, clock))
        return with_hardware(chip, hw)
    r = {**MEMORIES, **WIRES}[part["part"]](part, node, clock)
    board = hw.get("package") or {}
    if board.get("static_power_w") is not None and r.get("leakage_w"):       # the vendor states one figure for the whole board: the new part adds to it
        hw["package"] = {**board, "static_power_w": board["static_power_w"] + r["leakage_w"]}
        r["source"] += f"; its {r['leakage_w']:.3g} W of leakage is in package.static_power_w"
        r["leakage_w"] = 0.0
    r["staged_through"] = list(through if through is not None else part.get("through") or ())
    r["scope"] = "per_chip"
    book = hw.setdefault("meta", {}).setdefault("nests", {})
    if part["part"] in WIRES:
        r["staging_access"] = "fill"
        if part["part"] != "link":
            made = machine("x", node=node, clock_ghz=clock, parts=[simd("u", 1), sram("s", 4096, bytes_per_clock=1, resident=["activation"]), part])
            book.setdefault("networks", {}).update(made["meta"]["nests"]["networks"])
    else:
        book.setdefault("levels", {})[part["name"]] = {"instances": part.get("count", 1), "overlap": part.get("overlap", "tile")}
    hw.setdefault("meta", {}).setdefault("residency", {}).setdefault("allowed_classes", {})[part["name"]] = list(part.get("resident") or ())
    names = [m["name"] for m in hw["memory"]]
    first = min((names.index(m) for m in inside), default=len(names))
    for m in inside:
        q = row(hw["memory"], m, "memory")
        q["staged_through"] = [*(q.get("staged_through") or ()), part["name"]]
    if part["part"] in WIRES:
        first = len(names)
    hw["memory"].insert(first, r)
    if first == 0 and len(names):
        hw["memory"][1]["staged_through"] = hw["memory"][1].get("staged_through") or []
    return with_hardware(chip, hw)


def remove(chip: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """Take a part out. Refused while a nest or another part still uses it; the planner then finds the tensors that lived there a new home, or says none fits."""
    if "chip" in chip and "base" in chip:
        raise MachineError("a chip spec has fixed parts; resize them, or write the machine with vlsr.ideas.machine")
    hw = hardware(chip)
    recipes = _recipes(chip)
    row([*hw.get("compute", ()), *hw.get("memory", ())], name, "part")
    if users := [u for u in _bookings(hw, name) if not u.endswith((".through", ".beside"))]:
        raise MachineError(f"{name} is still used by {', '.join(users)}")
    if recipes is not None:
        kept = [p for p in recipes if p["name"] != name]
        for p in kept:
            for key in ("through", "beside"):
                if key in p:
                    p[key] = [t for t in p[key] if t != name]
        return _rebuild(chip, kept)
    hw["compute"] = [u for u in hw["compute"] if u["name"] != name]
    hw["memory"] = [m for m in hw["memory"] if m["name"] != name]
    for u in hw["compute"]:
        if name in (u.get("concurrent_with") or ()):
            u["concurrent_with"] = [t for t in u["concurrent_with"] if t != name]
    for m in hw["memory"]:
        if name in (m.get("staged_through") or ()):
            m["staged_through"] = [t for t in m["staged_through"] if t != name]
    hw.get("meta", {}).get("residency", {}).get("allowed_classes", {}).pop(name, None)
    return with_hardware(chip, hw)


def parts_table(chip: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What every part came out as, and where the numbers are from."""
    hw = hardware(chip)
    out = []
    for r in (*hw.get("compute", ()), *hw.get("memory", ())):
        unit = r in (hw.get("compute") or ())
        energy = r.get("energy_pj_per_mac") or r.get("energy_pj_per_flop") if unit else r.get("energy_pj_per_bit")
        out.append({"part": r["name"], "kind": r.get("kind") if unit else r.get("technology"), "count": r.get("count") if unit else hw.get("meta", {}).get("nests", {}).get("levels", {}).get(r["name"], {}).get("instances", 1),
                    "area_mm2": r.get("area_mm2"), "leakage_w": r.get("leakage_w"), "clock_w": r.get("clock_pj_per_cycle", 0.0) * r["freq_ghz"] * r["count"] * 1e-3 if unit and r.get("freq_ghz") else None, "energy_pj": next(iter(energy.values())) if isinstance(energy, Mapping) else energy,
                    "energy_per": ("MAC" if r.get("energy_pj_per_mac") else "FLOP") if unit else "bit", "bytes": None if unit else r.get("capacity", r.get("capacity_bytes")),
                    "bytes_per_s": None if unit else r.get("bandwidth", r.get("bandwidth_bytes_per_s")), "latency_ns": None if unit else r.get("latency_ns"), "source": r.get("source")})
    return out

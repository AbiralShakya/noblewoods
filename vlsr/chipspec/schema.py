"""The chip spec's fields as data, for editors: per base kind, each field's path, type, allowed values, what the
base gives by default, whether its values are characterized (and by what file) or free, and what it does.

This sits beside the compiler (vlsr.chipspec) and is held to it by tests/test_chipspec_schema.py: every field
listed here compiles with each of its listed values, and every key the compiler accepts is listed. Characterized
choices are read from the files that characterize them (data/ch4_hand_022.json, the packaging designs), not typed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from vlsr.chipspec import HERE, REPO, _base_path, load_spec


def _hand():
    return json.loads((HERE / "data/ch4_hand_022.json").read_text())


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _nodes():
    from vlsr.chipspec import NODE_NM
    return list(NODE_NM)


def _thermal_modes():
    from vlsr.chipspec import THERMAL_MODES
    return THERMAL_MODES


def _accuracy():
    from vlsr.accuracy import OPTIONS
    return OPTIONS


def _excludable():
    from vlsr.evaluate import EXCLUDABLE_TERMS
    return list(EXCLUDABLE_TERMS)


def _design_defaults(base: Path) -> Dict[str, Any]:
    from vlsr.spec import load_yaml
    hw = load_yaml(base)["hardware"]
    hbm = next((t for t in hw.get("tiers", []) if t.get("name") == "hbm"), {})
    die = (hw.get("dies") or [{}])[0]
    return {"compute.arrays.count": (hw.get("logic") or {}).get("array_count"),
            "memory.hbm.stacks": hbm.get("instances"), "memory.hbm.generation": hbm.get("technology"),
            "floorplan.controller_length_mm": die.get("controller_length_mm"), "package.kind": base.stem}


def _preset_defaults(hw: dict) -> Dict[str, Any]:
    lvl = next((m for m in hw.get("memory", []) if m.get("name") in ("hbm", "hbm3", "hbm3e")), {})
    units = hw.get("compute") or []
    return {"die.clock_ghz": sorted({u.get("freq_ghz") for u in units if u.get("freq_ghz") is not None}),
            "compute.arrays.count": sorted({u.get("count") for u in units if u.get("count") is not None}),
            "memory.hbm.bandwidth": lvl.get("bandwidth"), "memory.hbm.capacity": lvl.get("capacity"),
            "memory.hbm.stream_efficiency": lvl.get("stream_efficiency")}


# Field statuses: characterized = our own routed/simulated measurement of the block; published = a value from a
# peer-reviewed paper, a standard or a vendor disclosure, with its citation in the source; derived = a hand
# derivation, fit, bridge or scaling of characterized or published values; assumption = a labelled design input;
# free = a knob with no evidence attached.
STATUSES = ("characterized", "published", "derived", "assumption", "free")

# Sources whose numbers are hand derivations, fits, bridged or scaled values (not a routed/simulated measurement of
# the block itself): a field drawing on one of them may not carry status "characterized".
DERIVED_SOURCES = ("vlsr/chipspec/data/ch4_hand_022.json", "vlsr/chipspec/data/ch4_exp_unit.json",
                   "physical/power/vdd_fit.json", "vlsr.node_scaling", "vlsr/bus_clock.py", "vlsr/hbm_knobs.py")


def F(path, type_, desc, *, choices=None, status="free", source=None, default=None, fixed=False, unit=None):
    return {"path": path, "type": type_, "description": desc, "choices": choices, "status": status,
            "source": source, "default": default, "fixed": fixed, "unit": unit}


def design_fields(base: Path) -> List[dict]:
    hand = _hand()
    rows = sorted(hand["broadcast"]["area_mm2_per_array"], key=int)
    pk = sorted(p.stem for p in base.parent.glob("*.yaml"))
    d = _design_defaults(base)
    src_hand = "vlsr/chipspec/data/ch4_hand_022.json"
    return [
        F("process.node", "choice", "Process node: nangate45 (45) is the routed design library; 7, 5 and 3 nm scale its "
          "blocks predictively (vlsr.node_scaling), so their numbers are predictions, not characterizations; "
          "7 nm uses our routed ASAP7 blocks and ASAP7 circuit port directly where they exist.",
          choices=["derived", "nangate45", *[n for n in _nodes() if n != 45]], status="derived",
          source="the design base's routed library; vlsr.node_scaling for 7, 5, 3 nm", default="derived"),
        F("clock.basis", "choice", "iso_45: every node runs at the 45 nm routed clock (default). asap7_signoff (7 nm "
          "only): each block's 45 nm period x its routed ASAP7 sign-off ratio (meshes 0.85-0.88x, FPnew lane 0.88x: "
          "period less worst setup slack), one shared clock set by the slowest block; SRAM and controller periods "
          "kept at 45 nm. asap5_estimate (5 nm, with accuracy.node_chain: asap5): 0.67 of those periods, an assumption.", choices=["iso_45", "asap7_signoff", "asap5_estimate"], status="derived",
          source="data/process_nodes/asap7.json routes; asap7_replay.json freepdk45_control", default="iso_45"),
        F("die.area_mm2", "fixed", "Derived from the floorplan.", fixed=True, default="derived"),
        F("die.clock_ghz", "fixed", "Set by the routed critical path.", fixed=True, default="derived"),
        F("compute.arrays.count", "int", "Number of Gemmini systolic arrays (each the routed array block).",
          default=d["compute.arrays.count"], status="assumption", unit="arrays"),
        F("compute.arrays.shape", "mapping", "[rows, columns] of the int8 mesh, powers of two from 16 to 256 (bf16 has half the "
          "columns), composed from the routed 8x8 blocks; derived is the base's routed 64x64.",
          default="derived", status="derived", source="vlsr/array_design.py"),
        F("compute.arrays.dataflow", "choice", "What each multiplier holds: its weight, or its running sum.",
          choices=["derived", "weight_stationary", "output_stationary"], default="derived", status="derived",
          source="vlsr/array_design.py"),
        F("compute.arrays.bus_bytes_per_cycle", "int", "Hold the controller-to-bank bus at this intake; derived sizes it to the "
          "arrays' weight ports.", default="derived", status="assumption", source="vlsr/array_design.py", unit="bytes per cycle"),
        F("compute.arrays.weight_load.buffer", "choice", "pipelined: two weight registers, folds back to back. double: two "
          "registers, the mesh drains every fold. single: one register, load then compute then drain.",
          choices=["derived", "pipelined", "double", "single"], default="derived", status="derived",
          source="vlsr/array_design.py"),
        F("compute.arrays.format", "fixed", "Operand formats, fixed by the routed array macro.", fixed=True,
          default="derived", status="characterized", source=_rel(base)),
        F("compute.arrays.weight_load.rows_per_cycle", "choice",
          "Rows of stationary weights written per cycle by the broadcast write path.",
          choices=[int(r) for r in rows], status="derived", source=src_hand, default="derived"),
        F("compute.arrays.weight_load.mode", "choice", "Weight write path (shift_chain, with rows_per_cycle: 1, is Gemmini's "
          "own).", choices=["broadcast"],
          status="derived", source=src_hand, default="broadcast"),
        F("compute.arrays.sums_in", "choice", "SRAM that may hold partial sums: beside the arrays only, or also the shared one. A mapping {memory: shared, clocks, pj_per_bit, bytes_per_clock} states "
          "what that path costs; no layout of it exists. Left out: AccelForge takes the faster one and the path is free, as in every published number.", choices=["beside", "shared"], status="assumption", source="vlsr/mappers/sum_home.py"),
        F("compute.arrays.fold", "choice", "Fold pipelining of the array's output reduction.",
          choices=["derived", "pipelined"], default="derived"),
        F("compute.arrays.accumulator", "choice", "Accumulator circuit; 'hand' adds the hand-designed accumulator.",
          choices=["derived", "hand"], status="derived", source=src_hand, default="derived"),
        F("compute.vector.lanes", "int", "FPnew vector lanes over the die, in whole banks of 128.",
          default=128, status="assumption", unit="lanes (multiple of 128)"),
        F("compute.vector.dividers", "fixed", "One iterative divide/sqrt unit per two lanes (the FPnew bank).",
          fixed=True, default="derived"),
        F("compute.vector.banks_per_array", "int", "Copies of each array's vector bank (the logic generator's "
          "vector_banks_per_array): lanes, dividers, area and leakage scale with it.", default=1,
          status="assumption", unit="banks per array"),
        F("compute.special_units.pipelined_divider.count", "int", "Pipelined fp32 dividers beside the vector lanes "
          "(vlsr.vector_circuits), routed at 45 nm and characterized on Qwen4 decode operands; omit for the FPnew "
          "bank's own iterative divide/sqrt units.", status="characterized",
          source="vlsr/chipspec/data/circuits.json", default=None, unit="dividers over the die"),
        F("compute.special_units.port_converters.count", "int", "Operand-port format converters beside the vector "
          "lanes (vlsr.vector_circuits), routed at 45 nm and characterized on Qwen4 decode operands; omit to run "
          "casts on the lanes.", status="characterized", source="vlsr/chipspec/data/circuits.json", default=None,
          unit="converters over the die"),
        F("compute.special_units.exp_unit", "choice", "The exp unit on every vector lane: a synthesized (not routed) "
          "netlist's zero-delay energy x a bridge factor to the routed FPnew multiply, plus estimated pipeline "
          "registers (bit-exact on 28,146 cases).",
          choices=[None, "measured"], status="derived", source="vlsr/chipspec/data/ch4_exp_unit.json",
          default=None),
        F("compute.special_units.sfu", "choice", "The measured special-function unit: pipelined fp32 reciprocal and "
          "reciprocal square root (table interpolation, 12.8 good bits), one per FPnew bank, beside its lanes and "
          "divider; sigmoid/SiLU reciprocals and norm rsqrts run on it, true divisions stay on the divider.",
          choices=[None, "measured"], status="characterized", source="vlsr/chipspec/data/sfu.json",
          default=None),
        F("memory.sram", "fixed", "SRAM tiers are set by the base; change them with overrides.", fixed=True,
          default="derived"),
        F("memory.hbm.generation", "choice", "HBM generation of the base's tier: organization, pin rate and timings from "
          "JEDEC (JESD235C / JESD238A / JESD270-4), device energy from the Ayna HBM power model (CMU-SAFARI "
          "HBM-Power via Ramulator 2.1).",
          choices=["derived", str(d["memory.hbm.generation"])], status="published",
          source=f"{_rel(base)}; JEDEC JESD270-4; vlsr/backends/ramulator_data/hbm3.json (Ayna)",
          default="derived"),
        F("memory.hbm.stacks", "int", "HBM stacks on the package.", default=d["memory.hbm.stacks"],
          status="assumption", unit="stacks"),
        F("memory.hbm.pin_rate_gbps", "float", "HBM4 data rate of one pin. With memory.hbm.timing: ramulator, a rate the stored runs do not hold "
          "is run in the installed Ramulator, once. The package wires must carry it too, or the chip is refused.", default="derived",
          status="assumption", unit="Gb/s", source="vlsr/hbm4_live.py"),
        F("memory.hbm.stack_dice", "choice", "DRAM dice in an HBM4 stack: capacity, stack IDs and the length of a refresh follow.",
          choices=["derived", 4, 8, 12, 16], default="derived", status="assumption", unit="dice", source="JESD270-4A Table 108, as Ramulator 2.1 transcribes it"),
        F("memory.hbm.die_gibit", "choice", "Capacity of one HBM4 DRAM die.", choices=["derived", 24, 32], default="derived",
          status="assumption", unit="Gibit", source="JESD270-4A Table 108, as Ramulator 2.1 transcribes it"),
        F("memory.hbm.bank_mapping", "choice", "Stacked HBM only: which stack each bank's data lives in "
          "(vlsr.stacked_delivery): interleaved over every stack, or nearest (bank-local delivery).",
          choices=["interleaved", "nearest"], status="assumption", source="vlsr/stacked_delivery.py",
          default="interleaved"),
        F("memory.hbm.wide_io", "mapping", "Stacked HBM only: size the vertical interface from the footprint "
          "(vlsr.wide_io: signal_fraction, lane_rate_gbps, core_bandwidth).", default=None,
          status="assumption", source="vlsr/wide_io.py"),
        F("memory.placement", "rules", "Placement rules {class, level} added to the design's placement.",
          default=[], status="assumption"),
        F("memory.placement_order", "choice", "What on-die SRAM is filled with first. state_first: recurrent state and caches, then working buffers, and partial sums take what is left. "
          "faster: prices that and working room first, and keeps the faster; a run takes up to three times as long.", choices=["state_first", "faster"], default="state_first",
          status="assumption", source="vlsr/working_room.py, docs/results/placement.md"),
        F("floorplan.controller_length_mm", "float", "Length of the HBM controller edge on the die.",
          default=d["floorplan.controller_length_mm"], status="assumption", unit="mm"),
        F("floorplan.outline_mm", "list", "Width and height of the die at its own node, in mm; memory stands on the sides of that width. It must fit a scanner's field, 26 x 33 mm. Left out: a square "
          "of the design's area, at a scaled node after it has shrunk.", choices=[], default=None, status="assumption", unit="mm", source="vlsr/bus_edge.py, docs/results/edge_wires.md"),
        F("memory.hbm.column_spacing", "choice", "HBM tCCD_S: design_budget (today, 4 command clocks) or jedec_hbm3 "
          "(2 clocks, JESD238A HBM3 value applied to HBM4; HBM4's is not in our sources).",
          choices=["design_budget", "jedec_hbm3"], default="design_budget", status="assumption",
          source="vlsr/hbm_knobs.py, docs/results/hbm_service_rate.md"),
        F("memory.hbm.controller_slice", "choice", "HBM controller slice: litedram_1x (today, characterized, one burst "
          "per 0.5 GHz cycle) or 2x_burst (two bursts per cycle; ESTIMATE: datapath doubled, control shared, area and "
          "standby x 1.5).", choices=["litedram_1x", "2x_burst"], default="litedram_1x", status="assumption",
          source="vlsr/hbm_knobs.py, docs/results/hbm_service_rate.md"),
        F("memory.hbm.timing", "choice", "HBM4 service: closed_form (today) or stored runs of Ramulator 2.1's own HBM4 model, with reads "
          "from different stack IDs 3 clocks apart (ramulator, the standard's minimum) or 2 (ramulator_gap_2, which a published part "
          "meets).", choices=["closed_form", *_accuracy()["hbm_timing"][0]], default="closed_form", status="derived",
          source=_accuracy()["hbm_timing"][2]),
        F("floorplan.bus_clock_ratio", "choice", "Controller-to-bank bus clock as a multiple of the core clock: 1 "
          "(today, one bit per lane per core cycle), 2 (2x or DDR, +4 % energy/bit), 3 (~1 GHz, one mid-route flop, "
          "+6 %). Bandwidth = lanes x bus clock; the bus clock tree is a lower bound.", choices=[1, 2, 3], default=1,
          status="derived", source="vlsr/bus_clock.py, docs/results/bus_floor.md"),
        F("package.kind", "choice", "Packaging design (each a design file under examples/design/packaging).",
          choices=pk, status="characterized", source=_rel(base.parent), default=d["package.kind"]),
        F("package.technology", "choice", "Packaging technology whose bump or bond pitch, package wiring and "
          "contact capacitance price the design's package links (data/packaging/technologies.json).",
          choices=["derived", *_package_technologies()], status="published", source="data/packaging/technologies.json "
          "(vendor and paper figures, each with its citation and published / not published flag)",
          default="derived"),
        F("package.dies", "fixed", "Multi-die packages come from their packaging design.", fixed=True, default=1),
        F("package.die_to_die", "fixed", "Set by the packaging design.", fixed=True, default="none"),
        F("system.chips", "fixed", "Chip specs compile single-chip systems.", fixed=True, default=1),
        F("system.scale_up", "fixed", "Chip specs compile single-chip systems.", fixed=True, default="none"),
        *(F(f"accuracy.{name}", "choice", what, choices=list(choices), status="derived", source=source, default=None)
          for name, (choices, what, source) in _accuracy().items() if name != "hbm_timing"),
        F("choices.weight_prefetch", "choice", "Cross-kernel weight prefetch from HBM into SRAM.",
          choices=["off", "auto", "on"], default="off"),
        F("choices.epilogue", "choice", "A product and the activation function after it: fused in one kernel, or faster: priced fused and apart, each pair kept in its faster form; "
          "a run takes up to three times as long.", choices=["fused", "faster"], default="fused", source="vlsr/epilogue.py, docs/results/training_ports.md"),
        F("choices.recurrent_replay_window", "int", "ReplaySSM for recurrent layers in decode: read the state every step, write it back once in this many "
          "(docs/OPEN_MIXERS.md). Not stated: written every step.", default=None),
        F("choices.recurrent_replay_products", "choice", "With recurrent_replay_window, where its outer products run: vector (as the released kernels) or matrix.",
          choices=[None, "vector", "matrix"], default=None),
        F("choices.gdn_qk_l2norm", "choice", "Gated DeltaNet decode with the fused recurrent update: in_kernel (default: "
          "q and k normalised inside the recurrent kernel, as FLA's use_qk_l2norm_in_kernel) or separate_pass (a "
          "standalone pass writing q, k back in bf16; reproduces runs before Dec 20 2026).",
          choices=[None, "in_kernel", "separate_pass"], default=None),
        F("choices.fp32_matmul_lowering", "choice", "fp32 matmuls on arrays without fp32: dtype (default: split "
          "into bf16 high + residual only operands whose dtype needs it; a bf16 operand is used as stored) or "
          "legacy_resplit (widen and split every operand every time; reproduces runs before Dec 20 2026).",
          choices=[None, "dtype", "legacy_resplit"], default=None),
        F("choices.sampling", "choice", "The decode step's token sampler, over the base design's choice: greedy "
          "(one-pass argmax), categorical by one-pass Gumbel-max (two logs per score), or categorical by streaming "
          "inverse-CDF passes.", choices=[None, "greedy", "gumbel_max", "streaming"], default=None),
        F("options.exclude_terms", "list", "Evaluator cost terms left out of every run of this chip.",
          choices=_excludable(), default=[]),
        _BLOCKS_FIELD(),
        _CIRCUITS_FIELD(),
        F("options.mapper", "choice", "Contraction mapper: the pinned AccelForge (default; a run without it stops) or "
          "the analytic mapper, only when named. Results differ; every result and anchor key records it.",
          choices=["accelforge", "analytic"], default="accelforge"),
        F("thermal.mode", "string", "solved: the HotSpot coupled solve; fixed: every die held at thermal.junction_c "
          "(no solve; leakage, SRAM/logic energy and DRAM refresh priced there). One of: "
          + ", ".join(_thermal_modes()) + " (fixed also needs thermal.junction_c).", default="solved"),
        F("thermal.junction_c", "float", "Junction temperature of fixed mode.", default=None, unit="C"),
        F("power.clock_gating", "choice", "Clock gating of idle units: one CLKGATETST_X1 per array PE and/or per FPnew "
          "bank root (energy from our ngspice clock-gate measurement).", choices=[None, "off", "arrays", "vector",
          "arrays+vector"], status="derived", source="vlsr/chipspec/data/power_modes.json", default=None),
        F("power.power_gating", "choice", "Race-to-idle power gating of the arrays over idle stretches longer than the "
          "393 ns break-even (ngspice header, staggered wake).", choices=[None, "off", "race_to_idle"],
          status="characterized", source="vlsr/chipspec/data/power_modes.json", default=None),
        F("power.dvfs", "choice", "Voltage and frequency scaling of array kernels with slack (law fitted to our ngspice "
          "supply sweep, 0.70-1.25 V).", choices=[None, "off", "array_kernels"], status="derived",
          source="physical/power/vdd_fit.json", default=None),
        F("power.dram_states", "choice", "HBM power-down / self-refresh in idle windows. No public HBM3/4 state "
          "currents: each choice is a labelled estimate.", choices=[None, "off", "hbm2_sim", "hbm3_tutorial",
          "ddr5_datasheet"], status="assumption", source="vlsr/chipspec/data/power_modes.json", default=None),
    ]


def _BLOCKS_FIELD():
    return F("blocks", "cards", "Block cards: your own blocks by their numbers, each with its process node and source "
             "(vlsr.chipspec.cards). On a design they re-specify its blocks; on a preset they can add blocks.",
             status="assumption", default=[], unit=None)


def _CIRCUITS_FIELD():
    return F("circuits", "circuits", "Your own circuit in place of a block, {die, parts: {block: numbers}}: clock, area, wires and leakage follow (vlsr/circuit_parts.py, "
             "vlsr.ideas.circuits.swap). On a preset: the energy of a multiply-add or of the HBM interface.", status="assumption", default=None, unit=None)


def preset_fields(hw: dict, base: Path) -> List[dict]:
    d = _preset_defaults(hw)
    src = _rel(base)
    return [
        F("process.node", "fixed", "A published part's process is fixed by its preset.", fixed=True, default="derived"),
        F("die.area_mm2", "fixed", "Area does not enter a preset's timing.", fixed=True, default="derived"),
        F("die.clock_ghz", "float", "Clock of every compute unit.", default=d["die.clock_ghz"], status="assumption",
          source=src, unit="GHz"),
        F("compute.arrays.count", "int", "SMs / cores per compute unit.", default=d["compute.arrays.count"],
          status="assumption", source=src),
        F("compute.arrays.shape", "fixed", "Fixed by the preset's tensor unit; use overrides.", fixed=True,
          default="derived"),
        F("compute.arrays.format", "fixed", "Fixed by the preset's tensor unit; use overrides.", fixed=True,
          default="derived"),
        F("memory.hbm.bandwidth", "string", "HBM bandwidth (with unit, e.g. '2039 GB/s').",
          default=d["memory.hbm.bandwidth"], status="assumption", source=src),
        F("memory.hbm.capacity", "string", "HBM capacity (with unit, e.g. '80 GB').", default=d["memory.hbm.capacity"],
          status="assumption", source=src),
        F("memory.hbm.stream_efficiency", "float", "Sustained fraction of HBM bandwidth on streams.",
          default=d["memory.hbm.stream_efficiency"], status="assumption", source=src),
        F("system.chips", "fixed", "Chip specs compile single-chip runs.", fixed=True, default=1),
        F("options.exclude_terms", "list", "Evaluator cost terms left out of every run of this chip.",
          choices=_excludable(), default=[]),
        _BLOCKS_FIELD(),
        _CIRCUITS_FIELD(),
    ]


def schema(spec) -> Dict[str, Any]:
    """Fields for the spec's base, plus the override tree root ('hardware' document for designs, the preset dict)."""
    spec = load_spec(spec)
    kind = str(spec["base"]).partition(":")[0]
    base = _base_path(spec)
    if kind == "design":
        fields = design_fields(base)
        node = str((spec.get("process") or {}).get("node")).replace("nm", "").strip()
        # asap7_signoff exists only at 7 nm (the routed ASAP7 sign-off), asap5_estimate where a 5 nm chip asks for ASAP5; other chips list iso_45 alone.
        from vlsr.accuracy import check, node_of
        more = {"7": ["asap7_signoff"], "5": ["asap5_estimate"] if check(spec.get("accuracy"), node_of(spec)).get("node_chain") == "asap5" else []}.get(node, [])
        fields = [{**f, "choices": ["iso_45", *more]} if f["path"] == "clock.basis" else f for f in fields]
        return {"kind": "design", "base": _rel(base), "fields": fields,
                "overrides_root": "the design document (paths start with hardware., workload. or options.)"}
    from vlsr.chipspec import compile_chip
    chip = compile_chip({k: v for k, v in spec.items() if k in ("chip", "base", "_source")})
    return {"kind": "preset", "base": _rel(base), "fields": preset_fields(chip.hardware, base),
            "overrides_root": "the preset's hardware description (paths like memory.hbm.bandwidth)"}


def override_tree(spec) -> Any:
    """The base description that overrides address (resolved for presets that extend another)."""
    spec = load_spec(spec)
    kind = str(spec["base"]).partition(":")[0]
    if kind == "design":
        from vlsr.spec import load_yaml
        return load_yaml(_base_path(spec))
    from vlsr.chipspec import compile_chip
    return compile_chip({k: v for k, v in spec.items() if k in ("chip", "base", "_source")}).hardware


def resolved(spec) -> Dict[str, Dict[str, Any]]:
    """What each 'derived' field resolves to in the compiled hardware, with where it is read from, for display beside
    the field. Read from the compiled chip (vlsr.chipspec.compile_chip), never typed. Fields the compiled
    description does not hold (e.g. a design's clock, set per run by the routed critical path) are left out."""
    from vlsr.chipspec import compile_chip
    spec = load_spec(spec)
    chip = compile_chip(spec)
    hw = chip.hardware or {}
    out: Dict[str, Dict[str, Any]] = {}

    def put(path, value, source):
        if value not in (None, [], ""):
            out[path] = {"value": value, "source": source}
    if chip.kind == "preset":
        units = hw.get("compute") or []
        tensor = next((u for u in units if u.get("kind") == "tensor_core"), units[0] if units else {})
        src = _rel(chip.base_path)
        clocks = sorted({u.get("freq_ghz") for u in units if u.get("freq_ghz") is not None})
        put("die.clock_ghz", clocks[0] if len(clocks) == 1 else clocks, f"{src}: compute[].freq_ghz")
        counts = sorted({u.get("count") for u in units if u.get("count") is not None})
        put("compute.arrays.count", counts[0] if len(counts) == 1 else counts, f"{src}: compute[].count")
        put("compute.arrays.shape", tensor.get("shape"), f"{src}: compute.{tensor.get('name')}.shape")
        put("compute.arrays.format", sorted((tensor.get("macs_per_pe_per_cycle") or {}).keys()),
            f"{src}: compute.{tensor.get('name')}.macs_per_pe_per_cycle")
        lvl = next((m for m in hw.get("memory", []) if m.get("name") in ("hbm", "hbm3", "hbm3e")), {})
        for k in ("bandwidth", "capacity", "stream_efficiency"):
            put(f"memory.hbm.{k}", lvl.get(k), f"{src}: memory.{lvl.get('name')}.{k}")
        put("die.area_mm2", (hw.get("package") or {}).get("area_mm2"), f"{src}: package.area_mm2")
        put("process.node", (hw.get("tech") or {}).get("node") if isinstance(hw.get("tech"), dict) else hw.get("tech"),
            f"{src}: tech")
        put("memory.sram", ", ".join(f"{m['name']} {m.get('capacity')}" for m in hw.get("memory", [])
                                     if m.get("technology") == "sram" and m.get("capacity")),
            f"{src}: memory[technology=sram].capacity")
    else:
        src = _rel(chip.base_path)
        die = (hw.get("dies") or [{}])[0]
        put("process.node", die.get("node"), f"{src}: dies.{die.get('name')}.node")
        put("die.area_mm2", die.get("area_mm2"), f"{src}: dies.{die.get('name')}.area_mm2")
        put("compute.arrays.count", (hw.get("logic") or {}).get("array_count"), f"{src}: logic.array_count")
        hbm = next((t for t in hw.get("tiers", []) if t.get("name") == "hbm"), {})
        put("memory.hbm.stacks", hbm.get("instances"), f"{src}: tiers.hbm.instances")
        put("memory.hbm.generation", hbm.get("technology"), f"{src}: tiers.hbm.technology")
        put("memory.sram", ", ".join(f"{t['name']} {t.get('size')}" for t in hw.get("tiers", [])
                                     if t.get("technology") == "sram" and t.get("size")), f"{src}: tiers[technology=sram]")
        put("package.kind", chip.design_edits.get("package_kind", chip.base_path.stem), "the packaging design file")
        if chip.design_edits.get("package_technology"):
            put("package.technology", chip.design_edits["package_technology"], "data/packaging/technologies.json")
    return json.loads(json.dumps(out, default=str))


def _package_technologies():
    from vlsr import package_technology
    return list(package_technology.keys())

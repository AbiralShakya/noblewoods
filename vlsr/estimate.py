"""A chip file and a piece of work in, every level of the step out, in milliseconds: the whole-step spreadsheet of docs/results/what_vlsr_adds.md as a module.

    from vlsr import estimate
    estimate.warm("qwen4_35b_a3b")                                       # a few seconds, once
    estimate.estimate(chip_file, "qwen4_35b_a3b", "decode", 16, 4096)      # chip_file: a dict, as examples/chips/*.yaml

Every number is an analytical estimate. Nothing is priced by the engine: from it come the compiled chip's numbers, the model's list of operations and the die's area rules, each kept by content.
The arithmetic is the second version of the spreadsheet: the frozen first one, word for word, and ``fitted_total`` with its three lines, chosen after two chips had been compared with the engine.
Of 1,080 changes to one chip it calls 1,066 as the engine does with the analytic mapper, and 779 of 876 with AccelForge; it is 5% fast at the median (docs/results/what_vlsr_adds.md).
Kept answers take 2 ms. A new value of a knob takes about 30 ms, or 100 to 200 where it needs new wires (an SRAM size, a corner, the HBM stacks) or a new list of operations (users, context, formats); a new node or a split 0.3 to 1 s, once. It searches no plan, so ``options.mapper`` changes nothing here.
A field of the chip file that the sheet cannot read is refused with its name (``UnreadKnob``), and so is a value the arithmetic does not know.

An operation takes the slowest of its columns, plus the fill of its array or its lanes once. The step is the sum of the rows. Nothing else happens: no plan is searched,
no two operations overlap, no temperature, no address is followed. Every figure this file gives is an analytical estimate.

Matrix product, M tokens by K inputs by N outputs, ``count`` of them, on A arrays of R rows and C columns (half of the columns in BF16):

    tiles   = ceil(K / R) ceil(N / C) count / A          tiles one array serves
    tokens  = tiles M                                    clocks to pass the tokens
    loader  = tiles R / r                                clocks to load the weights, r rows a clock
    sums    = (8 M N folds count + other bytes) / P      each tile reads and writes a 4-byte sum for each column and token; P bytes a clock of the local SRAM
    wait    = (ceil(F / S) - 1) (h R + 2) + ...          a sum must be back before the next fold needs it: docs/results/attention_rtl.md. S: separate sums, up to 8
    bus     = bytes from and to HBM / bus bytes a clock
    HBM     = the same bytes / (pins x 0.68)             a sequential stream in Ramulator: docs/results/hbm_replay.md
    shared  = activations / bytes a clock of the shared SRAM
    refresh : all channels stop 490 ns every 3.9 us and need 130 ns to refill. What the stream buffer does not cover is added to products fed by HBM

Work on the lanes: the element operations of each class over the lanes' rate for that class, one class after the other; bus, HBM, local and shared as above.

Where a tensor lies: weights, caches and recurrent state in HBM; attention's selected keys, scores and probabilities in local SRAM; other activations in shared SRAM, or in HBM if one is larger than it.
"""
from __future__ import annotations

import copy
import json
import math
import re
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

# ---------------------------------------------------------------- the first version, frozen on 26 December 2026: tests/test_what_vlsr_adds.py holds its hash
HBM_STREAM = 0.68                                    # share of the pins (Ramulator, stored)
SUMS = 8                                             # separate sums a block, at most
EXTRA = {"exp": ("exp2", "mul"), "rotate": ("mul", "fma"), "convert": ("float_to_bf16",)}                 # classes the chip file has no rate for, from those it has


def chip(hw, sums=SUMS):
    """The cells of the chip: every number is from the compiled chip file, none from a priced step. ``sums``: separate sums a block may have."""
    a = next(u for u in hw.compute if u.kind == "systolic")
    v = next(u for u in hw.compute if u.kind == "vector")
    level = {m.name: m for m in hw.memory}
    hz = a.freq_ghz * 1e9
    bus, pins = (hw.links[n] for n in ("logic_controller_to_bank", "hbm_attachment"))
    gap = level["hbm"].dram_timing.get("refresh_gap") or {}
    return dict(
        hz=hz, sums=sums, arrays=a.count, rows=a.shape[0], columns={f: a.shape[1] * x for f, x in a.macs_per_pe_per_cycle.items()}, load=a.weight_load_rows_per_cycle or 1,
        fill={f: a.fill_drain_cycles(f) for f in a.macs_per_pe_per_cycle}, row_clocks={"int8": 1, "bf16": 3},
        local=level["local"].bandwidth_bytes_per_s / hz, shared=level["sram"].bandwidth_bytes_per_s / hz, shared_bytes=level["sram"].capacity_bytes,
        bus=bus.bandwidth_bytes_per_s / hz, hbm=level["hbm"].bandwidth_bytes_per_s * HBM_STREAM / hz,
        gap=(gap.get("tRFC_ns", 0) + gap.get("refill_ns", 0)) * 1e-9 * hz, gap_every=gap.get("tREFI_ns", 3900) * 1e-9 * hz, buffer=gap.get("buffer_bytes", 0),
        banks=v.count, rate=dict(v.vector_rates), late=dict(v.vector_instructions),
        pj_mac=dict(a.energy_pj_per_mac), pj_load=dict(a.weight_load_pj_per_pe), pj_lane=dict(v.energy_pj_per_vector_op),
        pj_local=8 * (level["local"].energy_pj_per_bit + level["local"].write_energy_pj_per_bit) / 2, pj_shared=8 * (level["sram"].energy_pj_per_bit + level["sram"].write_energy_pj_per_bit) / 2,
        pj_hbm=8 * (level["hbm"].energy_pj_per_bit + bus.energy_pj_per_bit + pins.energy_pj_per_bit) + level["hbm"].activation_energy_pj_per_page / level["hbm"].activation_page_bytes,
        standing_w=a.leakage_w + v.leakage_w + sum(m.leakage_w for m in hw.memory) + sum(x.leakage_w_per_lane * x.lanes for x in (bus, pins)))


def places(op, c, matrix):
    """Bytes of an operation by where they go: hbm, local, shared."""
    out = dict(hbm=0.0, local=0.0, shared=0.0)
    here = op.name.split(".", 1)[-1]
    attends = op.fusion_kind in ("attention", "attn", "indexer")
    for x in op.accesses:
        t, name = x.tensor, x.tensor.name.rsplit(".", 1)[-1]
        r, w = x.read_bytes, x.write_bytes
        if name == "attn_selected_kv":               # scattered rows: from HBM into local SRAM, and from there into the arrays. Charged where they are used, not at the gather
            if matrix:
                out["hbm"] += r
                out["local"] += 2 * r
        elif t.cls != "activation":
            out["hbm"] += r + w
        elif t.transient and attends:
            out["local"] += r if matrix else r + w   # a product's own output is in its sums already
        elif t.transient or t.bytes <= c["shared_bytes"]:
            if not (matrix and "experts." in here and r):          # an expert's inputs are read from local SRAM for every tile (docs/results/full_rate.md)
                out["shared"] += r + w
        else:
            out["hbm"] += r + w
    return out


def product(op, c):
    fmt, passes = ("bf16", 3) if op.compute_fmt == "fp32" else (op.compute_fmt, 1)
    R, C, A = c["rows"], c["columns"][fmt], c["arrays"]
    m, folds, blocks = op.m * passes, math.ceil(op.k / R), math.ceil(op.n / C) * op.count
    tiles = math.ceil(folds * blocks / A)
    at = places(op, c, True)
    at["local"] += 8 * m * op.n * folds * op.count
    if "experts." in op.name:
        at["local"] += m * op.k * blocks
    row = dict(tokens=tiles * m, loader=tiles * R / c["load"], sums=at["local"] / c["local"], bus=at["hbm"] / c["bus"], hbm=at["hbm"] / c["hbm"], shared=at["shared"] / c["shared"])
    t = max(row.values()) / tiles
    turn, f = (blocks / A, folds) if blocks >= A else (1, math.ceil(folds * blocks / A))
    s = min(c["sums"], f)
    row["wait"] = (math.ceil(f / s) - 1) * (c["row_clocks"][fmt] * R + 2) + ((f - 1) % s + 1) * turn * t if f > 1 else 0
    clocks = max(row.values())
    if at["hbm"]:                                    # the gap of refresh, less what the buffer holds
        clocks *= c["gap_every"] / (c["gap_every"] - max(0.0, c["gap"] - c["buffer"] * clocks / at["hbm"])) if row["hbm"] < clocks else 1
    macs = op.m * op.n * op.k * op.count * passes
    pj = macs * c["pj_mac"][fmt] + op.n * op.k * op.count * c["pj_load"][fmt]
    return clocks + c["fill"][fmt], row, at, pj


def lanes(op, c):
    at = places(op, c, False)
    parts = [(k, n) for name, n in op.vector_ops.items() for k in EXTRA.get(name, (name,))]
    work = sum(n / (c["banks"] * c["rate"][k]) for k, n in parts)
    chain = [k for name in (op.vector_dependency or op.vector_ops) for k in EXTRA.get(name, (name,))]
    row = dict(lanes=work, sums=at["local"] / c["local"], bus=at["hbm"] / c["bus"], hbm=at["hbm"] / c["hbm"], shared=at["shared"] / c["shared"])
    return max(row.values()) + sum(c["late"][k] for k in chain), row, at, sum(n * c["pj_lane"][k] for k, n in parts)


def step(c, ops):
    """[{name, s, by, terms (s), j}] of a step. ``j`` is what the operation's work takes; the chip's standing power is added in ``total``."""
    out = []
    for op in ops:
        clocks, row, at, pj = product(op, c) if op.kind == "matmul" else lanes(op, c)
        pj += at["local"] * c["pj_local"] + at["shared"] * c["pj_shared"] + at["hbm"] * c["pj_hbm"]
        out.append(dict(name=op.name, s=clocks / c["hz"], by=max(row, key=row.get), terms={k: v / c["hz"] for k, v in row.items()}, j=pj * 1e-12))
    return out


def total(c, ops):
    rows = step(c, ops)
    s = sum(r["s"] for r in rows)
    return s, sum(r["j"] for r in rows) + c["standing_w"] * s, rows


# ---------------------------------------------------------------- the second version: three lines more
#
# FITTED AFTER THE FACT, once the first version's gaps to the engine on two chips had been seen. It is no blind test of anything.
# 1. Every 32-byte read from HBM sends an 8-byte request over the same wires as the data (the chip file's request_bytes), so weights get 1 / 1.25 of the bus.
# 2. Output blocks are dealt out whole: a product with 4 blocks keeps 4 of 8 arrays busy. The first version splits its folds between arrays.
# 3. A running sum on a lane waits for the adder, 5 clocks a step, where the first version keeps several sums going.

def fitted_chip(c):
    return {**c, "bus": c["bus"] / 1.25, "rate": {**c["rate"], "reduce": c["rate"]["reduce"] / c["late"]["reduce"]}}


def whole_blocks(c, op):
    if op.kind != "matmul":
        return c
    blocks = math.ceil(op.n / c["columns"]["bf16" if op.compute_fmt == "fp32" else op.compute_fmt]) * op.count
    return {**c, "arrays": blocks / math.ceil(blocks / c["arrays"])}


def fitted_total(c, ops):
    c = fitted_chip(c)
    rows = []
    for op in ops:
        rows += step(whole_blocks(c, op), [op])
    s = sum(r["s"] for r in rows)
    return s, sum(r["j"] for r in rows) + c["standing_w"] * s, rows


# ---------------------------------------------------------------- which fields of a chip file the sheet reads

class UnreadKnob(ValueError):
    """A field of the chip file that the sheet has no term for. ``knob`` is its path."""

    def __init__(self, knob: str, why: str):
        super().__init__(f"{knob}: {why}")
        self.knob = knob


class DieTooSmall(ValueError):
    """The chip does not fit its die. ``used_mm2``, ``of_mm2`` and ``parts`` say by how much and what takes the room."""

    def __init__(self, message: str, used_mm2: float, of_mm2: float, parts: Dict[str, float]):
        super().__init__(message)
        self.used_mm2, self.of_mm2, self.parts = used_mm2, of_mm2, parts


ANY = None
# Path: the values the sheet can stand for. ANY: whatever it is, it reaches the sheet through the compiled chip or the list of operations.
READ = {
    "chip": ANY, "schema": ANY, "notes": ANY, "base": ("design:interposer_25d",), "process.node": ANY, "clock.basis": ANY, "die.area_mm2": ANY, "die.clock_ghz": ANY,
    "compute.arrays.count": ANY, "compute.arrays.shape": ANY, "compute.arrays.format": ANY, "compute.arrays.sums_per_block": ANY, "compute.arrays.accumulator": ANY,
    "compute.arrays.in_use": ANY,                             # best: in the sheet a step is never slower for having more arrays, so the best is all of them
    "compute.arrays.bus_bytes_per_cycle": ANY, "compute.arrays.dataflow": ("weight_stationary",), "compute.arrays.fold": ("pipelined",),
    "compute.arrays.weight_load.rows_per_cycle": ANY, "compute.arrays.weight_load.mode": ("broadcast",), "compute.arrays.weight_load.buffer": ("pipelined",),
    "compute.vector.lanes": ANY, "compute.vector.banks_per_array": ANY, "compute.vector.dividers": ANY, "compute.special_units.sfu": ("measured",),
    "memory.sram": ANY, "memory.hbm.generation": ANY, "memory.hbm.stacks": ANY, "memory.hbm.controller_slice": ANY, "memory.hbm.pin_rate_gbps": ANY, "memory.hbm.stack_dice": ANY,
    "memory.hbm.die_gibit": ANY, "memory.hbm.column_spacing": ("jedec_hbm3",), "memory.placement_order": ("state_first",), "memory.hbm.timing": ("ramulator",),          # the sheet has one stream rate, of that model
    "floorplan.controller_length_mm": ANY, "floorplan.bus_clock_ratio": ANY, "floorplan.outline_mm": ANY, "package.kind": ("interposer_25d",), "package.dies": ANY, "package.die_to_die": ANY, "system.chips": ANY,
    "system.scale_up": ANY, "choices.weight_prefetch": ("auto", "on"), "choices.sampling": ANY, "choices.attention_folds": ("overlapped",), "choices.gdn_qk_l2norm": ANY,
    "choices.score_buffers": ("separate",), "choices.epilogue": ANY, "choices.fp32_matmul_lowering": ("dtype",), "choices.recurrent_replay_window": ANY, "choices.recurrent_replay_products": ANY,
    "power.clock_gating": ("arrays+vector",), "power.power_gating": ("race_to_idle",), "thermal.mode": ("fixed",), "thermal.junction_c": (25, 25.0), "options.mapper": ANY,
}
# accuracy: the sheet is written with these corrections in it, so each must be on; and these it reads through the chip. The rest it has no term for.
WRITTEN_IN = {"fused_stages": ("in_series",), "expert_weights": ("streamed",), "weight_load": ("skewed", "dot_tiles"), "array_drain": ("by_format",), "hbm_controller_energy": ("by_activation",), "package_wires": ("solved",)}
THROUGH = ("corner", "sram_clock", "sram_bitline", "sram_leakage", "sram_cell", "array_glitches", "int8_zeros", "array_feeding", "bus_repeaters", "bus_cross_section", "bus_edge", "hbm_phy", "hbm_data",
           "hbm_standby", "hbm_refresh_gap", "sum_readback", "expert_tokens", "node_chain", "node_sram_energy")
OVERRIDES = re.compile(r"hardware\.tiers\.(local|sram)\.(size|regions|active_banks_per_region)|workload\.precision\.(weights|activations|kv_cache|state|compute)")
NOT_HARDWARE = ("chip", "notes", "options", "_source")


def _leaves(node, path=""):
    if isinstance(node, Mapping) and node:
        for key, value in node.items():
            yield from _leaves(value, f"{path}.{key}" if path else str(key))
    else:
        yield path, node


def check(spec: Mapping[str, Any]) -> Dict[str, str]:
    """The corrections in force, or ``UnreadKnob`` with the first field the sheet cannot stand for."""
    from vlsr import accuracy
    for path, value in _leaves({k: v for k, v in spec.items() if k not in ("accuracy", "overrides", "circuits", "_source", "notes")}):
        if value is None or value == {}:
            continue
        if path not in READ:
            if path in ("options.exclude_terms", "memory.placement", "blocks", "power.dvfs", "power.dram_states") and value in ([], "off", False):
                continue
            raise UnreadKnob(path, "the estimate has no term for this field; run the engine")
        if READ[path] is not ANY and value not in READ[path] and value != "derived":
            raise UnreadKnob(path, f"the estimate stands for {' or '.join(map(str, READ[path]))}, not {value!r}; run the engine")
    for path in spec.get("overrides") or {}:
        if not OVERRIDES.fullmatch(path):
            raise UnreadKnob(f"overrides.{path}", "the estimate has no term for this field; run the engine")
    said = accuracy.check(spec.get("accuracy"), accuracy.node_of(spec))
    if (timing := ((spec.get("memory") or {}).get("hbm") or {}).get("timing")) and "hbm_timing" not in said:
        said["hbm_timing"] = timing
    for name, values in {**WRITTEN_IN, "hbm_timing": ("ramulator",)}.items():
        if said.get(name) not in values:
            raise UnreadKnob("memory.hbm.timing" if name == "hbm_timing" else f"accuracy.{name}", f"the estimate has {' or '.join(values)} written into it, and the chip file says {said.get(name) or 'nothing'}; run the engine")
    for name, value in said.items():
        if name not in WRITTEN_IN and name not in THROUGH and name != "hbm_timing" and not (name == "power_gate_breakeven" and value == accuracy.corrected(accuracy.node_of(spec)).get(name)):
            raise UnreadKnob(f"accuracy.{name}", "the estimate has no term for this correction; run the engine")
    for section, field, needed in (("choices", "attention_folds", "overlapped"), ("compute", "special_units.sfu", "measured"), ("compute", "arrays.fold", "pipelined"), ("thermal", "mode", "fixed"),
                                   ("power", "clock_gating", "arrays+vector"), ("power", "power_gating", "race_to_idle"), ("choices", "weight_prefetch", "auto"), ("memory", "hbm.column_spacing", "jedec_hbm3")):
        at = spec.get(section) or {}
        for part in field.split("."):
            at = (at.get(part) if isinstance(at, Mapping) else None)
        if at is None:
            raise UnreadKnob(f"{section}.{field}", f"the estimate stands for {needed} only, and the chip file leaves it out; run the engine")
    return said


# ---------------------------------------------------------------- what is kept, by content

class _Kept:
    """The last answers of a slow step, by the content of its question."""

    def __init__(self, most: int):
        self.most, self.rows, self.lock = most, OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.rows:
                self.rows.move_to_end(key)
                return self.rows[key]
        value = make()
        with self.lock:
            self.rows[key] = value
            while len(self.rows) > self.most:
                self.rows.popitem(last=False)
        return value


_chips, _works, _links, _files, _leaks = _Kept(4096), _Kept(512), _Kept(20000), _Kept(64), _Kept(256)


def _content(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


@contextmanager
def _quick(context):
    """The engine's own compile with the slow parts of it kept: a wire sized for a length, a file read, a leakage read off a table. ``context`` is what else they depend on."""
    import silicon.links as links
    from vlsr import design
    from vlsr.backends import openram
    from vlsr.accuracy import TURN
    with TURN:
        wire, read, leak = links.characterize_link_detailed, design._read_mapping, openram.leakage_temperature_ratio

        def wired(*a, **k):
            return copy.deepcopy(_links.get((context[0], repr(a), repr(sorted(k.items()))), lambda: wire(*a, **k)))

        def reads(path, **k):
            return copy.deepcopy(_files.get((str(path), Path(path).stat().st_mtime_ns, repr(k)), lambda: read(path, **k)))

        def leaks(*a):
            return copy.deepcopy(_leaks.get((context[1], a), lambda: leak(*a)))
        links.characterize_link_detailed, design._read_mapping, openram.leakage_temperature_ratio = wired, reads, leaks
        try:
            yield
        finally:
            links.characterize_link_detailed, design._read_mapping, openram.leakage_temperature_ratio = wire, read, leak


def _config(model: str) -> str:
    from vlsr._resources import resource_path
    path = Path(str(model)).expanduser()
    if not path.exists():
        path = resource_path() / "data" / "models" / str(model) / "config.json"
    if not path.exists():
        raise ValueError(f"model: no model {str(model)!r}")
    return str(path.resolve())


def _compiled(spec):
    from vlsr.chipspec import compile_chip
    chip_ = compile_chip({k: v for k, v in spec.items() if k != "_source"})
    chip_.design_edits.pop("arrays_in_use", None)             # best is all of them here
    return chip_


def _context(edits):
    """What a wire's size, and what a leakage ratio, depend on beside their own arguments: the node, and the options that replace the functions behind them (vlsr/package_lines.py is the only one that sizes a wire)."""
    said = edits.get("accuracy") or {}
    wire = [said.get("package_wires"), said.get("node_chain"), *(edits.get(k) for k in ("node_nm", "clock_basis", "package_technology", "package_kind"))]
    return _content(wire), _content([wire, said, edits.get("circuits")])


def _hardware(spec) -> Dict[str, Any]:
    """The sheet's cells of a chip file and its die, kept by the file's content."""
    said = check(spec)

    def make():
        from vlsr.chipspec import runner
        compiled = _compiled(spec)
        with _quick(_context(compiled.design_edits)):
            try:
                hw = runner.hardware_spec(compiled, _config("qwen3_5_2b"), 1, 4096)
            except ValueError as error:
                raise _too_small(error) from error
        stated = ((spec.get("compute") or {}).get("arrays") or {}).get("sums_per_block") or 1
        sums = SUMS if stated == "best" else int(stated)
        if said.get("sum_readback") != "counted":
            sums = 10 ** 9                                    # a sum may be read back at once: nothing waits
        budget = hw.meta["fabric"]["dies"][0]["placement_budget"]
        unit = {u.kind: u for u in hw.compute}
        level = {m.name: m for m in hw.memory}
        parts = {"arrays": unit["systolic"].area_mm2, "vector_lanes": unit["vector"].area_mm2, "local_sram": level["local"].area_mm2, "shared_sram": level["sram"].area_mm2,
                 "hbm_controllers": budget["controller_core_mm2"] + budget["controller_route_mm2"]}
        rest = budget["die_used_mm2"] - sum(parts.values())
        return {"cells": fitted_chip(chip(hw, sums)), "hw": hw, "die": {"used_mm2": budget["die_used_mm2"], "of_mm2": hw.meta["fabric"]["dies"][0]["area_mm2"], "parts": {**parts, **({"other_logic": rest} if rest > 1e-6 else {})}},
                "hbm_bytes": level["hbm"].capacity_bytes}
    return _chips.get(_content({k: v for k, v in spec.items() if k not in NOT_HARDWARE}), make)


def _too_small(error: ValueError) -> ValueError:
    found = re.search(r"needs ([\d.]+) mm² for compute.*only ([\d.]+) mm² available \(logic ([\d.]+), on-die tiers ([\d.]+), PHY landing ([\d.]+), controllers ([\d.]+)", str(error))
    if not found:
        return error
    used, limit, logic, tiers, landing, controllers = map(float, found.groups())
    return DieTooSmall(str(error), used, limit, {"arrays_and_lanes": logic, "sram": tiers, "hbm_controllers": controllers, **({"phy_landing": landing} if landing else {})})


# ---------------------------------------------------------------- the work

PHASES = {"decode": "decode", "prompt": "prefill", "prefill": "prefill", "train_fwd": "train_fwd", "train_bwd": "train_bwd"}
KINDS = (("expert", r"^experts\."), ("residual_streams", r"attn_hc|mlp_hc|final_hc"), ("recurrent", r"state_fused|qk_gates|conv1d|gated_norm|chunk|qk_l2|state_store"),
         ("attention", r"^(qk|pv|softmax|kv_select|attn_operand_convert)(\.|$)|indexer_(scores|topk|compress)"), ("dense", r"proj|lm_head|mlp\.|^gate_|router|shared|ple\.(key|value)|out_gate"))
NETWORKS = {"a100_ring": ("a100", "ring", "a ring, its time fitted on A100s"), "gb200_ring": ("gb200", "ring", "a ring, times published for a GB200 rack"),
            "gb200_switch": ("gb200", "switch", "reduction in the switch, times published for a GB200 rack")}


def kind_of(name: str) -> str:
    return next((kind for kind, pattern in KINDS if re.search(pattern, name)), "other")


def _graph(spec, found, model, phase, users, context, edit):
    """One rank's workload as the engine's builder makes it for this chip, collectives left out."""
    from contextlib import nullcontext

    import vlsr.packaging_compare as pc
    from vlsr import design, node_scaling, roofline, split_step
    from vlsr.chipspec import runner
    compiled = _compiled(spec)
    edits = compiled.design_edits
    path = compiled.base_path.with_name(f"{edits.get('package_kind', compiled.base_path.stem)}.yaml")
    training = phase.startswith("train")
    with _quick(_context(edits)), runner._design_scope(edits), node_scaling.use(edits.get("node_nm"), clock_basis=edits.get("clock_basis")), split_step.editing(edit) if edit else nullcontext():
        d = pc._design(str(path), "decode" if training else phase, "shared", context if phase == "prefill" else None, users)
        d["workload"]["context"] = context
        runner._mutate(d, compiled, model)
        d["workload"]["context"] = context
        if training:
            stated = {v for k, v in (spec.get("overrides") or {}).items() if k.startswith("workload.precision.")}
            if stated - {"bf16"}:
                raise UnreadKnob("overrides.workload.precision", "training runs in bf16")
            build = {"optimizer": "adamw"} if edit and dict(edit.parallelism).get("pp", 1) > 1 else None
            d["workload"] = {"model": model, "phase": phase, "batch": users, "context": context, **roofline._training_workload(build), "precision": dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")}
        source, scenario = design._source_and_scenario("single call source", d["workload"], path.parent, hardware=found["hw"], allow_training=True)
        made = design._workload(source, scenario)
    return (edit.whole if edit else made), (split_step.rank_collectives(edit.workload) if edit else [])


def _same(op) -> str:
    """What the sheet reads of an operation, without its layer: equal ones are worked out once."""
    held = [(re.sub(r"\bL\d+\.", "", x.tensor.name), x.tensor.cls, x.tensor.transient, x.tensor.bytes, x.read_bytes, x.write_bytes) for x in op.accesses]
    return repr((re.sub(r"^L\d+\.", "", op.name), op.kind, op.compute_fmt, op.fusion_kind, op.m, op.n, op.k, op.count, sorted(op.vector_ops.items()), op.vector_dependency, held))


def _work(spec, found, model, phase, users, context, split, chips):
    """[one entry a rank that differs: {ops: [(operation, how many)], calls, needs_bytes}], kept by everything the builder reads."""
    accuracy_ = check(spec)
    software = {"choices": spec.get("choices"), "accuracy": {k: accuracy_.get(k) for k in ("expert_weights", "expert_tokens")}, "node": (spec.get("process") or {}).get("node"),
                "precision": {k: v for k, v in (spec.get("overrides") or {}).items() if k.startswith("workload.")}}

    def make():
        from vlsr import arch_scale, rack, split_step
        from workloads.hf import load_config
        edits: List[Any] = [None]
        if split or phase.startswith("train"):
            cfg = load_config(model)
            par = split_step.layout(cfg, split or "tp", chips, 1, 1)
            edits = [split_step.StepEdit(parallelism=par, stage=s if par["pp"] > 1 else None) for s in range(par["pp"])]
        ranks = []
        for edit in edits:
            graph, calls = _graph(spec, found, model, phase, users, context, edit)
            same: Dict[str, List[Any]] = {}
            for op in graph.ops:
                same.setdefault(_same(op), [op, 0])[1] += 1
            held = {name: t.bytes for name, t in graph.tensors().items() if t.cls != "activation"}
            seconds = {}
            for name, (latency, algorithm, _) in NETWORKS.items():
                with arch_scale.collective_times(latency):
                    seconds[name] = split_step.network_time(calls, chips, "nvl72", algorithm, 1.0, rack.levels("nvl72", chips))["seconds"] if chips > 1 else 0.0
            ranks.append({"ops": list(same.values()), "network_s": seconds, "needs_bytes": sum(held.values())})
        return ranks
    return _works.get((_content(software), model, phase, users, context, split, chips), make)


# ---------------------------------------------------------------- the answer

NAMES = {"tokens": "tokens", "loader": "loader", "sums": "sum_ports", "bus": "bus", "hbm": "hbm", "shared": "shared_sram", "lanes": "lanes", "wait": "wait"}


def _rows(c, ops):
    out, joules = [], 0.0
    for op, times in ops:
        mine = whole_blocks(c, op)
        r, = step(mine, [op])
        joules += times * r["j"]
        terms = {NAMES[k]: v * times for k, v in r["terms"].items()}
        order = sorted(terms, key=terms.get, reverse=True)       # the first of equals, as the sheet has it
        name = re.sub(r"^L\d+\.", "", op.name)
        row = {"name": name, "kind": kind_of(name), "count": times, "time_s": r["s"] * times, "energy_j": r["j"] * times, "terms": terms, "limit": NAMES[r["by"]], "runner_up": order[1],
               "runner_up_ratio": terms[order[0]] / terms[order[1]] if terms[order[1]] else None, "tile": None}
        if op.kind == "matmul":
            fmt, passes = ("bf16", 3) if op.compute_fmt == "fp32" else (op.compute_fmt, 1)
            tiles = math.ceil(math.ceil(op.k / c["rows"]) * math.ceil(op.n / c["columns"][fmt]) * op.count / mine["arrays"])
            clocks = {k: v * c["hz"] / tiles for k, v in r["terms"].items()}
            row["tile"] = {"M": op.m * passes, "loader": clocks["loader"], "sum_ports": clocks["sums"], "bus": clocks["bus"], "wait": clocks["wait"], "clocks": max(clocks.values()), "tiles": tiles, "format": fmt}
        out.append(row)
    return out, joules


def estimate(spec: Mapping[str, Any], model: str, phase: str = "decode", users: int = 16, context: int = 4096, *, split: Optional[str] = None, chips: int = 1, network: str = "a100_ring") -> Dict[str, Any]:
    """One step of ``model`` on the chip that ``spec`` describes. Kind: analytical estimate.

    ``users``: sequences of one chip; under ``split="tp"`` those of the whole group of ``chips``, which shares them; under ``"ep"`` of each chip; under ``"pp"`` of the microbatch each stage works on.
    ``phase``: decode, prompt, train_fwd or train_bwd (a pass over ``users`` sequences of ``context`` tokens, in bf16).
    ``step_s`` = ``chip_s`` + ``network_s``; every network time in ``networks`` is itself an estimate, and ``network`` names the one that is added. ``energy_j`` is that of all chips, waiting included, without the network's own.
    An operation's ``time_s`` is its largest term, the fill of its array or lanes and the refresh of HBM; its rows are those of the slowest rank, for all ``count`` equal ones together. ``tile`` is in clocks."""
    if phase not in PHASES:
        raise ValueError(f"phase: one of decode, prompt, train_fwd, train_bwd (got {phase!r})")
    if split not in (None, "tp", "ep", "pp"):
        raise ValueError(f"split: one of tp, ep, pp (got {split!r})")
    if network not in NETWORKS:
        raise ValueError(f"network: one of {', '.join(NETWORKS)} (got {network!r})")
    for name, value in (("users", users), ("context", context), ("chips", chips)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name}: a whole number of at least 1 (got {value!r})")
    if (split is None) != (chips == 1):
        raise ValueError("chips: more than one chip needs a split (tp, ep or pp), and a split needs more than one chip")
    model, phase = _config(model), PHASES[phase]
    found = _hardware(spec)
    c = found["cells"]
    priced = []
    for rank in _work(spec, found, model, phase, users, context, split, chips):
        rows, joules = _rows(c, rank["ops"])
        priced.append((sum(r["time_s"] for r in rows), joules, rows, rank))
    chip_s, _, rows, slowest = max(priced, key=lambda p: p[0] + p[3]["network_s"][network])
    step_s = chip_s + slowest["network_s"][network]
    alike = chips // len(priced)                              # tp and ep: every chip is the same rank
    work_j = sum(j for _, j, _, _ in priced) * alike
    tokens = users * (chips if split == "ep" else 1) * (1 if phase == "decode" else context)
    need = max(p[3]["needs_bytes"] for p in priced)
    return {"kind": "estimate", "step_s": step_s, "chip_s": chip_s, "network_s": step_s - chip_s, "network": network if chips > 1 else None,
            "networks": {n: {"seconds": s, "what": NETWORKS[n][2]} for n, s in slowest["network_s"].items()} if chips > 1 else {}, "energy_j": work_j + c["standing_w"] * step_s * chips, "work_j": work_j,
            "standing_w": c["standing_w"] * chips, "tokens": tokens, "tokens_per_s": tokens / step_s, "chips": chips, "die": copy.deepcopy(found["die"]), "clock_hz": c["hz"],
            "memory": {"weights_and_state_gb": need / 1e9, "has_gb": found["hbm_bytes"] / 1e9, "fits": need <= found["hbm_bytes"]}, "ops": rows}


SIZES = {"local": (1, 2, 4, 6, 8), "sram": (2, 4, 8, 12, 14, 15, 16)}             # MiB whose wires ``warm`` sizes ahead


def warm(model: str, spec: Optional[Mapping[str, Any]] = None, *, users=(1, 2, 4, 8, 16, 32, 64, 128), context: int = 4096, phases=("decode",)) -> float:
    """Do the slow work once for a model, on ``spec`` or the published nw45_vlsr_realistic: its operations at each number of ``users``, and the wires of the usual SRAM sizes. Returns the seconds it took."""
    import time

    import yaml

    from vlsr._resources import resource_path
    begun = time.perf_counter()
    spec = spec or yaml.safe_load((resource_path("examples", "chips") / "nw45_vlsr_realistic.yaml").read_text())
    for phase in phases:
        for n in users:
            estimate(spec, model, phase, n, context)
    for tier, sizes in SIZES.items():
        for size in sizes:
            try:
                _hardware({**spec, "overrides": {**(spec.get("overrides") or {}), f"hardware.tiers.{tier}.size": f"{size}MiB"}})
            except ValueError:                                # a size that this chip cannot have still leaves its wires behind
                pass
    return time.perf_counter() - begun

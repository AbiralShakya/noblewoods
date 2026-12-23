"""Number formats as a design choice: weights, activations, KV cache, recurrent state, accumulators, and the block feet
of MX formats, priced through the whole engine on a characterized chip.

    from vlsr.number_formats import Formats, evaluate
    evaluate(chip, model, batch=16, context=4096, formats=Formats(weights="int4", accumulator="exact"))

or ``python -m vlsr.number_formats MODEL CHIP --batch 1,16`` for the table of docs/results/number_formats.md.

Opt-in: nothing here runs unless it is called, and ``Formats()`` changes nothing (tests/test_number_formats.py holds
the engine's result to the last digit). The changes live inside ``scope`` and are undone when it ends. Not
thread-safe: one scope per process at a time.

Where each number comes from
* Cells: our own routed NanGate45 blocks, one flow, one testbench, the same operands in each format
  (physical/openroad/number_formats, data/number_formats/nangate45_format_blocks.json). The engine keeps its measured
  INT8 mesh; another format is that mesh times the ratio of the two routed blocks. An INT8 accumulator change uses the
  ratio of Gemmini-shaped cells, a format change that of weight-stationary cells.
* Block feet: routed. One per column and block of rows: scale, convert to fp32, add to the running sum.
* SRAM, bus and HBM: the engine's own, at the format's stored width, block scales included.
* Casts of FP8 and FP4 elements on the vector lanes: the measured int8 and int4 casts of the same width (assumption).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from vlsr._resources import resource_path
from vlsr.numerics_contract import EVIDENCE

BLOCKS = resource_path("data", "number_formats", "nangate45_format_blocks.json")

# cell format -> (largest |activation|, largest |weight|) in units of the format's smallest step.
# int: symmetric clip at 2^(b-1) - 1. E2M1 (FP4): values up to 6 in steps of 1/2. E4M3 (FP8): 448 in steps of 2^-9.
MAGNITUDE = {"int8": (127, 127), "int4": (127, 7), "mxfp4": (12, 12), "nvfp4": (12, 12),
             "mxfp8": (229376, 229376), "fp8_e4m3": (229376, 229376)}
# Rows one foot serves: a block scale's elements (OCP MX v1.0; NVFP4). Plain FP8 has one scale per tensor; its foot
# only turns the mesh's exact sum into fp32, once per 64 rows.
BLOCK = {"mxfp4": 32, "nvfp4": 16, "mxfp8": 32, "fp8_e4m3": 64}
CELLS = {"int8": "w32", "mxfp4": "fp4", "nvfp4": "nvfp4", "mxfp8": "fp8", "fp8_e4m3": "fp8"}
FEET = {"mxfp4": "f_mxfp4", "nvfp4": "f_nvfp4", "mxfp8": "f_mxfp8", "fp8_e4m3": "f_mxfp8"}
FLOAT_MANTISSA = {"fp32": 23, "fp24": 15, "bf16": 7}
K_MAX = 4096                 # longest weight product the accumulator SRAM must hold exactly


def sum_bits(k: int, a: int, w: int) -> int:
    """Signed bits that hold any sum of ``k`` products |a_i| <= a, |w_i| <= w: the smallest W with
    k a w <= 2^(W-1) - 1. Exact, so a narrower register can overflow and a wider one never helps."""
    return (k * a * w).bit_length() + 1


def widths(fmt: str, rows: int = 64, k: int = K_MAX) -> Dict[str, int]:
    """Exact widths for one cell format: the register each cell adds into, and the accumulator SRAM word. A block
    format's cells only ever sum one block; what leaves its foot is fp32."""
    a, w = MAGNITUDE[fmt]
    if fmt in BLOCK:
        return {"mesh": sum_bits(min(rows, BLOCK[fmt]), a, w), "sram": 32}
    return {"mesh": sum_bits(rows, a, w), "sram": sum_bits(k, a, w)}


@dataclasses.dataclass(frozen=True)
class Formats:
    """One choice per tensor class. None or the default leaves the engine's own choice alone."""
    weights: Optional[str] = None            # stored weights
    activations: Optional[str] = None        # stored activations
    compute: Optional[str] = None            # the cells' format; None: the weights', or int8 cells for int4 weights
    kv_cache: Optional[str] = None
    state: Optional[str] = None              # recurrent state
    accumulator: str = "int32"               # int32 | exact: integer cells' sums, in the mesh and in SRAM
    float_accumulator: str = "fp32"          # fp32 | fp24: SRAM word of bf16 products' sums (attention)
    unpack: str = "wiring"                   # wiring | lanes: int4 weights to int8 cells
    block_bits: str = "exact"                # exact | floor | ceil: bits per value of a block format, its share of the
    #                                          block's scale included. The tile mapper takes whole bits only, so exact
    #                                          (4.5 for nvfp4) falls back to a coarse bound; floor and ceil bracket it.

    def __post_init__(self):
        if self.accumulator not in ("int32", "exact"):
            raise ValueError("accumulator: int32 or exact")
        if self.float_accumulator not in ("fp32", "fp24"):
            raise ValueError("float_accumulator: fp32 or fp24")
        if self.unpack not in ("wiring", "lanes"):
            raise ValueError("unpack: wiring or lanes")
        if self.block_bits not in ("exact", "floor", "ceil"):
            raise ValueError("block_bits: exact, floor or ceil")
        if self.cells not in ("int8", "bf16", *BLOCK):
            raise ValueError(f"compute: no routed cell for {self.cells!r}")

    @property
    def cells(self) -> str:
        return self.compute or ("int8" if self.weights in (None, "int4") else self.weights)

    @property
    def precision(self) -> Dict[str, str]:
        p = {k: getattr(self, k) for k in ("weights", "activations", "kv_cache", "state") if getattr(self, k)}
        if self.cells != "int8" or self.compute:
            p["compute"] = self.cells
        return p


@lru_cache
def blocks() -> Dict[str, Any]:
    return json.loads(BLOCKS.read_text())["blocks"]


def cell(fmts: Formats) -> Dict[str, float]:
    """What the integer or block mesh becomes, as ratios to the engine's INT8, 32-bit mesh, plus its feet."""
    b, f = blocks(), fmts.cells
    keys = ("area_um2", "pj_per_mac", "idle_pj_per_cycle", "leakage_w")
    if f == "int8":
        # The widest circuit that is still at most the bound: the mesh register for K = 64 rows (21 bits).
        # int4 weights in int8 cells need less; the INT8 bound is kept so both weight widths run on one mesh.
        name, ref = ("g21" if fmts.accumulator == "exact" else "g32"), "g32"
    else:
        name, ref = CELLS[f], "w32"
    out = {k: b[name][k] / b[ref][k] for k in keys}
    out["foot"] = {**b[FEET[f]], "rows": BLOCK[f]} if f in FEET else None
    return out


def _reshape(p: Dict[str, Any], fmts: Formats) -> Dict[str, Any]:
    """The logic profile with its INT8 mesh rebuilt for ``fmts``."""
    from vlsr.ir import FORMAT_BITS
    m, f = p["compute"][0], fmts.cells
    if "int8" not in m["macs_per_pe_per_cycle"]:
        raise ValueError("number formats: this chip has no INT8 mesh to rebuild")
    if fmts.float_accumulator != "fp32" and "bf16" in m["accumulator_fmt"]:
        m["accumulator_fmt"]["bf16"] = fmts.float_accumulator
    if f == "bf16":
        return p
    n, clock, (rows, cols) = m["count"], p["matrix"]["clock_ghz"], m["shape"]
    mesh, r = p["matrix"]["meshes"]["int8"], cell(fmts)
    foot, wb = r["foot"], FORMAT_BITS[f] / 8
    feet = cols * rows / foot["rows"] if foot else 0
    pj = m["energy_pj_per_mac"]["int8"] * r["pj_per_mac"] + (foot["pj_per_op"] / foot["rows"] if foot else 0)
    acc = "fp32" if f in BLOCK else ("int32" if fmts.accumulator == "int32" else f"int{widths(f)['sram']}")
    area = mesh["area_mm2"] * r["area_um2"] + feet * (foot["area_um2"] if foot else 0) * 1e-6
    leak = mesh["leakage_w"] * r["leakage_w"] + feet * (foot["leakage_w"] if foot else 0)
    idle = mesh["idle_pj_per_cycle"] * r["idle_pj_per_cycle"] + feet * (foot["idle_pj_per_cycle"] if foot else 0)

    def move(d, value=None, scale=None):
        old = d.pop("int8")
        d[f] = value if value is not None else old if scale is None else old * scale
    for key in ("systolic_columns_by_format", "systolic_fill_cycles_by_format", "macs_per_pe_per_cycle"):
        move(m[key])
    move(m["accumulator_fmt"], acc)
    move(m["energy_pj_per_mac"], pj)
    for key in ("weight_load_pj_per_pe", "stationary_write_energy_pj"):       # per weight: wires and muxes per bit
        move(m[key], scale=wb)
    if "accumulator_add_energy_pj" in m:
        adds = m["accumulator_add_energy_pj"]
        move(adds, adds.get("bf16", adds["int8"]) if acc == "fp32" else adds["int8"])
    if "operand_ingress_bytes_per_s_by_format" in m:
        by = m["operand_ingress_bytes_per_s_by_format"]
        move(by, scale=wb)
        m["operand_ingress_bytes_per_s"] = max(by.values())
    for key in ("per_array_bytes_per_s", "peak_bytes_per_s"):
        move(p["ingress"][key], scale=wb)
    move(p["peak_macs_per_s"])
    p["formats"] = [f if x == "int8" else x for x in p["formats"]]
    m["internal_energy_fraction"] = {k.replace(":int8", f":{f}"): v for k, v in m["internal_energy_fraction"].items()}
    m["area_mm2"] += n * (area - mesh["area_mm2"])
    p["logic_area_estimate_mm2"] += n * (area - mesh["area_mm2"])
    p["compute_area_per_array_mm2"] += area - mesh["area_mm2"]
    m["leakage_w"] += n * (leak - mesh["leakage_w"])
    p["powered_idle_w"][m["name"]] += n * clock / 1000 * (idle - mesh["idle_pj_per_cycle"])
    p["number_formats"] = {"cells": f, "mesh_area_mm2_per_array": area, "mesh_pj_per_mac": pj, "idle_pj_per_cycle": idle,
                           "accumulator": acc, "feet_per_array": feet,
                           "baseline": {k: mesh[k] for k in ("area_mm2", "energy_pj_per_mac", "idle_pj_per_cycle")}}
    return p


LAST: Dict[str, Any] = {}        # what the last scope built (mesh area, pJ per MAC), for reports


@contextmanager
def scope(fmts: Formats):
    """Price every evaluation inside with ``fmts``; the engine is put back afterwards."""
    if fmts == Formats():
        yield
        return
    import vlsr.logic as lg
    from vlsr import vector as vec
    from vlsr.chipspec import runner
    from vlsr.ir import FORMAT_BITS
    saved = (runner._design_scope, runner._mutate, dict(FORMAT_BITS), dict(vec._DIRECT_CONVERSION), set(vec._FLOAT),
             vec.word_casts, vec.conversion)
    changes_mesh = fmts.cells != "int8" or fmts.accumulator != "int32" or fmts.float_accumulator != "fp32"

    @contextmanager
    def design_scope(edits):
        with saved[0](edits):
            inner = lg.logic_profile

            def profile(*a, **k):
                p = _reshape(copy.deepcopy(inner(*a, **k)), fmts)
                LAST.clear(); LAST.update(p.get("number_formats", {}))
                return p
            if changes_mesh:
                lg.logic_profile = profile
            try:
                yield
            finally:
                lg.logic_profile = inner

    def word_casts(op, access, verb):
        """A stored FP8 or FP4 word crosses the fp32 lanes as an integer of its width does: one cast, one multiply by
        its scale, and on the way out one maximum to find that scale. The divide per block is left out (1 in 16 to 32)."""
        fmt = access.tensor.fmt
        if fmt not in BLOCK:
            return saved[5](op, access, verb)
        if verb == "read":
            return {vec._DIRECT_CONVERSION[fmt, "fp32"]: 1.0, "mul": 1.0}
        return {"mul": 1.0, vec._DIRECT_CONVERSION["fp32", fmt]: 1.0, **({"max": 1.0} if fmt != "fp8_e4m3" else {})}

    def conversion(op, source, result):
        """Casts between two stored formats go through fp32, as the engine's own int8 to bf16 cast does."""
        if source != result and "fp32" not in (source, result) and {source, result} & BLOCK.keys():
            return vec._DIRECT_CONVERSION[source, "fp32"], vec._DIRECT_CONVERSION["fp32", result]
        return saved[6](op, source, result)

    def mutate(d, chip, model):
        saved[1](d, chip, model)
        if fmts.precision:
            d["workload"]["precision"] = {**(d["workload"].get("precision") or {}), **fmts.precision}
        if fmts.weights == "int4" and fmts.cells == "int8" and fmts.unpack == "wiring":
            d.setdefault("options", {})["weight_unpack"] = [["int4", "int8"]]
    try:
        runner._design_scope, runner._mutate = design_scope, mutate
        vec.word_casts, vec.conversion = word_casts, conversion
        FORMAT_BITS["fp24"] = 24.0
        for w in range(17, 32):
            FORMAT_BITS[f"int{w}"] = float(w)
        if fmts.block_bits != "exact":
            for f in BLOCK:
                FORMAT_BITS[f] = float(getattr(math, fmts.block_bits)(FORMAT_BITS[f]))
        for f, same in (("mxfp4", "int4"), ("nvfp4", "int4"), ("mxfp8", "int8"), ("fp8_e4m3", "int8")):
            vec._DIRECT_CONVERSION[f, "fp32"] = vec._DIRECT_CONVERSION[same, "fp32"]
            vec._DIRECT_CONVERSION["fp32", f] = vec._DIRECT_CONVERSION["fp32", same]
            vec._FLOAT.add(f)
        yield
    finally:
        runner._design_scope, runner._mutate = saved[:2]
        vec.word_casts, vec.conversion = saved[5:]
        FORMAT_BITS.clear(); FORMAT_BITS.update(saved[2])
        vec._DIRECT_CONVERSION.clear(); vec._DIRECT_CONVERSION.update(saved[3])
        vec._FLOAT.clear(); vec._FLOAT.update(saved[4])


def evaluate(chip, model, batch: int, context: int, formats: Formats = Formats(), **kw) -> Dict[str, Any]:
    """``chip.evaluate`` with ``formats``; the result gains ``number_formats`` when a mesh was rebuilt."""
    if chip.kind != "design":
        raise ValueError("number formats: needs a chip built on one of our characterized designs, not a GPU preset")
    LAST.clear()
    with scope(formats):
        r = chip.evaluate(model, batch, context, **kw)
    if LAST:
        r["number_formats"] = dict(LAST)
    return r


# ---------------------------------------------------------------- what is known about quality
_RUN = "our B300 run, Qwen4-35B-A3B, WikiText-2 (docs/NUMERICS.md)"
_KU = "https://arxiv.org/abs/2610.26083"


def _measured(variant: str) -> str:
    _, ppl, kl, top1 = EVIDENCE["variants"][variant]
    return f"measured: perplexity {ppl:.2f} against 14.23, decode KL {kl:.3f}, top-1 {100 * top1:.0f} %; {_RUN}"


QUALITY = {
    "baseline": _measured("w8a8"),
    "int_exact": "identical results: the sum cannot overflow (proof in docs/results/number_formats.md)",
    "attn_fp24": "unverified; static rule only: 71 dB at 4,096 terms against a 60 dB target",
    "int4": "unverified on this model, and per-channel INT4, the scheme priced here, is the coarsest 4-bit scheme",
    "int4_lanes": "as int4",
    "mxfp4": f"unverified on this model; perplexity +45 % on average over four small models ({_KU})",
    "mxfp4_a8": "unverified on this model; the FP4 cells still see FP4 activations",
    "nvfp4": "unverified on this model; Qwen3-30B-A3B keeps 95.8 to 98.9 % of BF16 over six reasoning tasks (same vLLM "
             f"sweep, router and LM head left in BF16); perplexity +23 % on four small models without calibration ({_KU})",
    "mxfp8": _measured("mxwa"),
    "fp8": "unverified on this model",
    "bf16": "reference",
    "state_bf16": "harmful with round to nearest: Qwen3.5-9B falls from 85.6 to 70.8 % on competition maths; stochastic rounding "
                  "restores it (https://arxiv.org/abs/2611.12127)",
    "state_int8": "robust with stochastic rounding and value-axis scales on Qwen3.5-9B (https://arxiv.org/abs/2611.01864); "
                  "unverified on this model",
    "kv_int8": "unverified on this model",
    "best": "as int4, plus attn_fp24",
}
CHOICES: Dict[str, Tuple[str, Formats]] = {
    "baseline": ("INT8 weights and activations, as designed", Formats()),
    "int_exact": ("INT8 sums at exact width: 21 bits in the mesh, 27 in SRAM", Formats(accumulator="exact")),
    "attn_fp24": ("Attention sums in FP24, not FP32", Formats(float_accumulator="fp24")),
    "state_bf16": ("Recurrent state in BF16, not FP32", Formats(state="bf16")),
    "state_int8": ("Recurrent state in INT8", Formats(state="int8")),
    "kv_int8": ("KV cache in INT8, not BF16", Formats(kv_cache="int8")),
    "int4": ("INT4 weights, widened by wiring into INT8 cells", Formats(weights="int4")),
    "int4_lanes": ("INT4 weights, widened on the vector lanes", Formats(weights="int4", unpack="lanes")),
    "mxfp4": ("MXFP4 weights and activations, FP4 cells", Formats(weights="mxfp4", activations="mxfp4")),
    "mxfp4_a8": ("MXFP4 weights, INT8 stored activations, FP4 cells", Formats(weights="mxfp4", activations="int8")),
    "nvfp4": ("NVFP4 weights and activations, FP4 cells", Formats(weights="nvfp4", activations="nvfp4")),
    "mxfp8": ("MXFP8 weights and activations, FP8 cells", Formats(weights="mxfp8", activations="mxfp8")),
    "fp8": ("FP8 E4M3 weights and activations, FP8 cells", Formats(weights="fp8_e4m3", activations="fp8_e4m3")),
    "bf16": ("BF16 weights and activations", Formats(weights="bf16", activations="bf16")),
    "best": ("INT4 weights by wiring, exact INT and FP24 attention sums",
             Formats(weights="int4", accumulator="exact", float_accumulator="fp24")),
}
BOUNDARIES = ("matrix arrays", "vector lanes", "local SRAM", "shared SRAM", "controller to bank wires", "HBM", "static")


def _boundary(key: str) -> str:
    """The boundary an engine time term or energy component belongs to."""
    if key.startswith("static") or key.startswith("grid_loss"):
        return "static"
    for text, name in (("mxu", "matrix arrays"), ("vpu", "vector lanes"), ("memory:local", "local SRAM"),
                       ("memory:sram", "shared SRAM"), ("logic_controller_to_bank", "controller to bank wires"),
                       ("hbm", "HBM")):
        if text in key:
            return name
    return "static"


def by_boundary(r: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    """Per step: ms each boundary is busy and ms it is the slowest term; per token: mJ, background power under static."""
    out = {b: {"busy_ms": 0.0, "binding_ms": 0.0, "mj_per_token": 0.0} for b in BOUNDARIES}
    for o in r["ops"]:
        busy: Dict[str, float] = {}
        for key, s in (o.get("terms_s") or {}).items():
            if key != "memory_completion":               # an end-to-end latency, not a boundary's own service time
                busy[_boundary(key)] = max(busy.get(_boundary(key), 0.0), s)
        for b, s in busy.items():
            out[b]["busy_ms"] += 1e3 * s
        if o["bound_by"] != "memory_completion":
            out[_boundary(str(o["bound_by"]))]["binding_ms"] += 1e3 * o["time_s"]
    for key, j in r["energy_j_per_token_by_component"].items():
        out[_boundary(key)]["mj_per_token"] += 1e3 * j
    return out


def row(name: str, chip, model, batch: int, context: int, block_bits: str = "exact") -> Dict[str, Any]:
    label, fmts = CHOICES[name]
    if fmts.cells in BLOCK:
        fmts = dataclasses.replace(fmts, block_bits=block_bits)
    r = evaluate(chip, model, batch, context, fmts, keep_ops=True)
    if not r.get("feasible"):
        return {"choice": name, "label": label, "batch": batch, "error": str(r.get("error")), "quality": QUALITY[name]}
    return {"choice": name, "label": label, "batch": batch, "context": context, "tokens_per_s": r["tokens_per_s"],
            "j_per_token": r["energy_j_per_token"], "step_ms": 1e3 * r["step_time_s"],
            "boundaries": by_boundary(r), "hbm_gb_per_step": sum((o["bytes_by_level"] or {}).get("hbm", 0) for o in r["ops"]) / 1e9,
            "mesh": r.get("number_formats"), "precision": r.get("precision"), "quality": QUALITY[name]}


def render(rows) -> str:
    base = {r["batch"]: r for r in rows if r["choice"] == "baseline"}
    out = []
    for r in rows:
        if "error" in r:
            out.append(f"b{r['batch']} {r['label']}: not priced, {r['error']}")
            continue
        b = base.get(r["batch"])
        gain = f" ({100 * (r['tokens_per_s'] / b['tokens_per_s'] - 1):+.1f} %, {100 * (r['j_per_token'] / b['j_per_token'] - 1):+.1f} %)" if b else ""
        out.append(f"b{r['batch']} {r['label']}: {r['tokens_per_s']:.1f} tok/s, {1e3 * r['j_per_token']:.1f} mJ/token{gain}")
        out.append("    " + "; ".join(f"{k} {v['busy_ms']:.2f} ms, {v['mj_per_token']:.1f} mJ" for k, v in r["boundaries"].items()))
        out.append("    quality: " + r["quality"])
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vlsr.number_formats", description=__doc__.split("\n\n")[0],
                                 epilog="choices: " + "; ".join(f"{k} = {v[0]}" for k, v in CHOICES.items()))
    ap.add_argument("model"); ap.add_argument("chip")
    ap.add_argument("--batch", default="16", help="comma-separated"); ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--choices", default="baseline,int_exact,int4", help="comma-separated, or all (about a minute each)")
    ap.add_argument("--block-bits", default="exact", choices=("exact", "floor", "ceil"),
                    help="whole bits per value for nvfp4, mxfp4 and mxfp8, which the tile mapper needs: floor and ceil bracket the exact 4.5, 4.25 and 8.25")
    ap.add_argument("--json", metavar="FILE", help="also write the rows here")
    a = ap.parse_args(argv)
    names = list(CHOICES) if a.choices == "all" else a.choices.split(",")
    if set(names) - set(CHOICES):
        ap.error(f"unknown choice; one of {', '.join(CHOICES)}")
    from vlsr import bundled, cli_input
    from vlsr.chipspec import compile_chip
    from vlsr.spec import load_yaml
    a.model = cli_input.check_model(bundled.model(a.model))         # a bundled name, as every other command takes it
    spec = load_yaml(bundled.chip(a.chip))
    spec.setdefault("thermal", {"mode": "fixed", "junction_c": 25})
    chip = compile_chip(spec)
    rows = [row(n, chip, a.model, int(b), a.context, a.block_bits) for b in a.batch.split(",") for n in names]
    print(render(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

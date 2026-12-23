"""Machines other people built, as inputs, beside what they measured.

    python -m vlsr.ideas.library.machine_published            # every table of docs/results/ideas_machine.md, under a minute

No constant here is fitted. Each comes from the paper or file named beside it. Times only: none of these papers gives an energy a boundary.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence

from vlsr.ideas.memory import dataflow
from vlsr.ir import Access, Op, Tensor, Workload

GB = 1e9


def _row(name, capacity, bandwidth, **more) -> Dict[str, Any]:
    return {"name": name, "capacity": capacity, "bandwidth": bandwidth, "energy_pj_per_bit": None, "technology": "sram", "stream_efficiency": 1.0, "random_access_efficiency": 1.0,
            "access_granularity_bytes": 1, "staged_through": [], "latency_ns": 0.0, "write_latency_ns": 0.0, "io_included": True, **more}


def _chip(name, compute, memory, nests, live, **more) -> Dict[str, Any]:
    return {"name": name, "compute": compute, "memory": memory, "fusion": {"patterns": ["none"], "overlap": {k: True for k in ("softmax", "norm", "activation", "elementwise")}},
            "system": {"chips": 1}, "meta": {"nests": nests, "residency": {"allowed_classes": {m["name"]: live.get(m["name"], []) for m in memory}}}, **more}


def _product(name: str, m: int, n: int, k: int, fmt: str, *, count: int = 1, a_cls="activation", b_cls="weight", flops=None, bytes_=None) -> Op:
    from vlsr.ir import FORMAT_BITS
    size = FORMAT_BITS[fmt] / 8
    a, b, c = bytes_ or (m * k * count * size, k * n * count * size, m * n * count * size)
    return Op(name, "matmul", "decode", flops or 2.0 * m * n * k * count, fmt, (
        Access(Tensor(f"{name}.in", a_cls, a, fmt), read_bytes=a), Access(Tensor(f"{name}.w", b_cls, b, fmt), read_bytes=b), Access(Tensor(f"{name}.out", "activation", c, fmt), write_bytes=c)),
        m=m, n=n, k=k, count=count)


def run(chip: Mapping[str, Any], ops: Sequence[Op]):
    """The engine's own evaluation of a list of operations, and how it ran each."""
    from vlsr.evaluate import evaluate
    from vlsr.spec import hardware_from_dict
    report = evaluate(hardware_from_dict(dict(chip)), Workload("published", "decode", 1, 1, 1, list(ops)), mapper="analytic", exclude_terms=("thermal",))
    return report, report.provenance.get("mapping_decisions", {})


# ---- TPU v1 --------------------------------------------------------------------------
# Jouppi et al., ISCA 2017. Section 2: 256 x 256 INT8, 700 MHz, weight FIFO four tiles deep, 256 clocks to shift a tile in, two tiles of weights in the
# matrix unit, 4 MiB of 32-bit accumulators (4,096 rows of 256), 24 MiB unified buffer. Table 2: 34 GB/s of weight memory.

def tpu_v1() -> Dict[str, Any]:
    clock = 0.7
    chip = _chip("tpu_v1", [{"name": "matrix", "kind": "systolic", "count": 1, "freq_ghz": clock, "shape": [256, 256], "macs_per_pe_per_cycle": {"int8": 1}, "accumulator_fmt": {"int8": "int32"},
                              "dataflow": "weight_stationary", "fold_pipelining": "pipelined", "weight_load_rows_per_cycle": 1},
                             {"name": "activation", "kind": "vector", "count": 1, "freq_ghz": clock, "flops_per_cycle": 256}],
                 [_row("accumulators", "4MiB", 2 * 256 * 4 * clock * GB), _row("unified", "24MiB", 2 * 256 * clock * GB), _row("fifo", "256KiB", 2 * 256 * clock * GB),
                  _row("ddr", "8GiB", 34 * GB, technology="ddr3")], {"levels": {"accumulators": {"overlap": "stream"}}}, {"unified": ["activation"], "ddr": ["weight"]})      # a row leaves for the activation unit when its last sum is in
    return dataflow(chip, ".*", [
        {"level": "ddr", "for": [["G", "rest"], ["N", "rest"], ["K", "rest"]], "keep": ["B"]},
        {"level": "fifo", "keep": ["B"]},
        {"level": "unified", "keep": ["A", "C"]},
        {"level": "accumulators", "for": [["M", "rest"]], "spread": [["K", "min(K, 256)", "y"], ["N", "min(N, 256)", "x"]], "via": "array", "keep": ["C"]},
        {"level": "pe", "keep": ["B"]}])


# Table 1: weights, fully connected layers, batch. Table 3: TOPS, and shares of cycles active, shifting weights, waiting for weights, and not matrix.
TPU_V1 = {"MLP0": (20e6, 5, 200, 12.3, (12.7, 15.9, 53.9, 17.5)), "MLP1": (5e6, 4, 168, 9.7, (10.6, 13.4, 44.2, 31.9)),
          "LSTM0": (52e6, 24, 64, 3.7, (8.2, 15.8, 58.1, 17.9)), "LSTM1": (34e6, 37, 96, 2.8, (10.5, 17.1, 62.1, 10.3))}


def tpu_v1_table() -> List[Dict[str, Any]]:
    """The layer shapes are not in the paper. Equal square layers stand in for them, so the shares are the test and TOPS depends on the packing."""
    out = []
    chip = tpu_v1()
    for app, (weights, layers, batch, tops, shares) in TPU_V1.items():
        n = round(math.sqrt(weights / layers))
        report, how = run(chip, [_product("fc", batch, n, n, "int8")])
        cycles, tiles = how["fc"]["cycles"], math.ceil(n / 256) ** 2
        matrix = 100 - shares[3]
        active, shift = batch * tiles / cycles, 256 * tiles / cycles
        out.append({"app": app, "tops": 2 * batch * n * n / report.step_time_s / 1e12, "tops_published": tops, "active": active, "shift": shift, "stall": 1 - active - shift,
                    "active_published": shares[0] / matrix, "shift_published": shares[1] / matrix, "stall_published": shares[2] / matrix})
    # CNN0: 16 convolutions, 8M weights, 2,888 operations a weight byte, batch 8: 361 positions a board, 3 x 3 x 256 by 256 filters.
    report, how = run(chip, [_product("conv", 361 * 8, 256, 9 * 256, "int8")])
    out.append({"app": "CNN0", "tops": 2 * 361 * 8 * 9 * 65536 / report.step_time_s / 1e12, "tops_published": 86.0, "active": 361 * 8 * 9 / how["conv"]["cycles"], "shift": 0.0, "stall": 0.0,
                "active_published": 1.0, "shift_published": 0.0, "stall_published": 0.0})
    return out


# ---- Eyeriss -------------------------------------------------------------------------
# Chen et al., JSSC 2017. Table IV: 12 x 14 cells at 200 MHz, 108 KB buffer (100 KB for ifmaps and psums), per cell 224 weights, 12 ifmap values, 24 psums,
# 16 bits. Section V-B: filter and psum networks 64 bits a clock, ifmap network 16. Table III: the mapping. Table V: the measurements. Fig. 9: DRAM before compression.

ALEXNET = {  # H, R, E, C, M, stride; m n e p q r t; cells active; processing ms, buffer MB, DRAM MB uncompressed (read off the figure, +-0.03)
    "CONV1": ((227, 11, 55, 3, 96, 4), (96, 1, 7, 16, 1, 1, 2), 154, 16.5, 18.5, 6.05), "CONV2": ((31, 5, 27, 48, 256, 1), (64, 1, 27, 16, 2, 1, 1), 135, 39.2, 77.6, 5.43),
    "CONV3": ((15, 3, 13, 256, 384, 1), (64, 4, 13, 16, 4, 1, 4), 156, 21.8, 50.2, 5.07), "CONV4": ((15, 3, 13, 192, 384, 1), (64, 4, 13, 16, 3, 2, 2), 156, 16.0, 37.4, 3.93),
    "CONV5": ((15, 3, 13, 192, 256, 1), (64, 4, 13, 16, 3, 2, 2), 156, 10.0, 24.9, 2.61)}


def eyeriss() -> Dict[str, Any]:
    clock, cells = 0.2, 168
    return _chip("eyeriss", [{"name": "cells", "kind": "vector", "count": cells, "freq_ghz": clock, "flops_per_cycle": 2, "vector_rates": {"fma": 1}, "executes": ["matmul"]}],
                 [_row("spad", cells * 2 * (224 + 12 + 24), cells * 16 * clock * GB), _row("glb", 108e3, 25 * 8 * clock * GB), _row("dram", "1GiB", 1e3 * GB, technology="dram")],
                 {"levels": {"spad": {"instances": cells, "overlap": {"A": "stream", "B": "none", "C": "stream"}}, "glb": {"overlap": "stream"}},
                  "networks": {"noc": {"kind": "bus", "shape": {"x": 14, "y": 12}, "width": {"A": 2, "B": 8, "C": 8}, "latency": 1}}}, {"dram": ["weight", "activation"]})


def eyeriss_layer(name: str):
    """One layer of AlexNet, four images, by the paper's own mapping. A pass has p t filters, q r channels, n images and e rows of output."""
    (H, R, E, C, M, U), (m, n, e, p, q, r, t), *_ = ALEXNET[name]
    dims = {"N": 4, "M": M, "C": C, "E": E, "F": E, "R": R, "S": R}
    row = f"{U}*E + R" if U > 1 else "E + R"
    column = f"{U}*F + S" if U > 1 else "F + S"
    nest = [{"level": "dram", "for": [["E", "rest"], ["M", math.ceil(M / m)], ["N", math.ceil(4 / n)], ["C", "rest"]]},
            {"level": "glb", "for": [["M", "rest"], ["N", "rest"], ["F", E]], "spread": [["R", R, "y"], ["E", e, "x"], ["M", t, "filters"], ["C", r, "channels"]], "via": "noc", "keep": ["A", "C"]},
            {"level": "spad", "for": [["M", p], ["C", q], ["S", R]]}]
    size = 2.0
    a, b, c = 4 * C * H * H * size, M * C * R * R * size, 4 * M * E * E * size
    op = _product(name, 1, 1, 1, "int8", flops=2.0 * math.prod(dims.values()), bytes_=(a, b, c))
    return op, nest, dims, {"A": f"N, C, {row}, {column}", "B": "M, C, R, S", "C": "N, M, E, F"}


def eyeriss_table() -> List[Dict[str, Any]]:
    out = []
    for name, (_, _, cells, ms, buffer_mb, dram_mb) in ALEXNET.items():
        op, nest, dims, tensors = eyeriss_layer(name)
        chip = eyeriss()
        chip["meta"]["nests"]["networks"]["noc"]["shape"] = {"x": 27, "y": 12, "filters": 4, "channels": 2}      # sets, wherever they sit in the 12 x 14 cells (Fig. 5); the cells are counted
        chip = dataflow(chip, name, nest, dims=dims, tensors=tensors)
        report, how = run(chip, [op])
        found = how[name]
        level = report.ops[0].bytes_by_level
        out.append({"layer": name, "cells": math.prod(found["copies_used"].values()) and found["copies_used"]["spad"], "cells_published": cells, "ms": found["cycles"] / 2e5, "ms_published": ms,
                    "buffer_mb": level["glb"] / 1e6, "buffer_mb_published": buffer_mb, "dram_mb": level["dram"] / 1e6, "dram_mb_published": dram_mb})
    return out


# ---- WSE-2 ---------------------------------------------------------------------------
# WaferLLM, OSDI 2025, section 7: 1.1 GHz, 48 KB a core, two 32-bit operands read and one written a clock (two products of 16-bit values), one 32-bit message a
# link a clock. Luczynski et al., HPDC 2024, section 2: two clocks from a router to its processor.

def wse2(side: int, reduce: str, *, clock: float = 1.1, products: int = 2, cores=None) -> Dict[str, Any]:
    n = side * side
    return _chip(f"wse2_{side}", [{"name": "core", "kind": "vector", "count": n, "freq_ghz": clock, "flops_per_cycle": 2 * products, "vector_rates": {c: products for c in ("fma", "add", "mul", "compare", "reduce", "convert")} |
                                   {"rotate": products / 2, "exp": 1, "rsqrt": 1, "div": 1}, "executes": ["matmul", "vector", "gather"]}],
                 [_row("sram", 48e3 * n * (cores or 1), 24.0 * n * clock * GB)],
                 {"levels": {"sram": {"instances": n, "overlap": "tile"}},
                  "networks": {"mesh": {"kind": "line", "shape": {"x": side, "y": side}, "width": 4, "hop": 1, "ramp": 2, "add": 1, "reduce": reduce}}},
                 {"sram": ["weight", "embedding_table", "kv_cache", "recurrent_state", "activation"]})


def on_the_mesh(side: int) -> List[Dict[str, Any]]:
    """Inputs go down the columns, sums along the rows, the matrix stays where it is."""
    return [{"level": "sram", "remote": True, "keep": ["A", "C"], "spread": [["N", f"min(N, {side})", "y"], ["K", f"min(K, {side})", "x"]], "via": "mesh"},
            {"level": "sram", "for": [["G", "rest"], ["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", "min(K, lanes)"]]}]


SIDES = (120, 240, 360, 480, 600)
GEMV = {  # Fig. 10, clocks, read from the figure's vectors (+-10): the vendor's chain and broadcast, WaferLLM's two-phase reduce
    4096: ((1585, 2006, 2462, 3210, 4226), (1049, 741, 663, 774, 918)), 8192: ((3222, 2352, 2917, 3758, 4333), (2774, 1209, 966, 1021, 1135)),
    16384: ((10300, 4200, 3716, 4004, 4928), (10000, 3087, 1812, 1469, 1426))}


def wafer_table() -> List[Dict[str, Any]]:
    out = []
    for n, (chain, two) in GEMV.items():
        for side, a, b in zip(SIDES, chain, two):
            for how, measured in (("chain", a), ("two_phase", b)):
                op = _product("gemv", 1, n, n, "fp16")
                carried = ()
                ops = [op]
                if how == "two_phase":                         # the vector is already in every core of its column: an earlier product with the same input put it there
                    ops = [_product("first", 1, n, n, "fp16"), op]
                    ops[1] = Op(**{**ops[1].__dict__, "accesses": (ops[0].accesses[0], *ops[1].accesses[1:])})
                    carried = ("A",)
                chip = wse2(side, how, cores=10)               # the figure's matrices are smaller than the SRAM; two of them need not fit for this timing
                if carried:
                    chip = dataflow(dataflow(chip, "gemv", on_the_mesh(side), carried=carried), "first", on_the_mesh(side))
                else:
                    chip = dataflow(chip, "gemv", on_the_mesh(side))
                got = run(chip, ops)[1]["gemv"]["cycles"]
                out.append({"n": n, "side": side, "reduce": how, "clocks": got, "measured": measured, "error": got / measured - 1})
    return out


def both_travel(side: int) -> List[Dict[str, Any]]:
    """A matrix-matrix product whose output stays: at every turn a tile of each input arrives, one along the rows and one along the columns."""
    return [{"level": "sram", "remote": True, "keep": ["A", "B"], "via": "mesh", "for": [["G", "rest"], ["K", f"min(K, {side})"]], "spread": [["M", f"min(M, {side})", "y"], ["N", f"min(N, {side})", "x"]]},
            {"level": "sram", "for": [["M", "rest"], ["N", "rest"], ["K", "rest"]], "spread": [["K", "min(K, lanes)"]]}]


def gemm_table() -> List[Dict[str, Any]]:
    out = []
    for n, points in GEMM.items():
        for side, measured in points.items():
            chip = dataflow(wse2(side, "chain", cores=10), "gemm", both_travel(side))
            got = run(chip, [_product("gemm", n, n, n, "fp16")])[1]["gemm"]["cycles"]
            out.append({"n": n, "side": side, "clocks": got, "measured": measured, "error": got / measured - 1, "left_a_turn": (measured - got) / side})
    return out


GEMM = {  # Fig. 9, clocks of MeshGEMM, read from the figure's vectors (+-1%)
    2048: {180: 294e3, 360: 187e3, 540: 168e3, 720: 173e3}, 4096: {360: 588e3, 540: 438e3, 720: 374e3}, 8192: {360: 3385e3, 540: 1832e3, 720: 1176e3}}


# ---- the arrays of this repository ---------------------------------------------------
# docs/results/array_rtl.md and attention_rtl.md, repro/architecture_review/array_rtl.py: rows, columns, rows of weights a clock, accesses a column of sums a clock, arrays.

SHAPES = {"64x64": (64, 64, 8, 1, 8), "128x64": (128, 64, 16, 2, 4)}
RTL = {  # tokens a tile, K, output blocks on one of eight arrays; clocks in RTL with refresh and without, 64x64 and 128x64
    "dense": (16, 2048, 16, (16700, 8604)), "experts.gate_up, 2 tokens": (2, 2048, 52, (14492, 14584)), "experts.gate_up, 1 token": (1, 2048, 152, (41855, 41929)),
    "experts.down, 2 tokens": (2, 512, 104, (7369, 7480)), "experts.down, 1 token": (1, 512, 304, (21049, 21141))}


def our_array(shape: str, fmt: str = "int8") -> Dict[str, Any]:
    rows, columns, load, ports, arrays = SHAPES[shape]
    columns = columns if fmt == "int8" else columns // 2
    return _chip(f"array_{shape}", [{"name": "array", "kind": "systolic", "count": arrays, "freq_ghz": 1.0, "shape": [rows, columns], "macs_per_pe_per_cycle": {fmt: 1}, "accumulator_fmt": {fmt: "int32"},
                                     "dataflow": "weight_stationary", "fold_pipelining": "pipelined", "weight_load_rows_per_cycle": load, "weight_load_mode": "broadcast",
                                     **({"wave_row_cycles_by_format": {fmt: 3}} if fmt != "int8" else {})}],
                 [_row("sums", "1MiB", ports * columns * 4 * arrays * GB), _row("buffer", "64GiB", 1e6 * GB)],
                 {"levels": {"sums": {"instances": arrays, "overlap": "stream"}, "buffer": {"overlap": "stream"}}}, {"buffer": ["weight", "activation", "kv_cache"]})


def array_table() -> List[Dict[str, Any]]:
    out = []
    for name, (tokens, k, blocks, clocks) in RTL.items():
        for shape, measured in zip(SHAPES, clocks):
            rows, columns, load, ports, arrays = SHAPES[shape]
            spacing = max(tokens * (2 // ports), rows // load)
            mine = blocks * 8 // arrays                        # the RTL's rule: enough blocks take turns that a sum is written before it is read back
            turns = next(b for b in range(math.ceil((rows + 2) / spacing), mine + 1) if mine % b == 0)
            nest = [{"level": "buffer", "for": [["N", "rest"], ["K", "rest"]], "spread": [["N", arrays, "units"]]},
                    {"level": "sums", "for": [["N", turns], ["M", "rest"]], "spread": [["K", f"min(K, {rows})", "y"], ["N", columns, "x"]], "via": "array", "keep": ["C"]}, {"level": "pe", "keep": ["B"]}]
            op = _product("product", tokens, blocks * 8 * columns, k, "int8")
            got = run(dataflow(our_array(shape), "product", nest), [op])[1]["product"]["cycles"]
            out.append({"product": name, "shape": shape, "clocks": got, "rtl": measured, "error": got / measured - 1})
    return out


VALUES = {"64x64": (64, {1: 12632, 2: 6264, 3: 4232}), "128x64": (32, {1: 12184, 2: 5944, 3: 3984, 4: 2872, 5: 2416})}


def sums_table() -> List[Dict[str, Any]]:
    """The value product of one head: F folds of the same four output blocks, eight clocks a tile, so each fold waits for the sum before it."""
    out = []
    for shape, (folds, measured) in VALUES.items():
        rows, _, load, ports, _ = SHAPES[shape]
        for sums, clocks in measured.items():
            nest = [{"level": "buffer", "for": [["K", "rest"]], "spread": [["N", 1, "units"]]},
                    {"level": "sums", "for": [["N", "rest"], ["M", "rest"]], "spread": [["K", rows, "y"], ["N", 32, "x"]], "via": "array", "keep": ["C"], "sums": sums}, {"level": "pe", "keep": ["B"]}]
            op = _product("values", 8 if ports == 2 else 4, 128, folds * rows, "bf16", b_cls="kv_cache")
            got = run(dataflow(our_array(shape, "bf16"), "values", nest), [op])[1]["values"]["steady_cycles"]          # the RTL's count is of a steady stream
            out.append({"shape": shape, "sums": sums, "clocks": got, "rtl": clocks, "error": got / clocks - 1})
    return out


def scalesim_table() -> List[Dict[str, Any]]:
    """One product on one array, folds one after the other: SCALE-Sim v3's clocks (data/validation/crosscheck/arrays_scalesim.json) and ours."""
    import json

    from vlsr._resources import resource_path
    from vlsr.ideas import nest as N
    runs = json.loads(resource_path("data", "validation", "crosscheck", "arrays_scalesim.json").read_text())["rows"]
    laid = {"weight_stationary": ("B", "K", "N", "M"), "input_stationary": ("A", "K", "M", "N"), "output_stationary": ("C", "M", "N", "K")}
    out = []
    for flow, (stays, down, across, streams) in laid.items():
        full, part = [], []
        for r in (r for r in runs if r["dataflow"] == flow):
            side = r["array"]
            box = N.Machine({"sram": N.Level("sram", 1e12, 1e9), "pe": N.Level("pe", 8, math.inf, side * side)},
                            {"array": N.Network("array", "line", {"y": side, "x": side}, {"A": 1, "B": 1, "C": 4}, enter="y", through=True)}, slots=side * side)
            nest = [{"level": "sram", "for": [[across, "rest"], [down, "rest"]], "spread": [[down, f"min({down}, {side})", "y"], [across, f"min({across}, {side})", "x"]], "via": "array"},
                    {"level": "pe", "for": [[streams, "rest"]], "keep": [stays], "overlap": "none"}]
            got = N.plan(nest, N.product(r["m"], r["n"], r["k"]), box).cycles
            # SCALE-Sim ends an output-stationary fold before its outputs are drained, one row a clock. That is added here.
            drains = side * math.ceil(r["m"] / side) * math.ceil(r["n"] / side) if flow == "output_stationary" else 0
            error = got / (r["scalesim"] + drains) - 1
            (full if r[down.lower()] % side == 0 and r[across.lower()] % side == 0 else part).append(error)
        worst = lambda e: max(e, key=abs) if e else 0.0
        out.append({"dataflow": flow, "full tiles": len(full), "worst": f"{worst(full):+.1%}", "with part tiles": len(part), "worst there": f"{worst(part):+.1%}"})
    return out


TABLES = {"TPU v1": tpu_v1_table, "Eyeriss, AlexNet": eyeriss_table, "WSE-2, matrix times vector": wafer_table, "WSE-2, matrix times matrix": gemm_table, "arrays of this repository": array_table, "waiting for sums": sums_table, "SCALE-Sim v3": scalesim_table}


def show(rows: Sequence[Mapping[str, Any]]) -> str:
    keys = list(rows[0])
    text = lambda k, v: f"{v:+.1%}" if k == "error" else f"{v:,.3g}" if isinstance(v, float) and abs(v) < 1000 else f"{v:,.0f}" if isinstance(v, (int, float)) and abs(v) >= 1000 and k != "n" else str(v)
    body = [[text(k, r[k]) for k in keys] for r in rows]
    wide = [max(len(k), *(len(b[i]) for b in body)) for i, k in enumerate(keys)]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(line, wide)) for line in [keys, *body])


if __name__ == "__main__":
    for title, table in TABLES.items():
        print(f"\n{title}\n{show(table())}")

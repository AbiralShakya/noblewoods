"""How large must a matrix product be to fill a mesh of cores with their own SRAM, and what does it cost to start from DRAM?

    python -m vlsr.ideas.library.study_architecture_tiled            # VLSR's answer
    python -m vlsr.ideas.library.study_architecture_tiled measured   # beside the vendor's runs

Two chips people can buy, from the presets ``tenstorrent_wormhole_n150`` and ``tenstorrent_blackhole_p150``, on products of the sizes the vendor measured
(github.com/tenstorrent/tt-metal, tech_reports/GEMM_FLOPS): both inputs and the output interleaved over the DRAM channels.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Sequence, Tuple

from vlsr.ideas import add, dataflow, operation, place, price, resize
from vlsr.ideas.machine import mesh, registers
from vlsr.mappers.base import CapacityError

STORED = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024}          # bytes a value: a tile of 1,024 values and its 64 shared exponents (tech_reports/data_formats)
CHIPS = {"n150": ("tenstorrent_wormhole_n150", (8, 8), 32), "p150": ("tenstorrent_blackhole_p150", (13, 10), 64)}      # preset, grid of compute cores, bytes a clock of one lane
SIZES = {"n150": ((512, 512, 512), (512, 1024, 1024), (1024, 1024, 1024), (1024, 2048, 2048), (2048, 2048, 2048), (2048, 3072, 3072), (3072, 3072, 3072), (3072, 4096, 4096), (4096, 4096, 4096)),
         "p150": ((640, 832, 832), (640, 1664, 1664), (1280, 1664, 1664), (1280, 3328, 3328), (2560, 3328, 3328), (2560, 4992, 4992), (3840, 4992, 4992), (3840, 6656, 6656), (5120, 6656, 6656))}   # M, K, N


def chip(which: str, *, start: str = "gddr6", network: bool = False) -> Dict[str, Any]:
    """``start``: the memory the operands are in. ``network``: the cores' mesh, one lane each way between neighbours."""
    preset, (x, y), lane = CHIPS[which]
    out: Dict[str, Any] = {"extends": preset}
    for unit in ("fpu", "sfpu", "riscv_gather"):                 # a core is three units in the preset, and they share its SRAM
        out = resize(out, unit, count=x * y)
    for what in ("weight", "activation"):
        out = place(out, what, start)
    if network:
        out = add(out, mesh("noc", x, y, bytes_per_clock=lane, stop_mm=1.5, hop=9))                         # nine clocks a router (tt-isa-documentation, NoC)
        out = add(out, registers("dst", 32 * 1024, count=x * y, bytes_per_clock=4096))                      # the matrix unit's result registers, 16 tiles of 16-bit values
        out = add(out, registers("src", 8 * 1024, count=x * y, bytes_per_clock=4096))                       # and its two source registers: two banks of a tile each
    return out


def product(m: int, k: int, n: int, fmt: str):
    each = STORED[fmt]
    return operation("gemm", m=m, n=n, k=k, fmt=fmt, input_bytes=m * k * each, weight_bytes=k * n * each, output_bytes=m * n * each)


def broadcast(which: str) -> List[Dict[str, Any]]:
    """The output stays in the cores. At every turn a block of columns of the first input goes along the rows and a block of rows of the second along the columns.
    Inside a core, results of 2 by 4 tiles stay in the unit's registers while the block of K passes."""
    x, y = CHIPS[which][1]
    return [{"level": "gddr6", "for": [["K", "fit"]], "spread": [["M", y, "y"], ["N", x, "x"]], "via": "noc"},
            {"level": "l1", "for": [["M", "rest"], ["N", "rest"]]},
            {"level": "dst", "keep": ["C"], "for": [["K", "rest"], ["M", 2], ["N", 4]]},
            {"level": "src", "keep": ["A", "B"], "for": [["M", 4], ["K", 2], ["N", "32 * 128 / lanes"]], "spread": [["M", 8], ["K", 16], ["N", "lanes / 128"]]}]


def answer(which: str, m: int, k: int, n: int, fmt: str) -> Dict[str, Any]:
    """Three descriptions of the same run, each with more of the machine in it. Microseconds; None where the operands do not fit."""
    asked = {"in SRAM": chip(which, start="l1"), "from DRAM": chip(which), "over the mesh": dataflow(chip(which, network=True), "gemm", broadcast(which))}
    out: Dict[str, Any] = {"chip": which, "M": m, "K": k, "N": n, "format": fmt}
    for name, described in asked.items():
        try:
            out[name] = price(described, [product(m, k, n, fmt)], exclude=("thermal", "power_limit")).time_s * 1e6      # the presets' energies are shares of the board's rating
        except CapacityError:
            out[name] = None
    return out


def ideal(which: str, m: int, k: int, n: int, fmt: str) -> float:
    """Microseconds at the matrix units' rate: 8 x 16 x 16 products a clock, half that in BF16 (two fidelity phases)."""
    (x, y), clock = CHIPS[which][1], {"n150": 1.0, "p150": 1.35}[which]
    return m * k * n / (x * y * 2048 * (0.5 if fmt == "bf16" else 1.0)) / clock / 1e3


def answers() -> List[Dict[str, Any]]:
    from concurrent.futures import ProcessPoolExecutor
    points = [(which, *size, fmt) for which in CHIPS for size in SIZES[which] for fmt in STORED]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(answer, *zip(*points)))
    return [{**r, "peak alone": ideal(*point)} for r, point in zip(rows, points)]


def shares(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Share of the grid's peak rate."""
    part = lambda r, name: "-" if r[name] is None else f"{r['peak alone'] / r[name]:.0%}"
    return [{**{k: r[k] for k in ("chip", "M", "K", "N", "format")}, **{name: part(r, name) for name in ("in SRAM", "from DRAM", "over the mesh")}, "us, mesh": r["over the mesh"]} for r in rows]


def main(*asked: str) -> None:
    from vlsr.ideas.library.machine_published import show
    print("Share of the grid's peak rate, by what is described\n" + show(shares(answers())))


if __name__ == "__main__":
    main(*sys.argv[1:])

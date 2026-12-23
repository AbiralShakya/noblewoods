"""How large must a matrix product be to fill a mesh of cores with their own SRAM, and what does it cost to start from DRAM?

    python -m vlsr.ideas.library.study_architecture_tiled            # VLSR's answer
    python -m vlsr.ideas.library.study_architecture_tiled measured   # beside 172 of the vendor's runs, 40 seconds

Two chips people can buy, from the presets ``tenstorrent_wormhole_n150`` and ``tenstorrent_blackhole_p150``, on products of the sizes the vendor measured
(github.com/tenstorrent/tt-metal, tech_reports/GEMM_FLOPS): both inputs and the output interleaved over the DRAM channels.
"""
from __future__ import annotations

import statistics
import sys
from typing import Any, Dict, List, Sequence, Tuple

from vlsr.ideas import add, dataflow, operation, place, price, resize
from vlsr.ideas.machine import mesh, registers
from vlsr.ideas.memory import hardware
from vlsr.mappers.base import CapacityError

STORED = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024}          # bytes a value: a tile of 1,024 values and its 64 shared exponents (tech_reports/data_formats)
CHIPS = {"n150": ("tenstorrent_wormhole_n150", (8, 8), 32), "p150": ("tenstorrent_blackhole_p150", (13, 10), 64)}      # preset, grid of compute cores, bytes a clock of one lane
SIZES = {"n150": ((512, 512, 512), (512, 1024, 1024), (1024, 1024, 1024), (1024, 2048, 2048), (2048, 2048, 2048), (2048, 3072, 3072), (3072, 3072, 3072), (3072, 4096, 4096), (4096, 4096, 4096)),
         "p150": ((640, 832, 832), (640, 1664, 1664), (1280, 1664, 1664), (1280, 3328, 3328), (2560, 3328, 3328), (2560, 4992, 4992), (3840, 4992, 4992), (3840, 6656, 6656), (5120, 6656, 6656))}   # M, K, N


def chip(which: str, *, start: str = "gddr6", network: bool = False, result_in: str = "") -> Dict[str, Any]:
    """``start``: the memory the operands are in. ``result_in``: where the first input and the result are, if elsewhere. ``network``: the cores' mesh, one lane each
    way between neighbours, and the matrix unit's registers."""
    preset, (x, y), lane = CHIPS[which]
    out: Dict[str, Any] = {"extends": preset}
    for unit in ("fpu", "sfpu", "riscv_gather"):                 # a core is three units in the preset, and they share its SRAM
        out = resize(out, unit, count=x * y)
    out = place(place(out, "weight", start), "activation", result_in or start)
    if network:
        out = add(out, mesh("noc", x, y, bytes_per_clock=lane, stop_mm=1.5, hop=9))                         # nine clocks a router (tt-isa-documentation, NoC)
        out = add(out, registers("dst", 32 * 1024, count=x * y, bytes_per_clock=4096))                      # the matrix unit's result registers, 16 tiles of 16-bit values
        out = add(out, registers("src", 8 * 1024, count=x * y, bytes_per_clock=4096))                       # and its two source registers: two banks of a tile each
    return out


def product(m: int, k: int, n: int, fmt: str):
    each = STORED[fmt]
    return operation("gemm", m=m, n=n, k=k, fmt=fmt, input_bytes=m * k * each, weight_bytes=k * n * each, output_bytes=m * n * each)


def broadcast(which: str) -> List[Dict[str, Any]]:
    """The output stays in the cores, in blocks of at most 512 x 512 a core. At every turn a block of columns of the first input goes along the rows and a block of
    rows of the second along the columns. Inside a core, results of 2 by 4 tiles stay in the unit's registers while the block of K passes."""
    x, y = CHIPS[which][1]
    return [{"level": "gddr6", "for": [["M", f"ceil(M / {512 * y})"], ["N", f"ceil(N / {512 * x})"], ["K", "fit"]], "spread": [["M", y, "y"], ["N", x, "x"]], "via": "noc"},
            {"level": "l1", "for": [["M", "rest"], ["N", "rest"]]},
            {"level": "dst", "keep": ["C"], "for": [["K", "rest"], ["M", 2], ["N", 4]]},
            {"level": "src", "keep": ["A", "B"], "for": [["M", 4], ["K", 2], ["N", "32 * 128 / lanes"]], "spread": [["M", 8], ["K", 16], ["N", "lanes / 128"]]}]


def microseconds(described: Dict[str, Any], *what: Any) -> Any:
    try:
        return price(described, [product(*what)], exclude=("thermal", "power_limit")).time_s * 1e6      # the presets' energies are shares of the board's rating
    except CapacityError:
        return None


def answer(which: str, m: int, k: int, n: int, fmt: str) -> Dict[str, Any]:
    """Three descriptions of the same run, each with more of the machine in it. Microseconds; None where the operands do not fit."""
    asked = {"in SRAM": chip(which, start="l1"), "from DRAM": chip(which), "over the mesh": dataflow(chip(which, network=True), "gemm", broadcast(which))}
    return {"chip": which, "M": m, "K": k, "N": n, "format": fmt, **{name: microseconds(described, m, k, n, fmt) for name, described in asked.items()}}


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


# ---- beside the vendor's runs --------------------------------------------------------
# Elapsed microseconds, commands replayed from a trace; BF16 at HiFi2, BFP8 and BFP4 at LoFi; (M, K, N). "default": the program the library picks, everything in DRAM.
# "SRAM": tuned, the first input and the result in the cores. "DRAM": tuned, everything in DRAM.

MEASURED = {
    ("n150", "default"): {
        "bf16": {(512, 512, 512): 20, (512, 1024, 1024): 115.2, (512, 1024, 2048): 140.7, (1024, 1024, 1024): 69, (1024, 1024, 2048): 113.1, (1024, 2048, 2048): 159.7, (2048, 2048, 2048): 298.9, (2048, 2048, 3072): 450.6, (2048, 3072, 3072): 576.9, (3072, 3072, 3072): 886.2, (3072, 3072, 4096): 1142.6, (3072, 4096, 4096): 1458.8, (4096, 4096, 4096): 2008.5},
        "bfp8": {(512, 512, 512): 14.2, (512, 1024, 1024): 72.4, (512, 1024, 2048): 86.5, (1024, 1024, 1024): 41, (1024, 1024, 2048): 66.1, (1024, 2048, 2048): 89.8, (2048, 2048, 2048): 156, (2048, 2048, 3072): 235.4, (2048, 3072, 3072): 297.1, (3072, 3072, 3072): 438.8, (3072, 3072, 4096): 577.4, (3072, 4096, 4096): 729.2, (4096, 4096, 4096): 927.3},
        "bfp4": {(512, 512, 512): 12.3, (512, 1024, 1024): 56.6, (512, 1024, 2048): 62, (1024, 1024, 1024): 27.2, (1024, 1024, 2048): 44.9, (1024, 2048, 2048): 63.5, (2048, 2048, 2048): 114.9, (2048, 2048, 3072): 173.4, (2048, 3072, 3072): 231.7, (3072, 3072, 3072): 336.4, (3072, 3072, 4096): 439.4, (3072, 4096, 4096): 558.7, (4096, 4096, 4096): 746.7},
    },
    ("p150", "default"): {
        "bf16": {(640, 832, 832): 18.1, (640, 1664, 1664): 32.4, (640, 1664, 3328): 54.4, (1280, 1664, 1664): 48.3, (1280, 1664, 3328): 84.8, (1280, 3328, 3328): 127.1, (2560, 3328, 3328): 239.7, (2560, 3328, 4992): 343.9, (2560, 4992, 4992): 465.2, (3840, 4992, 4992): 699.4, (3840, 4992, 6656): 941.2, (3840, 6656, 6656): 1211.1, (5120, 6656, 6656): 1609.8},
        "bfp8": {(640, 832, 832): 15.2, (640, 1664, 1664): 24.5, (640, 1664, 3328): 38.2, (1280, 1664, 1664): 31.9, (1280, 1664, 3328): 50.7, (1280, 3328, 3328): 72.8, (2560, 3328, 3328): 127, (2560, 3328, 4992): 181.5, (2560, 4992, 4992): 243.9, (3840, 4992, 4992): 358.2, (3840, 4992, 6656): 480.1, (3840, 6656, 6656): 614.6, (5120, 6656, 6656): 812.8},
        "bfp4": {(640, 832, 832): 13.5, (640, 1664, 1664): 21, (640, 1664, 3328): 30.8, (1280, 1664, 1664): 25.1, (1280, 1664, 3328): 39.5, (1280, 3328, 3328): 60.3, (2560, 3328, 3328): 110, (2560, 3328, 4992): 156.9, (2560, 4992, 4992): 219.6, (3840, 4992, 4992): 324.7, (3840, 4992, 6656): 435.4, (3840, 6656, 6656): 562.3, (5120, 6656, 6656): 744},
    },
    ("n150", "SRAM"): {
        "bf16": {(512, 512, 512): 12.5, (512, 1024, 1024): 28.3, (512, 1024, 2048): 50.8, (1024, 1024, 1024): 37.3, (1024, 1024, 2048): 65.7, (1024, 2048, 2048): 123.5, (2048, 2048, 2048): 224.2, (2048, 2048, 3072): 334.9, (2048, 3072, 3072): 500.4, (3072, 3072, 3072): 773.6},
        "bfp8": {(512, 512, 512): 11.2, (512, 1024, 1024): 20, (512, 1024, 2048): 32, (1024, 1024, 1024): 23.1, (1024, 1024, 2048): 38.4, (1024, 2048, 2048): 69.2, (2048, 2048, 2048): 124.4, (2048, 2048, 3072): 185, (2048, 3072, 3072): 272.1, (3072, 3072, 3072): 409.1, (3072, 3072, 4096): 537.1},
        "bfp4": {(512, 512, 512): 10, (512, 1024, 1024): 16.9, (512, 1024, 2048): 25.8, (1024, 1024, 1024): 18.5, (1024, 1024, 2048): 29.8, (1024, 2048, 2048): 51.7, (2048, 2048, 2048): 93.8, (2048, 2048, 3072): 139.2, (2048, 3072, 3072): 202.2, (3072, 3072, 3072): 296.1, (3072, 3072, 4096): 392.5, (3072, 4096, 4096): 530.5, (4096, 4096, 4096): 698.3},
    },
    ("n150", "DRAM"): {
        "bf16": {(3072, 3072, 4096): 1149.3, (3072, 4096, 4096): 1386.3, (3328, 2560, 2560): 727.9, (4096, 4096, 4096): 2008, (8192, 8192, 8192): 13551.7, (16384, 16384, 16384): 103052},
        "bfp8": {(3328, 2560, 2560): 390.4, (4096, 4096, 4096): 978, (8192, 8192, 8192): 7068.3, (16384, 16384, 16384): 53902.5},
        "bfp4": {(3328, 2560, 2560): 266.1, (8192, 8192, 8192): 5612.3, (16384, 16384, 16384): 44041.7},
    },
    ("p150", "SRAM"): {
        "bf16": {(640, 832, 832): 13.3, (640, 1664, 1664): 23.5, (640, 1664, 3328): 37.7, (1280, 1664, 1664): 28.7, (1280, 1664, 3328): 52.1, (1280, 3328, 3328): 97.3, (2560, 3328, 3328): 183.1, (2560, 3328, 4992): 271.6, (2560, 4992, 4992): 401.7, (3840, 4992, 4992): 604.4},
        "bfp8": {(640, 832, 832): 12.3, (640, 1664, 1664): 20.1, (640, 1664, 3328): 29.9, (1280, 1664, 1664): 20.8, (1280, 1664, 3328): 31.9, (1280, 3328, 3328): 53.7, (2560, 3328, 3328): 97, (2560, 3328, 4992): 142.9, (2560, 4992, 4992): 208.8, (3840, 4992, 4992): 309.9, (3840, 4992, 6656): 407.7},
        "bfp4": {(640, 832, 832): 11.8, (640, 1664, 1664): 18.8, (640, 1664, 3328): 27.1, (1280, 1664, 1664): 19.6, (1280, 1664, 3328): 30.5, (1280, 3328, 3328): 52.6, (2560, 3328, 3328): 96.4, (2560, 3328, 4992): 142, (2560, 4992, 4992): 207.4, (3840, 4992, 4992): 305.1, (3840, 4992, 6656): 403.1, (3840, 6656, 6656): 534.4, (5120, 6656, 6656): 707.4},
    },
    ("p150", "DRAM"): {
        "bf16": {(3840, 4992, 6656): 952.7, (3840, 6656, 6656): 1201.2, (4160, 4160, 4160): 540.4, (5120, 6656, 6656): 1609.9, (10240, 13312, 13312): 12722.6, (20480, 26624, 26624): 121322},
        "bfp8": {(4160, 4160, 4160): 282.5, (5120, 6656, 6656): 837.1, (10240, 13312, 13312): 6188.6, (20480, 26624, 26624): 62425.1},
        "bfp4": {(4160, 4160, 4160): 247, (10240, 13312, 13312): 5686.1, (20480, 26624, 26624): 52535.1},
    },
}

# What the presets do not know, each from the runs named: (operands, format, size)
SMALL, LARGE, WIDE = ("SRAM", "bfp4", (1024, 1024, 1024)), ("SRAM", "bfp4", (4096, 4096, 4096)), ("SRAM", "bf16", (3072, 3072, 3072))
CALIBRATED = {"n150": (SMALL, LARGE, WIDE), "p150": (("SRAM", "bfp4", (1280, 1664, 1664)), ("SRAM", "bfp4", (5120, 6656, 6656)))}


def characterize(which: str) -> Dict[str, float]:
    """Launch: the time left when the work goes to zero. A tile's product: the slope of time over work in BFP4, whose values are small enough to never wait for the unpackers.
    On the n150 the same slope in BF16 is 1.7 clocks a clock, which is taken as the rate at which a core unpacks operands into the matrix unit."""
    run = lambda where: (MEASURED[which, where[0]][where[1]][where[2]], ideal(which, *where[2], where[1]))
    (t0, w0), (t1, w1), *wide = map(run, CALIBRATED[which])
    slope = (t1 - t0) / (w1 - w0)
    out = {"launch_us": t0 - slope * w0, "slowdown": slope}
    if wide:
        t, w = wide[0]
        clocks = 32 * (t - out["launch_us"]) / w                                     # of one 32 x 32 x 32 product, 32 clocks at the peak rate
        out["unpack_bytes_per_clock"] = 1.25 * 1024 * STORED["bf16"] / clocks         # one tile of the second input, and a fourth of one of the first
    return out


def characterized(which: str, operands: str) -> Dict[str, Any]:
    """The mesh description with those numbers in it, as parts."""
    known, (x, y) = characterize(which), CHIPS[which][1]
    out, nest = hardware(chip(which, network=True, result_in="l1" if operands == "SRAM" else "")), broadcast(which)
    for unit in out["compute"]:
        if unit["name"] == "fpu":
            unit["launch_overhead_us"] = known["launch_us"]
        if which == "p150":                                                         # the same share in every format: as if the clock were 1.22 GHz and not 1.35
            unit["freq_ghz"] /= known["slowdown"]
    if which == "n150":
        nest[2]["start"] = 16 * (known["slowdown"] - 1)                             # clocks a tile's product costs beyond its multiplications
        out = add(out, registers("unpack", 8 * 1024, count=x * y, bytes_per_clock=2 * known["unpack_bytes_per_clock"]))        # in and out again
        nest.insert(3, {"level": "unpack", "keep": ["A", "B"]})
    return dataflow(out, "gemm", nest)


def _three(point) -> Tuple[Any, ...]:
    which, operands, fmt, size = point
    there = {"result_in": "l1"} if operands == "SRAM" else {}
    return (microseconds(chip(which, **there), *size, fmt), microseconds(dataflow(chip(which, network=True, **there), "gemm", broadcast(which)), *size, fmt),
            microseconds(characterized(which, operands), *size, fmt))


def against() -> List[Dict[str, Any]]:
    """VLSR's time over the measured one, run by run."""
    from concurrent.futures import ProcessPoolExecutor
    points = [(which, operands, fmt, size) for (which, operands), per in MEASURED.items() for fmt, runs in per.items() for size in runs]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(_three, points, chunksize=4))
    names = ("preset", "with the mesh", "with measured parts")
    return [{"chip": w, "operands": o, "format": f, "size": size, "used": (o, f, size) in CALIBRATED[w], "us": MEASURED[w, o][f][size],
             **{name: t / MEASURED[w, o][f][size] for name, t in zip(names, times)}} for (w, o, f, size), times in zip(points, found)]


def summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Runs used for the characterization are left out. Short: 512 or 640 rows, 8 to 16 tiles for 8 or 10 rows of cores."""
    out = []
    for which in CHIPS:
        for operands in ("SRAM", "DRAM", "default"):
            for short in (False, True):
                mine = [r for r in rows if (r["chip"], r["operands"]) == (which, operands) and not r["used"] and (r["size"][0] in (512, 640)) == short]
                if mine:
                    row = {"chip": which, "operands": operands, "rows": "few" if short else "1,024 up", "runs": len(mine)}
                    for name in ("preset", "with the mesh", "with measured parts"):
                        got = [r[name] for r in mine]
                        row[name] = f"{statistics.median(got):.2f} ({min(got):.2f} to {max(got):.2f})"
                    out.append(row)
    return out


def main(*asked: str) -> None:
    from vlsr.ideas.library.machine_published import show
    if "measured" not in asked:
        print("Share of the grid's peak rate, by what is described\n" + show(shares(answers())))
        return
    for which in CHIPS:
        print(which, {k: round(v, 3) for k, v in characterize(which).items()})
    print("\nVLSR's time over the measured one: median (least to most)\n" + show(summary(against())))


if __name__ == "__main__":
    main(*sys.argv[1:])

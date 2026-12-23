"""How many chiplets is one layer worth? A 36-chiplet inference package (Shao et al., MICRO 2019), described from its Table 2 and priced layer by layer.

    python -m vlsr.ideas.library.study_architecture_chiplets            # VLSR's answer, 20 seconds
    python -m vlsr.ideas.library.study_architecture_chiplets measured   # the same beside the silicon

Everything in ``package()`` is in the paper's Tables 1 and 2 and Section 3 unless a comment says otherwise. Times only: no energy per buffer is published.
"""
from __future__ import annotations

import itertools
import math
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

from vlsr.ideas import dataflow, operation, price

CLOCK = 1.03                    # GHz, Section 4.1
PES, MACS = 16, 64              # processing elements a chiplet; 8 vector units of 8
NOC, NOP = 68 / CLOCK, 100 / CLOCK                  # bytes a clock: a PE's port, a chiplet's links together (Table 2)
NOC_HOP, NOP_HOP = 10 * CLOCK, 20 * CLOCK           # clocks a hop (Table 2)

# ResNet-50, one image. Name: output positions, outputs, inputs, kernel.
LAYERS = {"res2a_branch1": (56 * 56, 256, 64, 1), "res2a_branch2b": (56 * 56, 64, 64, 3), "res3a_branch1": (28 * 28, 512, 256, 1), "res3a_branch2a": (28 * 28, 128, 256, 1), "res3b_branch2b": (28 * 28, 128, 128, 3),
          "res4a_branch1": (14 * 14, 1024, 512, 1), "res4b_branch2a": (14 * 14, 256, 1024, 1), "res5a_branch1": (7 * 7, 2048, 1024, 1),
          "res5b_branch2b": (7 * 7, 512, 512, 3)}


def package(chiplets: int, across: Tuple[int, int], *, nop: float = 1.0, hop: float = 1.0, pes: Tuple[int, int] = (4, 4)) -> Dict[str, Any]:
    """``nop``, ``hop``: the package network's bandwidth and latency, times the prototype's."""
    row = lambda name, size, per_clock, count: {"name": name, "capacity": size * count, "bandwidth": per_clock * count * CLOCK * 1e9, "energy_pj_per_bit": None, "technology": "sram", "stream_efficiency": 1.0,
                                                "random_access_efficiency": 1.0, "access_granularity_bytes": 1, "staged_through": [], "latency_ns": 0.0, "write_latency_ns": 0.0, "io_included": True}
    units = chiplets * PES
    line = lambda shape, width, hop: {"kind": "line", "shape": dict(zip("xy", shape)), "width": width, "hop": hop, "ramp": 0, "add": 1, "reduce": "chain"}
    return {"name": f"package_{chiplets}", "compute": [{"name": "pe", "kind": "vector", "count": units, "freq_ghz": CLOCK, "flops_per_cycle": 2 * MACS, "vector_rates": {"fma": MACS}, "executes": ["matmul"], "accumulator_fmt": {"int8": "int24"}}],
            "memory": [row("weights", 32 * 1024, MACS, units), row("inputs", 8 * 1024, 16, units), row("sums", 3 * 1024, 48, units),      # an 8-value vector in and 8 sums read and written a clock
                       row("global", 2 ** 24, 3 * NOC, chiplets)],                  # 64 KiB with three router ports. Made larger: the paper loads inputs before the clock starts
            "fusion": {"patterns": ["none"]}, "system": {"chips": 1},
            "meta": {"residency": {"allowed_classes": {"weights": ["weight"], "inputs": [], "sums": [], "global": ["activation"]}},
                     "nests": {"levels": {"weights": {"instances": units, "overlap": "stream"}, "inputs": {"instances": units, "overlap": "stream"}, "sums": {"instances": units, "overlap": "stream"},
                                          "global": {"instances": chiplets}},
                               "networks": {"noc": line(pes, NOC, NOC_HOP), "nop": line(across, NOP * nop, NOP_HOP * hop)}}}}


def halves(n: int) -> List[Tuple[int, int, int]]:
    """Every way to write a power of two as inputs x outputs x positions."""
    powers = [2 ** i for i in range(int(math.log2(n)) + 1)]
    return [(k, o, n // (k * o)) for k in powers for o in powers if n % (k * o) == 0]


def tilings(chiplets: int, pes: int = PES, positions: bool = True) -> Iterator[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """``positions``: chiplets may also take different positions of the image, each with a copy of the weights."""
    return ((outer, inner) for outer, inner in itertools.product(halves(chiplets), halves(pes)) if positions or outer[2] == inner[2] == 1)


def nest(name: str, package_split, chip_split, *, waits: bool = False) -> List[Dict[str, Any]]:
    """Weights stay where they are. Inputs go down the columns of the package and of each chiplet, partial sums along the rows (the paper's Listing 2).
    A PE takes positions in blocks that its 8 KiB of inputs and 3 KiB of 24-bit sums hold. ``waits``: no position is sent before the sums of the one before it are back,
    which the paper does not say; it is what the straight line of its Fig. 9 looks like."""
    m, n, k, kernel = LAYERS[name]
    mine = max(1, math.ceil(k * kernel ** 2 / (package_split[0] * chip_split[0])))        # inputs of one PE
    spread = lambda k, n, m: [["K", k, "x"], ["N", n, "y"], ["M", m, "y"]]
    block = 1 if waits else f"min(M, 128, {max(1, 8192 // mine)})"
    return [{"level": "global", "remote": True, "keep": ["A", "C"], "via": "nop", "spread": spread(*package_split), **({"for": [["M", "rest"]]} if waits else {})},
            {"level": "global", "keep": [], "via": "noc", "spread": spread(*chip_split), **({"overlap": "none"} if waits else {})},
            {"level": "weights", "keep": ["B"], **({} if waits else {"for": [["M", "rest"]]})},
            {"level": "inputs", "keep": ["A"], "for": [["N", "rest"]]},
            {"level": "sums", "keep": ["C"], "for": [["K", "rest"], ["M", block]], "spread": [["K", 8], ["N", 8]]}]


def layer(name: str):
    m, n, k, kernel = LAYERS[name]
    return operation(name, m, n, k * kernel ** 2, "int8", input_bytes=m * k)              # a window's neighbours share their inputs


def best(name: str, chiplets: int, pes: int = PES, *, waits: bool = False, **network: float) -> Dict[str, Any]:
    """The fastest uniform tiling, as the paper's mapper looks for."""
    found: Optional[Dict[str, Any]] = None
    for outer, inner in tilings(chiplets, pes, positions=not waits):
        across = outer[0], outer[1] * outer[2]
        chip = package(chiplets, across, pes=(inner[0], inner[1] * inner[2]), **network)
        try:
            row = price(dataflow(chip, name, nest(name, outer, inner, waits=waits)), [layer(name)]).operations[0]
        except ValueError:                                                                 # a tile that does not fit
            continue
        if found is None or row["cycles"] < found["cycles"]:
            found = {"layer": name, "chiplets": chiplets, "split": outer, "inside": inner, **row}
    if found is None:
        raise ValueError(f"no tiling of {name} on {chiplets} chiplets fits")
    return found


COUNTS = (1, 2, 4, 8, 16, 32)


def fits(name: str, chiplets: int) -> Optional[Dict[str, Any]]:
    try:
        return best(name, chiplets)
    except ValueError:                                     # the weights of res5a need four chiplets
        return None


def curve(name: str) -> Dict[str, Any]:
    clocks = {c: found["cycles"] for c in COUNTS if (found := fits(name, c))}
    first = min(clocks)
    return {"layer": name, **{str(c): f"{clocks[c] / clocks[first]:.3f}" if c in clocks else "-" for c in COUNTS}, "best at": min(clocks, key=clocks.get), "us on fewest": clocks[first] / CLOCK / 1e3}


def scaling() -> List[Dict[str, Any]]:
    """Time of each layer on 1 to 32 chiplets, over its time on the fewest that hold its weights."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(curve, LAYERS))


def one_or_many(name: str = "res4a_branch1") -> List[Dict[str, Any]]:
    """The same number of PEs on one chiplet, and one on each of as many chiplets (Fig. 6)."""
    one = best(name, 1, 1)["cycles"]
    return [{"PEs": n, "one chiplet": best(name, 1, n)["cycles"] / one, "many chiplets": best(name, n, 1)["cycles"] / one} for n in (1, 2, 4, 8, 16)]


def network(name: str = "res3a_branch1") -> List[Dict[str, Any]]:
    """Step time over the prototype's, with a package network of other bandwidth and latency."""
    out = []
    for chiplets in (4, 8, 16, 32):
        base = best(name, chiplets)["cycles"]
        out.append({"chiplets": chiplets, **{f"bandwidth x{f:g}": best(name, chiplets, nop=f)["cycles"] / base for f in (0.25, 0.5, 2, 4)},
                    **{f"hop x{f:g}": best(name, chiplets, hop=f)["cycles"] / base for f in (2, 4, 8)}})
    return out


def dollars() -> List[Dict[str, Any]]:
    """The other side of the split: four 213 mm2 dies against one of 777 mm2 with the same cores, 14 nm class (AMD, 'AMD Optimizes EPYC Memory with NUMA', 2018).
    Silicon only, which is what the vendor compares. The ratio does not depend on the wafer's price."""
    from vlsr.dollar_model import Die, good_die_cost
    out = []
    for d0 in (0.07, 0.1, 0.2, 0.3):
        cost = lambda area: good_die_cost(Die("die", area, 16), overrides={"defect_density_per_cm2": d0})
        whole, part = cost(777), cost(213)
        out.append({"defects/cm2": d0, "yield 777 mm2": whole["yield_"], "yield 213 mm2": part["yield_"], "four small / one large": 4 * part["usd"] / whole["usd"]})
    return out


TABLES = {"Time over one chiplet's, by chiplets": scaling, "The same PEs on one chiplet or many": one_or_many, "Time over the prototype's, res3a_branch1": network, "Cost of silicon": dollars}


def main(*asked: str) -> None:
    from vlsr.ideas.library.machine_published import show
    for title, table in TABLES.items():
        print(f"\n{title}\n{show(table())}")


if __name__ == "__main__":
    main(*sys.argv[1:])

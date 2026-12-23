"""Split one of our chips into equal chiplets on the same interposer, and price the package.

    python -m vlsr.chiplets examples/chips/nw45_vlsr.yaml --dies 4 --batch 16

The chip file is not changed. ``split_chip`` divides what it states: each of N chiplets gets 1/N of the arrays, vector
banks, SRAM, die outline, power budget and HBM channels, so the package holds the same hardware as the one die. Below
one stack per chiplet, a chiplet owns a share of a stack's channels (HBM4 has 32 independent ones, JESD270-4); the
wiring from one stack to several chiplets is assumed to route at the one-die length.

The chiplets are joined by the UCIe-class ring of examples/design/packaging/chiplets_4x.yaml: 256 lanes a port at
8 Gb/s over 2 mm, tensor parallel: attention heads, experts and wide layers are divided; norms, routers and
hyper-connection mixes are repeated on every chiplet. (Splitting by layers is refused by the engine for chips inside a
package: explicit pipeline schedules need routed stage ports.)

Only equal chiplets of one process are described. See docs/results/packaging_split.md for what unequal ones need.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_MODEL = "examples/chips/qwen4_35b_a3b_config.json"
LANES = 256                       # per ring port, chiplets_4x.yaml: four x64 modules


def _share(value: int, parts: int, what: str) -> int:
    if value % parts:
        raise ValueError(f"{what}: {value} does not divide over {parts} chiplets")
    return value // parts


def _bytes(text) -> int:
    from vlsr.spec import parse_bytes
    return int(parse_bytes(text))


def split_chip(chip, dies: int, lanes: int = LANES, link_area: float = 0.0):
    """The compiled ``chip`` (2.5D design base, one die) as ``dies`` equal chiplets. Returns (compiled chip, design
    mapping); the mapping must be written to a file and set as the chip's ``base_path`` (``evaluate`` does both).

    ``link_area``: silicon each chiplet adds for its die-to-die links, as a share of itself. 0 charges none, which flatters a split; Chiplet Actuary (DAC 2022,
    arXiv:2203.12268) assumes 0.10."""
    if type(link_area) not in (int, float) or not 0 <= link_area < 1:
        raise ValueError("link_area: a share of the chiplet, from 0 up to 1")
    if type(dies) is not int or dies < 2:
        raise ValueError("dies: a whole number of chiplets, at least 2")
    if type(lanes) is not int or lanes < 1:
        raise ValueError("lanes: a positive whole number per port")
    if chip.kind != "design" or chip.design_edits.get("package_kind") != "interposer_25d":
        raise ValueError("a chiplet split starts from a one-die chip with package.kind interposer_25d")
    if chip.design_edits.get("overrides"):
        raise ValueError("a chip with overrides cannot be split: an override names the whole die's value")

    from vlsr._resources import resource_path
    design = yaml.safe_load(chip.base_path.read_text())
    ring = yaml.safe_load(Path(resource_path("examples", "design", "packaging", "chiplets_4x.yaml")).read_text())
    hw, edits = design["hardware"], copy.deepcopy(chip.design_edits)
    note = f"One {dies}th of the one-die chip {chip.name} (vlsr.chiplets)."

    arrays = int(edits.get("array_count", hw["logic"]["array_count"]))
    # The runner shares the die's vector lanes over ``array_count`` arrays, so that stays the whole package's count and
    # the chiplet's own count goes in last, as an override. Lanes per array then equal the one die's.
    edits["array_count"] = arrays
    edits["overrides"] = {"hardware.logic.array_count": _share(arrays, dies, "compute.arrays.count")}

    die = hw["dies"][0]
    die["area_mm2"] = die["area_mm2"] / dies * (1 + link_area)
    die["source"] = note
    if "controller_length_mm" in edits:                 # the same share of a smaller die's side
        edits["controller_length_mm"] /= math.sqrt(dies)
    for tier in hw["tiers"]:
        if tier["name"] in ("local", "sram"):
            tier["size"] = _share(_bytes(tier["size"]), dies, f"{tier['name']} SRAM bytes")
            tier["regions"] = _share(tier["regions"], dies, f"{tier['name']} SRAM regions")
        elif tier["name"] == "hbm":
            stacks = int(edits.get("hbm_stacks", tier["instances"]))
            if stacks % dies == 0:
                edits["hbm_stacks"] = stacks // dies
            else:
                parts = _share(dies, stacks, "chiplets per HBM stack")
                if parts & (parts - 1):
                    raise ValueError(f"chiplets per HBM stack: {parts} is not a power of two")
                edits["hbm_stacks"] = 1
                rates = tier["rates"]
                for key in ("data_io_bits", "device_io_bits"):
                    rates[key] = _share(rates[key], parts, f"HBM {key}")
                rates["capacity"] = _share(_bytes(rates["capacity"]), parts, "HBM capacity")
                rates["bandwidth"] = rates["data_io_bits"] * rates["lane_rate_gbps"] * 1e9 / 8
                rates["area_mm2"] /= parts
                outline = sorted(tier["device_outline_mm"], reverse=True)
                for _ in range(int(math.log2(parts))):  # halve the longer side each time: 14.2 x 11, 11 x 7.1, 7.1 x 5.5
                    outline = sorted((outline[0] / 2, outline[1]), reverse=True)
                tier["device_outline_mm"] = outline
                for key in ("capacity", "bandwidth", "area_mm2"):
                    rates["assumptions"][key] = (f"1/{parts} of a stack: this chiplet's share of its independent "
                                                 f"channels. Whole stack: {rates['assumptions'][key]}")
    hw["power_limit_w"] /= dies
    hw["assumptions"]["power_limit_w"] = f"1/{dies} of the one-die package budget per chiplet."

    system = copy.deepcopy(ring["hardware"]["system"])
    system.update(chips_per_package=dies, source=note)
    level = system["network_levels"][0]
    level.update(group_size=dies, lanes=lanes, links_per_chip=1 if dies == 2 else 2,
                 source=f"Design: {lanes} lanes per ring port at the UCIe advanced-package reach limit.")
    hw["system"] = system
    hw["name"] = f"{chip.name}-{dies}chiplets"
    # The ring's trial adder is 16 lanes per array's bank: 6.24 GOPS an array, 10 pJ (chiplets_4x.yaml).
    design["asserted"] = copy.deepcopy(ring["asserted"])
    design["asserted"]["network_endpoint.add_gops"]["value"] = (
        ring["asserted"]["network_endpoint.add_gops"]["value"] / ring["hardware"]["logic"]["array_count"]
        * edits["array_count"])
    design["workload"]["parallelism"] = {"tp": dies}
    edits["package_kind"] = "chiplets"
    spec = {**copy.deepcopy(chip.spec), "chip": hw["name"], "notes": f"split over {dies} chiplets, {lanes} lanes a port"}
    return replace(chip, spec=spec, design_edits=edits), design


def evaluate(chip, model: str, batch: int, context: int, dies: int = 1, lanes: int = LANES,
             keep_ops: bool = False, link_area: float = 0.0) -> Dict[str, Any]:
    """One full-simulator point of the chip as one die (``dies=1``: exactly ``chip.evaluate``) or split."""
    if dies == 1:
        return chip.evaluate(model, batch, context, keep_ops=keep_ops)
    from vlsr.chipspec import runner
    part, design = split_chip(chip, dies, lanes, link_area)
    with tempfile.TemporaryDirectory(prefix="vlsr-chiplets-") as folder:
        path = Path(folder) / "chiplets.yaml"
        path.write_text(yaml.safe_dump(design, sort_keys=False))
        return runner.evaluate(replace(part, base_path=path), model, batch, context, keep_ops=keep_ops)


def package_price(row: Dict[str, Any], dies: int, node_nm: int, stacks: int = 2, bonded_mm2: float = 0.0,
                  scenario: str = "central", die_mm2: Optional[float] = None, overrides=()) -> Dict[str, Any]:
    """Dollars per good package (vlsr.dollar_model) for an evaluated row, and per million tokens at its rate and power.
    ``die_mm2`` replaces the evaluated outline, ``bonded_mm2`` adds one hybrid-bonded die of the same node."""
    from vlsr.dollar_model import Die, Package, package_cost, serving_cost
    area = die_mm2 or next(d["area_mm2"] for d in row["dies"] if d["role"] == "logic")
    parts = [Die("logic", area, node_nm, count=dies)]
    if bonded_mm2:
        parts.append(Die("bonded", bonded_mm2, node_nm, hybrid_bonded=True))
    package = package_cost(Package("package", tuple(parts), hbm_stacks=stacks, hbm_gb_per_stack=48 * 2**30 / 1e9,
                                   interposer_mm2=row.get("interposer_outline_mm2") or 0.0, overrides=dict(overrides)),
                           scenario)
    rate, joules = row["tokens_per_s"], row["energy_j_per_token"]
    return {"usd": package["usd"], "logic_usd": package["silicon"], "die_yield": package["dies"]["logic"]["yield_"],
            "assembly_yield": package["assembly_yield"],
            "usd_per_mtok": serving_cost(package["usd"], rate, rate * joules, scenario)["usd_per_mtok"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vlsr.chiplets", description=__doc__.split("\n\n")[0])
    ap.add_argument("chip")
    ap.add_argument("--dies", default="1,2,4", help="chiplet counts, comma separated (default 1,2,4)")
    ap.add_argument("--lanes", type=int, default=LANES, help="die-to-die lanes per ring port at 8 Gb/s")
    ap.add_argument("--link-area", type=float, default=0.0, help="silicon a chiplet adds for its links, as a share of itself (0.10 in Chiplet Actuary; default 0)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--solve-heat", action="store_true", help="HotSpot instead of every die at 25 C (minutes)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    from vlsr.chipspec import ChipSpecError, compile_chip
    try:
        counts = [int(n) for n in a.dies.split(",")]
        spec = yaml.safe_load(Path(a.chip).read_text())
        if not a.solve_heat:
            spec["thermal"] = {"mode": "fixed", "junction_c": 25}
        chip = compile_chip(spec)
        rows = []
        for n in counts:
            r = evaluate(chip, a.model, a.batch, a.context, n, a.lanes, link_area=a.link_area)
            row = {"dies": n, "error": r.get("error")}
            if r.get("feasible"):
                node = int(chip.design_edits.get("node_nm", 45))
                row.update(tokens_per_s=r["tokens_per_s"], j_per_token=r["energy_j_per_token"],
                           step_ms=r["step_time_s"] * 1e3, die_mm2=r["dies"][0]["area_mm2"],
                           peak_c=(r.get("thermal") or {}).get("peak_tj_c"),
                           **package_price(r, n, node, int(chip.design_edits.get("hbm_stacks", 4))))
            rows.append(row)
    except (ChipSpecError, ValueError, OSError) as e:
        print(f"error: {e}")
        return 2
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"{chip.name}, batch {a.batch}, {a.lanes} lanes a port; modelled, not built")
    print(f"{'chiplets':>8} {'mm2 each':>9} {'tok/s':>8} {'J/token':>8} {'$ package':>10} {'$ logic':>8} {'$/Mtok':>8}")
    for r in rows:
        if r["error"] or "tokens_per_s" not in r:
            print(f"{r['dies']:>8} refused: {r['error']}")
        else:
            print(f"{r['dies']:>8} {r['die_mm2']:>9.1f} {r['tokens_per_s']:>8.1f} {r['j_per_token']:>8.4f} "
                  f"{r['usd']:>10.0f} {r['logic_usd']:>8.0f} {r['usd_per_mtok']:>8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

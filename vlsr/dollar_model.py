"""Dollar model: cost per good die and per package, tokens/s per dollar and dollars per million tokens, with every
input a sourced [low, central, high] range (presets/fabric/dollar_model.yaml) and flip points for design conclusions.

Silicon: gross dies per wafer and negative-binomial defect yield (vlsr.cost), refused above the reticle.
Package: known-good dies and stacks plus interposer, assembly and test, divided by the assembly yield
(2.5D attach yield per component, hybrid-bond yield per bonded die): a failed assembly scraps every good part in it.
Serving: capital over lifetime x utilization plus wall power x PUE x price, per token.
Scenarios pair each input's favorable end (optimistic), central values, or unfavorable end (pessimistic)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import ceil, pi
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import yaml

from vlsr.cost import gross_dies_per_wafer, negative_binomial_yield

PRESET = Path(__file__).parent / "presets" / "fabric" / "dollar_model.yaml"
SCENARIOS = ("optimistic", "central", "pessimistic")


@lru_cache(maxsize=1)
def inputs() -> dict:
    return yaml.safe_load(PRESET.read_text())


def value(key: str, scenario: str = "central", node: Optional[int] = None) -> float:
    """One input at a scenario; `node` selects a wafer price row."""
    row = inputs()[key]
    if "value" in row:
        return float(row["value"])
    if node is not None and node in (row.get("by_node") or {}):
        rng = row["by_node"][node]["range"]
    elif "range" in row:
        rng = row["range"]
    else:
        raise KeyError(f"{key}: no row for node {node!r}; it has {', '.join(map(str, row.get('by_node') or {}))} nm. State another as an override, {{{key!r}: ...}}")
    lo, c, hi = (float(x) for x in rng)
    if scenario == "central":
        return c
    fav_low = row["favorable"] == "low"
    if scenario == "optimistic":
        return lo if fav_low else hi
    if scenario == "pessimistic":
        return hi if fav_low else lo
    raise ValueError(f"scenario must be one of {SCENARIOS}")


def usable_diameter_mm() -> float:
    w = inputs()["wafer_diameter_mm"]
    return float(w["value"]) - 2 * float(w["edge_exclusion_mm"])


@dataclass(frozen=True)
class Die:
    name: str
    area_mm2: float
    node_nm: int
    count: int = 1
    hybrid_bonded: bool = False      # bonded face-to-face onto another die (hybrid bond yield applies)


@dataclass(frozen=True)
class Package:
    name: str
    dies: Tuple[Die, ...]
    hbm_stacks: int = 0
    hbm_gb_per_stack: float = 0.0
    interposer_mm2: float = 0.0      # 0 = organic substrate only
    overrides: Mapping[str, float] = field(default_factory=dict)   # input key -> value, for flip-point studies


def _v(pkg: Package, key: str, scenario: str, node: Optional[int] = None) -> float:
    if key in pkg.overrides:
        return float(pkg.overrides[key])
    return value(key, scenario, node)


def good_die_cost(die: Die, scenario: str = "central", overrides: Mapping[str, float] = (),
                  stitched: bool = False) -> dict:
    """$ per good die: wafer price / (gross dies x negative-binomial yield), defect density by node. Refused above
    the reticle unless ``stitched``: then the die spans n = ceil(area / reticle) exposure fields and pays the
    defect yield over its whole area times stitch_boundary_yield ** (n - 1) (an assumption, see the preset)."""
    over = dict(overrides)
    reticle = value("reticle_mm2")
    fields = max(1, ceil(die.area_mm2 / reticle))
    if fields > 1 and not stitched:
        raise ValueError(f"die {die.name!r}: {die.area_mm2:g} mm2 exceeds the {reticle:g} mm2 reticle; split it into "
                         "chiplets or price a stitched part (stitched=True)")
    wafer = over.get("wafer_usd", value("wafer_usd", scenario, die.node_nm))
    d0 = over.get("defect_density_per_cm2", value("defect_density_per_cm2", scenario, die.node_nm))
    alpha = over.get("clustering_alpha", value("clustering_alpha", scenario))
    gross = gross_dies_per_wafer(die.area_mm2, usable_diameter_mm())
    if gross < 1:
        raise ValueError(f"die {die.name!r}: {die.area_mm2:g} mm2 does not fit a wafer")
    y = negative_binomial_yield(die.area_mm2, d0, alpha)
    stitch = over.get("stitch_boundary_yield", value("stitch_boundary_yield", scenario)) ** (fields - 1)
    y *= stitch
    return dict(usd=wafer / (gross * y), gross_dies=gross, yield_=y, wafer_usd=wafer, d0=d0, alpha=alpha,
                reticle_fields=fields, stitch_yield=stitch)


def interposer_cost(area_mm2: float, scenario: str = "central", overrides: Mapping[str, float] = ()) -> float:
    if area_mm2 <= 0:
        return 0.0
    over = dict(overrides)
    gross = gross_dies_per_wafer(area_mm2, usable_diameter_mm())
    if gross < 1:
        raise ValueError(f"interposer {area_mm2:g} mm2 does not fit a wafer")
    y = negative_binomial_yield(area_mm2, over.get("interposer_defect_density_per_cm2",
                                                   value("interposer_defect_density_per_cm2", scenario)),
                                over.get("clustering_alpha", value("clustering_alpha", scenario)))
    return over.get("interposer_wafer_usd", value("interposer_wafer_usd", scenario)) / (gross * y)


def package_cost(pkg: Package, scenario: str = "central") -> dict:
    """$ per good package and its parts."""
    o = pkg.overrides
    dies = {d.name: good_die_cost(d, scenario, o) for d in pkg.dies}
    n_dies = sum(d.count for d in pkg.dies)
    silicon = sum(dies[d.name]["usd"] * d.count for d in pkg.dies)
    test = _v(pkg, "kgd_test_usd_per_die", scenario) * n_dies
    hbm = pkg.hbm_stacks * pkg.hbm_gb_per_stack * _v(pkg, "hbm_usd_per_gb", scenario)
    interposer = interposer_cost(pkg.interposer_mm2, scenario, o)
    assembly = _v(pkg, "assembly_usd_per_package", scenario)
    attached = sum(d.count for d in pkg.dies if not d.hybrid_bonded) + pkg.hbm_stacks
    bonded = sum(d.count for d in pkg.dies if d.hybrid_bonded)
    y_asm = _v(pkg, "attach_yield_per_component", scenario) ** attached * _v(pkg, "hybrid_bond_yield_per_die", scenario) ** bonded
    parts = silicon + test + hbm + interposer + assembly
    return dict(usd=parts / y_asm, silicon=silicon, test=test, hbm=hbm, interposer=interposer, assembly=assembly,
                assembly_yield=y_asm, dies=dies)


def serving_cost(package_usd: float, tokens_per_s: float, power_w: float, scenario: str = "central",
                 overrides: Mapping[str, float] = ()) -> dict:
    """tok/s per $, and $ per million tokens = (capital per second + wall energy per second) / tok/s x 1e6."""
    if tokens_per_s <= 0 or package_usd <= 0 or power_w < 0:
        raise ValueError("tokens_per_s and package_usd must be positive, power_w nonnegative")
    o = dict(overrides)
    g = lambda k: o.get(k, value(k, scenario))
    life_s = g("lifetime_years") * 365.25 * 86400 * g("utilization")
    capital_per_s = (package_usd + g("nre_usd")) / life_s
    energy_per_s = power_w * g("pue") * g("power_usd_per_kwh") / 3.6e6
    usd_per_mtok = (capital_per_s + energy_per_s) / tokens_per_s * 1e6
    return dict(tok_s_per_usd=tokens_per_s / package_usd, usd_per_mtok=usd_per_mtok,
                capital_share=capital_per_s / (capital_per_s + energy_per_s))


def scenarios(fn: Callable[[str], float]) -> Dict[str, float]:
    return {s: fn(s) for s in SCENARIOS}


def flip_point(f_a: Callable[[float], float], f_b: Callable[[float], float], lo: float, hi: float,
               tol: float = 1e-6) -> Optional[float]:
    """x in [lo, hi] where f_a(x) = f_b(x) (bisection on the sign of the difference); None if no sign change."""
    d = lambda x: f_a(x) - f_b(x)
    a, b = lo, hi
    da, db = d(a), d(b)
    if da == 0:
        return a
    if da * db > 0:
        return None
    for _ in range(200):
        m = 0.5 * (a + b)
        dm = d(m)
        if abs(b - a) < tol * max(1.0, abs(m)):
            return m
        if da * dm <= 0:
            b, db = m, dm
        else:
            a, da = m, dm
    return 0.5 * (a + b)


# ---------------------------------------------------------------------------------------------- flip points
def split_vs_monolithic(area_mm2: float, node_nm: int, parts: int = 2, scenario: str = "central",
                        d0_range: Tuple[float, float] = (0.01, 1.0), interposer_extra_mm2: float = 0.0) -> dict:
    """Die-size conclusion: one die of `area_mm2` against `parts` chiplets of area/parts on an interposer (plus
    `interposer_extra_mm2` of interposer the monolithic part does not need). Returns the defect density at which
    the two packages cost the same (None if one always wins in d0_range) and both costs at the central D0."""
    mono = lambda d0: package_cost(Package("mono", (Die("logic", area_mm2, node_nm),),
                                           overrides={"defect_density_per_cm2": d0}), scenario)["usd"]
    split = lambda d0: package_cost(Package("split", (Die("chiplet", area_mm2 / parts, node_nm, count=parts),),
                                            interposer_mm2=interposer_extra_mm2,
                                            overrides={"defect_density_per_cm2": d0}), scenario)["usd"]
    d0c = value("defect_density_per_cm2", "central")
    mono_ok = area_mm2 <= value("reticle_mm2")
    flip = flip_point(mono, split, *d0_range) if mono_ok else None
    return dict(flip_d0_per_cm2=flip, monolithic_usd=mono(d0c) if mono_ok else None, split_usd=split(d0c),
                monolithic_allowed=mono_ok)


def stacked_vs_planar(logic_mm2: float, memory_mm2: float, logic_node: int, memory_node: int,
                      scenario: str = "central", bond_range: Tuple[float, float] = (0.80, 0.9999)) -> dict:
    """Stacking conclusion, cost only: memory on the logic die (one die of logic + memory area, logic node) against a
    separate memory die hybrid-bonded onto the logic die. Returns the hybrid-bond yield per die at which the two cost
    the same (stacking is cheaper above it), and both costs at the central inputs."""
    planar_area = logic_mm2 + memory_mm2

    def stacked(bond_y):
        return package_cost(Package("stack", (Die("logic", logic_mm2, logic_node),
                                              Die("memory", memory_mm2, memory_node, hybrid_bonded=True)),
                                    overrides={"hybrid_bond_yield_per_die": bond_y}), scenario)["usd"]

    planar_ok = planar_area <= value("reticle_mm2")
    planar = (package_cost(Package("planar", (Die("logic+memory", planar_area, logic_node),)), scenario)["usd"]
              if planar_ok else None)
    flip = flip_point(lambda y: stacked(y), lambda y: planar, *bond_range) if planar_ok else None
    return dict(flip_bond_yield=flip, planar_usd=planar, stacked_usd=stacked(value("hybrid_bond_yield_per_die", scenario)),
                planar_allowed=planar_ok)

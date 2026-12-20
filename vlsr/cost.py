"""Installed accelerator manufacturing cost proxy with explicit sensitivity bounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import floor, fsum, isfinite, log1p, exp, pi, sqrt
from pathlib import Path
from typing import Mapping, Sequence

import yaml


def _number(value, label, *, positive=False):
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (positive and value == 0):
        constraint = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be a finite {constraint} number")


def _count(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


@dataclass(frozen=True)
class CostRange:
    """Ordered low, central and high cases, in the field's stated units."""

    low: float
    central: float
    high: float

    def __post_init__(self):
        for value in self.values:
            _number(value, "range endpoint")
        if not self.low <= self.central <= self.high:
            raise ValueError("range endpoints must be in low, central, high order")

    @property
    def values(self) -> tuple[float, float, float]:
        return self.low, self.central, self.high

    def _scaled(self, positive_factor) -> CostRange:
        return CostRange(*(amount * positive_factor for amount in self.values))

    def _divided_by(self, denominator) -> CostRange:
        if denominator.low <= 0:
            raise ValueError("a cost denominator must be positive")
        return CostRange(self.low / denominator.high, self.central / denominator.central,
                         self.high / denominator.low)


@dataclass(frozen=True)
class WaferProcess:
    diameter_mm: float
    edge_exclusion_mm: float
    reticle_area_mm2: float
    wafer_cost_usd: CostRange
    defect_density_per_cm2: CostRange
    clustering: float
    wafer_survival_fraction: CostRange
    critical_area_fraction: float
    basis: str

    @property
    def usable_diameter_mm(self) -> float:
        return self.diameter_mm - 2 * self.edge_exclusion_mm

    def __post_init__(self):
        _number(self.diameter_mm, "wafer diameter", positive=True)
        _number(self.edge_exclusion_mm, "wafer edge exclusion")
        _number(self.reticle_area_mm2, "reticle area", positive=True)
        _number(self.clustering, "negative-binomial clustering", positive=True)
        _number(self.critical_area_fraction, "critical area fraction", positive=True)
        if self.diameter_mm <= 2 * self.edge_exclusion_mm:
            raise ValueError("wafer edge exclusion leaves no usable diameter")
        if self.wafer_cost_usd.low <= 0:
            raise ValueError("wafer cost must be positive")
        if not 0 < self.wafer_survival_fraction.low <= self.wafer_survival_fraction.high <= 1:
            raise ValueError("wafer survival must be in (0, 1]")
        if self.critical_area_fraction > 1:
            raise ValueError("critical area fraction must be at most 1")
        if not self.basis.strip():
            raise ValueError("wafer process requires a price and yield basis")


@dataclass(frozen=True)
class UnitPrice:
    usd: CostRange
    basis: str

    def __post_init__(self):
        if self.usd.low <= 0 or not self.basis.strip():
            raise ValueError("unit prices require a positive USD range and a basis")


@dataclass(frozen=True)
class CostCatalog:
    wafers: Mapping[int, WaferProcess]
    memory_per_gb: Mapping[str, UnitPrice]
    package_per_unit: Mapping[str, UnitPrice]


@lru_cache(maxsize=None)
def _catalog_data():
    path = Path(__file__).with_name("presets") / "fabric" / "cost.yaml"
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _reference_node():
    return _catalog_data()["reference_process"]["node_nm"]


@dataclass(frozen=True)
class LogicDie:
    name: str
    area_mm2: float
    count: int = 1
    node_nm: int = field(default_factory=_reference_node)


@dataclass(frozen=True)
class Memory:
    name: str
    technology: str
    capacity_gb: float
    count: int = 1


@dataclass(frozen=True)
class Package:
    name: str
    technology: str
    count: int = 1


@dataclass(frozen=True)
class WaferScaleLogic:
    name: str
    count: int = 1
    node_nm: int = field(default_factory=_reference_node)
    saleable_yield: CostRange | None = None
    yield_basis: str = "Caller-supplied fraction of started wafers usable as logic assemblies."


@dataclass(frozen=True)
class CostLine:
    name: str
    kind: str
    count: int
    unit_usd: CostRange
    total_usd: CostRange
    basis: str
    details: dict[str, float | str | CostRange]


@dataclass(frozen=True)
class SystemCost:
    total_usd: CostRange
    output_tokens_per_s: float | None
    output_tokens_per_s_per_usd: CostRange | None
    lines: tuple[CostLine, ...]
    scope: str = "Installed logic, purchased memory and explicitly itemized package assemblies."


def default_cost_catalog() -> CostCatalog:
    raw = _catalog_data()
    wafers = {}
    for node, entry in raw["wafers"].items():
        config = {key: value for key, value in entry.items() if key not in ("source", "assumptions")}
        config["basis"] += " " + entry["source"]
        for key in ("wafer_cost_usd", "defect_density_per_cm2", "wafer_survival_fraction"):
            config[key] = CostRange(*config[key])
        wafers[node] = WaferProcess(**config)
    return CostCatalog(
        wafers,
        {key: UnitPrice(CostRange(*row["usd"]), row["basis"]) for key, row in raw["memory_per_gb"].items()},
        {key: UnitPrice(CostRange(*row["usd"]), row["basis"]) for key, row in raw["package_per_unit"].items()},
    )


def gross_dies_per_wafer(area_mm2: float, usable_diameter_mm: float) -> int:
    """Area-only circular-wafer approximation, rounded down to whole dies."""
    _number(area_mm2, "die area", positive=True)
    _number(usable_diameter_mm, "usable wafer diameter", positive=True)
    wafer_area = pi * (usable_diameter_mm / 2) ** 2
    edge_loss = pi * usable_diameter_mm / sqrt(2 * area_mm2)
    return max(0, floor(wafer_area / area_mm2 - edge_loss))


def negative_binomial_yield(critical_area_mm2: float, defect_density_per_cm2: float, clustering: float) -> float:
    """Probability of zero critical defects under a gamma-Poisson model."""
    _number(critical_area_mm2, "critical area")
    _number(defect_density_per_cm2, "defect density")
    _number(clustering, "negative-binomial clustering", positive=True)
    critical_area_m2 = critical_area_mm2 * 1e-6
    critical_area_cm2 = critical_area_m2 * 1e4
    expected_defects = critical_area_cm2 * defect_density_per_cm2
    return exp(-clustering * log1p(expected_defects / clustering))


def _lookup(items, key, label):
    if key not in items:
        raise ValueError(f"{label} {key!r} has no cost entry; choose from {', '.join(map(str, sorted(items)))} "
                         "or supply a cost catalog")
    return items[key]


def _line(item, kind, unit, basis, **details):
    return CostLine(item.name, kind, item.count, unit, unit._scaled(item.count), basis, details)


def _logic_line(die, process):
    _number(die.area_mm2, f"die {die.name!r} area_mm2", positive=True)
    if die.area_mm2 > process.reticle_area_mm2:
        raise ValueError(f"die {die.name!r} exceeds the {process.reticle_area_mm2:g} mm² reticle area; "
                         "price a physically stitched wafer-scale assembly separately")
    usable = process.usable_diameter_mm
    dies = gross_dies_per_wafer(die.area_mm2, usable)
    if not dies:
        raise ValueError(f"die {die.name!r} has no gross dies per wafer at the specified area")
    critical_area = die.area_mm2 * process.critical_area_fraction
    low, central, high = (
        negative_binomial_yield(critical_area, density, process.clustering)
        for density in reversed(process.defect_density_per_cm2.values)
    )
    defect_yield = CostRange(low, central, high)
    survival = process.wafer_survival_fraction
    yielded_dies = CostRange(*(dies * a * b for a, b in zip(defect_yield.values, survival.values)))
    return _line(
        die, "logic_die", process.wafer_cost_usd._divided_by(yielded_dies), process.basis,
        node_nm=die.node_nm, die_area_mm2=die.area_mm2, critical_area_mm2=critical_area,
        usable_wafer_diameter_mm=usable, gross_dies_per_wafer=dies,
        defect_yield_fraction=defect_yield, wafer_survival_fraction=survival,
        defect_density_per_cm2=process.defect_density_per_cm2, clustering=process.clustering,
        wafer_cost_usd=process.wafer_cost_usd, good_dies_per_started_wafer=yielded_dies,
    )


def _wafer_line(wafer, process):
    saleable = wafer.saleable_yield
    if saleable is None or not isinstance(saleable, CostRange) or not 0 < saleable.low <= saleable.high <= 1:
        raise ValueError(f"wafer-scale logic {wafer.name!r} requires a saleable_yield range in (0, 1]")
    if not wafer.yield_basis.strip():
        raise ValueError(f"wafer-scale logic {wafer.name!r} requires a saleable yield basis")
    basis = f"{process.basis} Wafer-scale yield basis: {wafer.yield_basis}"
    return _line(wafer, "wafer_scale_logic", process.wafer_cost_usd._divided_by(saleable), basis,
                 node_nm=wafer.node_nm, wafer_cost_usd=process.wafer_cost_usd,
                 saleable_yield_fraction=saleable)


def estimate_system_cost(
    *,
    logic_dies: Sequence[LogicDie] = (),
    memories: Sequence[Memory] = (),
    packages: Sequence[Package] = (),
    wafer_scale_logic: Sequence[WaferScaleLogic] = (),
    output_tokens_per_s: float | None = None,
    catalog: CostCatalog | None = None,
) -> SystemCost:
    """Add component costs and optionally divide a same-boundary output rate by them."""
    components = (*logic_dies, *memories, *packages, *wafer_scale_logic)
    if not components:
        raise ValueError("system cost requires at least one priced component")
    names = set()
    for item in components:
        if not isinstance(item.name, str) or not item.name.strip() or item.name in names:
            raise ValueError("priced components must each have a distinct nonempty name")
        names.add(item.name)
        _count(item.count, f"component {item.name!r} count")
    if output_tokens_per_s is not None:
        _number(output_tokens_per_s, "output_tokens_per_s")
    catalog = default_cost_catalog() if catalog is None else catalog

    lines = []
    for die in logic_dies:
        _count(die.node_nm, "logic process node_nm")
        lines.append(_logic_line(die, _lookup(catalog.wafers, die.node_nm, "logic process node")))
    for wafer in wafer_scale_logic:
        _count(wafer.node_nm, "wafer-scale logic process node_nm")
        lines.append(_wafer_line(wafer, _lookup(catalog.wafers, wafer.node_nm, "logic process node")))
    for memory in memories:
        _number(memory.capacity_gb, f"memory {memory.name!r} capacity_gb", positive=True)
        price = _lookup(catalog.memory_per_gb, memory.technology, "memory technology")
        lines.append(_line(memory, "memory", price.usd._scaled(memory.capacity_gb), price.basis,
                           technology=memory.technology, capacity_gb_per_unit=memory.capacity_gb,
                           usd_per_gb=price.usd))
    for package in packages:
        price = _lookup(catalog.package_per_unit, package.technology, "package technology")
        lines.append(_line(package, "package", price.usd, price.basis, technology=package.technology))

    total = CostRange(*(fsum(values) for values in zip(*(line.total_usd.values for line in lines))))
    efficiency = None
    if output_tokens_per_s is not None:
        efficiency = CostRange(output_tokens_per_s, output_tokens_per_s, output_tokens_per_s)._divided_by(total)
    return SystemCost(total, output_tokens_per_s, efficiency, tuple(lines))

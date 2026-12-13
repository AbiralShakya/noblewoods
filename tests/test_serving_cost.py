from dataclasses import replace

import pytest

from noblewoods.cost import (
    CostCatalog, CostRange, LogicDie, Memory, Package, UnitPrice, WaferProcess, WaferScaleLogic,
    default_cost_catalog, estimate_system_cost, gross_dies_per_wafer, negative_binomial_yield,
)


def test_45nm_die_cost_against_an_independent_estimate():
    die = estimate_system_cost(logic_dies=(LogicDie("die", 100),)).lines[0]
    assert die.details["gross_dies_per_wafer"] == 613
    process = default_cost_catalog().wafers[45]
    expected_defects = process.defect_density_per_cm2.central * process.critical_area_fraction
    expected_yield = (1 + expected_defects / process.clustering) ** -process.clustering
    good_dies = 613 * expected_yield * process.wafer_survival_fraction.central
    assert die.details["defect_yield_fraction"].central == pytest.approx(expected_yield)
    assert die.unit_usd.central == pytest.approx(process.wafer_cost_usd.central / good_dies)


def test_lower_defect_density_and_edge_exclusion_reduce_cost():
    reference = default_cost_catalog()
    mature = reference.wafers[45]
    changed = replace(mature, defect_density_per_cm2=CostRange(0, 0, 0), edge_exclusion_mm=0)
    catalog = replace(reference, wafers={45: changed})
    well_yielding = estimate_system_cost(logic_dies=(LogicDie("base", 100),), catalog=catalog)
    small = estimate_system_cost(logic_dies=(LogicDie("base", 100),))
    large = estimate_system_cost(logic_dies=(LogicDie("base", 200),))
    assert well_yielding.lines[0].details["gross_dies_per_wafer"] == 640
    assert well_yielding.lines[0].details["defect_yield_fraction"].central == 1
    assert well_yielding.total_usd.central < small.total_usd.central
    assert large.total_usd.central > 2 * small.total_usd.central


def test_known_good_components_make_one_package_boundary():
    declared = UnitPrice(CostRange(1, 2, 3), "Supplier scenario for each successful purchased unit.")
    package = UnitPrice(CostRange(10, 20, 40), "Supplier scenario with organic carrier included.")
    catalog = CostCatalog({}, {"hbm": declared}, {"silicon_interposer": package})
    price = estimate_system_cost(
        memories=(Memory("hbm stacks", "hbm", 10, 2),),
        packages=(Package("shared substrate", "silicon_interposer"),),
        output_tokens_per_s=120, catalog=catalog,
    )
    assert price.total_usd == CostRange(30, 60, 100)
    assert price.output_tokens_per_s_per_usd == CostRange(1.2, 2, 4)


def test_whole_wafer_prices_fault_tolerant_assembly_separately():
    process = WaferProcess(
        diameter_mm=300, edge_exclusion_mm=3, reticle_area_mm2=858,
        wafer_cost_usd=CostRange(100, 200, 400),
        defect_density_per_cm2=CostRange(0.2, 0.5, 1), clustering=10,
        wafer_survival_fraction=CostRange(0.1, 0.2, 0.3),
        critical_area_fraction=1, basis="Declared wafer scenario.",
    )
    catalog = CostCatalog({45: process}, {}, {})
    result = estimate_system_cost(
        wafer_scale_logic=(WaferScaleLogic("whole wafer", count=2, saleable_yield=CostRange(0.25, 0.5, 0.8)),),
        catalog=catalog,
    )
    # The stated saleable yield already includes started wafer survival.
    assert result.total_usd == CostRange(250, 800, 3200)
    with pytest.raises(ValueError, match="saleable_yield"):
        estimate_system_cost(wafer_scale_logic=(WaferScaleLogic("wafer"),), catalog=catalog)


def test_defaults_distinguish_node_memory_and_package_technologies():
    catalog = default_cost_catalog()
    assert catalog.wafers[45].wafer_cost_usd.central < catalog.wafers[7].wafer_cost_usd.central
    assert catalog.memory_per_gb["ddr"].usd.central < catalog.memory_per_gb["hbm"].usd.central
    assert catalog.package_per_unit["organic"].usd.central < catalog.package_per_unit["silicon_interposer"].usd.central
    assert negative_binomial_yield(100, 0, 10) == 1
    assert gross_dies_per_wafer(100, 294) < gross_dies_per_wafer(100, 300)


def test_cost_rejects_missing_prices_and_nonmanufacturable_die():
    with pytest.raises(ValueError, match="has no cost entry"):
        estimate_system_cost(memories=(Memory("unknown DRAM", "other", 20),))
    with pytest.raises(ValueError, match="exceeds .* reticle"):
        estimate_system_cost(logic_dies=(LogicDie("large conventional die", 900),))
    with pytest.raises(ValueError, match="distinct nonempty name"):
        estimate_system_cost(logic_dies=(LogicDie("duplicate", 100), LogicDie("duplicate", 50)))

"""Translate compiled physical inventory into the shared installed cost model."""

from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from numbers import Real

from noblewoods.cost import (CostRange, LogicDie, Memory, Package, UnitPrice, WaferScaleLogic,
                             default_cost_catalog, estimate_system_cost)
from noblewoods.default_assumptions import use_default
from noblewoods.fabric import _keys
from noblewoods.process_nodes import process_node


def _technology(technology):
    if technology.startswith("hbm"):
        return "hbm"
    if technology.startswith("lpddr"):
        return "lpddr"
    if technology.startswith("gddr"):
        return "gddr"
    if technology in {"sedram", "stacked_dram"}:
        return "stacked_dram"
    if technology.startswith("ddr"):
        return "ddr"
    raise ValueError(f"cost model has no memory price class for {technology!r}")


@lru_cache
def _package_price_catalog():
    return default_cost_catalog()


def _hybrid_interposer_price(prices):
    baseline = prices["silicon_interposer"].usd.values
    bonded = prices["hybrid_bonding"].usd.values
    organic = prices["organic"].usd.values
    return UnitPrice(
        CostRange(*(interposer + max(hybrid - substrate, float())
                    for interposer, hybrid, substrate in zip(baseline, bonded, organic))),
        "Hybrid interposer estimate combines the full interposer assembly with an incremental bond premium. "
        "The premium is the corresponding hybrid package scenario less an organic package, floored at zero.",
    )


def _scenario_range(key, nominal, unit, basis, *, ceiling=None):
    shorter = tuple(value / 2 for value in nominal.values)
    longer = tuple(value + value / 2 for value in nominal.values)
    if ceiling is not None:
        longer = tuple(min(ceiling, value) for value in longer)
    chosen = use_default(key, nominal.values, unit, basis, sensitivity=(shorter, longer))
    return CostRange(*chosen)


def _resolved_costs(dies, wafers, memories, packages, supplied_prices):
    catalog = _package_price_catalog()
    priced_wafers = dict(catalog.wafers)
    for node in sorted({item.node_nm for item in (*dies, *wafers)}):
        process = catalog.wafers[node]
        key = f"cost.wafers.{node}"
        wafer_fields = {"wafer_cost_usd": _scenario_range(f"{key}.wafer_cost_usd", process.wafer_cost_usd,
                                                          "USD/wafer", process.basis)}
        if any(die.node_nm == node for die in dies):
            wafer_fields.update(
                edge_exclusion_mm=use_default(
                    f"{key}.edge_exclusion_mm", process.edge_exclusion_mm, "mm", process.basis,
                    relative_sensitivity=True),
                clustering=use_default(f"{key}.clustering", process.clustering, "dimensionless", process.basis,
                                       relative_sensitivity=True),
                critical_area_fraction=use_default(
                    f"{key}.critical_area_fraction", process.critical_area_fraction, "fraction", process.basis,
                    relative_sensitivity=True, bounds=(0, 1)),
                defect_density_per_cm2=_scenario_range(f"{key}.defect_density_per_cm2", process.defect_density_per_cm2,
                                                        "defects/cm²", process.basis),
                wafer_survival_fraction=_scenario_range(f"{key}.wafer_survival_fraction", process.wafer_survival_fraction,
                                                         "fraction", process.basis, ceiling=1),
            )
        priced_wafers[node] = replace(process, **wafer_fields)

    def unit_cases(prices, kinds, group, unit):
        resolved = dict(prices)
        for kind in sorted(kinds):
            row = prices[kind]
            resolved[kind] = replace(row, usd=_scenario_range(f"cost.{group}.{kind}.usd", row.usd, unit, row.basis))
        return resolved

    memory = unit_cases(catalog.memory_per_gb, {item.technology for item in memories}, "memory_per_gb", "USD/GB")
    kinds = {item.technology for item in packages}
    package_kinds = kinds - {"hybrid_interposer"} - supplied_prices.keys()
    if "hybrid_interposer" in kinds:
        package_kinds |= {"silicon_interposer", "hybrid_bonding", "organic"}
    package = unit_cases(catalog.package_per_unit, package_kinds, "package_per_unit", "USD/assembly")
    if "hybrid_interposer" in kinds:
        package["hybrid_interposer"] = _hybrid_interposer_price(package)
    return replace(catalog, wafers=priced_wafers, memory_per_gb=memory,
                   package_per_unit={**package, **supplied_prices})


def _package_class(fabric, wafer):
    if wafer:
        return "wafer_scale"
    bond = bool(fabric.get("carrier_link")) or any(
        d["placement_budget"].get("bond_windows") for d in fabric["dies"])
    silicon = fabric.get("interposer_outline_mm2") is not None
    if bond and silicon:
        return "hybrid_interposer"
    if bond:
        return "hybrid_bonding"
    return "silicon_interposer" if silicon else "organic"


def cost_proxy(hw, rate, *, options=None, token_kind="output"):
    """Installed per-system cost, including inactive capacity and explicitly shared packages."""
    from noblewoods.design import _design_defaults

    replicas = _design_defaults()["serving"]["replicas"]
    return serving_cost_proxy({"system": (hw, replicas, None)}, rate, options=options, token_kind=token_kind)


def missing_cost_inputs(hw):
    if hw.capabilities.installation.get("dies") or hw.meta.get("installed_cost"):
        return []
    return ["package.installed_cost"]


def cost_coverage(hardware):
    """Report undeclared missing inputs and vendor-disclosed unavailable costs."""
    missing = []
    unpublished = {}
    for prefix, hw in hardware.items():
        for path in missing_cost_inputs(hw):
            field = prefix + path
            disclosure = hw.meta.get("unpublished_inputs", {}).get(path)
            if disclosure and disclosure["status"] == "unavailable":
                unpublished[field] = disclosure
            else:
                missing.append(field)
    return {"cost_missing": missing, "cost_unpublished": unpublished}


def serving_cost_proxy(inventory, rate, *, options=None, token_kind="output"):
    """Inventory values hold hardware, installed replica count and optional co-package group."""
    from noblewoods.design import _design_defaults

    from noblewoods.marginal_trace import Number

    if isinstance(rate, Number):
        rate = float(rate)
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("cost must be a mapping")
    _keys(options, [], ["wafer_saleable_yield"])
    yield_values = options.get("wafer_saleable_yield", _design_defaults()["cost"]["exploratory_wafer_yield_fraction"])
    if not isinstance(yield_values, (list, tuple)) or len(yield_values) != len(CostRange.__dataclass_fields__):
        raise ValueError("cost.wafer_saleable_yield must give low, central and high fractions")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1
           for value in yield_values) or list(yield_values) != sorted(yield_values):
        raise ValueError("cost.wafer_saleable_yield: give ordered fractions in (0, 1]")
    yield_range = CostRange(*yield_values)
    dies, memories, packages, wafers, assemblies = [], [], [], [], {}
    wafer_geometry = {}
    supplied_scopes = {}
    prices = {}
    package_network = False
    switch_cost_unknown = False
    group_sizes = Counter(group for _, _, group in inventory.values() if group)
    for name, (hw, replicas, package_group) in inventory.items():
        fabric = hw.capabilities.installation
        installed = hw.meta.get("installed_cost")
        if installed:
            if group_sizes[package_group] > 1:
                raise ValueError(f"pools.{name}.hardware.package.installed_cost: a standalone quote cannot price "
                                 f"shared package {package_group!r}")
            technology = f"supplied installation for {name}"
            price = installed["usd"]
            prices[technology] = UnitPrice(CostRange(price, price, price), f"{installed['scope']} {installed['source']}")
            label = f"{name} installed hardware"
            supplied_scopes[label] = installed["scope"]
            units = hw.system.chips if installed.get("basis") == "per_rank" else 1
            packages.append(Package(label, technology, replicas * units))
            continue
        if not fabric or not fabric.get("dies"):
            return None
        package_network |= bool(fabric.get("network_levels"))
        switch_cost_unknown |= any(network.get("topology") == "switch"
                                   for network in fabric.get("networks", {}).values())
        ranks = hw.system.chips * replicas
        processes = {die["name"]: process_node(die["node"], f"pools.{name}.hardware.dies.{die['name']}.node")
                     for die in fabric["dies"]}
        if any(p.cost_scenario_nm is None for p in processes.values()):
            return None
        for die in fabric["dies"]:
            physical_node = processes[die["name"]].cost_scenario_nm
            label = f"{name}/{die['name']}"
            stitched = fabric.get("wafer_stitch")
            if die["role"] == "logic" and (stitched or die["area_mm2"] >
                    _package_price_catalog().wafers[physical_node].reticle_area_mm2):
                basis = _design_defaults()["cost"]["source"]
                scenario_yield = yield_range if "wafer_saleable_yield" in options else _scenario_range(
                    "cost.wafer_saleable_yield", yield_range, "fraction", basis, ceiling=1)
                wafers.append(WaferScaleLogic(label, count=ranks * die["count"], node_nm=physical_node,
                                             saleable_yield=scenario_yield, yield_basis=basis))
                if stitched:
                    wafer_geometry[label] = {"active_reticles_per_wafer": stitched["regions"],
                                             "active_area_mm2_per_wafer": stitched["active_area_mm2"],
                                             "usable_wafer_diameter_mm": stitched["usable_wafer_diameter_mm"]}
            else:
                dies.append(LogicDie(label, die["area_mm2"], count=ranks * die["count"], node_nm=physical_node))
        tiers = fabric["memory"]
        for level in hw.memory:
            info = tiers[level.name]
            if level.technology == "sram":
                if level.location != "on_die" and not (fabric.get("carrier_link") and info["host"] in
                        {die["name"] for die in fabric["dies"] if die["role"] == "io"}):
                    instances = info["instances"]
                    field = f"pools.{name}.hardware.tiers.{level.name}.node"
                    process = process_node(info["node"], field) if "node" in info else processes[info["host"]]
                    if process.cost_scenario_nm is None:
                        return None
                    dies.append(LogicDie(f"{name}/{level.name} SRAM", info["area_mm2"] / instances,
                                         count=ranks * instances, node_nm=process.cost_scenario_nm))
                continue
            instances = info["instances"]
            memories.append(Memory(f"{name}/{level.name}", _technology(level.technology),
                                   level.capacity_bytes / instances / 1e9, count=ranks * instances))
        tech = _package_class(fabric, any(w.name.startswith(name + "/") for w in wafers))
        if package_group:
            if fabric["packages"] != 1 or replicas != 1:
                raise ValueError("a shared serving package needs one package in each participating pool")
            classes = assemblies.setdefault(package_group, [])
            classes.append(tech)
        else:
            packages.append(Package(f"{name} assembly", tech, fabric["packages"] * replicas))
    for group, classes in assemblies.items():
        if len(classes) == 1:
            tech = classes[0]
        else:
            tech = ("hybrid_interposer" if set(classes) & {"hybrid_bonding", "hybrid_interposer"}
                    else "silicon_interposer")
        packages.append(Package(f"shared {group} assembly", tech))
    estimate = estimate_system_cost(logic_dies=dies, memories=memories, packages=packages,
                                    wafer_scale_logic=wafers, output_tokens_per_s=None if switch_cost_unknown or package_network else rate,
                                    catalog=_resolved_costs(dies, wafers, memories, packages, prices))
    details = asdict(estimate)
    for line in details["lines"]:
        line["details"].update(wafer_geometry.get(line["name"], {}))
        if line["name"] in supplied_scopes:
            line["details"]["scope"] = supplied_scopes[line["name"]]
    if token_kind in {"prompt", "query", "training"}:
        details[f"{token_kind}_tokens_per_s"] = details.pop("output_tokens_per_s")
        details[f"{token_kind}_tokens_per_s_per_usd"] = details.pop("output_tokens_per_s_per_usd")
    return {"value": estimate.total_usd.central, "unit": "USD", "token_kind": token_kind,
            **({"inventory_boundary": "Compute packages and memory only. External fabrics, cabling and switches "
                                      "have no installed cost model."} if package_network else {}),
            "basis": "Illustrative installed component cost and yield scenarios",
            **details,
            **({"scope": "Rank hardware subtotal with switch capital cost unavailable",
                "switch_capital_cost_usd": None} if switch_cost_unknown else {})}

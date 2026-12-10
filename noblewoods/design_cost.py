"""Translate compiled physical inventory into the shared installed cost model."""

from dataclasses import asdict, replace
from functools import lru_cache

from noblewoods.cost import (CostRange, LogicDie, Memory, Package, UnitPrice, WaferScaleLogic,
                             default_cost_catalog, estimate_system_cost)
from noblewoods.fabric import _keys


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
    catalog = default_cost_catalog()
    prices = catalog.package_per_unit
    baseline = prices["silicon_interposer"].usd.values
    bonded = prices["hybrid_bonding"].usd.values
    organic = prices["organic"].usd.values
    carrier = UnitPrice(
        CostRange(*(interposer + max(hybrid - substrate, float())
                    for interposer, hybrid, substrate in zip(baseline, bonded, organic))),
        "Hybrid interposer estimate combines the full interposer assembly with an incremental bond premium. "
        "The premium is the corresponding hybrid package scenario less an organic package, floored at zero.",
    )
    return replace(catalog, package_per_unit={**prices, "hybrid_interposer": carrier})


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


def serving_cost_proxy(inventory, rate, *, options=None, token_kind="output"):
    """Inventory values hold hardware, installed replica count and optional co-package group."""
    from noblewoods.design import _design_defaults

    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("cost must be a mapping")
    _keys(options, [], ["wafer_saleable_yield"])
    yield_values = options.get("wafer_saleable_yield", _design_defaults()["cost"]["exploratory_wafer_yield_fraction"])
    if not isinstance(yield_values, (list, tuple)) or len(yield_values) != len(CostRange.__dataclass_fields__):
        raise ValueError("cost.wafer_saleable_yield must give low, central and high fractions")
    yield_range = CostRange(*yield_values)
    dies, memories, packages, wafers, assemblies = [], [], [], [], {}
    wafer_geometry = {}
    for name, (hw, replicas, package_group) in inventory.items():
        fabric = hw.meta.get("fabric")
        if not fabric:
            return None
        ranks = hw.system.chips * replicas
        for die in fabric["dies"]:
            physical_node = int("".join(filter(str.isdecimal, die["node"])))
            label = f"{name}/{die['name']}"
            stitched = fabric.get("wafer_stitch")
            if die["role"] == "logic" and (stitched or die["area_mm2"] >
                    _package_price_catalog().wafers[physical_node].reticle_area_mm2):
                wafers.append(WaferScaleLogic(label, count=ranks * die["count"], node_nm=physical_node,
                                             saleable_yield=yield_range,
                                             yield_basis=_design_defaults()["cost"]["source"]))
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
                    node = next(d["node"] for d in fabric["dies"] if d["name"] == info["host"])
                    dies.append(LogicDie(f"{name}/{level.name} SRAM", info["area_mm2"] / instances,
                                         count=ranks * instances, node_nm=int("".join(filter(str.isdecimal, node)))))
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
                                    wafer_scale_logic=wafers, output_tokens_per_s=rate,
                                    catalog=_package_price_catalog())
    details = asdict(estimate)
    for line in details["lines"]:
        line["details"].update(wafer_geometry.get(line["name"], {}))
    if token_kind == "prompt":
        details["prompt_tokens_per_s"] = details.pop("output_tokens_per_s")
        details["prompt_tokens_per_s_per_usd"] = details.pop("output_tokens_per_s_per_usd")
    return {"value": estimate.total_usd.central, "unit": "USD", "token_kind": token_kind,
            "basis": "Illustrative installed component cost and yield scenarios",
            **details}

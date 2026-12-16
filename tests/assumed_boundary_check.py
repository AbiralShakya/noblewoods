"""Check the assumed JESD51 package boundary record a design publishes under when joint heat is not solved."""

REFERENCES = ["JEDEC JESD51-2A", "JEDEC JESD51-7", "JEDEC JESD51"]


def check_assumed_boundary(thermal, scope, *, package_solved=True):
    """The record states its scope, the four boundary conditions, the JESD51 references and its effect.

    ``package_solved`` is False where the rank evaluation excluded the HotSpot package solve: the record must
    then say so and name why instead of claiming a steady package solution.
    """
    from noblewoods.serving_thermal import ASSUMED_BOUNDARY

    assert thermal["model"] == "hotspot"
    assert thermal["status"] == "assumed package boundary" and thermal["assumed"] is True
    assert thermal["scope"] == f"{scope} Assumed standard package boundary."
    conditions = thermal["conditions"]
    assert set(conditions) == {"package", "board", "environment", "schedule"}
    assert conditions["board"].startswith("JESD51-7 high effective thermal conductivity test board")
    assert conditions["environment"].startswith("JESD51-2A style reference ambient: thermal.ambient_c")
    assert conditions["schedule"].startswith("Co-resident, repeated, transfer and idle heat of the schedule")
    assert [reference.split(",")[0] for reference in thermal["references"]] == REFERENCES
    assert thermal["effect"] == ASSUMED_BOUNDARY["effect"]
    if package_solved:
        assert conditions["package"] == ASSUMED_BOUNDARY["conditions"]["package"]
        assert "unsolved_package_reasons" not in thermal
    else:
        assert conditions["package"] == ASSUMED_BOUNDARY["unsolved_package"]
        assert thermal["unsolved_package_reasons"]
        assert "min_stage_margin_c" not in thermal
    return thermal


def check_unsolved_rank_heat(thermal):
    """A routed expert design under thermal_policy ignore: the rank evaluations exclude the HotSpot package
    solve, so the record is the policy-ignore counterfactual, not the assumed boundary."""
    assert thermal["model"] == "hotspot"
    assert thermal["status"] == "counterfactual: thermal policy ignore"
    assert "package heat is not solved" in thermal["reason"]
    assert "assumed" not in thermal and "margin_c" not in thermal and "min_stage_margin_c" not in thermal
    return thermal

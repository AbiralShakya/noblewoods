"""Checks of the stated JESD51 package boundary that stands in for an unsolved joint heat schedule."""
from noblewoods.serving_thermal import ASSUMED_BOUNDARY

REFERENCES = ["JEDEC JESD51-2A", "JEDEC JESD51-7", "JEDEC JESD51"]


def assert_assumed_boundary(thermal, stage_thermals):
    """The record names its conditions, its standards and the smallest solved stage margin it rests on."""
    assert thermal["model"] == "hotspot"
    assert thermal["status"] == "assumed package boundary" and thermal["assumed"] is True
    # The scope names the unsolved joint heat before stating the boundary that stands in for it.
    unsolved, boundary = thermal["scope"].rsplit(" Assumed", 1)
    assert unsolved.strip() and boundary == " standard package boundary."
    unsolved = [row for row in filter(None, stage_thermals) if row.get("status") != ASSUMED_BOUNDARY["status"]
                and not isinstance(row.get("margin_c", row.get("min_stage_margin_c")), (int, float))]
    if unsolved or any(row.get("unsolved_package_reasons") for row in filter(None, stage_thermals)):
        # An unchecked, excluded or ignored stage package is not solved, and the record says so.
        assert thermal["conditions"] == {**ASSUMED_BOUNDARY["conditions"], "package": ASSUMED_BOUNDARY["unsolved_package"]}
        assert thermal["unsolved_package_reasons"]
    else:
        assert thermal["conditions"] == ASSUMED_BOUNDARY["conditions"]
    assert thermal["conditions"].keys() == {"package", "board", "environment", "schedule"}
    assert "JESD51-7" in thermal["conditions"]["board"]
    assert "JESD51-2A" in thermal["conditions"]["environment"]
    assert [reference.split(",")[0] for reference in thermal["references"]] == REFERENCES
    assert thermal["effect"] == ASSUMED_BOUNDARY["effect"]
    margins = [margin for row in filter(None, stage_thermals)
               if isinstance(margin := row.get("margin_c", row.get("min_stage_margin_c")), (int, float))]
    if margins:
        # Publication rests on every solved stage staying within its junction limit.
        assert thermal["min_stage_margin_c"] == min(margins) >= 0
    else:
        # No stage package was solved (thermal excluded), so the record claims no margin.
        assert "min_stage_margin_c" not in thermal and "default_assumptions" not in thermal

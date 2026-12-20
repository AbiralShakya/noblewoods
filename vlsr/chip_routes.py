"""Installed on-die conductors shared by chip assembly and its analytical model."""

from math import isfinite


def installed_routes(plan, die_name):
    for index, route in enumerate(plan["routes"]):
        if route.get("host") != die_name or route.get("package") or not route.get("lane_count"):
            continue
        field = f"fabric.floorplan.routes[{index}]"
        points = (route.get("from_mm"), *route.get("via_mm", ()), route.get("to_mm"))
        if any(not isinstance(p, (tuple, list)) or len(p) != 2 or
               any(not isinstance(v, (int, float)) or not isfinite(v) for v in p) for p in points):
            raise ValueError(f"{field}: expected finite from_mm, to_mm and waypoint coordinates")
        bundles = []
        for plane in route.get("planes", (route,)):
            count = plane["lane_count"]
            per_direction = plane.get("lanes_per_direction", count)
            shared = plane.get("link_model", {}).get("shared_directions")
            if shared is True and per_direction == count:
                bundles.append(("INOUT", "INOUT", count))
            elif shared is False and 2 * per_direction == count:
                bundles.extend((("OUTPUT", "INPUT", per_direction), ("INPUT", "OUTPUT", per_direction)))
            elif shared is None and per_direction == count:
                bundles.append(("OUTPUT", "INPUT", count))
            else:
                raise ValueError(f"{field}: lane_count disagrees with the direction ledger on {plane.get('layer')}")
        if sum(n for _, _, n in bundles) != route["lane_count"]:
            raise ValueError(f"{field}: lane_count disagrees with the sum of the installed planes")
        yield index, route, points, bundles

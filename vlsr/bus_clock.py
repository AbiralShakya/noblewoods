"""Controller-to-bank bus clock as a multiple of the core (routing) clock (docs/results/bus_floor.md).

The engine sizes the striped controller-to-bank bus at the core clock, one bit per lane per cycle. A design can
clock the bus faster behind its endpoint registers. For ratio r the lane rate is r x the core clock; the energy per
bit and the mid-route retiming flops come from the bus-floor study (data/derivations/bus_clock_options.json, a copy
of docs/results/bus_floor.json: least-energy repeated 7.25 mm M8 lane that closes at the slow corner, plus 7.2 fJ
per flop per cycle for launch, capture and mid-route flops). The flop term counts the bus clock tree only at the
per-flop rate of a 2,202-flop routed block: a lower bound for a 51,232-lane bus spread over the die.
Ratio 1 is the default and changes nothing."""
from functools import lru_cache
import json

from vlsr._resources import resource_path

ROWS = {1: "core clock SDR (today)", 2: "2x core / DDR", 3: "1 GHz, 1 mid flop"}
SOURCE = ("docs/results/bus_floor.md (data/derivations/bus_clock_options.json): least-energy 45 nm M8 repeated lane "
          "closing 7.25 mm at SS (repeater sweep x 1.92, 282 ps flop/skew/jitter), plus 7.2 fJ per flop per cycle. "
          "Bus clock tree counted per flop only: lower bound.")


# Rows of the same study with size-6 repeaters: wire energy at 2 mm a repeater. At size 4 the lane misses the slow corner once its neighbours
# switch the other way. ngspice, 0.99 V, 125 C, slow card, ps against the time left after 282 ps of flop, skew and jitter:
#   ratio 2, 7.25 mm:   size 4 1,465 to 1,581, size 6 1,093 to 1,178, allowed 1,287
#   ratio 3, 3.625 mm:  size 4 718 to 750, size 6 536 to 553, allowed 718
# The low figure has quiet wires outside the pair of neighbours, the high one every other wire opposed (_wire_spice.coupled and .wire).
COUPLED_ROW = "2 GHz, 3 mid flops"
COUPLED_SOURCE = " Repeaters of size 6 (accuracy.bus_repeaters: coupled), so that it still closes with both neighbours switching the other way."


@lru_cache(maxsize=1)
def _table():
    rows = json.loads(resource_path("data", "derivations", "bus_clock_options.json").read_text())
    return {r["name"]: r for r in rows}


def option(ratio, repeaters=None):
    """{'ratio', 'energy_factor', 'mid_flops', 'source'} for a supported ratio (1, 2, 3)."""
    if ratio not in ROWS:
        raise ValueError(f"floorplan.bus_clock_ratio: {ratio!r} not characterized; choose one of {sorted(ROWS)}")
    t = _table(); base = t[ROWS[1]]["total_fj_bit"]; row = t[ROWS[ratio]]
    if repeaters == "coupled" and ratio > 1:              # ratio 1 closes as it is: 2,599 to 2,807 ps of 2,856
        total = t[COUPLED_ROW]["wire_fj_bit"] + row["flop_fj_bit"]
        return {"ratio": ratio, "energy_factor": total / base, "mid_flops": row["stages"] - 1,
                "design_clock_ghz": row["f_ghz"], "source": SOURCE + COUPLED_SOURCE}
    return {"ratio": ratio, "energy_factor": row["total_fj_bit"] / base, "mid_flops": row["stages"] - 1,
            "design_clock_ghz": row["f_ghz"], "source": SOURCE}

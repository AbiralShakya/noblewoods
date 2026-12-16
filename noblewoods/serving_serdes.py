"""Characterize a placed interposer SerDes leg in a serving graph."""

from math import isclose

from noblewoods.default_assumptions import use_default
from noblewoods.evaluate import NS
from noblewoods.fabric import _keys, _port_rate
from silicon.links import characterize_link_detailed

# Word-clock periods one message spends in the transceiver logic outside the characterized analog
# path, in pipeline order from the transmit word register to the receiving core. The elastic buffer
# depends on the receiver clocking: a forwarded clock arrives with the data, and an embedded-clock
# receiver moves words from its recovered clock to the local word clock with room for phase wander.
PROTOCOL_COMPLETION_PERIODS = {
    "forwarded": (
        ("transmit word register to serializer load", 1),
        ("deserializer word capture", 1),
        ("word alignment and lane deskew", 1),
        ("forwarded-clock elastic buffer at mid fill", 2),
        ("framing and check", 1),
    ),
    "cdr": (
        ("transmit word register to serializer load", 1),
        ("deserializer word capture", 1),
        ("word alignment and lane deskew", 1),
        ("recovered-to-local clock elastic buffer at mid fill", 3),
        ("framing and check", 1),
    ),
}
RECOVERY_SCOPE = {
    "forwarded": "The forwarded clock lane carries the sampling clock, so no clock recovery is in the path.",
    "cdr": ("The receiver is taken as locked: clock and data recovery acquisition at link training and after an "
            "idle clock stop is not in this estimate and stays a separate open stage."),
}


def protocol_completion(name, clock_ghz, clocking):
    """Labeled estimate of the protocol and elastic-buffer stages a derived SerDes leg leaves open."""
    pipeline = PROTOCOL_COMPLETION_PERIODS[clocking]
    nominal = sum(periods for _, periods in pipeline)
    stages = ", ".join(f"{label} {periods}" for label, periods in pipeline)
    basis = (f"Engineering estimate of the {clocking}-clocked transceiver logic between the parallel word interface "
             f"and the analog lane, counted in periods of the derived word clock: {stages}; {nominal} in all, once "
             f"per message. The driver, channel crossing and sampler stay charged from the characterized circuit. "
             f"{RECOVERY_SCOPE[clocking]} Not measured. Evaluated at half and twice the value.")
    periods = use_default(f"links.{name}.phy_protocol_completion.word_periods", nominal, "word periods", basis,
                          sensitivity=(nominal / 2, 2 * nominal), bounds=(0.0, float("inf")), conditional=True)
    return {
        "classification": "engineering estimate", "charged_ns": periods / clock_ghz, "word_periods": periods,
        "word_clock_ghz": clock_ghz, "clocking": clocking, "basis": basis,
        "physical_uncertainty": ("Framing format, elastic buffer depth and its fill policy, and the receiving "
                                 "core clock relationship are uncharacterized."),
    }


def characterize_port(name, link, pools, placed, trace):
    field = f"links.{name}"
    try:
        _keys(link, ["lanes", "derive"], ["price_energy"])
        derive = link["derive"]
        if not isinstance(derive, dict) or derive.get("kind") != "serdes" or derive.get("medium") != "interposer":
            raise ValueError("derive: give kind: serdes and medium: interposer")
        if trace is None or trace <= 0:
            raise ValueError("derive: place the endpoints in one shared package with a positive trace length")
        if "length_mm" in derive:
            raise ValueError("derive.length_mm: comes from the shared floorplan")
        if {"tech", "name", "lanes"} & derive.keys():
            raise ValueError("derive: technology, name and lane count come from the installed endpoints")
        lanes = link["lanes"]
        if type(lanes) is not int or lanes <= 0:
            raise ValueError("lanes: expected a positive integer")
        technologies = {pool.hardware.tech for pool in pools}
        if len(technologies) != 1 or None in technologies:
            raise ValueError("derive: both endpoints need the same characterized wiring technology")
        tech, = technologies
        model, circuit = characterize_link_detailed(name, tech, lanes=lanes, length_mm=trace, **derive)
        if circuit.transceiver is None:
            raise ValueError("derive.transceiver: provide the clocked transceiver settings")
        settings = circuit.transceiver["settings"]
        group = int(settings["lanes_per_clock"])
        if lanes % group:
            raise ValueError("lanes: install whole transceiver clock groups or set derive.transceiver.lanes_per_clock")
        clock = model.derived_from["clock_ghz"]
        if not isclose(model.lane_rate_gbps, clock * model.derived_from["mux_ratio"], rel_tol=1e-12):
            raise ValueError("derive.clock_ghz: lower the word clock to fit the characterized serial lane rate")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{field}: {exc}") from None

    clock_lanes = lanes // group if settings["clocking"] == "forwarded" else 0
    width = (lanes + clock_lanes) * model.lane_pitch_um / 1e3
    area = ((lanes + clock_lanes) * model.lane_area_um2 + lanes * circuit.cell_area_um2) / 1e6
    for pool, endpoint in placed.items():
        if area > endpoint["block_area_mm2"]:
            raise ValueError(f"{field}.derive: transceiver needs {area:g} mm² at pool {pool!r}, "
                             f"placed port has {endpoint['block_area_mm2']:g} mm²")

    clocking = settings["clocking"]
    estimate = protocol_completion(name, float(clock), clocking)
    return {
        "attachment": "interposer_serdes",
        "bandwidth_bytes_per_s": _port_rate(lanes, float(model.lane_rate_gbps)),
        "latency_s": (float(model.latency_ns) + estimate["charged_ns"]) * NS,
        "propagation_s": float(circuit.transceiver["t_line_ps"]) * NS / 1e3,
        "energy_pj_per_bit": float(model.energy_pj_per_bit),
        "source": model.source,
        "assumptions": {
            **model.assumptions,
            "latency_ns": ("Derived driver, channel crossing and sampler delay, plus the labeled word-clock estimate "
                           "for serializer, deserializer, alignment, elastic buffering and framing."),
            "endpoint_layout": "Single shared half-duplex lane bank, with Tx and Rx cells at each port and a whole forwarded-clock group where selected.",
            "idle": "Lane leakage charged at both endpoints. Clocks may stop in idle; clock restart costs are uncharacterized.",
        },
        "timing_unknown": ("cdr_lock_after_idle",) if clocking == "cdr" else (),
        "link_circuits": {"timing_estimates": {"phy_protocol_completion": estimate}},
        "transceiver": {**circuit.transceiver, "lanes": lanes, "clock_lanes": clock_lanes,
                        "lane_rate_gbps": model.lane_rate_gbps, "endpoint_area_mm2": area,
                        "endpoint_leakage_w": lanes * model.leakage_w_per_lane},
    }, width, clock

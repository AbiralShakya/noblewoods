"""Interposer and package lanes solved as lossy lines (accuracy.package_wires: solved).

``silicon.links.elmore_ps`` treats a wire as a chain of RC. A 15 mm trace is a transmission line: its edge needs 95 ps to arrive at the speed of light in the
dielectric, where the formula gives 26, and what reflects off the far end is still there for later bits. ``vlsr.stack.steps.interposer.solve``
has the closed form of three coupled lines with resistance, inductance and skin effect, checked against ngspice (tests/test_stack_links.py).

Here it replaces the Elmore delay of the last driver and the wire, at the lane's own delay Miller factor; the driver chain before it stays. A lane
also runs no faster than the rate at which its worst-case eye closes (peak distortion: every other bit and both neighbours at their worst).
The engine's own rule is kept: one bit in flight, so flight time costs rate. A lane that forwards its clock would not pay it; its eye still would.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

EYE_RATES = (1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32)


def line(tech, d, length_mm):
    """The solver's inputs for one designed lane."""
    ip, unit = tech.interposer, tech.units
    wire = next(e for e in d.passive_channel.elems if e[0] == "RC")
    pad = d.passive_channel.elems[0][1] - (d.c_esd_ff or 0.0)
    k = d.repeater_size
    return {"r_drv_ohm": tech.r_unit_at(d.vdd) / k, "c_drv_ff": unit.gamma * k * unit.c_in_ff, "c_rx_ff": unit.c_in_ff,
            "edge_ps": tech.fo4_at(d.vdd), "c_pad_ff": pad, "c_esd_ff": d.c_esd_ff or 0.0, "r_ohm_per_mm": wire[1] / length_mm,
            "c_ff_per_mm": (wire[2] + wire[3]) / length_mm, "coupling": wire[3] / (wire[2] + wire[3]),
            "width_um": ip.rdl["width_um"], "thickness_um": ip.rdl["thickness_um"],
            "eps_r": 3.9 if ip.rdl["dielectric"] == "SiO2" else float(ip.rdl["dielectric"]),
            "rho_ohm_m": ip.rdl.get("resistivity_ohm_m") or 1.678e-8}


def corrected(tech, d, p, miller):
    """(delay in ps, highest rate with an open eye in Gb/s) of a designed lane."""
    from vlsr.stack.steps.interposer import crossing, eye, far_delay_ps, solve
    mm = float(p["length_mm"])
    w = line(tech, d, mm)
    t, own, both = solve(w, mm)
    solved = crossing(t, own + (1 - miller) * both) - w["edge_ps"] / 2
    delay = d.delay_ps + solved - far_delay_ps(w, mm, miller)
    best = 0.0
    for rate in EYE_RATES:
        if eye(own, both, rate)["height"] <= 0:
            break
        best = float(rate)
    return delay, best


@contextmanager
def installed():
    import silicon.links as links
    from vlsr import link_endpoint
    saved, seen = links.design_link, {}

    def design_link(tech, kind, p, **options):
        d = saved(tech, kind, p, **options)
        if kind != "interposer_25d" or d.passive_channel is None or d.repeater_size is None:
            return d
        key = (repr(d), repr(sorted((k, repr(v)) for k, v in p.items())))
        if key not in seen:
            seen[key] = corrected(tech, d, p, float(p.get("miller_delay", p["miller"])))
        delay, open_rate = seen[key]
        rate = min(links.link_rate_gbps(tech, delay, d.vdd, float(p["clock_margin_ps"]), d.guard_frac), open_rate or 1e-3)
        return replace(d, delay_ps=delay, link_rate_gbps=rate, lane_rate_gbps=min(rate, float(p["clock_ghz"])),
                       notes=d.notes + (f"solved as a lossy line: {delay:.1f} ps, eye open to {open_rate:g} Gb/s (vlsr/package_lines.py)",))
    links.design_link = design_link
    link_endpoint._routed_lane.cache_clear()              # results made without the correction, and then with it
    try:
        yield
    finally:
        links.design_link = saved
        link_endpoint._routed_lane.cache_clear()

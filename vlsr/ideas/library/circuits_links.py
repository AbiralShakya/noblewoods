"""Wires: the bus from the HBM controllers to the SRAM banks, three ways, and the interface to the HBM as others have measured it."""
from __future__ import annotations

from dataclasses import replace

from vlsr.ideas import Idea
from vlsr.ideas.circuits import VTL, Part, compiled, swap, tail
from vlsr.ideas.links import Driver, Receiver, devices, link, repeated, serializer, wire_on_die

SLOW = 1.92                                    # our bus transistors, 0.99 V and 125 C over typical (docs/results/one_corner.md)
# A StrongARM latch by the width of its input pair: offset in mV, one sigma, and pJ a decision (repro/ideas_circuits/comparator.py).
LATCH = {1.0: (42.2, 0.0154), 2.0: (27.6, 0.0271), 4.0: (19.7, 0.0508)}


def low_swing_pair(bits_a_clock: int = 2, pair_um: float = 2.0, good: float = 0.99) -> Idea:
    """Twisted pairs driven through a capacitor, a clocked latch at the end, no repeaters: after Mensink et al., JSSC 2010, in our metal and our transistors."""
    def chip(spec):
        record = compiled(spec)
        bus, clock_ns = record["blocks"]["bus"], max(record["domain_ns"].values())
        line, (offset, pj) = wire_on_die("M8", bus["length_mm"]), LATCH[pair_um]
        needs = tail(bus["copies"], good) * offset                         # every latch of the bus must decide
        typical, slow = devices(), devices(slow=SLOW)
        drive = lambda d, volts: Driver(d.ohm / 16, volts, own_ff=16 * d.own_ff, series_ff=0.15 * line.ff_per_mm * line.mm, gate_pj=0.5 * 16 * (4 / 3 * d.in_ff + d.own_ff / 3) * 1e-3 * volts ** 2)
        sense = Receiver(2 * pair_um, needs_mv=needs, pj=pj)
        part = link("capacitively driven pair", line, {"typical": drive(typical, 1.1), "slow": drive(slow, 0.99)}, {"typical": sense, "slow": sense}, wires=2, neighbours="quiet",
                    pitch_um=2 * bus["pitch_um"], bits_a_clock=bits_a_clock, rate=bits_a_clock / clock_ns, serializing=serializer(typical, bits_a_clock), node=45, library="freepdk45_vtl",
                    source="links.solve in M8; latch from repro/ideas_circuits/comparator.py", area_um2=30.0, leakage_w=60 * typical.leak_w, error={"fixed_pj": 0.2, "toggle_pj": 0.2},
                    assumes=(f"every latch of {bus['copies']:,} decides at {needs:.0f} mV, {good:.0%} of chips", "pairs are twisted, so neighbours cancel", "receiver clocks arrive with the data"))
        return swap(spec, "bus", part)
    return Idea(f"low-swing pairs, {bits_a_clock} bits a clock", chip=chip, source="Mensink et al., JSSC 45(2), 2010")


def charge_recycling(bits_a_clock: int = 2, size: float = 16, every_mm: float = 1.0) -> Idea:
    """Two repeated buses stacked between the rails, each swinging half the supply; what leaves the upper one feeds the lower. After Wilson et al., ISSCC 2016."""
    def chip(spec):
        record = compiled(spec)
        bus, clock_ns = record["blocks"]["bus"], max(record["domain_ns"].values())
        line, full = wire_on_die("M8", bus["length_mm"]), devices()
        half = replace(full, volts=0.55, ohm=full.ohm * VTL.delay(0.55, 1.1))
        # Slow corner at half of 0.99 V: 2.66 times the delay at 0.55 V typical (ngspice, repro/ideas_circuits/links_spice.py).
        typical, slow = repeated(line, half, size, every_mm), repeated(line, replace(half, ohm=half.ohm * 2.66), size, every_mm)
        fits = 1e3 / (slow["delay_ps"] + 282)                              # one bit in flight; flop, skew and jitter as our own bus allows for (vlsr/bus_clock.py)
        fixed, toggle = serializer(full, bits_a_clock)
        part = Part("charge-recycling repeated bus", 45, "freepdk45_vtl", "links.repeated at half the supply, M8", {
            "fixed_pj": fixed, "toggle_pj": typical["toggle_pj"] + toggle + 2 * 0.0066, "coupling_pj": 0.5 * line.ff_per_mm * line.mm * line.coupling * 1e-3 * 0.55 ** 2, "activity": 0.5,
            "gbps": {"typical": 1e3 / (typical["delay_ps"] + 282 / SLOW), "slow": fits}, "bits_a_clock": bits_a_clock, "pitch_um": bus["pitch_um"], "length_mm": bus["length_mm"], "repeated": True, "area_um2": typical["um2"] + 20, "leakage_w": typical["leak_w"] * 0.35,
            "latency_ns": typical["delay_ps"] / 1e3}, error={"toggle_pj": 0.2},
            assumes=("upper and lower halves carry equal charge: with thousands of random lanes they differ by about a percent; the middle rail's decoupling is not priced",
                     "a level shifter at each end, 6.6 fJ a transition"))
        return swap(spec, "bus", part)
    return Idea("charge-recycling bus", chip=chip, source="Wilson et al., ISSCC 2016, 8.6")


# Whole measured interfaces, pJ a bit at full rate: serializer, clock, driver, wire and receiver of both ends.
HBM_INTERFACES = {
    "intel4": Part("HBM3 PHY, 7.2 Gb/s", 4, "Intel 4", "IEEE Xplore 10900678", {"fixed_pj": 0.5, "toggle_pj": 0.0, "activity": 0.5}, {"fixed_pj": 0.1}),
    "soi32": Part("16 x 12 Gb/s parallel link", 32, "32 nm SOI", "Dickson et al., JSSC 2015, 10.1109/JSSC.2015.2412688", {"fixed_pj": 1.4, "toggle_pj": 0.0, "activity": 0.5}, {"fixed_pj": 0.1}),
    "soi45": Part("8 x 10 Gb/s over a silicon interposer", 45, "45 nm SOI", "Dickson et al., JSSC 2012, 10.1109/jssc.2012.2185184", {"fixed_pj": 5.3, "toggle_pj": 0.0, "activity": 0.5}, {"fixed_pj": 0.1}),
}


def measured_interface(name: str) -> Idea:
    """The whole HBM interface as somebody measured it, in place of our driver and wire."""
    from vlsr.ideas.circuits import as_is
    return Idea(f"HBM interface: {name}", chip=lambda spec: swap(spec, "hbm_phy", as_is(HBM_INTERFACES[name], "hbm_phy", "an interface is bought with its process; no 45 nm HBM interface is published")),
                source=HBM_INTERFACES[name].source)

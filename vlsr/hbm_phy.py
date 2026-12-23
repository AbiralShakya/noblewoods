"""Serializing, clocking and sampling the HBM lanes on the compute die (accuracy.hbm_phy).

The engine's HBM lane is a full-swing driver, a wire and a receiver at 8 Gb/s. Nothing turns a 45 nm die's words into 8 Gb/s bits or back: the routed blocks'
flip-flops close near 2 ns typical, and a bit lasts 0.125 ns. Each value below is a whole measured interface, transmitter, receiver and clocks, per bit:

* ``intel4``: 0.5 pJ. An HBM3 PHY at 7.2 Gb/s a pin over an embedded bridge, low swing, unterminated. IEEE Xplore 10900678.
* ``soi32``: 1.4 pJ. 16 lanes at 12 Gb/s over 0.75 inch of board, 32 nm SOI. Dickson et al., JSSC 2015, doi 10.1109/JSSC.2015.2412688.
* ``soi45``: 5.3 pJ. 8 lanes at 10 Gb/s over up to 4 cm of silicon interposer, equalized, 45 nm SOI. Dickson et al., JSSC 2012,
  doi 10.1109/JSSC.2012.2185184.

No HBM PHY in 45 nm was found. A 28 nm one was sold for 2 Gb/s a pin (eSilicon, December 2016). ``soi45`` is the right process with ten times our reach;
``soi32`` is nearer in reach and one node newer. 45 nm at 4 mm lies between, so a design should show both. The device's own interface is in the HBM device's
energy or left out there; it is not added here. The engine's wire energy, 0.25 pJ, stays, so a little of the driver is counted twice.
"""
from dataclasses import replace

# No published HBM PHY area was found. The 45 nm link shrinks its I/O cell to its 50 um bump pitch: that square for each data lane, 5 mm2 a stack.
LANE_MM2 = 0.050 ** 2
PJ_PER_BIT = {"intel4": 0.5, "soi32": 1.4, "soi45": 5.3}


def add(link, name):
    """Charge the interface on every bit of one HBM attachment's compiled record."""
    for key in ("energy_pj_per_bit", "fixed_pj_per_bit"):
        if link.get(key) is not None:
            link[key] += PJ_PER_BIT[name]
    link["assumptions"]["hbm_phy"] = name
    link["assumptions"]["energy_pj_per_bit"] = (f"{link['assumptions'].get('energy_pj_per_bit') or ''} Plus {PJ_PER_BIT[name]} pJ/bit to serialize, clock and "
                                                f"sample (accuracy.hbm_phy: {name}, vlsr/hbm_phy.py).").strip()


def kept(link, name):
    """A lane sized again for its neighbours' switching keeps the interface behind it."""
    return replace(link, fixed_pj_per_bit=link.fixed_pj_per_bit + PJ_PER_BIT[name], energy_pj_per_bit=link.energy_pj_per_bit + PJ_PER_BIT[name])

"""Heat resistance of bonded layers, as measured (accuracy.bond_heat: measured). mm2 K/W, the layer between the two dies only.

The engine's own stacks put 5 um of a 1 W/mK dielectric between any two bonded dies, 5.0 mm2K/W, and leave the metal out. That is close to a
microbump layer and about five times too much for a hybrid bond. The packaging comparison (physical/packaging/thermal.py) errs the other way:
13 um of plain underfill, 26, for microbumps, and copper pads in oxide, 0.15, for hybrid bonds.
"""
IMEC_MICROBUMP = "imec, 40 um pitch, 13 um standoff, junction-to-junction layer; value as given in the accuracy audit of Dec 22, 2026, paper not read here"
IBM = ("E. G. Colgan et al. (IBM), Measurement of microbump thermal resistance in 3D chip stacks, SEMI-THERM 2012, doi 10.1109/STHERM.2012.6188818: "
       "with underfill 8.0, 15.5 and 19.0 at 50, 71 and 100 um pitch, 16.1 um high")
IMEC_HYBRID = ("H. Oprins et al. (imec), 3D Wafer-to-Wafer Bonding Thermal Resistance Comparison, ITherm 2020, doi 10.1109/ITherm45881.2020.9190392: "
               "1.3 um layer, 0.80 +- 0.08 with 22% copper, 0.95 +- 0.09 with 17%, 1.28 +- 0.16 with none")
MEASURED = {
    "microbump_3d": {"value": 8.0, "range": (4.2, 8.0), "source": f"{IBM}. Low end: {IMEC_MICROBUMP}"},
    "hybrid_bond_3d": {"value": 0.95, "range": (0.80, 1.28), "source": IMEC_HYBRID},
}


def layer(kinds):
    """The measured entry for the bonds a design has: its worst one, or None when it has none."""
    found = [MEASURED[kind] for kind in kinds if kind in MEASURED]
    return max(found, key=lambda row: row["value"]) if found else None

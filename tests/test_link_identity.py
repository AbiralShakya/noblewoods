"""Wires, bonds and interposer lines keep the exact records stored for them."""

import json
import math
from pathlib import Path

import pytest

from silicon.links import characterize_link_detailed
from silicon.tech import load_tech

pytestmark = pytest.mark.usefixtures("hotspot_default")

TECH = "45nm"
FIXTURE = Path(__file__).parent / "fixtures" / "link_identity_base.json"


def test_derived_links_keep_their_full_identity():
    """Every derived link equals its stored record, and an interposer line reprices with temperature by hand."""
    import dataclasses

    from vlsr.thermal_links import reprice
    from vlsr.thermal_stack import COPPER_TEMPERATURE

    for row in json.loads(FIXTURE.read_text()):
        kind, kw = row["case"]
        lm, d = characterize_link_detailed("x", TECH, kind, **kw)
        got = json.loads(json.dumps(dataclasses.asdict(lm), sort_keys=True, default=str))
        # The bus clock knob (vlsr.bus_clock) adds this field to every link; a link that does not ask for it reads 1.0.
        assert got.pop("clock_ratio", 1.0) == 1.0
        assert got == row["link"], (kind, kw)
        assert json.loads(json.dumps(d.breakdown(), sort_keys=True, default=str)) == row["design"], (kind, kw)
        if kind == "interposer_25d":
            tech = load_tech(TECH)
            reference_c = tech.corner(lm.derived_from["corner"]).temp_c
            cold, _ = reprice(lm, reference_c)
            hot, receipt = reprice(lm, reference_c + 20)
            assert cold == lm
            assert d.n_repeaters == 1
            ip = tech.interposer
            length_um = kw["length_mm"] * 1000
            resistance = ip.r_ohm_per_um * length_um
            coefficient = COPPER_TEMPERATURE["tcr_per_k"]
            delta_r = resistance * coefficient * 20 / (
                1 + coefficient * (reference_c - COPPER_TEMPERATURE["reference_c"]))
            # The two bump resistors are lumped in series and carry no copper coefficient.
            bonds = receipt["lumped_resistance_ohm"]
            assert len(bonds) == 2 and all(bond["material"] == "nominal" for bond in bonds)
            assert all(bond["resistance_ohm"] == bond["reference_ohm"] > 0 for bond in bonds)
            bond_ohm = math.fsum(bond["reference_ohm"] for bond in bonds)
            assert receipt["reference_ohm"] == pytest.approx(resistance + bond_ohm)
            assert receipt["resistance_ohm"] == pytest.approx(resistance + delta_r + bond_ohm)
            # An RDL resistor sees half the distributed wire capacitance, the
            # far bump and the receiver gate. This fixture uses unit Miller.
            assert lm.derived_from["miller"] == 1
            bump = tech.microbump.parasitics(ip.bump_pitch_um).c_total_quiet_ff
            gate = tech.circuit("full_swing")["rx_mult"] * tech.units.c_in_ff
            delta_ns = math.log(2) * delta_r * (ip.c_ff_per_um * length_um / 2 + bump + gate) * 1e-6
            assert hot.latency_ns - lm.latency_ns == pytest.approx(delta_ns, rel=1e-9, abs=0)
            assert hot.lane_rate_gbps == lm.lane_rate_gbps
            assert hot.energy_pj_per_bit > lm.energy_pj_per_bit

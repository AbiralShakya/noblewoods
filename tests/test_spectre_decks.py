"""Spectre decks carry the real ngspice topology + measurements; the SPICE body reproduces ngspice."""

import re
import shutil
import unittest

from silicon.spice_gen import (
    _corner_model_block,
    _ngspice_netlist_for,
    export_spectre_scs,
    spice_body_for_spectre,
)
from silicon.spice_runner import run_ngspice_cir

CASES = [
    ("3d_bond", 4.0, 1.0, "M6", None, "TT_27C"),
    ("3d_bond", 4.0, 1.0, "M6", None, "SS_85C"),
    ("2d_wire", 2000.0, 1.0, "M6", None, "TT_27C"),
    ("low_swing_sa", 4.0, 1.0, "M6", "3d_bond", "TT_27C"),
    ("domino_coupling", 3000.0, 1.0, "M8", "2d_wire", "TT_27C"),
]


def _measured(out: str, names):
    vals = {}
    for n in names:
        m = re.search(rf"^\s*{n}\s*=\s*([-+0-9.eE]+)", out, re.M | re.I)
        vals[n] = float(m.group(1)) if m else None
    return vals


class TestSpectreDecks(unittest.TestCase):
    def test_deck_structure(self) -> None:
        scs = export_spectre_scs("3d_bond", 4.0, corner="SS_85C", pdk_models_path="/pdk/models.scs",
                                 pdk_nmos="nch_core", pdk_pmos="pch_core")
        self.assertIn("simulator lang=spectre", scs)
        self.assertIn('include "/pdk/models.scs" section=ss', scs)
        self.assertIn("temp=85", scs)
        self.assertIn("simulator lang=spice", scs)
        self.assertIn("NOT YET RUN IN SPECTRE", scs)
        self.assertNotIn(".model", scs)          # devices come from the PDK
        self.assertNotIn("#branch", scs)         # ngspice-only syntax removed
        self.assertNotIn(".control", scs)
        self.assertIn("nch_core", scs)
        self.assertIn("pch_core", scs)
        self.assertRegex(scs, r"\.meas tran t_delay TRIG")
        self.assertRegex(scs, r"\.meas tran q_tot INTEG i\(vdd_dut\)")
        self.assertRegex(scs, r"\.meas tran e_cycle_pj param=")

    @unittest.skipUnless(shutil.which("ngspice"), "ngspice not installed")
    def test_body_reproduces_ngspice_within_1pct(self) -> None:
        for kind, p, vdd, layer, sub, corner in CASES:
            with self.subTest(kind=kind, corner=corner):
                cir, _ = _ngspice_netlist_for(kind, p, vdd, layer, sub, corner)  # type: ignore[arg-type]
                body = spice_body_for_spectre(cir)
                names = re.findall(r"^\.meas tran (\w+)", body, re.M)
                self.assertIn("t_delay", names)
                ref = _measured(run_ngspice_cir(cir), names)
                new = _measured(run_ngspice_cir(_corner_model_block(corner) + body + ".end\n"), names)
                for n in names:
                    self.assertIsNotNone(ref[n], n)
                    self.assertIsNotNone(new[n], n)
                    self.assertLess(abs(new[n] - ref[n]), 0.01 * max(abs(ref[n]), 1e-30), n)


if __name__ == "__main__":
    unittest.main()

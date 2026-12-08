"""Regenerate cadence_decks/*.scs from the ngspice testbenches (no matplotlib needed).

Each deck has the same transistor-level circuit and .meas statements as its ngspice testbench,
with device models taken from the PDK. Set the PDK path / device names via the arguments or
edit the placeholders at the top of each deck before running Spectre.

    python3 scripts/export_cadence_decks.py [--pdk-models PATH] [--nmos NAME] [--pmos NAME]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from silicon.spice_gen import (  # noqa: E402
    SPECTRE_PDK_MODELS_PLACEHOLDER,
    SPECTRE_PDK_NMOS_PLACEHOLDER,
    SPECTRE_PDK_PMOS_PLACEHOLDER,
    export_spectre_scs,
)

DECKS = [
    ("fo4_calibration.scs", "fo4", 0.0, 1.0, "M6", None),
    ("wire_2d_m6_1000um.scs", "2d_wire", 1000.0, 1.0, "M6", None),
    ("wire_2d_m6_2000um.scs", "2d_wire", 2000.0, 1.0, "M6", None),
    ("wire_2d_m6_5000um.scs", "2d_wire", 5000.0, 1.0, "M6", None),
    ("bond_3d_2um.scs", "3d_bond", 2.0, 1.0, "M6", None),
    ("bond_3d_4um.scs", "3d_bond", 4.0, 1.0, "M6", None),
    ("bond_3d_10um.scs", "3d_bond", 10.0, 1.0, "M6", None),
    ("bond_3d_40um.scs", "3d_bond", 40.0, 1.0, "M6", None),
    ("interposer_25d_4000um.scs", "25d_interposer", 4000.0, 1.0, "M6", None),
    ("low_swing_sa_2d_5000um.scs", "low_swing_sa", 5000.0, 1.0, "M6", "2d_wire"),
    ("low_swing_sa_3d_4um.scs", "low_swing_sa", 4.0, 1.0, "M6", "3d_bond"),
    ("hiraki95_cs_2d_5000um.scs", "hiraki95_cs", 5000.0, 1.0, "M6", "2d_wire"),
    ("zhang98_pd_2d_500um.scs", "zhang98_pd", 500.0, 1.0, "M6", "2d_wire"),
    ("domino_coupling_2d_m8_3000um.scs", "domino_coupling", 3000.0, 1.0, "M8", "2d_wire"),
    ("domino_coupling_3d_4um.scs", "domino_coupling", 4.0, 0.75, "M8", "3d_bond"),
]
CORNERS = ("TT_27C", "SS_85C", "FF_0C")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "cadence_decks"))
    ap.add_argument("--pdk-models", default=SPECTRE_PDK_MODELS_PLACEHOLDER)
    ap.add_argument("--nmos", default=SPECTRE_PDK_NMOS_PLACEHOLDER)
    ap.add_argument("--pmos", default=SPECTRE_PDK_PMOS_PLACEHOLDER)
    ap.add_argument("--all-corners", action="store_true", help="also write _ss_85c / _ff_0c variants")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for fname, kind, p, vdd, layer, sub in DECKS:
        for corner in (CORNERS if a.all_corners else ("TT_27C",)):
            name = fname if corner == "TT_27C" else fname.replace(".scs", f"_{corner.lower()}.scs")
            (out / name).write_text(export_spectre_scs(
                kind, p, vdd=vdd, layer_name=layer, sub_kind=sub, corner=corner,  # type: ignore[arg-type]
                pdk_models_path=a.pdk_models, pdk_nmos=a.nmos, pdk_pmos=a.pmos,
            ))
            print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

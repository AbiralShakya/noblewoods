"""Add a row count to the broadcast weight-load entry of vlsr/chipspec/data/ch4_hand_022.json with the
method that produced the 4- and 16-row entries (~/vlsr-report/chapters/scripts/ch4_hand_022.py section 5):
area per array = per-PE write muxes (4,096 x 8 int8 + 2,048 x 16 bf16 NanGate45 MUX2_X1, 1.862 um2) + n rows x
(64 x 8 + 32 x 16) port drivers x 0.8 um2; wire and write energy per weight do not depend on n in that method
(mean broadcast drop H/2 on the 0.157 fF/um semi-global layer). The 4/16 values are recomputed and must match the
stored ones exactly before the new entry is added; nothing else in the file changes.
usage: python tools/broadcast_rows_entry.py N"""
import json, math, sys
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "vlsr/chipspec/data/ch4_hand_022.json"
MUX_UM2, DRV_UM2, TRACK_UM_PER_BIT = 1.862, 0.8, 0.28


def area_mm2(n):
    a8 = 4096 * 8 * MUX_UM2 + n * 64 * 8 * DRV_UM2
    a16 = 2048 * 16 * MUX_UM2 + n * 32 * 16 * DRV_UM2
    return (a8 + a16) * 1e-6


if __name__ == "__main__":
    n = int(sys.argv[1])
    d = json.loads(P.read_text())
    bc = d["broadcast"]
    for k, v in bc["area_mm2_per_array"].items():
        assert math.isclose(area_mm2(int(k)), v, rel_tol=1e-12), (k, v, area_mm2(int(k)))
    if str(n) in bc["area_mm2_per_array"]:
        sys.exit(f"{n} rows already present")
    bc["area_mm2_per_array"][str(n)] = area_mm2(n)
    tracks = n * 64 * 8 * TRACK_UM_PER_BIT
    layers = math.ceil(tracks / bc["int8_mesh_width_um"])
    bc.setdefault("rows_added", {})[str(n)] = {
        "method": "chapters/scripts/ch4_hand_022.py section 5 formula (hand, like the 4 and 16 entries; not routed)",
        "generator": "tools/broadcast_rows_entry.py",
        "tracks_um_int8": tracks, "int8_mesh_width_um": bc["int8_mesh_width_um"], "layers_needed_int8": layers,
        "note": "Wire and write energy per weight are row-count independent in this method; a second routing layer's "
                "capacitance is taken equal to the first (0.157 fF/um)."}
    P.write_text(json.dumps(d, indent=1))
    print(json.dumps(bc["rows_added"][str(n)], indent=1), bc["area_mm2_per_array"])

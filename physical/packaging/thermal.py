"""HotSpot stack per packaging technology, and the steady-state junction temperatures of one reference die pair.

Reference: two 10 x 10 mm logic dies at 50 W each (0.5 W/mm^2). Lateral technologies place them side by side (0.5 mm
apart; 0.1 mm on wafer scale, Si-IF's 'inter-dielet spacing (<= 100 um)') over the technology's contact layer and,
where its material is characterized, its carrier; vertical ones stack them (a thinned bottom die, the bond or bump
layer, the full top die). Cooling: physical/hotspot/cooling.yaml air_hotspot_ref. A layer whose material
physical/hotspot/materials.yaml does not hold (organic laminate, polyimide RDL) is left out and named in the result:
it lies below the dies, on the side HotSpot's primary path treats as adiabatic.

Writes physical/hotspot/stacks/pkg_<key>.yaml (the preset's stack) and merges "thermal" into
data/packaging/link_physics.json.   usage: thermal.py [--only KEY ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr import package_technology as pt  # noqa: E402
from vlsr.backends import hotspot as hs  # noqa: E402

STACKS = REPO / "physical/hotspot/stacks"
OUT = REPO / "data/packaging/link_physics.json"
DIE_MM = 10.0
POWER_W = 50.0
COOLER = "air_hotspot_ref"
BEOL = dict(beol_um=7.1128, device_um=2.0, bulk_sublayers=2)
BEOL_NOTES = {
    "beol_um": ("As physical/hotspot/stacks/tile45_3d_sram_on_top.yaml: 2.18 K mm2/W x 3.263 W/mK = 7.11 um so the BEOL "
                "layer's vertical resistance equals imec's measured 'Rth, M7 = 2.18 mm2-K/W'. Replace with a BEOL "
                "thermal extraction; sensitivity x0.5 / x2."),
    "device_um": ("Numerical: power is injected in a thin silicon layer at the device side of each die; "
                  "data/hotspot/convergence.json."),
    "bulk_sublayers": "Numerical: two bulk sub-layers resolve lateral spreading with depth (data/hotspot/convergence.json).",
}
MATS = {"silicon", "underfill", "hybrid_bond", "tim_grease", "mold_compound", "copper", "sio2"}


def _die(name, rect, power):
    return {"name": name, "rect_mm": list(rect), "materials": {"beol": "beol", "device": "silicon", "bulk": "silicon"},
            "device_power": power}


def _layer(row, name=None):
    t, m = row["thickness_um"], row["material"]
    return {"layer": {"name": name or row["layer"], "thickness_um": float(t["value"]), "material": m["value"],
                      "assumptions": {"thickness_um": f"{t['badge']}: {t['basis']}"},
                      "source": f"material {m['badge']}: {m['basis']}"}}


def stack(key):
    t = pt.technology(key)
    rows = {r["layer"]: r for r in t["thermal_stack"]}
    omitted, layers = [], []
    tim = rows.pop("tim1")
    if key in pt.LATERAL:
        gap = 0.1 if key == "wafer_scale" else 0.5
        foot = [2 * DIE_MM + gap, DIE_MM]
        dies_row = rows.pop("dies")
        for name, r in rows.items():          # carrier and contact layers, bottom to top
            if r["material"]["value"] not in MATS:
                omitted.append(f"{name} ({r['material']['basis']})")
                continue
            layers.append(_layer(r))
        layers.append({"tier": {"name": "dies", "face": "down", "height_um": float(dies_row["thickness_um"]["value"]),
                                **BEOL, "fill": "mold_compound", "junction": True,
                                "dies": [_die("die_a", (0, 0, DIE_MM, DIE_MM), "die_a"),
                                         _die("die_b", (DIE_MM + gap, 0, DIE_MM, DIE_MM), "die_b")],
                                "source": f"reference pair: two {DIE_MM:g} mm dies, {gap:g} mm apart",
                                "assumptions": {**BEOL_NOTES, "height_um": dies_row["thickness_um"]["basis"],
                                                "dies": ("Reference geometry for comparing packaging technologies, "
                                                         "not a product floorplan.")}}})
    else:
        foot = [DIE_MM, DIE_MM]
        bot, bond, top = rows["bottom_die"], rows.get("bond") or rows.get("ubump_underfill"), rows["top_die"]
        layers.append({"tier": {"name": "bottom", "face": "up", "height_um": float(bot["thickness_um"]["value"]),
                                **BEOL, "fill": "silicon", "junction": True,
                                "dies": [_die("bottom", (0, 0, DIE_MM, DIE_MM), "bottom")],
                                "source": "reference 3D pair, bottom die",
                                "assumptions": {**BEOL_NOTES, "height_um": bot["thickness_um"]["basis"]}}})
        layers.append(_layer(bond))
        layers.append({"tier": {"name": "top", "face": "down", "height_um": float(top["thickness_um"]["value"]),
                                **BEOL, "fill": "silicon", "junction": True,
                                "dies": [_die("top", (0, 0, DIE_MM, DIE_MM), "top")],
                                "source": "reference 3D pair, top die",
                                "assumptions": {**BEOL_NOTES, "height_um": top["thickness_um"]["basis"]}}})
    layers.append(_layer(tim))
    doc = {"name": f"pkg_{key}", "footprint_mm": foot, "grid": {"rows": 64, "cols": 64},
           "source": f"vlsr.package_technology {key}: {t['name']} (physical/packaging/thermal.py)",
           "assumptions": {"grid": "Numerical grid of 64 cells per axis (data/hotspot/convergence.json)."},
           "materials": {"include": "../materials.yaml"}, "stack": layers}
    return doc, omitted


def measured_bond(doc, key):
    """The same stack with the bond layer's measured resistance (vlsr/bond_heat.py) in place of its bulk material's."""
    from vlsr.bond_heat import MEASURED
    row = MEASURED["hybrid_bond_3d" if key == "hybrid_bond" else "microbump_3d"]
    layer = next(x["layer"] for x in doc["stack"] if "layer" in x and x["layer"]["name"] in ("bond", "ubump_underfill"))
    layer["material"] = "measured_bond"
    doc["materials"]["measured_bond"] = {"k_w_per_mk": layer["thickness_um"] / row["value"], "source": row["source"]}
    return doc


def run(key, bonds=None):
    doc, omitted = stack(key)
    path = STACKS / f"pkg_{key}.yaml"
    if bonds == "measured":
        doc, path = measured_bond(doc, key), STACKS / f"pkg_{key}_measured_bond.yaml"
    path.write_text(f"# Generated by physical/packaging/thermal.py for package technology {key}.\n"
                    + yaml.safe_dump(doc, sort_keys=False, width=118))
    st = hs.load_stack(path, hs.with_cooler(COOLER))
    power = {k: POWER_W for k in st.power_keys()}
    res = hs.steady_state(st, power, workdir=Path("/tmp/packaging-tech/hotspot") / key)
    junction = {name: res["tmax_c_by_layer"][name] for name in res["tmax_c_by_layer"]
                if any(l.name == name and l.junction for l in st.layers)}
    return {"value": {"stack_file": str(path.relative_to(REPO)), "cooler": COOLER, "power_w": power,
                      "tj_max_c": res["tj_max_c"], "tmax_c_by_junction_layer": junction,
                      "tmax_c_spreader": res["tmax_c_spreader"], "omitted_layers": omitted},
            "badge": "ours", "basis": "HotSpot 7.0 steady state (vlsr.backends.hotspot) of the reference pair"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--bonds", choices=["measured"], help="print the stacked pairs with measured bond layers; writes no table")
    a = ap.parse_args(argv)
    if a.bonds:
        for key in a.only or pt.VERTICAL:
            print(key, json.dumps(run(key, a.bonds)["value"]["tmax_c_by_junction_layer"]))
        return
    out = json.loads(OUT.read_text()) if OUT.exists() else {"technologies": {}}
    for key in a.only or pt.keys():
        out["technologies"].setdefault(key, {})["thermal"] = r = run(key)
        print(key, json.dumps(r["value"]["tmax_c_by_junction_layer"]), "omitted:", r["value"]["omitted_layers"])
    out["thermal_generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()

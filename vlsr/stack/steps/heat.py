"""Heat and power delivery: conductivities, coolers, the power grid, and the solved cases this step is checked against."""
import json
from pathlib import Path

from vlsr._resources import resource_path

COOLERS = {"air": ("air_hotspot_ref_lid80", "Air, HotSpot reference sink"), "liquid": ("liquid_ats_aic1019", "Cold plate, ATS-AIC-1019"),
           "reference": ("air_hotspot_ref", "Air, 60 mm sink")}

# Bonds measured by others. mm2 K/W.
IBM_MICROBUMP = {"pitch_um": 50, "height_um": 16.1, "r": 8.0,
                 "source": "E. G. Colgan et al. (IBM), Measurement of microbump thermal resistance in 3D chip stacks, SEMI-THERM 2012, "
                           "doi:10.1109/STHERM.2012.6188818, abstract: \"With underfill, the unit thermal resistance values were 8.0, 15.5, "
                           "and 19.0 C-mm2/W for 50, 71, and 100 um pitch microbumps ... The average microbump height was 16.1 microns.\""}
PUBLISHED = [
    {"part": "imec, HBM on a GPU, 2025", "rows": [["imec 2025, HBM on a GPU", "141.7 °C"], ["imec 2025, HBM beside it", "69.1 °C"], ["imec 2025, on top, improved", "70.8 °C"]],
     "source": "imec press release, 8 December 2025, on Y. Chen et al., Breaking Thermal Bottleneck in 3D HBM-on-GPU Integration via "
               "System-Technology Co-Optimization, IEDM 2025, doi:10.1109/IEDM50572.2025.11353711: \"the 3D model yields a peak GPU "
               "temperature of 141.7 C ... while the 2.5D integration benchmark peaks at a workable 69.1 C\", and \"reduced from 141.7 C to 70.8 C\" with a changed stack, double-sided cooling and a slower clock. Simulated, 4 stacks, GPU power map."},
    {"part": "TSMC, water on silicon, 2025", "rows": [["TSMC 2025, water on silicon, measured", "1.9 W/mm²"], ["TSMC 2025, micropillars, simulated", "2.5 W/mm²"]],
     "source": "Y.-J. Lien et al. (TSMC), Direct-to-Silicon Liquid Cooling Integrated on CoWoS Platform, ECTC 2025, "
               "doi:10.1109/ECTC51687.2025.00131, abstract: \"can dissipate uniform power up to 3.4 kW (2.5 W/mm2 on 1.6X-reticle SoCs) at a "
               "flow rate of 10 LPM using 40 C water\". That figure is simulated, for micropillars (Figs. 5 and 6). Measured on bare silicon: 2.5 kW, 1.9 W/mm2 at 11.5 LPM."},
    {"part": "imec, hybrid bond, 2020", "rows": [["imec 2020, hybrid bond, 22% copper", "0.80 mm²K/W"], ["imec 2020, microbump at 40 µm", "4.2 mm²K/W"]],
     "source": "H. Oprins et al. (imec), 3D Wafer-to-Wafer Bonding Thermal Resistance Comparison, ITherm 2020, "
               "doi:10.1109/ITherm45881.2020.9190392, abstract: \"a reduction of the bonding layer thermal resistance of 5x and 20x for the "
               "hybrid bonding and dielectric bonding respectively, compared to ... micro-bumps and underfill\". Measured."},
    {"part": "NVIDIA H100, 2022", "rows": [["NVIDIA H100, power over die", "0.86 W/mm²"]],
     "source": "NVIDIA Hopper Architecture In-Depth, NVIDIA technical blog, 22 March 2022, Table 3. Board power over die area, our division."},
]


def data():
    from vlsr import package_technology as pt
    from vlsr.backends import hotspot as hs
    from silicon.links import grid_sheet_resistance, load_power_grid
    from silicon.tech import load_tech
    import yaml
    lib = hs.materials_from_dict(hs.materials_library())
    mats = {k: lib[k].k_w_per_mk for k in ("silicon", "copper", "beol", "hybrid_bond", "tim_grease", "mold_compound", "underfill", "hbm_stack", "sio2")}
    cool = yaml.safe_load(resource_path("physical", "hotspot", "cooling.yaml").read_text())
    coolers = {}
    for key, (name, label) in COOLERS.items():
        c = cool[name]
        coolers[key] = {"name": name, "label": label, "spreader_mm": c["spreader"]["side_mm"], "spreader_um": 1000 * c["spreader"]["thickness_mm"],
                        "sink_mm": c["sink"]["side_mm"], "sink_um": 1000 * c["sink"]["thickness_mm"], "r": c["r_convec_k_per_w"], "ambient": c["ambient_c"]}
    coolers["liquid"]["spreader_mm"] = 70.0        # the entry's 30 mm lid does not cover this package; its plate is 73.7 mm
    physics = json.loads(resource_path("data", "packaging", "link_physics.json").read_text())["technologies"]
    reference = {b: physics[k]["thermal"]["value"]["tj_max_c"] for b, k in (("side", "si_interposer"), ("micro", "microbump_f2f"), ("hybrid", "hybrid_bond"))}
    layer = {k: {x["layer"]: (x.get("thickness_um") or {}).get("value") for x in pt.technology(k)["thermal_stack"]} for k in ("si_interposer", "microbump_f2f", "hybrid_bond")}
    tech, grid = load_tech("45nm"), load_power_grid()
    rx, ry = grid_sheet_resistance(tech, grid)
    pads = {}
    for b, k in (("side", "si_interposer_hbm"), ("micro", "microbump_f2f"), ("hybrid", "hybrid_bond")):
        row = physics[k]["power_delivery"]["value"]["row"]
        pads[b] = {"kind": row["kind"], "pitch_um": row["pitch_um"], "shape": row["pad_shape"], "pad_um": row["pad_um"], "ohm": row["r_bond_ohm"],
                   "checked": {"sites": row["sites_per_pad_cell"], "grid_drop_v": row["grid_drop_v"], "w_per_mm2": physics[k]["power_delivery"]["value"]["power_density_w_per_mm2"]}}
    pitch, width = grid.landing()
    hand = json.loads((Path(__file__).parents[2] / "chipspec/data/ch4_hand_022.json").read_text())
    return {"materials": mats, "coolers": coolers, "reference": reference,
            "bond_um": {"bump": layer["si_interposer"]["ubump_underfill"], "micro": layer["microbump_f2f"]["ubump_underfill"], "hybrid": layer["hybrid_bond"]["bond"]},
            "hbm_standby_w": hand["hbm"]["leak_w_per_stack"], "stacked_sram_w": 6.937158419358946,     # 64 MiB at 25 C: the engine's static:memory:stacked
            "grid": {"rx": rx, "ry": ry, "landing": pitch, "landingWidth": width}, "pads": pads, "vdd": tech.vdd_nom, "budget": 0.025,
            "ibm": IBM_MICROBUMP, "published": PUBLISHED}

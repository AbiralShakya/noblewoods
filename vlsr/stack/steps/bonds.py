"""Bumps and bonds: pad capacitance by pitch (FasterCap), the package technologies' dimensions, and ESD per volt."""


def data():
    from vlsr import package_technology as pt
    techs = {}
    for key in pt.keys():
        lane, dens, tech = pt.lane(key), pt.densities(key), pt.technology(key)
        techs[key] = {"name": tech["name"], "what": tech["what_it_is"], "geometry": pt.geometry(key), "pad_ff": lane["pad"]["c_total_ff"],
                      "wire_ff": lane["c_wire_ff"], "sites_per_mm2": dens["sites_per_mm2"],
                      "layers": [{"layer": x["layer"], "um": (x.get("thickness_um") or {}).get("value"), "badge": (x.get("thickness_um") or {}).get("badge")}
                                 for x in tech["thermal_stack"]]}
    return {"technologies": techs, "esd_ff_per_v": 4.15 / 5,          # docs/ESD.md: 4.15 fF per pad at 5 V CDM, 45 nm
            "bond_pad_ff": {str(p): pt.bond_capacitance(p, 1.0, 4.9)["c_total_ff"] for p in range(1, 11)},
            "bump_pad_ff": {str(p): pt.bump_capacitance(p, 0.36 * p, 3.29)["c_total_ff"] for p in (20, 25, 30, 36, 40, 45, 50)}}

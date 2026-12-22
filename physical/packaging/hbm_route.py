"""The 4 mm HBM route on a lateral package technology at 8 Gb/s: ngspice eye and energy at 45 nm and 7 nm, and the
engine's own closure (silicon.links through hardware.package.technology on examples/design/packaging/interposer_25d).

Lane as in link_spice.py (flop, tapered chain, contact, RC ladder, contact, unit receiver), with the technology's 30 V
CDM ESD cells, the route length and bit period given here. Eye: link_spice.eye (vertical eye at the far pad, best
sampling phase). Writes data/packaging/hbm_route.json.

usage: hbm_route.py [--keys si_interposer si_interposer_hbm] [--length-mm 4] [--gbps 8] [--nodes 45nm 7nm] [--jobs 2]
"""
import argparse
import copy
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import link_spice as ls  # noqa: E402
from vlsr import package_technology as pt  # noqa: E402

OUT = REPO / "data/packaging/hbm_route.json"


def case(key, node, length_mm, gbps):
    g = pt.geometry(key)
    ln = pt.lane(key)
    esd_v = g["esd_cdm_v"]
    c_esd = ls.ESD_45_FF_PER_V * esd_v * (ls.ESD_7_SWING if node == "7nm" else 1.0)
    c_wire = ln["wire"]["c_total_ff_per_mm"] * length_mm
    r_wire = ln["r_ohm_per_mm"] * length_mm
    c_load = 2 * ln["pad"]["c_total_ff"] + c_wire + 2 * c_esd
    chain = ls.chain_sizes(c_load, node)
    n = ls.NODES[node]
    hand = pt.energy_fj(c_load + sum(chain) * n["c_in_unit_ff"] * (1 + n["gamma"]), n["vdd"])
    return dict(key=key, node=node, name=f"{key}_{length_mm:g}mm_{gbps:g}G", esd_cdm_v=esd_v, c_esd_ff=c_esd,
                c_pad_ff=ln["pad"]["c_total_ff"], c_wire_ff=c_wire, r_wire_ohm=r_wire,
                segments=max(8, min(40, math.ceil(length_mm / 0.1))), c_load_ff=c_load, chain=chain,
                per_ps=1000.0 / gbps, length_mm=length_mm, gbps=gbps, hand_fj=hand,
                elmore_ps=r_wire * (c_wire / 2 + ln["pad"]["c_total_ff"] + c_esd) * 1e-3)


def engine(key, length_mm, gbps):
    """The engine's closure of the design's HBM route with this technology (silicon.links), via inspect_config."""
    from vlsr.design import _read_mapping, inspect_config

    p = REPO / "examples/design/packaging/interposer_25d.yaml"
    d = copy.deepcopy(dict(_read_mapping(p)))
    d["hardware"].setdefault("package", {})["technology"] = key
    a = d["hardware"]["attachments"]["hbm_rdl"]
    a["reference_route_mm"] = length_mm
    a["derive"]["clock_ghz"] = gbps
    try:
        r = inspect_config(d, config_dir=p.parent)
    except ValueError as e:
        return {"closes": False, "error": str(e)[:400]}
    link = r["links"]["hbm_attachment"]
    return {"closes": True, "energy_pj_per_bit": link.get("energy_pj_per_bit"), "latency_ns": link.get("latency_ns"),
            "lane_rate_gbps": link.get("lane_rate_gbps"), "lane_pitch_um": link.get("lane_pitch_um")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="*", default=["si_interposer"])
    ap.add_argument("--length-mm", type=float, default=4.0)
    ap.add_argument("--gbps", type=float, default=8.0)
    ap.add_argument("--nodes", nargs="*", default=list(ls.NODES))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--hand-only", action="store_true")
    a = ap.parse_args(argv)
    jobs = [case(k, n, a.length_mm, a.gbps) for k in a.keys for n in a.nodes]
    if a.hand_only:
        print(json.dumps([{x: c[x] for x in ("node", "name", "c_load_ff", "r_wire_ohm", "elmore_ps", "chain",
                                             "hand_fj", "per_ps")} for c in jobs], indent=1))
        return
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        refs = {n: ex.submit(ls.simulate, n, {"name": "ref", "ref": True, "per_ps": 1000.0 / a.gbps}) for n in a.nodes}
        futs = [(c, ex.submit(ls.simulate, c["node"], c)) for c in jobs]
        ref = {n: f.result()["e_launch_fj_per_bit"] for n, f in refs.items()}
        rows = []
        for c, f in futs:
            try:
                r = f.result()
            except Exception as e:
                rows.append({**{k: c[k] for k in ("key", "node", "name")}, "error": str(e)[:800]})
                continue
            added = r["e_launch_fj_per_bit"] - ref[c["node"]]
            rows.append({**{k: c[k] for k in ("key", "node", "name", "length_mm", "gbps", "esd_cdm_v", "c_load_ff",
                                              "r_wire_ohm", "elmore_ps", "chain", "hand_fj")},
                         "e_added_fj_per_bit": added, "gap_vs_hand": added / c["hand_fj"] - 1,
                         **{k: r[k] for k in ("clk_to_far_ps", "eye_height_v", "eye_height_frac", "eye_phase_ps")}})
    eng = {k: engine(k, a.length_mm, a.gbps) for k in a.keys}
    old = json.loads(OUT.read_text()) if OUT.exists() else {"spice": [], "engine": {}}
    names = {(r["node"], r["name"]) for r in rows}
    old["spice"] = [r for r in old.get("spice", []) if (r["node"], r["name"]) not in names] + rows
    old["engine"] = {**old.get("engine", {}), **{f"{k}_{a.length_mm:g}mm_{a.gbps:g}G": v for k, v in eng.items()}}
    old.update(schema="vlsr.packaging.hbm_route/1", generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               reference_fj={**old.get("reference_fj", {}), **{f"{n}_{a.gbps:g}G": v for n, v in ref.items()}},
               wall_s=time.time() - t0)
    OUT.write_text(json.dumps(old, indent=1, default=float) + "\n")
    for r in rows:
        print(json.dumps({k: r.get(k) for k in ("node", "name", "e_added_fj_per_bit", "eye_height_frac", "clk_to_far_ps",
                                                 "error")}, default=str))
    print(json.dumps(eng, default=str))


if __name__ == "__main__":
    main()

"""Die-to-die lane energy per packaging technology, in ngspice, at 45 nm (FreePDK45 VTL + NanGate45) and 7 nm (ASAP7).

One lane: a launch flop clocked at 1 GHz with PRBS7 data, a tapered inverter chain where the load needs one, the
near contact (bump or bond capacitance from the FasterCap tables, plus the near ESD cell when asked), the technology's
wire as a distributed RC ladder (lateral technologies), the far contact (and far ESD cell), and a unit receiver
inverter on the other die. The lane adds ``E = (launch-die supply charge with the lane - the same flop driving one
receiver inverter directly) x V / bits``. Geometry and capacitance come from vlsr.package_technology (the
FasterCap tables); nothing here is fitted.

ESD cells are linear capacitors of the charge-equivalent value of docs/ESD.md (4.15 fF per pad at 5 V CDM in the 45 nm
card, proportional to the CDM target; x 1.07 at 7 nm for the smaller 0.7 V reverse-bias swing, asap7_port/hand/hand4.py).

7 nm needs the ASAP7 port ($VLSR_ASAP7_PORT: converted BSIM-CMG cards and the extracted
asap7sc7p5t_28 cells) and the BSIM-CMG 110 OSDI ($VLSR_BSIMCMG_OSDI, built with
OpenVAF-reloaded for this Mac; its README records the reproduction of the archived 9 um bond deck).

usage: link_spice.py [--jobs 4] [--only KEY ...] [--pdn]   writes data/packaging/link_physics.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from vlsr import package_technology as pt  # noqa: E402

NGSPICE = os.environ.get("VLSR_NGSPICE", "/opt/homebrew/bin/ngspice")
ASAP7 = Path(os.environ.get("VLSR_ASAP7_PORT", REPO / "asap7_port"))
OSDI = Path(os.environ.get("VLSR_BSIMCMG_OSDI", REPO / "tools/osdi/bsimcmg110.osdi"))
CARDS45 = REPO / "silicon/cards/freepdk45"
WORK = Path("/tmp/packaging-tech/spice")
OUT = REPO / "data/packaging/link_physics.json"

F_GHZ = 1.0
PER = 1000.0 / F_GHZ                     # ps
NB = 127                                 # PRBS7 bits measured
ESD_45_FF_PER_V = 4.15 / 5               # docs/ESD.md hand case: 4.15 fF per pad at 5 V CDM, 45 nm card
ESD_7_SWING = 1.07
FINGER_45 = 16                           # largest single 45 nm chain device, in unit inverters                       # asap7_port/hand/hand4.py: smaller reverse-bias swing at 0.7 V

NODES = {
    "45nm": dict(vdd=1.1, temp=27.0, c_in_unit_ff=1.759, gamma=0.886,
                 source="FreePDK45 VTL nominal cards (silicon/cards/freepdk45) and NanGate45 DFF_X1 / INV_X1 "
                        "(nangate45_cells.sp), TT 1.1 V 27 C; unit inverter C0 1.759 fF and gamma 0.886 from "
                        "asap7_port/table_45nm_vs_7nm.csv (ngspice)"),
    "7nm": dict(vdd=0.7, temp=27.0, c_in_unit_ff=0.326, gamma=1.129,
                source="ASAP7 r1p7 TT cards (BSIM-CMG 110 via OSDI), asap7sc7p5t_28 extracted DFFHQNx1 / INVx1, "
                       "schematic sized inverters for the chain (nfin = 3k), TT 0.7 V 27 C; INVx1 input 0.326 fF "
                       "(asap7_port/scripts/s2_bus.py), gamma 1.129 (asap7_port table)"),
}


def prbs(n, seed=0x5A):
    s, out = seed & 0x7F or 1, []
    for _ in range(n):
        b = ((s >> 6) ^ (s >> 5)) & 1
        s = ((s << 1) | b) & 0x7F
        out.append(b)
    return out


def pwl(bits, v, per=PER):
    pts, lvl = ["0 0"], 0
    for i, b in enumerate(bits):
        t = 0.3 * per + i * per                # D settles 30 % of a bit after each launching edge
        if b != lvl:
            pts += [f"{t:.1f}p {lvl * v}", f"{t + 15:.1f}p {b * v}"]
            lvl = b
    return "PWL(" + " ".join(pts) + ")"


def chain_sizes(c_load_ff, node):
    """Tapered chain from the x1 flop: none while the load is within 40 unit inputs (the archived 7 nm bond decks drive
    11.3 fF, 35 unit inputs, straight from the flop), else stages 4, 16, ... 4^n with n = floor(log4(F / 4)), so the
    last stage drives the load at a fanout between 4 and 16."""
    f = c_load_ff / NODES[node]["c_in_unit_ff"]
    if f <= 40:
        return []
    n = max(1, math.floor(math.log(f / 4, 4)))
    return [4 ** i for i in range(1, n + 1)]


def _header(node):
    n = NODES[node]
    if node == "45nm":
        return [f"* lane 45nm", f".include {CARDS45}/NMOS_VTL_nom.inc", f".include {CARDS45}/PMOS_VTL_nom.inc",
                f".include {CARDS45}/nangate45_cells.sp", f".temp {n['temp']}",
                ".subckt invk a y vdd vss k=1\nMp y a vdd vdd PMOS_VTL W={0.63u*k} L=0.05u\n"
                "Mn y a vss vss NMOS_VTL W={0.415u*k} L=0.05u\n.ends"]
    return [f"* lane 7nm", f".include {ASAP7}/models/asap7_TT_110.mod", f".include {ASAP7}/models/cells_R_x_used.sp",
            f".temp {n['temp']}"]


def _inv(node, name, a, y, vdd, k):
    if node == "45nm":
        # Fingers of at most 16 units (W_p <= 10 um): a single VTL device wider than about 60 um draws several times
        # its C V^2 in the BSIM4 card (k = 256 into 2.56 pF: 67 pC over four cycles against 14 pC for four parallel
        # k = 64 devices), a model artefact a real multi-finger driver does not have.
        n = math.ceil(k / FINGER_45)
        return "\n".join(f"{name}f{i} {a} {y} {vdd} 0 invk k={k / n:g}" for i in range(n))
    # OSDI (BSIM-CMG) instances take the N prefix
    return (f"N{name}n {y} {a} 0 0 nmos_rvt l=20n nfin={3 * k}\n"
            f"N{name}p {y} {a} {vdd} {vdd} pmos_rvt l=20n nfin={3 * k}")


def _flop(node, d, ck, q, vdd):
    if node == "45nm":
        return f"Xl {d} {ck} {q} qn_unused {vdd} 0 DFF_X1"
    return f"Xl 0 {vdd} {ck} {d} {q} DFFHQNx1_ASAP7_75t_R"


def _rx(node, a, vdd):
    if node == "45nm":
        return f"Xr {a} o {vdd} 0 INV_X1"
    return f"Xr 0 {vdd} {a} o INVx1_ASAP7_75t_R"


def deck(node, case):
    v = NODES[node]["vdd"]
    per = case.get("per_ps", PER)
    bits = prbs(NB + 2)
    L = _header(node) + [f"Vdl vdl 0 {v}", f"Vdr vdr 0 {v}",
                         f"Vck ck 0 PULSE(0 {v} {per:.1f}p 15p 15p {per / 2 - 15:.1f}p {per:.1f}p)",
                         f"Vd d 0 {pwl(bits, v, per)}", _flop(node, "d", "ck", "n0", "vdl")]
    if case.get("ref"):
        L.append(_rx(node, "n0", "vdr"))
        far = "n0"
    else:
        prev = "n0"
        for i, k in enumerate(case["chain"]):
            L.append(_inv(node, f"Xc{i}", prev, f"n{i + 1}", "vdl", k))
            prev = f"n{i + 1}"
        c_end = case["c_pad_ff"] + case["c_esd_ff"]
        segs = case["segments"]
        if segs:
            cw, rw = case["c_wire_ff"] / segs, case["r_wire_ohm"] / segs
            L.append(f"Cpa {prev} 0 {c_end + cw / 2:.6g}f")
            for s in range(segs):
                a, b = (prev if s == 0 else f"w{s}"), ("pb" if s == segs - 1 else f"w{s + 1}")
                L.append(f"Rw{s} {a} {b} {rw:.6g}")
                L.append(f"Cw{s} {b} 0 {(cw if s < segs - 1 else cw / 2 + c_end):.6g}f")
        else:
            L += [f"Cpa {prev} 0 {c_end:.6g}f", f"Rb {prev} pb 0.02", f"Cpb pb 0 {c_end:.6g}f"]
        L.append(_rx(node, "pb", "vdr"))
        far = "pb"
    t1 = (NB + 1) * per
    L += [f".save v(ck) v({far}) vdl#branch", f".tran {0.5 if per < 500 else 1}p {t1 + per:.0f}p", ".end"]
    return "\n".join(L), far


def _read_raw(path):
    lines = Path(path).read_text().splitlines()
    nv = int(next(l for l in lines if l.startswith("No. Variables")).split(":")[1])
    i = next(k for k, l in enumerate(lines) if l.startswith("Variables:"))
    names = [lines[i + 1 + j].split()[1].lower() for j in range(nv)]
    j0 = next(k for k, l in enumerate(lines) if l.startswith("Values:")) + 1
    vals = [float(l.split()[-1]) for l in lines[j0:] if l.split()]
    a = np.array(vals).reshape(-1, nv)
    return {n: a[:, k] for k, n in enumerate(names)}


def simulate(node, case):
    txt, far = deck(node, case)
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f"{node}_{case['name']}_", dir=WORK))
    init = "set ngbehavior=hsa\nset num_threads=1\nset filetype=ascii\n"
    if node == "7nm":
        init = f"osdi {OSDI}\n" + init
    (d / ".spiceinit").write_text(init)
    (d / "deck.cir").write_text(txt)
    p = subprocess.run([NGSPICE, "-b", "-r", "out.raw", "deck.cir"], capture_output=True, text=True, cwd=d,
                       timeout=7200)
    if not (d / "out.raw").exists():
        raise RuntimeError(f"{node} {case['name']}: ngspice wrote no rawfile\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
    raw = _read_raw(d / "out.raw")
    (d / "out.raw").unlink()
    t = raw["time"]
    v = NODES[node]["vdd"]
    PER = case.get("per_ps", globals()["PER"])
    if t[-1] < (NB + 1.99) * PER * 1e-12:
        raise RuntimeError(f"{node} {case['name']}: transient ended early at {t[-1]:.3g} s")
    t0, t1 = 2 * PER * 1e-12, (NB + 1) * PER * 1e-12
    m = (t >= t0) & (t <= t1)
    i = raw["i(vdl)"]
    q = np.sum((i[m][1:] + i[m][:-1]) / 2 * np.diff(t[m]))
    e_fj = -q * v / NB * 1e15
    ck, x = raw["v(ck)"], raw[f"v({far})"]
    s = ck - v / 2
    edges = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    worst = []
    for k in edges[2:-1]:
        w = (t > t[k]) & (t < t[k] + PER * 1e-12)
        y, tw = x[w] - v / 2, t[w]
        c = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
        if len(c):
            worst.append(tw[c[0]] - t[k])
    out = {"e_launch_fj_per_bit": e_fj, "clk_to_far_ps": max(worst) * 1e12 if worst else None,
           "deck": str(d / "deck.cir")}
    if not case.get("ref"):
        out.update(eye(t, x, edges, v, PER))
    return out


def eye(t, x, edges, v, per_ps):
    """Vertical eye at the far pad: for each sampling phase after a launching clock edge, sample every bit, split the
    samples by the PRBS bit that edge launched (either polarity: the chain may invert), and take the smallest one-level
    minus the largest zero-level; report the best phase. Negative = closed. Edge k launches the D value set after edge
    k-1; detected rising edge j sits at (j + 1) bit periods and launches PRBS bit j (bit j settles 0.3 bit after j bits)."""
    bits = prbs(NB + 2)
    ks = list(range(2, min(len(edges) - 2, NB)))
    best = (-np.inf, None)
    for phase in np.linspace(0, 2 * per_ps, 81)[1:]:
        vs = np.interp(t[edges[ks]] + phase * 1e-12, t, x)
        want = np.array([bits[k] for k in ks])
        for pol in (want, 1 - want):
            ones, zeros = vs[pol == 1], vs[pol == 0]
            if len(ones) and len(zeros):
                h = ones.min() - zeros.max()
                if h > best[0]:
                    best = (h, phase)
    return {"eye_height_v": float(best[0]), "eye_height_frac": float(best[0] / v), "eye_phase_ps": best[1]}


def cases_for(key):
    ln = pt.lane(key)
    t = pt.technology(key)
    esd_v = t["link_geometry"]["esd_cdm_v"]["value"]
    out = []
    for node in NODES:
        for esd in sorted({0, esd_v}):
            c_esd = ESD_45_FF_PER_V * esd * (ESD_7_SWING if node == "7nm" else 1.0)
            c_load = ln["c_lane_ff"] + 2 * c_esd
            segs = 0 if key in pt.VERTICAL else max(4, min(40, math.ceil(ln["length_mm"] / 0.25)))
            out.append(dict(key=key, node=node, name=f"{key}_esd{esd}V", esd_cdm_v=esd, c_esd_ff=c_esd,
                            c_pad_ff=ln["pad"]["c_total_ff"], c_wire_ff=ln["c_wire_ff"], r_wire_ohm=ln["r_wire_ohm"],
                            segments=segs, c_load_ff=c_load, chain=chain_sizes(c_load, node),
                            hand_cv2_fj=pt.energy_fj(c_load, NODES[node]["vdd"])))
    return out


def hand(case):
    """The prediction written before the run: C V^2 / 4 of the lane plus the chain's own switched capacitance
    (input of each stage, ~(1 + gamma) x the sum of stage inputs), all at PRBS activity."""
    n = NODES[case["node"]]
    c_chain = sum(case["chain"]) * n["c_in_unit_ff"] * (1 + n["gamma"])
    return pt.energy_fj(case["c_load_ff"] + c_chain, n["vdd"])


def power_delivery(key):
    """Static P/G share of the technology's contact field (silicon.links.power_pad_budget at the reference tile's
    power density, the same call vlsr.derivations.pdn makes), at 45 nm."""
    from vlsr.derivations.pdn import reference_tile, IR_BUDGET_FRAC
    from silicon.links import load_power_grid, power_pad_budget
    from silicon.tech import load_tech

    g = pt.geometry(key)
    kind = "hybrid_bond" if pt.technology(key)["contact"] == "hybrid_bond" else "microbump"
    w = reference_tile()["design_w_per_mm2"]
    grid_row = pt.technology(key).get("power_delivery_grid")
    grid = load_power_grid(str(REPO / grid_row["value"])) if grid_row else load_power_grid()
    with pt.active(key):
        tech = load_tech("45nm")
        b = power_pad_budget(tech, kind, g["bond_pitch_um"], w, ir_budget_frac=IR_BUDGET_FRAC, grid=grid)
    if not b.get("feasible"):
        return {"value": None, "badge": "ours", "basis": f"infeasible on grid {grid.name}: {b.get('reason')}"}
    sites = pt.sites_per_mm2(g["bond_pitch_um"])
    row = {**b, "option": f"package technology {key}", "kind": kind, "pitch_um": g["bond_pitch_um"],
           "signal_site_fraction_max": 1 - b["pg_site_fraction"],
           "scope": ("static IR only (no first-droop L di/dt, no electromigration limit, no clock or repair lanes): "
                     "the P/G share is a lower bound and the signal share an upper bound")}
    return {"value": {"pg_site_fraction": b["pg_site_fraction"], "signal_site_fraction_max": 1 - b["pg_site_fraction"],
                      "pg_sites_per_mm2": sites * b["pg_site_fraction"], "power_density_w_per_mm2": w,
                      "kind": kind, "pitch_um": g["bond_pitch_um"], "grid": grid.name, "row": row},
            "badge": "ours",
            "basis": (f"silicon.links.power_pad_budget({kind}, {g['bond_pitch_um']:g} um, {w:.3g} W/mm^2, IR budget "
                      f"{IR_BUDGET_FRAC:.0%} of VDD) on the 45 nm reference grid with this technology's contact; static "
                      "IR only (no L di/dt, no electromigration): the P/G share is a lower bound")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--pdn", action="store_true", help="also derive the power-delivery share per technology")
    ap.add_argument("--hand-only", action="store_true")
    ap.add_argument("--nodes", nargs="*", choices=list(NODES), help="rerun only these nodes; other rows are kept")
    ap.add_argument("--pdn-only", action="store_true", help="only the power-delivery share, merged into the file")
    a = ap.parse_args(argv)
    keys = a.only or list(pt.keys())
    if a.pdn_only:
        out = json.loads(OUT.read_text()) if OUT.exists() else {"schema": "vlsr.packaging.link_physics/1",
                                                                 "technologies": {}}
        for k in keys:
            out["technologies"].setdefault(k, {})["power_delivery"] = power_delivery(k)
        out["power_delivery_generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(json.dumps({k: out["technologies"][k]["power_delivery"]["value"] for k in keys}, indent=1))
        return
    nodes = a.nodes or list(NODES)
    jobs = [c for k in keys for c in cases_for(k) if c["node"] in nodes]
    for c in jobs:
        c["hand_fj"] = hand(c)
    if a.hand_only:
        print(json.dumps([{k: c[k] for k in ("node", "name", "c_load_ff", "chain", "hand_cv2_fj", "hand_fj")}
                          for c in jobs], indent=1))
        return
    refs = [dict(name="ref", ref=True)]
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        ref_out = {n: ex.submit(simulate, n, refs[0]) for n in nodes}
        futs = [(c, ex.submit(simulate, c["node"], c)) for c in jobs]
        ref = {n: f.result() for n, f in ref_out.items()}
        res = []
        for c, f in futs:
            try:
                res.append((c, f.result()))
            except Exception as e:  # recorded as a failed case, reported, never dropped silently
                res.append((c, {"error": f"{type(e).__name__}: {e}"[:1500]}))
    old = json.loads(OUT.read_text()) if OUT.exists() else {"technologies": {}}
    techs = old.get("technologies", {})
    for k in keys:
        rows = []
        for c, r in res:
            if c["key"] != k:
                continue
            if "error" in r:
                rows.append({"node": c["node"], "name": c["name"], "error": r["error"], "hand_fj": c["hand_fj"]})
                continue
            added = r["e_launch_fj_per_bit"] - ref[c["node"]]["e_launch_fj_per_bit"]
            rows.append({**{x: c[x] for x in ("node", "name", "esd_cdm_v", "c_pad_ff", "c_esd_ff", "c_wire_ff",
                                              "r_wire_ohm", "segments", "c_load_ff", "chain", "hand_cv2_fj", "hand_fj")},
                         "e_added_fj_per_bit": added, "e_added_pj_per_bit": added / 1000,
                         "e_launch_fj_per_bit": r["e_launch_fj_per_bit"], "clk_to_far_ps": r["clk_to_far_ps"],
                         "gap_vs_hand": added / c["hand_fj"] - 1})
        kept = [r for r in ((techs.get(k, {}).get("spice") or {}).get("value") or []) if r["node"] not in nodes]
        techs.setdefault(k, {})["spice"] = {"value": sorted(kept + rows, key=lambda r: (r["node"], r["name"])),
                                            "badge": "ours",
                                            "basis": "ngspice lane energy, physical/packaging/link_spice.py"}
        if a.pdn:
            techs[k]["power_delivery"] = power_delivery(k)
    out = {
        "schema": "vlsr.packaging.link_physics/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": "physical/packaging/link_spice.py " + " ".join(argv or sys.argv[1:]),
        "ngspice": subprocess.run([NGSPICE, "-v"], capture_output=True, text=True).stdout.splitlines()[1:2],
        "osdi_sha256": subprocess.run(["shasum", "-a", "256", str(OSDI)], capture_output=True, text=True).stdout.split()[:1],
        "platform": platform.platform(),
        "nodes": NODES, "rate_gbps": F_GHZ, "bits": NB,
        "reference": {**old.get("reference", {}), **{n: ref[n]["e_launch_fj_per_bit"] for n in nodes}},
        "wall_s": time.time() - t0,
        "technologies": techs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

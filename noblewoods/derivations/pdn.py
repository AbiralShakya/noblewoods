"""Derive the static IR drop of the on-die power grid and the power/ground pads each packaging option needs.

The grid is the NanGate45 block grid that routed the repository's characterized blocks (data/pdn), its
resistance comes from the tech preset's metal stack, and the load is the compute tile's peak power density
from the evaluator's characterized MAC, SRAM and leakage figures. The derivation reports the static drop map,
the P/G pad spacing that holds a stated static budget for each packaging option, the signal pad sites that
leaves, the resulting payload bandwidth density, and the resistive loss by the die that dissipates it.
An explicit stripe-and-via mesh of the same grid, solved by ngspice at held-out cell sizes, checks the
homogenised lattice solver. Derivation: docs/POWER_DELIVERY.md.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from noblewoods._resources import resource_path

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = resource_path("data", "derivations", "pdn.json")

TECH = "45nm"
REFERENCE_CONFIG = "examples/design/hbm_decode.yaml"   # the banked 45 nm compute tile's characterized figures
IR_BUDGET_FRAC = 0.025      # design: static supply collapse (VDD drop + VSS rise) <= 2.5 % of Vdd
BUDGET_SENSITIVITY = (0.01, 0.05)
TEMP_POINTS_C = (25.0, 50.0, 100.0)   # TT corner; the tile presets' declared junction (SRAM_JUNCTION_C); hot sensitivity
POWER_SCALE_SENSITIVITY = (2.0, 4.0)
GRID_PITCH_SENSITIVITY = 2.0          # the ORFS platform default grid (metal4 / metal7 at twice the pitch)


# --------------------------------------------------------------------------------------
# 1. The load: peak power density of one compute array from the evaluator's own figures
# --------------------------------------------------------------------------------------

def reference_tile(config: str = REFERENCE_CONFIG) -> Dict[str, Any]:
    """Peak density of each active precision mesh and average density of its matrix bank and local SRAM."""
    from noblewoods.design import _hardware_config, _load_design_hardware, _read_design
    from noblewoods.evaluate import _unit_clock_power

    hw = _load_design_hardware(_hardware_config(*_read_design(REPO / config)))
    mxu = hw.unit("mxu")
    local = next(level for level in hw.memory if level.name == "local")
    n = mxu.count
    rows, cols = mxu.shape
    f = mxu.freq_ghz * 1e9
    area = mxu.area_mm2 / n
    leak = mxu.leakage_w / n
    clock_w = (_unit_clock_power(hw).get(f"compute:{mxu.name}", 0.0)
               + hw.meta.get("compute_powered_idle_w", {}).get(mxu.name, 0.0)) / n
    sram_w = local.bandwidth_bytes_per_s / n * 8 * local.energy_pj_per_bit * 1e-12
    meshes = hw.meta.get("fabric", {}).get("logic", {}).get("matrix", {}).get("meshes", {})
    mesh_area = sum(mesh["area_mm2"] for mesh in meshes.values())
    mesh_idle = sum(mesh["idle_pj_per_cycle"] for mesh in meshes.values())
    mesh_leak = sum(mesh["leakage_w"] for mesh in meshes.values())
    out = {"config": config, "arrays": n, "shape": [rows, cols], "clock_ghz": mxu.freq_ghz, "array_area_mm2": area,
           "array_leakage_w": leak, "array_clock_w": clock_w, "local_sram_w_per_array": sram_w,
           "local_sram_area_mm2_per_array": local.area_mm2 / n, "formats": {}}
    for fmt, e_mac in mxu.energy_pj_per_mac.items():
        macs = rows * cols * mxu.macs_per_pe_per_cycle[fmt]
        p_mac = e_mac * 1e-12 * macs * f
        active_area, active_clock, active_leak = area, clock_w, leak
        if meshes:
            # Physically distinct precision meshes share the bank's installed totals.
            # Partition area and standby by the characterized contributions of each mesh.
            mesh = meshes[fmt]
            active_area = area * mesh["area_mm2"] / mesh_area
            active_clock = clock_w * mesh["idle_pj_per_cycle"] / mesh_idle if mesh_idle else 0.0
            active_leak = leak * mesh["leakage_w"] / mesh_leak if mesh_leak else 0.0
        tile_area = area + local.area_mm2 / n
        out["formats"][fmt] = {
            "energy_pj_per_mac": e_mac, "macs_per_cycle": macs, "mac_w": p_mac,
            "active_mesh_area_mm2": active_area, "active_mesh_clock_w": active_clock,
            "active_mesh_leakage_w": active_leak,
            "array_w_per_mm2": (p_mac + active_clock + active_leak) / active_area,
            "tile_w_per_mm2": (p_mac + clock_w + leak + sram_w + local.leakage_w / n) / tile_area,
        }
    worst = max(out["formats"], key=lambda k: out["formats"][k]["array_w_per_mm2"])
    out["design_format"] = worst
    out["design_w_per_mm2"] = out["formats"][worst]["array_w_per_mm2"]
    out["scope"] = ("Peak over the active precision mesh footprint: every PE active each cycle at characterized "
                    "operand activity, with that mesh's clocked idle and leakage. The tile average includes local "
                    "SRAM streaming and the installed standby of all its meshes.")
    return out


# --------------------------------------------------------------------------------------
# 2. Packaging options and the pad budget for each
# --------------------------------------------------------------------------------------

def packaging_options(tech, grid) -> List[Dict[str, Any]]:
    """The tech's microbump and interposer bump field, and every area-geometry bond attachment of the fabric
    catalog at its own pitch, plus the grid study's declared pad fields."""
    from noblewoods.fabric import catalog

    mb = tech.microbump
    rows = [
        {"option": "microbump", "kind": "microbump", "pitch_um": float(mb.r_ref_pitch_um),
         "source": "tech vertical.microbump reference pitch"},
        {"option": "interposer", "kind": "microbump", "pitch_um": float(tech.interposer.bump_pitch_um),
         "shoreline_depth_um": float(tech.interposer.shoreline_depth_um),
         "source": "tech interposer bump_pitch_um: the die's microbumps onto the interposer"},
    ]
    kinds = {"hybrid_bond_3d": "hybrid_bond", "microbump_3d": "microbump"}
    for name, a in catalog()["attachments"].items():
        if a.get("geometry") == "area" and "pitch_um" in a and a.get("kind") in kinds:
            rows.append({"option": f"attachment {name}", "kind": kinds[a["kind"]], "pitch_um": float(a["pitch_um"]),
                         "attachment": name, "source": f"fabric catalog attachment {name}"})
    rows.extend(grid.raw.get("study_pad_fields", ()))
    return rows


def _attribution(kind: str, b: Dict[str, Any]) -> Dict[str, Any]:
    """Where the resistive loss dissipates: the grid on the die that carries it; a hybrid bond between the two
    bonded dies (half each, the bond convention of noblewoods.derivations.link_power_split); a microbump between
    the die and the substrate below it (half on the die)."""
    lw = b["loss_w_per_mm2"]
    return {"this_die_w_per_mm2": lw["die_grid"] + 0.5 * lw["bond"],
            "other_side_w_per_mm2": 0.5 * lw["bond"],
            "other_side": "the bonded die" if kind == "hybrid_bond" else "the package or interposer",
            "rule": "grid I^2R on the die that carries it; bond I^2R split half to each side"}


def _brief(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sensitivity lines: the option, the P/G pad spacing and share, and the static collapse."""
    keys = ("option", "pitch_um", "feasible", "pad_spacing_um", "pg_site_fraction", "static_collapse_v", "reason")
    return [{k: r[k] for k in keys if k in r} for r in rows]


def option_table(tech, grid, w_per_mm2: float, *, budget: float = IR_BUDGET_FRAC, temp_c: Optional[float] = None,
                 pitch_scale: float = 1.0) -> List[Dict[str, Any]]:
    from silicon.links import power_pad_budget

    rows = []
    for o in packaging_options(tech, grid):
        b = power_pad_budget(tech, o["kind"], o["pitch_um"], w_per_mm2, ir_budget_frac=budget, grid=grid,
                             temp_c=temp_c, pitch_scale=pitch_scale)
        row = {**o, **{k: v for k, v in b.items() if k not in ("kind", "pitch_um")}}
        if b["feasible"]:
            row["sites_per_mm2"] = 1e6 / o["pitch_um"] ** 2
            row["pg_sites_per_mm2"] = row["sites_per_mm2"] * b["pg_site_fraction"]
            row["signal_sites_per_mm2_max"] = row["sites_per_mm2"] - row["pg_sites_per_mm2"]
            row["loss_by_die"] = _attribution(o["kind"], b)
            if "shoreline_depth_um" in o:
                row["signal_bumps_lost_per_mm_shoreline"] = (o["shoreline_depth_um"] * 1e3 / o["pitch_um"] ** 2
                                                             * b["pg_site_fraction"])
        rows.append(row)
    return rows


def bandwidth_density(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Opt-in, labelled: payload bandwidth density of each area attachment with the catalog's declared payload
    share and with the static P/G deduction alone (an upper bound: clock, repair and dynamic-droop pads are not
    deducted). The catalog's attachments keep their declared share unless they opt in (data_fraction: pdn)."""
    from noblewoods.fabric import catalog

    att = catalog()["attachments"]
    out = {}
    for r in rows:
        name = r.get("attachment")
        if not name or not r["feasible"]:
            continue
        a = att[name]
        sites = 1e6 / a["pitch_um"] ** 2
        out[name] = {
            "pitch_um": a["pitch_um"], "gbps_per_lane": a["gbps_per_lane"],
            "declared_data_fraction": a["data_fraction"],
            "declared_gbps_per_mm2": sites * a["data_fraction"] * a["gbps_per_lane"],
            "pdn_data_fraction_max": r["signal_site_fraction_max"],
            "pdn_gbps_per_mm2_max": sites * r["signal_site_fraction_max"] * a["gbps_per_lane"],
            "label": ("upper bound: static P/G pads only (no first-droop L di/dt, electromigration, clock or repair "
                      "lanes); for the reference compute tile's peak power density"),
        }
    return out


# --------------------------------------------------------------------------------------
# 3. Drop maps
# --------------------------------------------------------------------------------------

def drop_map(tech, grid, row: Dict[str, Any], w_per_mm2: float, temp_c: float, n: int = 9) -> Dict[str, Any]:
    """The one-net drop on an n x n grid of points over the pad cell (pad at the cell corner = map corner), at
    ``temp_c``; supply collapse is twice the one-net drop plus twice the bond drop."""
    import numpy as np

    from silicon.links import bond_resistance_ohm, cell_ir_drop, grid_sheet_resistance

    rx, ry = grid_sheet_resistance(tech, grid, temp_c)
    j = w_per_mm2 / tech.vdd_nom * 1e-6
    cell = row["pad_spacing_um"]
    c = cell_ir_drop(rx, ry, cell, cell, row["pad_shape"], row["pad_um"], j, landing=grid.landing())
    m = c["drop_map_v"]
    nx, ny = m.shape
    pts = np.linspace(0.0, 1.0, n)
    grid_v = [[float(m[int(round(fx * (nx - 1))) % nx, int(round(fy * (ny - 1))) % ny]) for fx in pts] for fy in pts]
    r_bond = bond_resistance_ohm(tech, row["kind"], row["pitch_um"], temp_c)
    return {"temp_c": temp_c, "cell_um": cell, "points_um": [float(p * cell) for p in pts],
            "one_net_drop_mv": [[round(v * 1e3, 4) for v in r] for r in grid_v],
            "max_one_net_mv": c["max_v"] * 1e3, "bond_drop_mv": c["i_cell_a"] * r_bond * 1e3,
            "supply_collapse_mv": 2e3 * (c["max_v"] + c["i_cell_a"] * r_bond),
            "cell_centre_one_net_mv": float(m[nx // 2, ny // 2]) * 1e3}


# --------------------------------------------------------------------------------------
# 4. ngspice: the explicit stripe-and-via mesh, and the lattice solver itself
# --------------------------------------------------------------------------------------

def _via_stack_ohm(stack: Sequence[Dict[str, Any]], w_a: float, w_b: float) -> float:
    """Series stack; each cut layer holds the largest array of cuts fitting the w_a x w_b overlap (parallel)."""
    total = 0.0
    for v in stack:
        n = max(1, math.floor((w_a + v["spacing_um"]) / (v["width_um"] + v["spacing_um"]))) * \
            max(1, math.floor((w_b + v["spacing_um"]) / (v["width_um"] + v["spacing_um"])))
        total += v["r_ohm"] / n
    return total


def stripe_mesh(tech, grid, cell_x_um: float, cell_y_um: float, pad_shape: str, pad_um: float, j_a_per_um2: float,
                *, seg_um: float = 2.8, pad_xy: Tuple[float, float] = (0.0, 0.0)) -> Tuple[str, List[str]]:
    """A periodic (torus) netlist of one net's explicit grid: followpin rails, the two stripe layers, their via
    stacks at every crossing, the pad shorting the top stripes under it to an ideal 0 V source, and a uniform DC
    sink J x (rail spacing) per unit rail length. Returns (netlist, rail node names)."""
    raw = grid.raw
    st = {s["layer"]: s for s in raw["stripes"]}
    rail, ys_layer, xs_layer = (next(s for s in raw["stripes"] if s.get("followpins")),
                                next(s for s in raw["stripes"] if s["direction"] == "y"),
                                [s for s in raw["stripes"] if s["direction"] == "x" and not s.get("followpins")][0])
    off = raw["offsets_um"]
    rsq = {k: tech.layer(k).r_ohm_per_um * tech.layer(k).width_um for k in st}
    px, py = cell_x_um, cell_y_um
    for p, what in ((px / ys_layer["pitch_um"], "x / vertical stripe pitch"), (py / xs_layer["pitch_um"], "y / top stripe pitch"),
                    (py / rail["pitch_um"], "y / rail pitch"), (px / seg_um, "x / rail segment")):
        if abs(p - round(p)) > 1e-9:
            raise ValueError(f"cell {px} x {py} um is not periodic in the grid: {what} = {p:g}")
    xv = [(off[ys_layer["layer"]] + k * ys_layer["pitch_um"]) % px for k in range(round(px / ys_layer["pitch_um"]))]
    yr = [(off[rail["layer"]] + k * rail["pitch_um"]) % py for k in range(round(py / rail["pitch_um"]))]
    yt = [(off[xs_layer["layer"]] + k * xs_layer["pitch_um"]) % py for k in range(round(py / xs_layer["pitch_um"]))]
    r_v14 = _via_stack_ohm(raw["via_stacks"][f"{rail['layer']}-{ys_layer['layer']}"], rail["width_um"], ys_layer["width_um"])
    r_v47 = _via_stack_ohm(raw["via_stacks"][f"{ys_layer['layer']}-{xs_layer['layer']}"], ys_layer["width_um"],
                           xs_layer["width_um"])

    def wrap(d, period):
        return (d + period / 2.0) % period - period / 2.0

    def in_pad(x, y):
        dx, dy = wrap(x - pad_xy[0], px), wrap(y - pad_xy[1], py)
        if pad_shape == "disk":
            return dx * dx + dy * dy <= (pad_um / 2.0) ** 2 + 1e-12
        return abs(dx) <= pad_um / 2.0 + 1e-12 and abs(dy) <= pad_um / 2.0 + 1e-12

    lines: List[str] = ["* periodic power-grid cell", "Vpad pad 0 0"]
    count = [0]

    def res(a, b, r):
        if a == b:
            return
        count[0] += 1
        lines.append(f"R{count[0]} {a} {b} {r:.9g}")

    def chain(name, coord_list, period, r_per_um, fixed, horizontal, pad_cut):
        pts = sorted(set(round(c % period, 9) for c in coord_list))
        if pad_cut:
            # chord ends of the pad on this line
            if pad_shape == "disk":
                d = wrap(fixed - pad_xy[1], py) if horizontal else wrap(fixed - pad_xy[0], px)
                half = math.sqrt(max(0.0, (pad_um / 2.0) ** 2 - d * d)) if abs(d) <= pad_um / 2.0 else None
            else:
                d = wrap(fixed - pad_xy[1], py) if horizontal else wrap(fixed - pad_xy[0], px)
                half = pad_um / 2.0 if abs(d) <= pad_um / 2.0 else None
            if half is not None:
                c0 = pad_xy[0] if horizontal else pad_xy[1]
                pts = sorted(set(pts) | {round((c0 - half) % period, 9), round((c0 + half) % period, 9)})
        names = {}
        for c in pts:
            x, y = (c, fixed) if horizontal else (fixed, c)
            names[c] = "pad" if pad_cut and in_pad(x, y) else f"{name}_{len(names)}"
        for i, c in enumerate(pts):
            nxt = pts[(i + 1) % len(pts)]
            length = (nxt - c) % period or period
            a, b = names[c], names[nxt]
            if not (a == "pad" and b == "pad"):
                res(a, b, r_per_um * length)
        return names

    rail_nodes: List[str] = []
    xr = sorted(set([round(x, 9) for x in xv] + [round(k * seg_um, 9) for k in range(round(px / seg_um))]))
    r_rail = rsq[rail["layer"]] / rail["width_um"]
    r_vert = rsq[ys_layer["layer"]] / ys_layer["width_um"]
    r_top = rsq[xs_layer["layer"]] / xs_layer["width_um"]
    rails = {}
    for j, y in enumerate(yr):
        names = chain(f"m1r{j}", xr, px, r_rail, y, True, False)
        rails[y] = names
        pts = sorted(names)
        for i, c in enumerate(pts):
            left = (c - pts[i - 1]) % px or px
            right = (pts[(i + 1) % len(pts)] - c) % px or px
            i_sink = j_a_per_um2 * rail["pitch_um"] * (left + right) / 2.0
            lines.append(f"I{names[c]} {names[c]} 0 {i_sink:.9g}")
            rail_nodes.append(names[c])
    verts = {}
    for k, x in enumerate(xv):
        verts[x] = chain(f"m4v{k}", yr + yt, py, r_vert, x, False, False)
    tops = {}
    for i, y in enumerate(yt):
        tops[y] = chain(f"m7h{i}", xv, px, r_top, y, True, True)
    for y, names in rails.items():
        for x in xv:
            res(names[round(x, 9)], verts[x][round(y % py, 9)], r_v14)
    for y, names in tops.items():
        for x in xv:
            res(verts[x][round(y % py, 9)], names[round(x, 9)], r_v47)
    lines += [".control", "set filetype=ascii", "op", "write {raw}", ".endc", ".end"]
    return "\n".join(lines), rail_nodes


def lattice_netlist(r_x: float, r_y: float, cell_x_um: float, cell_y_um: float, pad_shape: str, pad_um: float,
                    j_a_per_um2: float, nodes: Tuple[int, int]) -> str:
    """The lattice the FFT solver uses (scaled frame, same node counts), written out for ngspice."""
    from silicon.links import _pad_mask
    import numpy as np

    s = math.sqrt(r_y / r_x)
    r = math.sqrt(r_x * r_y)
    nx, ny = nodes
    hx, hy = cell_x_um / nx, cell_y_um * s / ny
    gx, gy = (hy / hx) / r, (hx / hy) / r
    ix = np.arange(nx); ix = np.where(ix > nx // 2, ix - nx, ix) * hx
    iy = np.arange(ny); iy = np.where(iy > ny // 2, iy - ny, iy) * hy
    X, Y = np.meshgrid(ix, iy / s, indexing="ij")
    mask = _pad_mask(pad_shape, pad_um, X, Y)
    if not mask.any():
        mask[0, 0] = True
    name = lambda a, b: "pad" if mask[a % nx, b % ny] else f"n{a % nx}_{b % ny}"
    i_node = j_a_per_um2 * cell_x_um * cell_y_um / (nx * ny)
    out = ["* lattice", "Vpad pad 0 0"]
    k = 0
    for a in range(nx):
        for b in range(ny):
            n0 = name(a, b)
            for n1, g in ((name(a + 1, b), gx), (name(a, b + 1), gy)):
                if not (n0 == "pad" and n1 == "pad"):
                    k += 1
                    out.append(f"R{k} {n0} {n1} {1.0 / g:.12g}")
            out.append(f"I{a}_{b} {n0} 0 {i_node:.12g}")
    out += [".control", "set filetype=ascii", "op", "write {raw}", ".endc", ".end"]
    return "\n".join(out)


def _ngspice(netlist: str) -> Tuple[Dict[str, float], str]:
    exe = shutil.which("ngspice")
    if exe is None:
        raise RuntimeError("ngspice is not installed")
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "op.raw"
        cir = Path(d) / "mesh.cir"
        cir.write_text(netlist.replace("{raw}", str(raw)))
        p = subprocess.run([exe, "-b", str(cir)], capture_output=True, text=True, timeout=1800)
        if not raw.exists():
            raise RuntimeError(f"ngspice failed: {p.stdout[-2000:]} {p.stderr[-2000:]}")
        text = raw.read_text()
    version = subprocess.run([exe, "-v"], capture_output=True, text=True).stdout
    ver = re.search(r"ngspice-(\S+)", version)
    names = re.findall(r"^\s*\d+\s+(\S+)\s+\S+$", text.split("\nValues:")[0].split("\nVariables:")[1], re.M)
    vals = [float(v) for v in re.findall(r"[-+]?\d\.\d+e[-+]\d+|[-+]?\d+\.\d*(?:e[-+]\d+)?", text.split("\nValues:")[1])]
    vals = vals[1:] if len(vals) == len(names) + 1 else vals
    return dict(zip(names, vals)), (ver.group(1) if ver else "unknown")


def spice_checks(tech, grid, j_a_per_um2: float) -> Dict[str, Any]:
    """Held-out cells (sizes and pad placements the option table does not use; nothing in the model is fitted):
    (a) the FFT lattice against ngspice on the identical lattice (solver check); (b) the homogenised lattice against
    the explicit stripe/via mesh (homogenisation check), with the rail discretisation and pad placement varied.
    Stimulus: DC sink J per unit area on every rail node, pad held at 0 V by an ideal source; operating point, so
    there is no window or strobe. Metric: max and mean drop over the rail (load) nodes."""
    from silicon.links import cell_ir_drop, grid_sheet_resistance

    rx, ry = grid_sheet_resistance(tech, grid)
    out: Dict[str, Any] = {"stimulus": "DC operating point; uniform sink J on every load node; pad at 0 V",
                           "j_a_per_um2": j_a_per_um2, "sheet_ohm_sq": [rx, ry], "lattice": [], "mesh": []}
    # (a) small lattice, solved both ways
    for cx, cy, shape, pad in ((84.0, 60.0, "disk", 25.0), (60.0, 90.0, "square", 5.1)):
        c = cell_ir_drop(rx, ry, cx, cy, shape, pad, j_a_per_um2, max_nodes=900)
        v, ver = _ngspice(lattice_netlist(rx, ry, cx, cy, shape, pad, j_a_per_um2, tuple(c["nodes"])))
        drops = [-x for k, x in v.items() if k.startswith("v(n")]
        out["ngspice"] = ver
        out["lattice"].append({"cell_um": [cx, cy], "pad": [shape, pad], "nodes": c["nodes"],
                               "fft_max_v": c["max_v"], "spice_max_v": max(drops),
                               "rel_diff": max(drops) / c["max_v"] - 1.0})
    # (b) explicit stripe mesh at held-out cells; variants: rail segment, pad placement
    cases = [
        ("420x420 microbump pad on a crossing", 420.0, 420.0, "disk", 25.0, 2.8, (2.0, 2.0)),
        ("420x420 microbump, rails split at 1.4 um", 420.0, 420.0, "disk", 25.0, 1.4, (2.0, 2.0)),
        ("420x420 microbump pad between stripes", 420.0, 420.0, "disk", 25.0, 2.8, (16.0, 9.5)),
        ("840x420 microbump pad on a crossing", 840.0, 420.0, "disk", 25.0, 2.8, (2.0, 2.0)),
        ("420x420 hybrid-bond pad (5.1 um) on a crossing", 420.0, 420.0, "square", 5.125, 2.8, (2.0, 2.0)),
    ]
    for label, cx, cy, shape, pad, seg, at in cases:
        net, rails = stripe_mesh(tech, grid, cx, cy, shape, pad, j_a_per_um2, seg_um=seg, pad_xy=at)
        v, ver = _ngspice(net)
        drops = [-v[f"v({n})"] for n in rails if f"v({n})" in v]
        c = cell_ir_drop(rx, ry, cx, cy, shape, pad, j_a_per_um2, landing=grid.landing())
        out["mesh"].append({"case": label, "cell_um": [cx, cy], "pad": [shape, pad], "rail_segment_um": seg,
                            "pad_at_um": list(at), "mesh_max_v": max(drops), "mesh_mean_v": sum(drops) / len(drops),
                            "lattice_max_v": c["max_v"], "lattice_mean_v": c["mean_v"],
                            "max_rel_diff": c["max_v"] / max(drops) - 1.0,
                            "mean_rel_diff": c["mean_v"] / (sum(drops) / len(drops)) - 1.0,
                            "resistors": net.count("\nR")})
    return out


# --------------------------------------------------------------------------------------
# 5. Everything
# --------------------------------------------------------------------------------------

def derive(*, spice: bool = True) -> Dict[str, Any]:
    from silicon.links import load_power_grid, grid_sheet_resistance
    from silicon.tech import load_tech

    tech = load_tech(TECH)
    grid = load_power_grid()
    tile = reference_tile()
    w = tile["design_w_per_mm2"]
    rows = option_table(tech, grid, w)
    rx, ry = grid_sheet_resistance(tech, grid)
    out: Dict[str, Any] = {
        "schema": 1, "tech": tech.name, "vdd": tech.vdd_nom, "grid": {"name": grid.name, "source": grid.source,
                                                                     "sheet_ohm_sq_tt": [rx, ry]},
        "ir_budget_frac": IR_BUDGET_FRAC, "budget_source": "design: static supply collapse budget (VDD drop + VSS rise)",
        "reference_tile": tile, "options": rows, "bandwidth_density": bandwidth_density(rows),
        "maps": {r["option"]: [drop_map(tech, grid, r, w, t) for t in TEMP_POINTS_C] for r in rows if r["feasible"]},
        "sensitivity": {
            "budget": {str(b): _brief(option_table(tech, grid, w, budget=b)) for b in BUDGET_SENSITIVITY},
            "temperature_c": {str(t): _brief(option_table(tech, grid, w, temp_c=t)) for t in TEMP_POINTS_C[1:]},
            "power_density_scale": {str(k): _brief(option_table(tech, grid, w * k)) for k in POWER_SCALE_SENSITIVITY},
            "grid_pitch_scale": {str(GRID_PITCH_SENSITIVITY): _brief(option_table(tech, grid, w,
                                                                                  pitch_scale=GRID_PITCH_SENSITIVITY))},
            "format": {f: _brief(option_table(tech, grid, v["array_w_per_mm2"])) for f, v in tile["formats"].items()},
        },
        "scope": ("Static IR only. Not included: first-droop L di/dt and decap resonance, electromigration limits per "
                  "pad, package-side resistance beyond the bond, clock and repair lanes. The P/G share is therefore "
                  "a lower bound and the signal share an upper bound."),
    }
    if spice:
        out["spice_check"] = spice_checks(tech, grid, w / tech.vdd_nom * 1e-6)
    return out


def _slim(x):
    """Drop the numpy maps from option rows for JSON."""
    if isinstance(x, dict):
        return {k: _slim(v) for k, v in x.items() if k != "drop_map_v"}
    if isinstance(x, list):
        return [_slim(v) for v in x]
    return x


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", type=Path, default=JSON_PATH)
    ap.add_argument("--no-spice", action="store_true", help="skip the ngspice mesh checks")
    args = ap.parse_args(argv)
    args.output.write_text(json.dumps(_slim(derive(spice=not args.no_spice)), indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()

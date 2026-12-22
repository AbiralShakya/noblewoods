"""Packaging technologies as physical objects: what each one is, what it does to a die-to-die link, and how the
engine uses it.

Three layers, each value carrying a provenance badge:

* ``published``: data/packaging/technologies.json, per technology, the numbers a packaging paper or standard states,
  each with its quote and source, or ``not published`` with what was searched.
* ``ours``: the link physics derived here from the technology's nominal geometry: pad and bump capacitance from the
  repository's FasterCap tables (vlsr.backends.fastercap), wire R from copper resistivity and C from the same
  field-solved cross-sections, the hand energy per bit ``E = a C V^2`` and the ngspice lane energy at 45 nm
  (FreePDK45 VTL) and 7 nm (ASAP7), data/packaging/link_physics.json (physical/packaging/link_spice.py).
* ``assumption``: geometry a source does not fix (a height, a channel length), labelled with its range.

Hand derivations used here (also the tests' references):

* Area density. A square pad array at pitch p holds ``1e6 / p^2`` sites per mm^2.
* Edge density. A bump field of depth D behind one mm of edge holds ``(1000 / p) (1000 D / p) = 1e6 D / p^2`` bumps
  (D in mm); the wires that can leave that mm are ``layers x 1000 / (w + s)``. The smaller binds.
* Energy. A full-swing CMOS lane with data activity a (transitions per bit) draws ``C V^2`` from the supply on each
  rising transition, so ``E_bit = (a / 2) C V^2``; PRBS data has a = 1/2, so ``E_bit = C V^2 / 4``.
* Wire. ``R = rho / (w t)`` per unit length; per-length capacitance of a 2D cross-section depends only on its
  shape (Laplace's equation is scale invariant in 2D), so a geometry scaled by lambda keeps C per mm, and a 3D pad
  array scaled by lambda has lambda times the capacitance.

The engine side: ``active(key)`` makes ``silicon.tech.load_tech`` return the technology's package geometry (interposer
or substrate wiring, bump field, bond dielectric) in place of the process preset's, so the design's link derivation
(silicon.links) and its edge-escape density (vlsr.design_attachments) run on that technology. A design names it
as ``hardware.package.technology``; a chip spec as ``package.technology``.
"""

from __future__ import annotations

import contextvars
import json
import math
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from vlsr._resources import resource_path

COPPER_OHM_UM = 0.01678          # bulk Cu near 20 C (CRC Handbook), ohm um; same basis as vlsr.package_wires
PRBS_ACTIVITY = 0.5              # transitions per bit of PRBS data
LATERAL = ("organic_c4", "si_interposer", "si_interposer_hbm", "rdl_interposer", "si_bridge", "wafer_scale")
VERTICAL = ("microbump_f2f", "hybrid_bond")
ENGINE_KIND = {**{k: "interposer_25d" for k in LATERAL}, "microbump_f2f": "microbump_3d",
               "hybrid_bond": "hybrid_bond_3d"}
BADGES = ("published", "ours", "assumption")

_ACTIVE: contextvars.ContextVar = contextvars.ContextVar("vlsr_package_technology", default=None)


def _data(name):
    return Path(resource_path("data", "packaging", name))


@lru_cache
def table() -> Dict[str, Any]:
    return json.loads(_data("technologies.json").read_text())


@lru_cache
def physics() -> Dict[str, Any]:
    p = _data("link_physics.json")
    return json.loads(p.read_text()) if p.exists() else {}


def keys():
    return tuple(table()["technologies"])


def technology(key: str) -> Dict[str, Any]:
    techs = table()["technologies"]
    if key not in techs:
        raise ValueError(f"package technology {key!r}: choose one of {', '.join(techs)}")
    return techs[key]


def geometry(key: str) -> Dict[str, float]:
    """Nominal link geometry values (the numbers only); each entry's badge and basis stay in the table."""
    return {k: v["value"] for k, v in technology(key)["link_geometry"].items()}


# ---------------------------------------------------------------------------------------------------------------
# Hand derivations
# ---------------------------------------------------------------------------------------------------------------

def sites_per_mm2(pitch_um: float) -> float:
    return 1e6 / pitch_um ** 2


def bumps_per_mm_edge(pitch_um: float, depth_mm: float) -> float:
    return 1e6 * depth_mm / pitch_um ** 2


def tracks_per_mm_edge(layers: int, width_um: float, space_um: float) -> float:
    return layers * 1000.0 / (width_um + space_um)


def energy_fj(c_ff: float, vdd: float, activity: float = PRBS_ACTIVITY) -> float:
    """Supply energy per bit of a full-swing lane charging ``c_ff``: (a / 2) C V^2."""
    return activity / 2 * c_ff * vdd ** 2


def wire_r_ohm_per_mm(width_um: float, thickness_um: float, rho_ohm_um: float = COPPER_OHM_UM) -> float:
    return rho_ohm_um / (width_um * thickness_um) * 1000.0


# ---------------------------------------------------------------------------------------------------------------
# Field-solved capacitance (FasterCap tables), with the similarity scaling stated above
# ---------------------------------------------------------------------------------------------------------------

def _scale_into(values: Dict[str, float], bounds: Dict[str, tuple]) -> float:
    """The smallest lambda >= 1 that brings every value / lambda inside its tabulated [lo, hi] (1 if already in)."""
    lam = 1.0
    for k, v in values.items():
        lo, hi = bounds[k]
        if v > hi:
            lam = max(lam, v / hi)
    for k, v in values.items():
        lo, hi = bounds[k]
        if v / lam < lo - 1e-9:
            raise ValueError(f"{k}={v:g} cannot be scaled into the FasterCap table range with the other dimensions")
    return lam


def wire_capacitance(width_um: float, thickness_um: float, height_um: float, dielectric) -> Dict[str, Any]:
    """Per-mm capacitance of the centre line of five equal lines (space = width) over a ground plane."""
    from vlsr.backends import fastercap as fc

    lam = _scale_into({"width_um": width_um, "thickness_um": thickness_um, "height_um": height_um},
                      {"width_um": (0.4, 3.0), "thickness_um": (1.0, 3.0), "height_um": (1.0, 5.0)})
    o = fc.rdl_capacitance_per_mm(width_um / lam, thickness_um=thickness_um / lam, height_um=height_um / lam,
                                  dielectric=dielectric)
    return {"c_total_ff_per_mm": o["c_total_fF_per_mm"], "c_ground_ff_per_mm": o["c_ground_fF_per_mm"],
            "similarity_scale": lam, "interpolated": o["interpolated"], "eps_r": o["eps_r"],
            "source": o["source"] + (f"; cross-section solved at 1/{lam:.4g} scale (2D per-length C is scale "
                                     "invariant)" if lam != 1 else "")}


def bump_capacitance(pitch_um: float, height_um: float, dielectric) -> Dict[str, Any]:
    """Centre bump of a 5x5 array (diameter half the pitch), all neighbours grounded; a geometry outside the table is
    solved at 1/lambda scale and multiplied by lambda (3D capacitance scales with length)."""
    from vlsr.backends import fastercap as fc

    tab = fc.load_table("microbump")["families"]["bump_only"]["points"]
    lam = None
    for h in sorted({p["params"]["bump_height_um"] for p in tab}, key=lambda h: abs(math.log(height_um / h))):
        pitches = [p["params"]["pitch_um"] for p in tab if p["params"]["bump_height_um"] == h]
        cand = height_um / h
        if min(pitches) - 1e-9 <= pitch_um / cand <= max(pitches) + 1e-9:
            lam = cand
            break
    if lam is None:
        raise ValueError(f"bump {pitch_um:g} um pitch, {height_um:g} um high: no tabulated height/pitch aspect")
    o = fc.microbump_capacitance(pitch_um / lam, dielectric=dielectric, bump_height_um=height_um / lam)
    nb = o["c_neighbors_fF"]
    return {"c_total_ff": o["c_total_fF"] * lam, "c_ground_ff": o["c_ground_fF"] * lam, "similarity_scale": lam,
            "c_edge_ff": nb["edge"] * lam, "c_diagonal_ff": nb["diagonal"] * lam,
            "c_self_ff": (o["c_total_fF"] - 4 * nb["edge"] - 4 * nb["diagonal"]) * lam,
            "interpolated": o["interpolated"], "eps_r": o["eps_r"],
            "source": o["source"] + (f"; solved at 1/{lam:.4g} scale and multiplied by {lam:.4g} (3D C scales with "
                                     "length)" if lam != 1 else "")}


def bond_capacitance(pitch_um: float, pad_thickness_um: float, dielectric) -> Dict[str, Any]:
    from vlsr.backends import fastercap as fc

    o = fc.bond_capacitance(pitch_um, dielectric=dielectric, pad_thickness_um=pad_thickness_um)
    return {"c_total_ff": o["c_total_fF"], "c_ground_ff": o["c_ground_fF"], "similarity_scale": 1.0,
            "interpolated": o["interpolated"], "eps_r": o["eps_r"], "source": o["source"]}


def pad_capacitance(key: str) -> Dict[str, Any]:
    g = geometry(key)
    if technology(key)["contact"] == "hybrid_bond":
        return bond_capacitance(g["bond_pitch_um"], g["pad_thickness_um"], g["bond_dielectric_eps_r"])
    return bump_capacitance(g["bond_pitch_um"], g["bump_height_um"], g["underfill_eps_r"])


def lane(key: str) -> Dict[str, Any]:
    """Our lane model: a contact at each end and, for a lateral technology, its wire over the channel length.
    Capacitances in fF, R in ohm, hand energy per bit at 45 nm (1.1 V) and 7 nm (0.7 V)."""
    g = geometry(key)
    pad = pad_capacitance(key)
    out: Dict[str, Any] = {"pad": pad, "c_pads_ff": 2 * pad["c_total_ff"]}
    if key in LATERAL:
        w = wire_capacitance(g["wire_width_um"], g["wire_thickness_um"], g["wire_height_um"], g["wire_eps_r"])
        r = wire_r_ohm_per_mm(g["wire_width_um"], g["wire_thickness_um"])
        out.update(wire=w, r_ohm_per_mm=r, length_mm=g["channel_mm"],
                   c_wire_ff=w["c_total_ff_per_mm"] * g["channel_mm"], r_wire_ohm=r * g["channel_mm"])
    else:
        out.update(wire=None, r_ohm_per_mm=0.0, length_mm=0.0, c_wire_ff=0.0, r_wire_ohm=0.0)
    out["c_lane_ff"] = out["c_pads_ff"] + out["c_wire_ff"]
    out["rc_ps"] = out["r_wire_ohm"] * (out["c_wire_ff"] / 2 + pad["c_total_ff"]) * 1e-3
    out["hand_energy_fj"] = {"45nm": energy_fj(out["c_lane_ff"], 1.1), "7nm": energy_fj(out["c_lane_ff"], 0.7)}
    return out


def densities(key: str) -> Dict[str, Any]:
    """Signal sites per mm^2 (area) and per mm of edge (lateral), before and after the power/ground share."""
    g = geometry(key)
    p = g["bond_pitch_um"]
    out = {"sites_per_mm2": sites_per_mm2(p)}
    if key in LATERAL:
        bumps = bumps_per_mm_edge(p, g["bump_field_depth_mm"])
        tracks = tracks_per_mm_edge(int(g["routing_layers"]), g["wire_width_um"], g["wire_width_um"])
        out.update(bumps_per_mm_edge=bumps, tracks_per_mm_edge=tracks, wires_per_mm_edge=min(bumps, tracks),
                   edge_binding="bump field" if bumps <= tracks else "wiring tracks")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Preset: what the engine and the reports read
# ---------------------------------------------------------------------------------------------------------------

def _published(key, field):
    row = technology(key)["published"].get(field)
    if not row or row.get("value") is None:
        return None
    return row


def preset(key: str) -> Dict[str, Any]:
    t = technology(key)
    ln = lane(key)
    phys = physics().get("technologies", {}).get(key, {})
    pub_e = _published(key, "energy_pj_per_bit")
    return {
        "key": key, "name": t["name"], "engine_kind": ENGINE_KIND[key], "contact": t["contact"],
        "what_it_is": t["what_it_is"],
        "link": {
            "geometry": deepcopy(t["link_geometry"]),
            "densities": {"value": densities(key), "badge": "ours",
                          "basis": "hand: 1e6/p^2 sites per mm^2; 1e6 D/p^2 bumps and layers x 1000/(w+s) tracks per mm"},
            "lane": {"value": {k: v for k, v in ln.items() if k not in ("pad", "wire")}, "badge": "ours",
                     "basis": f"FasterCap tables: pad {ln['pad']['source']}"
                              + (f"; wire {ln['wire']['source']}" if ln["wire"] else "")},
            "energy_pj_per_bit": {
                "published": pub_e,
                "ours_spice": phys.get("spice"),
                "ours_hand": {"value": {n: e / 1000 for n, e in ln["hand_energy_fj"].items()}, "badge": "ours",
                              "basis": "C V^2 / 4 of the lane capacitance (PRBS activity 1/2)"},
            },
        },
        "thermal_stack": deepcopy(t["thermal_stack"]),
        "hotspot": phys.get("thermal") or {"value": None, "badge": "ours",
                                           "basis": "run physical/packaging/thermal.py"},
        "power_delivery": phys.get("power_delivery") or {"value": None, "badge": "ours",
                                                        "basis": "run physical/packaging/link_spice.py --pdn"},
        "published": deepcopy(t["published"]),
    }


# ---------------------------------------------------------------------------------------------------------------
# Engine hook: the technology's package geometry in the silicon technology record
# ---------------------------------------------------------------------------------------------------------------

def current() -> Optional[str]:
    return _ACTIVE.get()


@contextmanager
def active(key: Optional[str]):
    if key is not None:
        technology(key)
    token = _ACTIVE.set(key)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def for_config(config) -> Optional[str]:
    """The technology a design file or mapping names in ``hardware.package.technology``; None when it names none."""
    from vlsr.spec import load_yaml

    import yaml

    try:
        data = config if hasattr(config, "keys") else load_yaml(Path(config))
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        # A file that does not parse names no technology here; the design loader reports it with file:line:column.
        return None
    hw = data.get("hardware") if hasattr(data, "get") else None
    pkg = hw.get("package") if hasattr(hw, "get") else None
    key = pkg.get("technology") if hasattr(pkg, "get") else None
    if key is not None:
        technology(key)
    return key


def tech_overlay(raw: Dict[str, Any], key: str) -> Dict[str, Any]:
    """The silicon technology dict with this package technology's geometry in place of the preset's package
    sections. Lateral technologies replace ``interposer`` (wiring from the FasterCap cross-section and copper
    resistivity, bump field, layers) with the end contacts priced at the technology's bump; vertical ones
    re-centre the bond model's pitch range on the technology's pitch and set its dielectric."""
    d = deepcopy(raw)
    g = geometry(key)
    src = (f"Package technology {key} (data/packaging/technologies.json, vlsr.package_technology): "
           f"{technology(key)['name']}.")
    if key in LATERAL:
        w = wire_capacitance(g["wire_width_um"], g["wire_thickness_um"], g["wire_height_um"], g["wire_eps_r"])
        pad = pad_capacitance(key)
        ip = dict(d.get("interposer") or {})
        for k in ("rdl", "c_ff_per_um", "coupling_fraction", "trace_pitch_um", "r_ohm_per_um", "assumptions"):
            ip.pop(k, None)
        ip.update({
            "rdl": {"width_um": g["wire_width_um"], "thickness_um": g["wire_thickness_um"],
                    "height_um": g["wire_height_um"], "dielectric": g["wire_eps_r"], "family": "microstrip",
                    "sheet_resistance_ohm": COPPER_OHM_UM / g["wire_thickness_um"],
                    "similarity_scale": w["similarity_scale"]},
            "rdl_layers": int(g["routing_layers"]),
            "bump_pitch_um": g["bond_pitch_um"],
            "shoreline_depth_um": g["bump_field_depth_mm"] * 1000.0,
            "bump_c_ff": pad["c_total_ff"],
            "bump_r_ohm": COPPER_OHM_UM * g["bump_height_um"] / (math.pi * (g["bond_pitch_um"] / 4) ** 2),
            "source": (f"{src} Wire: Cu {g['wire_width_um']:g} x {g['wire_thickness_um']:g} um at "
                       f"{g['wire_height_um']:g} um over its return plane, eps_r {g['wire_eps_r']:g}, space = width; "
                       f"C from {w['source']}; R = bulk Cu resistivity / (w t). End contact: {pad['source']}; "
                       "R = rho_Cu h / (pi (p/4)^2)."),
        })
        d["interposer"] = ip
    vert = dict(d.get("vertical") or {})
    if technology(key)["contact"] == "hybrid_bond":
        row = dict(vert.get("hybrid_bond") or {})
        row.update(table_eps_r=g["bond_dielectric_eps_r"], source=f"{src} {row.get('source', '')}")
        vert["hybrid_bond"] = row
    else:
        vert["microbump"] = _microbump_model(g, src)
    d["vertical"] = vert
    return d


BUMP_TABLE_SPAN = 1.1


def _microbump_model(g, src):
    """The technology's bump as the process's microbump model: a three-pitch table around its pitch (p / 1.1, p,
    1.1 p at its fixed height), each from the FasterCap table in vacuum with the similarity scaling of
    bump_capacitance, scaled by the underfill permittivity; R = rho_Cu h / (pi (p/4)^2), ~1/p^2 at fixed height."""
    p, h = g["bond_pitch_um"], g["bump_height_um"]
    pitches = (p / BUMP_TABLE_SPAN, p, p * BUMP_TABLE_SPAN)
    rows = [bump_capacitance(q, h, 1.0) for q in pitches]
    return {
        "table_pitch_um": list(pitches), "table_c_self_ff": [r["c_self_ff"] for r in rows],
        "table_c_axial_ff": [r["c_edge_ff"] for r in rows], "table_c_diag_ff": [r["c_diagonal_ff"] for r in rows],
        "table_eps_r": g["underfill_eps_r"], "dielectric": f"eps_r {g['underfill_eps_r']:g}",
        "pitch_min_um": pitches[0], "pitch_max_um": pitches[-1], "pitch_floor_um": pitches[0],
        "r_ref_ohm": COPPER_OHM_UM * h / (math.pi * (p / 4) ** 2), "r_ref_pitch_um": p, "r_exponent": 2,
        "stub_len_over_pitch": 0.0, "landing_layer": "M6",
        "source": (f"{src} Bump: {p:g} um pitch, {h:g} um high, diameter p/2; C {rows[1]['source']}; R = bulk Cu "
                   "resistivity x h / (pi (p/4)^2), no solder or contact resistance."),
    }


def apply_to_attachments(attachments: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Set the design's package attachments to the technology's contact pitch. Lateral technologies apply to edge
    (interposer) attachments, vertical ones to area (bonded) attachments of their own kind; a design with neither
    cannot take the technology. A ``pdn`` payload share or edge density then resolves at the technology's pitch
    through vlsr.design_attachments.pdn_option (the technology's own power_pad_budget row)."""
    kind = ENGINE_KIND[key]
    g = geometry(key)
    out, hit = deepcopy(attachments), []
    from vlsr.fabric import catalog

    for name, row in out.items():
        base = catalog()["attachments"].get(row.get("extends"), {})
        k = row.get("kind", base.get("kind"))
        if kind == "interposer_25d" and k == "interposer_25d":
            row.setdefault("derive", {})["bump_pitch_um"] = g["bond_pitch_um"]
            hit.append(name)
        elif kind != "interposer_25d" and k == kind:
            row["pitch_um"] = g["bond_pitch_um"]
            row.setdefault("derive", {}).pop("pitch_um", None)
            hit.append(name)
    if not hit:
        raise ValueError(f"hardware.package.technology {key}: the design has no {kind} attachment to carry it")
    return out

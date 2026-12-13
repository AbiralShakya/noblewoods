"""Die-to-die link budget: the ESD, coupling and power-delivery results folded into one cumulative stack.

For each off-die link option of the ESD study (hybrid_bond_3d over the ESD study's pitches and the fabric
catalog's bond attachments that data/derivations/pdn.json derives, microbump_3d, interposer_25d, serdes) and each
JEP196 assembly-flow ESD target that applies to it, every step is re-derived by silicon.links at the ESD study's
technology, Vdd, clock and activity with meet-clock (minimum energy that still meets the clock) sizing:

  a. the bare link, exactly as silicon.links derives it today;
  b. + ESD at the assembly-flow target (docs/ESD.md, JEP196 Sec. 4.3);
  c. + drivers sized and delay computed at the worst delay Miller factor measured on real data
     (data/derivations/link_coupling.json, ``delay``), energy still at the link's own Miller factor;
  d. + coupling energy at the measured energy Miller factor m_E of real weights (int8, bf16; the link's
     coupling_topology), charged as the evaluator does: fixed + a [switching + (m_E - m_link) coupling], beside
     the random-bit control of the same lanes (rule 3);
  e. power delivery: the static power/ground pad share of sites at the pad pitch (pdn.json, or the same
     silicon.links.power_pad_budget re-derived at that pitch with pdn.json's load, budget and grid), the payload
     bandwidth density it leaves, and the link re-derived at Vdd minus the static supply collapse.

Each step also reports the meet-clock delay, the lane rate, the maximum rate (delay-optimal sizing of the same
channel) and the lane area; each arm reports where the energy dissipates (noblewoods.derivations.link_power_split:
TX die, RX die, the bond split half to each die, interposer).

Run: ``python -m noblewoods.derivations.d2d_budget [--write-docs]`` (writes data/derivations/d2d_budget.json;
``--write-docs`` regenerates the tables of docs/sections/INTERCONNECT.md from it). Derivation: that document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from noblewoods.derivations import esd_links

REPO = Path(__file__).resolve().parents[2]
JSON_PATH = REPO / "data" / "derivations" / "d2d_budget.json"
DOC_PATH = REPO / "docs" / "sections" / "INTERCONNECT.md"
COUPLING_JSON = REPO / "data" / "derivations" / "link_coupling.json"
PDN_JSON = REPO / "data" / "derivations" / "pdn.json"
DOC_BEGIN = "<!-- BEGIN GENERATED: python -m noblewoods.derivations.d2d_budget --write-docs -->"
DOC_END = "<!-- END GENERATED -->"

TECH = esd_links.TECH                       # the ESD study's technology; Vdd, clock and activity are its defaults
FORMATS = ("int8", "bf16")                  # measured weight formats folded in step d
PACKING = "word_contiguous"                 # the evaluator's packing (link_coupling.md sec. 3)
# Fine-pitch cutoff for the 5 V case in the study grid (docs/sections/INTERCONNECT.md).
FINE_PITCH_CASE_MAX_UM = 10.0
SCENARIO = {name: (target, basis) for name, target, basis in esd_links.HB_SCENARIOS}
BOND_SCENARIOS = ("none", "cdm_5v", "cdm_30v")    # wafer-on-wafer; chip-on-wafer fine-pitch; chip-on-wafer minimum
COARSE_SCENARIOS = ("cdm_30v",)                   # chip-on-wafer minimum (the 5 V relaxation is for <= 10 um only)
FLOW = {"none": "WoW, assessed (no ESD)", "cdm_5v": "CoW, CDM 5 V", "cdm_30v": "CoW, CDM 30 V"}
PDN_KIND = {"hybrid_bond_3d": "hybrid_bond", "microbump_3d": "microbump", "serdes": "hybrid_bond",
            "interposer_25d": "microbump"}


# --------------------------------------------------------------------------------------
# Inputs read from the other studies
# --------------------------------------------------------------------------------------

def coupling_inputs(path: Path = COUPLING_JSON) -> Dict[str, Any]:
    """Energy Miller factors (real, random control, difference) per format and topology, and the worst delay
    Miller factor per topology over the folded formats."""
    d = json.loads(Path(path).read_text())
    det = d["detail"]["weight"]
    m_e = {fmt: {topo: {"real": det[fmt][f"{topo}/{PACKING}"]["real"]["miller_energy"],
                        "random_control": det[fmt][f"{topo}/{PACKING}"]["random_control"]["miller_energy"],
                        "real_minus_random": det[fmt][f"{topo}/{PACKING}"]["miller_energy_real_minus_random"]}
                 for topo in ("line", "grid")} for fmt in FORMATS}
    m_d = {topo: max(d["delay"]["weight"][fmt][topo]["miller_delay_worst"] for fmt in FORMATS)
           for topo in ("line", "grid")}
    return {"miller_energy": m_e, "miller_delay_worst": m_d, "grid_source": d["setup"]["grid_source"],
            "packing": PACKING}


def pdn_inputs(path: Path = PDN_JSON) -> Dict[str, Any]:
    d = json.loads(Path(path).read_text())
    return {"w_per_mm2": d["reference_tile"]["design_w_per_mm2"], "ir_budget_frac": d["ir_budget_frac"],
            "options": d["options"], "bandwidth_density": d["bandwidth_density"], "tech": d["tech"]}


def bond_pitches(pdn: Mapping[str, Any]) -> List[float]:
    """The ESD study's hybrid-bond pitches and every bond attachment pitch pdn.json derives."""
    att = [o["pitch_um"] for o in pdn["options"] if o.get("attachment") and o["kind"] == "hybrid_bond"]
    return sorted(set(esd_links.HB_PITCHES_UM) | set(float(p) for p in att))


def arms(pdn: Mapping[str, Any]) -> List[Tuple[str, Dict[str, Any], str]]:
    out = []
    for p in bond_pitches(pdn):
        for s in BOND_SCENARIOS:
            if s == "cdm_5v" and p > FINE_PITCH_CASE_MAX_UM:
                continue
            out.append(("hybrid_bond_3d", {"pitch_um": p}, s))
    for kind, geom in esd_links.CASES:
        if kind == "hybrid_bond_3d":
            continue
        bonded_fine = kind == "serdes" and geom["pitch_um"] <= FINE_PITCH_CASE_MAX_UM
        for s in (BOND_SCENARIOS if bonded_fine else COARSE_SCENARIOS):
            out.append((kind, dict(geom), s))
    return out


# --------------------------------------------------------------------------------------
# One step of the stack
# --------------------------------------------------------------------------------------

def step(kind: str, params: Mapping[str, Any]) -> Dict[str, Any]:
    """silicon.links at meet-clock sizing, plus the delay-optimal sizing of the same channel for the max rate."""
    from silicon.links import characterize_link_detailed

    lm, d = characterize_link_detailed("d2d_budget", TECH, kind, **dict(params))
    _, df = characterize_link_detailed("d2d_budget", TECH, kind, sizing="delay_optimal", **dict(params))
    return {"pj_per_bit": lm.energy_pj_per_bit, "fixed_pj_per_bit": lm.fixed_pj_per_bit,
            "switching_pj_per_toggle": lm.switching_pj_per_toggle, "coupling_pj_per_toggle": lm.coupling_pj_per_toggle,
            "miller": lm.miller, "coupling_topology": lm.coupling_topology, "activity": lm.activity,
            "delay_ps": d.delay_ps, "lane_rate_gbps": d.lane_rate_gbps, "link_rate_gbps": d.link_rate_gbps,
            "max_rate_gbps": df.link_rate_gbps, "lane_area_um2": d.lane_area_um2, "cell_area_um2": d.cell_area_um2,
            "esd_area_um2_per_pad": d.esd_area_um2, "c_esd_ff_per_pad": d.c_esd_ff, "driver_size": d.repeater_size,
            "density_tbps_per_mm2": d.lane_rate_gbps / d.lane_area_um2 * 1e3}


def evaluator_energy(s: Mapping[str, Any], m_e: float) -> float:
    """noblewoods.evaluate's link_miller charge: fixed + activity x [switching + (m_E - m_link) x coupling]."""
    return s["fixed_pj_per_bit"] + s["activity"] * (s["switching_pj_per_toggle"]
                                                   + (m_e - s["miller"]) * s["coupling_pj_per_toggle"])


def die_split(kind: str, params: Mapping[str, Any]) -> Dict[str, float]:
    """Shares of (fixed + activity x toggle) energy per bit by where it dissipates (link_power_split, card I-V
    driver): TX die, RX die, interposer; the bond's own resistance is split half to each die."""
    from noblewoods.derivations.link_power_split import by_where, link_sites

    ls = link_sites(TECH, kind, dict(params))
    w = by_where(ls["sites"], ls["activity"])
    return {"tx_die": w["tx"] + 0.5 * w["bond"], "rx_die": w["rx"] + 0.5 * w["bond"], "interposer": w["off"],
            "route": w["route"], "bond": w["bond"]}


def pdn_share(kind: str, geom: Mapping[str, Any], pdn: Mapping[str, Any]) -> Dict[str, Any]:
    """Recompute pad-site demand and cross-check matching archived pitches."""
    from silicon.links import load_power_grid, power_pad_budget
    from silicon.tech import load_tech

    t = load_tech(TECH)
    pk = PDN_KIND[kind]
    pitch = float(t.interposer.bump_pitch_um if kind == "interposer_25d" else geom["pitch_um"])
    want = "interposer" if kind == "interposer_25d" else None
    row = next((o for o in pdn["options"] if o["kind"] == pk and float(o["pitch_um"]) == pitch
                and (want is None or o["option"] == want)), None)
    b = power_pad_budget(t, pk, pitch, pdn["w_per_mm2"], ir_budget_frac=pdn["ir_budget_frac"], grid=load_power_grid())
    out = {"pad_kind": pk, "pad_pitch_um": pitch, "pg_site_fraction": b["pg_site_fraction"],
           "pad_spacing_um": b["pad_spacing_um"], "static_collapse_v": b["static_collapse_v"],
           "budget_v": b["budget_v"]}
    if row is not None:
        if not math.isclose(b["pg_site_fraction"], row["pg_site_fraction"], rel_tol=1e-5):
            raise ValueError(f"pdn.options.{row['option']}.pg_site_fraction: archived and derived values differ")
        out["source"] = f"re-derived and checked against pdn.json option '{row['option']}'"
        out["pdn_json_pg_site_fraction"] = row["pg_site_fraction"]
    else:
        out["source"] = ("silicon.links.power_pad_budget re-derived at this pitch with pdn.json's tile load, budget "
                         "and grid (pdn.json does not list this pitch)")
    return out


# --------------------------------------------------------------------------------------
# One arm: the cumulative stack
# --------------------------------------------------------------------------------------

def payload_density(rate_gbps: float, cell_um2: float, pitch_um: float, pg_share: float) -> Dict[str, Any]:
    """Independent per-face bounds, assuming pads and cells can overlap in projection."""
    pad_limit = 1e3 * rate_gbps * (1.0 - pg_share) / pitch_um ** 2
    cell_limit = 1e3 * rate_gbps / cell_um2
    return {"pad_site_tbps_per_mm2": pad_limit, "io_cell_tbps_per_mm2": cell_limit,
            "payload_tbps_per_mm2": min(pad_limit, cell_limit),
            "binding": "P/G pads" if pad_limit < cell_limit else "I/O cell area"}


def arm(kind: str, geom: Mapping[str, Any], scenario: str, coupling: Mapping[str, Any],
        pdn: Mapping[str, Any]) -> Dict[str, Any]:
    target, basis = SCENARIO[scenario]
    p_a = dict(geom)
    p_b = {**p_a, **({"esd": esd_links._esd(target)} if target is not None else {})}
    a = step(kind, p_a)
    b = step(kind, p_b)
    topo = b["coupling_topology"]
    m_d = coupling["miller_delay_worst"][topo]
    p_c = {**p_b, "miller_delay": m_d}
    c = step(kind, p_c)
    serialized = kind == "serdes"
    d: Dict[str, Any] = {}
    for fmt in FORMATS:
        me = coupling["miller_energy"][fmt][topo]
        row = {"m_e": me["real"], "m_e_random_control": me["random_control"],
               "m_e_real_minus_random": me["real_minus_random"],
               "pj_per_bit": evaluator_energy(c, me["real"]),
               "pj_per_bit_random_control": evaluator_energy(c, me["random_control"])}
        row["pj_per_bit_real_minus_random"] = row["pj_per_bit"] - row["pj_per_bit_random_control"]
        if serialized:
            row["applies"] = False
            row["reason"] = ("a serialized lane carries M bits of one parallel word in time; the measured m_E is for "
                             "parallel word_contiguous lanes, so it is not folded into this link's total")
        d[fmt] = row
    e = pdn_share(kind, geom, pdn)
    pitch, pg = e["pad_pitch_um"], e["pg_site_fraction"]
    e.update(payload_density(c["lane_rate_gbps"], c["cell_area_um2"], pitch, pg))
    e["payload_tbps_per_mm2_without_esd_area"] = payload_density(
        c["lane_rate_gbps"], a["cell_area_um2"], pitch, pg)["payload_tbps_per_mm2"]
    from silicon.tech import load_tech

    vdd = load_tech(TECH).vdd_nom
    ir = step(kind, {**p_c, "vdd": vdd - e["static_collapse_v"]})
    e["ir"] = {"vdd_v": vdd - e["static_collapse_v"], "delay_ps": ir["delay_ps"], "lane_rate_gbps": ir["lane_rate_gbps"],
               "max_rate_gbps": ir["max_rate_gbps"], "pj_per_bit_at_local_vdd": ir["pj_per_bit"],
               "cell_area_um2": ir["cell_area_um2"], "lane_area_um2": ir["lane_area_um2"],
               **payload_density(ir["lane_rate_gbps"], ir["cell_area_um2"], pitch, pg),
               "max_rate_vs_nominal": ir["max_rate_gbps"] / c["max_rate_gbps"] - 1.0,
               "delay_vs_nominal": ir["delay_ps"] / c["delay_ps"] - 1.0}
    split = {"esd_sizing_miller_link": die_split(kind, p_b),
             "worst_miller_sizing_and_energy": die_split(kind, {**p_b, "miller": m_d})}
    label = (f"{kind} {geom['pitch_um']:g} um" if "pitch_um" in geom else f"{kind} {geom['length_mm']:g} mm")
    if kind == "serdes":
        label = f"serdes {geom['mux_ratio']}:1, {geom['pitch_um']:g} um"
    return {"label": label, "kind": kind, **geom, "scenario": scenario, "flow": FLOW[scenario],
            "esd_target": "none" if target is None else f"{target[0]} {target[1]:g} V", "esd_basis": basis,
            "coupling_topology": topo, "miller_delay": m_d,
            "steps": {"a_bare": a, "b_esd": b, "c_timing": c, "d_data": d, "e_pdn": e}, "die_split": split}


def final_pj(r: Mapping[str, Any], fmt: str = "int8") -> float:
    """The stack's total: step d for ``fmt`` where the measured m_E applies, else step c."""
    d = r["steps"]["d_data"][fmt]
    return d["pj_per_bit"] if d.get("applies", True) else r["steps"]["c_timing"]["pj_per_bit"]


def dominant(r: Mapping[str, Any]) -> Dict[str, Any]:
    s = r["steps"]
    a = s["a_bare"]["pj_per_bit"]
    terms = {"ESD": s["b_esd"]["pj_per_bit"] - s["a_bare"]["pj_per_bit"],
             "timing at worst Miller": s["c_timing"]["pj_per_bit"] - s["b_esd"]["pj_per_bit"]}
    for fmt, v in s["d_data"].items():
        if v.get("applies", True):
            terms[f"{fmt} data"] = v["pj_per_bit"] - s["c_timing"]["pj_per_bit"]
    e = s["e_pdn"]
    return {"energy_terms_rel": {k: v / a for k, v in terms.items()},
            "energy": max(terms, key=lambda k: abs(terms[k])),
            "density": e["binding"]}


def build() -> Dict[str, Any]:
    from silicon.links import resolve_params
    from silicon.tech import load_tech

    coupling = coupling_inputs()
    pdn = pdn_inputs()
    t = load_tech(TECH)
    p0 = resolve_params(t, "hybrid_bond_3d", {"pitch_um": esd_links.HB_PITCHES_UM[0]})
    rows = []
    for kind, geom, s in arms(pdn):
        r = arm(kind, geom, s, coupling, pdn)
        r["dominant"] = dominant(r)
        rows.append(r)
    return {
        "kind": "noblewoods.derivations.d2d_budget/1",
        "derivation": "docs/sections/INTERCONNECT.md",
        "tech": t.name, "vdd": p0["vdd"], "clock_ghz": p0["clock_ghz"], "activity": p0["activity"],
        "miller_link": p0["miller"], "sizing": p0["sizing"],
        "coupling": coupling, "pdn": {k: pdn[k] for k in ("w_per_mm2", "ir_budget_frac")},
        "catalog_data_fraction": {k: {"pitch_um": v["pitch_um"], "declared": v["declared_data_fraction"],
                                      "pdn_max": v["pdn_data_fraction_max"]}
                                  for k, v in pdn["bandwidth_density"].items()},
        "arms": rows,
        "scope": ("Static IR only (no first droop); no clock-forwarding or repair lanes; primary ESD diodes only (no "
                  "secondary clamp); weights only (KV cache and activations stay at Miller 1); no codec; activity "
                  "held at the ESD study's value in every step."),
        "provenance": provenance(),
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance() -> Dict[str, Any]:
    from silicon.links import PDN_GRID_PATH
    from silicon.tech import load_tech

    tech = load_tech(TECH)
    inputs = [COUPLING_JSON, PDN_JSON, Path(tech.path), REPO.joinpath(*PDN_GRID_PATH),
              REPO / "noblewoods" / "presets" / "fabric" / "catalog.yaml",
              REPO / "data" / "derivations" / "link_power_split.json", REPO / "silicon" / "links.py",
              REPO / "silicon" / "esd.py", Path(__file__),
              REPO / "noblewoods" / "derivations" / "esd_links.py",
              REPO / "noblewoods" / "derivations" / "link_power_split.py",
              REPO / "noblewoods" / "derivations" / "figure_style.py"]
    return {"inputs": {p.relative_to(REPO).as_posix(): _sha(p) for p in inputs},
            "device_card_sha256": {Path(file).name: _sha(Path(file)) for file in tech.card.files}}


# --------------------------------------------------------------------------------------
# Report tables (docs/sections/INTERCONNECT.md, generated block)
# --------------------------------------------------------------------------------------

def _f(x: Optional[float], n: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{n}g}"


def _pct(x: float) -> str:
    return f"{x * 100:+.1f} %"


def render(res: Mapping[str, Any]) -> str:
    L: List[str] = []
    L.append(f"Generated from `data/derivations/d2d_budget.json`. "
             f"{res['tech']}, Vdd {res['vdd']:g} V, clock {res['clock_ghz']:g} GHz, activity {res['activity']:g}, "
             f"{res['sizing']} sizing in every step. pJ/bit = fixed + activity x switching.")
    L.append("")
    L.append("**Energy stack (pJ/bit; each column adds one term to the previous).** (d) is charged at the measured "
             "energy Miller factor of real Qwen3-0.6B weights; `rand` is the same charge at the random-bit control's "
             "factor; `real - rand` is their difference.")
    L.append("")
    L.append("| link | flow | (a) bare | (b) + ESD | (c) + timing at m_D | (d) int8: m_E / pJ | (d) bf16: m_E / pJ "
             "| rand (int8 / bf16 m_E) | real - rand (int8 / bf16, pJ) | final int8 x bare |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in res["arms"]:
        s = r["steps"]
        d = s["d_data"]
        a = s["a_bare"]["pj_per_bit"]

        def cell(fmt: str) -> str:
            v = d[fmt]
            txt = f"{v['m_e']:.3f} / {_f(v['pj_per_bit'], 4)}"
            return txt if v.get("applies", True) else f"({txt}, not applied)"
        L.append(f"| {r['label']} | {r['flow']} | {_f(a, 4)} | {_f(s['b_esd']['pj_per_bit'], 4)} | "
                 f"{_f(s['c_timing']['pj_per_bit'], 4)} (m_D {r['miller_delay']:g}) | {cell('int8')} | {cell('bf16')} | "
                 f"{d['int8']['m_e_random_control']:.3f} / {d['bf16']['m_e_random_control']:.3f} | "
                 f"{d['int8']['pj_per_bit_real_minus_random']:+.2e} / {d['bf16']['pj_per_bit_real_minus_random']:+.2e} | "
                 f"{final_pj(r) / a:.2f} |")
    L.append("")
    L.append("**Delay, rate and area.** Delay is the meet-clock design's (50 % to 50 %, analytical). Max rate is the "
             "delay-optimal sizing of the same channel. Every arm meets the clock at every step unless the lane rate "
             "says otherwise.")
    L.append("")
    L.append("| link | flow | delay a / b / c (ps) | lane rate c (Gb/s) | max rate a / b / c (Gb/s) | lane area a / c (um^2) |")
    L.append("|---|---|---|---|---|---|")
    for r in res["arms"]:
        s = r["steps"]
        a, b, c = s["a_bare"], s["b_esd"], s["c_timing"]
        L.append(f"| {r['label']} | {r['flow']} | {_f(a['delay_ps'])} / {_f(b['delay_ps'])} / {_f(c['delay_ps'])} | "
                 f"{_f(c['lane_rate_gbps'])} | {_f(a['max_rate_gbps'])} / {_f(b['max_rate_gbps'])} / "
                 f"{_f(c['max_rate_gbps'])} | {_f(a['lane_area_um2'])} / {_f(c['lane_area_um2'])} |")
    L.append("")
    L.append("**(e) Power delivery and where the energy dissipates.** P/G share: static power/ground pads at the pad "
             f"pitch for the reference tile's peak load ({res['pdn']['w_per_mm2']:.3g} W/mm^2) and a static collapse "
             f"budget of {res['pdn']['ir_budget_frac'] * 100:g} % of Vdd. The attachment-face bound is the smaller of "
             "the available data-site density and the I/O-cell density, times lane rate. IR: the step-(c) link re-derived "
             "(meet-clock) at Vdd minus the static supply collapse; its energy is not credited (the table keeps the "
             "nominal-Vdd energy). Die split at step (b) sizing (TX die / RX die / "
             "interposer; the bond's own loss half to each die).")
    L.append("")
    L.append("| link | flow | P/G share | source | payload Tb/s/mm^2 (no ESD area) | static collapse (mV) | "
             "IR: Vdd (V), max rate (Gb/s, change), lane rate, face Tb/s/mm^2 | TX / RX / interposer |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in res["arms"]:
        e = r["steps"]["e_pdn"]
        ds = r["die_split"]["esd_sizing_miller_link"]
        src = "checked against pdn.json" if "pdn_json_pg_site_fraction" in e else "re-derived"
        L.append(f"| {r['label']} | {r['flow']} | {e['pg_site_fraction'] * 100:.3g} % | {src} | "
                 f"{_f(e['payload_tbps_per_mm2'])} ({_f(e['payload_tbps_per_mm2_without_esd_area'])}) | "
                 f"{e['static_collapse_v'] * 1e3:.1f} | {e['ir']['vdd_v']:.4f}, {_f(e['ir']['max_rate_gbps'])} "
                 f"({_pct(e['ir']['max_rate_vs_nominal'])}), {_f(e['ir']['lane_rate_gbps'])}, {_f(e['ir']['payload_tbps_per_mm2'])} | {ds['tx_die'] * 100:.0f} / {ds['rx_die'] * 100:.0f} / "
                 f"{ds['interposer'] * 100:.0f} % |")
    ir = [r["steps"]["e_pdn"]["ir"]["max_rate_vs_nominal"] for r in res["arms"]]
    met = sum(r["steps"]["e_pdn"]["ir"]["lane_rate_gbps"] >= r["steps"]["c_timing"]["lane_rate_gbps"]
              for r in res["arms"])
    L.append("")
    L.append(f"Static IR (worst point of the pad cell, static only, first droop not included): max rate changes by "
             f"{_pct(min(ir))} to {_pct(max(ir))}; the re-sized link keeps its nominal lane rate in {met} of "
             f"{len(ir)} arms.")
    L.append("")
    L.append("**What dominates** (energy terms relative to the bare link and binding attachment-face density bound).")
    L.append("")
    for r in res["arms"]:
        dm = r["dominant"]
        terms = ", ".join(f"{k} {_pct(v)}" for k, v in dm["energy_terms_rel"].items())
        L.append(f"- {r['label']}, {r['flow']}: energy dominated by **{dm['energy']}** ({terms}); density limited by "
                 f"**{dm['density']}**.")
    sw = max(abs(x["die_split"]["worst_miller_sizing_and_energy"][k] - x["die_split"]["esd_sizing_miller_link"][k])
             for x in res["arms"] for k in ("tx_die", "rx_die", "interposer"))
    L.append("")
    L.append(f"Die split at the worst-Miller sizing (energy also at that factor) differs from the column above by at "
             f"most {sw * 100:.1f} percentage points in any arm (`die_split` in the JSON).")
    cf = res["catalog_data_fraction"]
    L.append("")
    L.append("Fabric catalog payload share of a bond attachment's sites, declared vs the static P/G bound: "
             + "; ".join(f"`{k}` ({v['pitch_um']:g} um) {v['declared']:g} vs {v['pdn_max']:.4f}" for k, v in cf.items())
             + ".")
    return "\n".join(L)


def write_docs(res: Mapping[str, Any], path: Path = DOC_PATH) -> None:
    txt = path.read_text()
    i, j = txt.index(DOC_BEGIN), txt.index(DOC_END)
    path.write_text(txt[:i + len(DOC_BEGIN)] + "\n" + render(res) + "\n" + txt[j:])


def doc_block(path: Path = DOC_PATH) -> str:
    txt = path.read_text()
    return txt[txt.index(DOC_BEGIN) + len(DOC_BEGIN):txt.index(DOC_END)].strip("\n")


FIG_DIR = REPO / "docs" / "figures" / "interconnect"


def attachment_label(row: Mapping[str, Any]) -> str:
    kind = row["kind"]
    if kind == "interposer_25d":
        return f"Interposer RDL {row['length_mm']:g} mm"
    pitch = f"{row['pitch_um']:g} µm"
    if kind == "serdes":
        return f"Hybrid-bond SerDes {row['mux_ratio']}:1, {pitch}"
    medium = {"hybrid_bond_3d": "Hybrid bond", "microbump_3d": "Microbump"}[kind]
    return f"{medium} {pitch}"


def write_figures(res: Mapping[str, Any], out: Path = FIG_DIR) -> List[Path]:
    """The energy stack of every arm as a dot plot (one row per arm, one marker per step), SVG with its takeaway
    as the title; drawn from the same JSON as the tables."""
    from noblewoods.derivations.figure_style import SERIES, TEXT, save, style, subplots

    with style():
        arms_ = res["arms"]
        labels = [f"{attachment_label(r)}  ({r['flow']})" for r in arms_]
        y = list(range(len(arms_)))[::-1]
        fig, ax = subplots(figsize=(7.0, 0.32 * len(arms_) + 1.4))
        steps = [("a_bare", "(a) bare", SERIES[0], "o"), ("b_esd", "(b) + ESD", SERIES[1], "s"),
                 ("c_timing", "(c) + timing at worst Miller", SERIES[2], "^")]
        for key, name, col, mk in steps:
            ax.plot([r["steps"][key]["pj_per_bit"] for r in arms_], y, mk, color=col, label=name, ms=6)
        ax.plot([final_pj(r) for r in arms_], y, "|", color=TEXT, ms=12, mew=2, label="(d) at int8 data's Miller factor")
        ax.set_xscale("log")
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_xlabel("pJ per bit")
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=2)
        hb = [r for r in arms_ if r["kind"] == "hybrid_bond_3d" and r["esd_target"] != "none"]
        worst = max(r["steps"]["b_esd"]["pj_per_bit"] / r["steps"]["a_bare"]["pj_per_bit"] for r in hb) if hb else 0
        ax.set_title(f"On a hybrid bond the ESD cell, not the bond, sets the energy: up to {worst:.1f}x the bare lane",
                     loc="left", color=TEXT)
        return [save(fig, "energy_stack", out)]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(JSON_PATH))
    ap.add_argument("--write-docs", action="store_true", help="regenerate the tables of docs/sections/INTERCONNECT.md")
    ap.add_argument("--docs-only", action="store_true", help="regenerate the doc tables from the existing JSON")
    a = ap.parse_args(argv)
    if a.docs_only:
        res = json.loads(Path(a.out).read_text())
    else:
        res = esd_links._round(build())
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    if a.write_docs or a.docs_only:
        write_docs(res)
        write_figures(res)
    print(render(res))


if __name__ == "__main__":
    main()

"""Build data/packaging/technologies.json: the published table (from data/packaging/sources_read.json, every entry a
verbatim quote from a source read on 2026-12-20) and the nominal link geometry and thermal stack our physics uses,
each value with its badge (published / assumption) and basis.

usage: build_table.py   (rewrites data/packaging/technologies.json)
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data/packaging/sources_read.json"
OUT = REPO / "data/packaging/technologies.json"

FC = "data/fastercap materials table"


def P(value, unit, basis):
    return {"value": value, "unit": unit, "badge": "published", "basis": basis}


def A(value, unit, basis):
    return {"value": value, "unit": unit, "badge": "assumption", "basis": basis}


ESD_FINE = ("docs/ESD.md and the packaging designs: JEDEC JEP196 5 V CDM for chip-on-wafer bonds at or below 10 um pitch")
ESD_COARSE = ("docs/ESD.md and the packaging designs: 30 V CDM trial target from JEDEC JEP196 assembly guidance; "
              "range 5-250 V")
UNDERFILL_FP = ("underfill eps_r 3.29, data/fastercap/microbump.json materials 'underfill_fp4531' (sourced there)")
UNDERFILL_Z = ("underfill eps_r 3.74, data/fastercap/microbump.json materials 'underfill_zheng': Zheng (2023) Table 6.2")
SIO2 = "SiO2 eps_r 3.9: Hou et al., IEEE IRPS 2022, Sec. III (data/fastercap materials)"

TECH = {
    "organic_c4": dict(
        name="Organic laminate substrate, flip-chip C4 bumps (UCIe standard package)",
        contact="bump",
        what_it_is=("Dies are flipped onto an organic build-up laminate (glass-fibre core, polymer build-up layers, "
                    "plated copper traces) through solder C4 bumps. Die-to-die wires are substrate traces: wide and "
                    "thick, so low resistance, but at a coarse pitch, so few wires per mm of die edge, and with a "
                    "large capacitance per wire because the trace and its pads are big. It is the cheap, large, "
                    "mature option; the bump pitch limits how many signals leave each mm of edge."),
        link_geometry=dict(
            bond_pitch_um=P(130, "um", "AIB white paper (Kehlet 2018): standard flip-chip bumps 'spaced 130 or 150 "
                                       "microns apart'; UCIe 2.0 slides: UCIe-S bump pitch 100-130 um"),
            bump_height_um=A(65, "um", "half the pitch (the aspect of the Zheng 2023 microbump benchmark, 25 um at "
                                       "50 um); range 50-90 um"),
            underfill_eps_r=A(3.29, "", UNDERFILL_FP + "; a C4 underfill, not measured for this bump"),
            wire_width_um=P(10.5, "um", "Kyocera FCBGA brochure: 'Fine pattern L/S=9 um/12 um' (pitch 21 um); "
                                        "solved with space = width at the same 21 um pitch"),
            wire_thickness_um=A(15, "um", "build-up copper trace thickness, not found in a read source; range 10-20"),
            wire_height_um=A(30, "um", "build-up dielectric between the trace and its reference plane, not found; "
                                       "range 20-35"),
            wire_eps_r=A(3.3, "", "build-up film (ABF-class) permittivity, not found in a read source; range 3.0-3.5"),
            routing_layers=A(2, "layers", "signal layers given to die-to-die routing out of the published "
                                          "'10L/side build-up' (Kyocera); range 1-4"),
            channel_mm=P(15, "mm", "Melek et al., JSSC 2026: UCIe-SP 'measured for 5, 15, and 25 mm channel "
                                   "lengths' (the middle one)"),
            bump_field_depth_mm=A(1.0, "mm", "depth of the die-to-die bump field behind the edge; range 0.5-2"),
            esd_cdm_v=A(30, "V", ESD_COARSE),
        ),
        thermal_stack=[
            dict(layer="substrate", thickness_um=A(1000, "um", "laminate core plus build-up; range 400-1600"),
                 material=A("not characterized", "", "organic laminate conductivity not in physical/hotspot/"
                                                      "materials.yaml; below the die, so a secondary path")),
            dict(layer="c4_underfill", thickness_um=A(65, "um", "the bump height above"),
                 material=P("underfill", "", "physical/hotspot/materials.yaml underfill (0.5 W/m-K, CoolTherm)")),
            dict(layer="dies", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "Shin-Etsu X-23-7921-5 bond line 25 um (materials.yaml)"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
    "si_interposer": dict(
        name="Passive silicon interposer (CoWoS-S class)",
        contact="bump",
        what_it_is=("A slab of silicon, processed like the back end of a chip, carries a few layers of "
                    "sub-micron damascene copper wires in oxide and through-silicon vias down to an organic "
                    "substrate. Dies sit on it side by side on microbumps. Fine wires give many signals per mm of "
                    "edge and small pads, but the thin narrow wires are resistive and the area is capped by "
                    "lithography: larger than one reticle only by stitching exposures."),
        link_geometry=dict(
            bond_pitch_um=P(45, "um", "UCIe 2.0 slides: UCIe-A bump pitch 25-55 um (45 inside it, the pitch of the "
                                      "catalog cache_bridge from UCIe 1.1 Table 5-1); Samsung HBM2 55 um"),
            bump_height_um=A(25, "um", "the Zheng (2023) Table 6.1 benchmark stand-off (2 x 10 um Cu + 5 um solder) "
                                       "of the repository's microbump table"),
            underfill_eps_r=A(3.74, "", UNDERFILL_Z),
            wire_width_um=P(0.5, "um", "data/fastercap/interposer_rdl.json source: review table (Polymers 2023, "
                                       "Table 1) 'TSMC CoWoS ... SiO2 4 >2 0.5/0.5'; CoWoS-S5 abstract: "
                                       "'sub-micron Cu interconnect'"),
            wire_thickness_um=P(1.0, "um", "Zhang et al., Appl. Phys. Rev. 2015: '1 um thick M1 to M4 Cu lines' "
                                           "(data/fastercap/interposer_rdl.json source)"),
            wire_height_um=A(1.0, "um", "inter-layer oxide under the line; range 1-2 (Lannon ECTC 2012: 2 um)"),
            wire_eps_r=P(3.9, "", SIO2),
            routing_layers=A(2, "layers", "signal layers out of the published 5 (CoWoS-S5 abstract: '5 layers of "
                                          "sub-micron Cu interconnect'); range 2-4"),
            channel_mm=P(2, "mm", "UCIe advanced-package reach of at most 2 mm (UCIe Hot Chips 2023 tutorial, "
                                  "cited in examples/design/packaging/chiplets_4x.yaml)"),
            bump_field_depth_mm=A(1.2, "mm", "the 45 nm technology preset's interposer shoreline_depth_um 1200 "
                                             "(silicon/presets/45nm_ptm.yaml); range 0.5-2.5"),
            esd_cdm_v=A(30, "V", ESD_COARSE),
        ),
        thermal_stack=[
            dict(layer="interposer", thickness_um=A(100, "um", "CoWoS-S interposer thickness not published in the "
                                                              "abstracts read (searched); physical/hotspot/stacks/"
                                                              "example_25d_hbm.yaml uses 100 um; range 50-200"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="ubump_underfill", thickness_um=A(25, "um", "the bump height above"),
                 material=P("underfill", "", "physical/hotspot/materials.yaml")),
            dict(layer="dies", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "Shin-Etsu X-23-7921-5 bond line 25 um (materials.yaml)"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
    "rdl_interposer": dict(
        name="Organic RDL interposer / fan-out (CoWoS-R, InFO class)",
        contact="bump",
        what_it_is=("Instead of a silicon slab, several layers of polymer (polyimide) with plated copper "
                    "redistribution lines are built on a carrier and then the dies are attached on microbumps. The "
                    "lines are coarser than silicon interposer wires (about 2 um) but thicker, so less resistive; "
                    "the polymer has a lower permittivity than oxide; the size is not limited by one reticle the "
                    "same way, and there are no TSVs."),
        link_geometry=dict(
            bond_pitch_um=P(40, "um", "TSMC InFO page (via search text): 'minimum 40um I/O pitch'; inside UCIe-A "
                                      "25-55 um"),
            bump_height_um=A(25, "um", "the Zheng (2023) benchmark stand-off, as for the silicon interposer"),
            underfill_eps_r=A(3.74, "", UNDERFILL_Z),
            wire_width_um=P(2.0, "um", "CoWoS-R reliability abstract (2021): 'minimum line width/spacing of 2/2 um'; "
                                       "InFO_oS (2021): '2/2um RDL line width/space'"),
            wire_thickness_um=P(3.0, "um", "Liang et al., TCPMT 2020: '2-/2um line/spacing Cu RDLs, 3um in "
                                           "thickness ... embedded in polyimide' (data/fastercap/interposer_rdl.json)"),
            wire_height_um=A(5.0, "um", "polyimide between the line and its reference layer; range 3-7"),
            wire_eps_r=A(3.2, "", "polyimide permittivity; the table material polyimide_pi2610 is the sourced "
                                  "alternative; range 2.9-3.5"),
            routing_layers=A(2, "layers", "signal layers out of the published four (CoWoS-R 'Four RDL') to five "
                                          "(InFO_oS '5 layers of RDLs'); range 2-4"),
            channel_mm=P(2, "mm", "UCIe advanced-package reach of at most 2 mm, as for the silicon interposer"),
            bump_field_depth_mm=A(1.2, "mm", "as for the silicon interposer"),
            esd_cdm_v=A(30, "V", ESD_COARSE),
        ),
        thermal_stack=[
            dict(layer="rdl_interposer", thickness_um=A(30, "um", "four to five RDL layers of a few um each plus "
                                                                  "dielectric; range 20-60"),
                 material=A("not characterized", "", "polyimide/Cu composite conductivity not in materials.yaml")),
            dict(layer="ubump_underfill", thickness_um=A(25, "um", "the bump height above"),
                 material=P("underfill", "", "physical/hotspot/materials.yaml")),
            dict(layer="dies", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "materials.yaml tim_grease bond line"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
    "si_bridge": dict(
        name="Local silicon bridge in an organic substrate (EMIB / CoWoS-L class)",
        contact="bump",
        what_it_is=("A small piece of silicon with fine wires is embedded in the organic substrate (EMIB) or in a "
                    "reconstituted interposer (CoWoS-L) only under the edges where two dies meet. The dies use fine "
                    "microbumps over the bridge and coarse bumps elsewhere. Wire density is that of silicon where "
                    "it matters, without paying for a full silicon interposer or its reticle limit."),
        link_geometry=dict(
            bond_pitch_um=P(55, "um", "IFTLE 324 (Stratix 10 MX EMIB): '55 micron micro-bumps'; AIB white paper: "
                                      "'Common microbump pitch in the industry is 55 um'"),
            bump_height_um=A(25, "um", "the Zheng (2023) benchmark stand-off"),
            underfill_eps_r=A(3.74, "", UNDERFILL_Z),
            wire_width_um=P(2.0, "um", "IFTLE 324: EMIB 'fine pitch interconnect (~2um L/S)' (secondary article on "
                                       "Mahajan ECTC 2016)"),
            wire_thickness_um=A(1.0, "um", "as the silicon interposer's 1 um BEOL-class lines; range 1-2"),
            wire_height_um=A(2.0, "um", "Lannon ECTC 2012 '2 um oxide interlayer dielectric'; range 1-3"),
            wire_eps_r=P(3.9, "", SIO2),
            routing_layers=A(2, "layers", "bridge signal layers, not found; range 2-4"),
            channel_mm=A(2, "mm", "bridge span between two dies; UCIe-A reach 2 mm is the ceiling; range 1-3"),
            bump_field_depth_mm=A(1.2, "mm", "as for the silicon interposer"),
            esd_cdm_v=A(30, "V", ESD_COARSE),
        ),
        thermal_stack=[
            dict(layer="substrate_with_bridge", thickness_um=A(1000, "um", "organic laminate; the bridge is < 75 um "
                                                                          "(IFTLE 324) inside it"),
                 material=A("not characterized", "", "organic laminate conductivity not in materials.yaml")),
            dict(layer="ubump_underfill", thickness_um=A(25, "um", "the bump height above"),
                 material=P("underfill", "", "physical/hotspot/materials.yaml")),
            dict(layer="dies", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "materials.yaml tim_grease bond line"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
    "microbump_f2f": dict(
        name="Microbump face-to-face 3D stack (Foveros class; HBM microbumps)",
        contact="bump",
        what_it_is=("One die is stacked on another, face to face, through solder-capped copper pillars and "
                    "underfill. There is no lateral wire: a signal crosses one bump. Density is per mm^2 of overlap "
                    "rather than per mm of edge. The bottom die needs TSVs to reach the package, and the top die's "
                    "heat has to cross the bottom die's interface or the bottom die's heat the top die."),
        link_geometry=dict(
            bond_pitch_um=P(36, "um", "Intel Foveros Direct brief (2025): 'Foveros (S/R) 2.5D ... 36 um microbump "
                                      "interconnects'; IFTLE 407: leading-edge microbumps '30-40um'"),
            bump_height_um=P(13, "um", "Chen et al., Trans. JIEP 2020 Table 1: 30 um pitch, 'Cu/Sn-2.5Ag (5/8)' "
                                       "(data/fastercap/microbump.json)"),
            underfill_eps_r=A(3.29, "", UNDERFILL_FP),
            esd_cdm_v=A(30, "V", ESD_COARSE),
        ),
        thermal_stack=[
            dict(layer="bottom_die", thickness_um=A(100, "um", "a die below another die is thinned for its TSVs; 100 um assumed, not from a read source; replace with the stack drawing; range 50-150 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="ubump_underfill", thickness_um=P(13, "um", "the bump height above"),
                 material=P("underfill", "", "physical/hotspot/materials.yaml")),
            dict(layer="top_die", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "materials.yaml tim_grease bond line"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
    "hybrid_bond": dict(
        name="Cu-Cu hybrid bonding (SoIC / Foveros Direct class)",
        contact="hybrid_bond",
        what_it_is=("The two dies' top copper pads and the dielectric around them are polished flat and bonded "
                    "directly, oxide to oxide and copper to copper, with no solder and no underfill. Pitches fall to "
                    "a few um, so the contact is a pad of a few um^2 with femtofarad capacitance, and the bond "
                    "layer conducts heat far better than an underfilled bump field."),
        link_geometry=dict(
            bond_pitch_um=P(9, "um", "UCIe 2.0 white paper: UCIe-3D 'very fine pitches (9 um down to approximately "
                                     "1 um)'; SoIC (ECTC 2019): 'The bond pitch starts from sub-10 um rule'"),
            pad_thickness_um=P(1.0, "um", "Zheng (2023) Sec. 6.3.3 'The single I/O height (hCuP) ... 1 um' "
                                          "(data/fastercap/hybrid_bond.json)"),
            bond_dielectric_eps_r=P(4.9, "", "SiCN bonding interface, Hou et al., IRPS 2022 'k = 4.9' (the 45 nm "
                                             "technology preset's choice; SiO2 3.9 is the lower bound)"),
            esd_cdm_v=A(5, "V", ESD_FINE),
        ),
        thermal_stack=[
            dict(layer="bottom_die", thickness_um=A(100, "um", "a die below another die is thinned for its TSVs; 100 um assumed, not from a read source; replace with the stack drawing; range 20-150 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="bond", thickness_um=P(2.0, "um", "two 1 um pads (Zheng 2023), the bond layer"),
                 material=P("hybrid_bond", "", "physical/hotspot/materials.yaml hybrid_bond (Cu pads in SiO2)")),
            dict(layer="top_die", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "materials.yaml tim_grease bond line"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
    "wafer_scale": dict(
        name="Wafer-scale integration (Si-IF; Cerebras WSE, InFO_SoW)",
        contact="bump",
        what_it_is=("The whole wafer is the package: either one wafer of identical dies whose wires continue "
                    "across the scribe lines (Cerebras), or bare dies bonded at fine pitch onto a passive silicon "
                    "wafer with a few layers of wires (Si-IF). Links between neighbours are a few hundred um long "
                    "on silicon, so they are short, dense and cheap per bit; the limits move to yield, power "
                    "delivery through the wafer and cooling a wafer's worth of power."),
        link_geometry=dict(
            bond_pitch_um=P(10, "um", "Si-IF (Power Delivery for Ultra-Large-Scale Applications on Si-IF, 2022, "
                                      "Table I): 'Cu pillar diameter/height/pitch 5/5/10 um'"),
            bump_height_um=P(5, "um", "same Table I: pillar height 5 um"),
            underfill_eps_r=A(3.9, "", "no underfill on Si-IF; the gap is taken as SiO2-like (eps_r 3.9) as an "
                                       "upper bound; vacuum 1.0 is the lower bound"),
            wire_width_um=P(2.0, "um", "same Table I: 'Interconnect width/thickness/pitch 2/2/4 um'"),
            wire_thickness_um=P(2.0, "um", "same Table I"),
            wire_height_um=A(2.0, "um", "dielectric to the reference layer below; range 1-3"),
            wire_eps_r=P(3.9, "", SIO2),
            routing_layers=P(2, "layers", "same Table I: 'Number of interconnect layers 2-4' (the low end)"),
            channel_mm=P(0.5, "mm", "Si-IF electrical characterization (2018): 'short links on Si-IF (<= 500 um)'"),
            bump_field_depth_mm=A(0.5, "mm", "I/O field depth at the dielet edge; range 0.2-1"),
            esd_cdm_v=A(5, "V", ESD_FINE),
        ),
        thermal_stack=[
            dict(layer="si_if_wafer", thickness_um=P(500, "um", "Si-IF Table I: 'Si substrate diameter/thickness "
                                                                "300/0.5 mm'"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="pillar_gap", thickness_um=P(5, "um", "pillar height 5 um (Table I)"),
                 material=A("underfill", "", "gap fill not stated; underfill (0.5 W/m-K) as the conservative case")),
            dict(layer="dies", thickness_um=A(775, "um", "an unthinned die faces the TIM; 775 um for a 300 mm wafer is assumed, not from a read source; replace with the package drawing; range 100-775 um"),
                 material=P("silicon", "", "physical/hotspot/materials.yaml")),
            dict(layer="tim1", thickness_um=P(25, "um", "materials.yaml tim_grease bond line"),
                 material=P("tim_grease", "", "physical/hotspot/materials.yaml")),
        ],
    ),
}

MM22 = ("Micromachines 13(7):1070 (2022), 'A Novel Interposer Channel Structure with Vertical Tabbed Vias ...' "
        "(https://pmc.ncbi.nlm.nih.gov/articles/PMC9319913/), Table 1: 'Width of channel 3 um', 'Space of channel 3 um', "
        "'Height of RDL layer 1 um', 'Height of SiO2 layer 1 um', 'Relative permittivity of SiO2 4.1', 'Length of "
        "channel 5 mm'; Sec. 2: 'it is possible to manufacture a relatively wide channel with a width of at least 2 um "
        "or more' (an HBM interposer channel used for signal-integrity design, not a TSMC production cross-section, "
        "which no source read gives; data/packaging/gaps_sources_read.json)")
TECH["si_interposer_hbm"] = copy.deepcopy(TECH["si_interposer"])
TECH["si_interposer_hbm"].update(
    name="Passive silicon interposer, HBM routing lines (CoWoS-S class, 3/3 um)",
    what_it_is=("The silicon interposer with the wider lines an HBM channel is routed on: 3 um lines and spaces, 1 um "
                "thick over 1 um of oxide, instead of the sub-micron minimum. Six times less resistance per mm than the "
                "0.5 um line, more capacitance, and a third of the tracks per mm."))
TECH["si_interposer_hbm"]["link_geometry"].update(
    wire_width_um=P(3.0, "um", MM22), wire_thickness_um=P(1.0, "um", MM22), wire_height_um=P(1.0, "um", MM22),
    wire_eps_r=P(4.1, "", MM22), channel_mm=P(5.0, "mm", MM22 + " (the longest HBM interposer channel)"))
SRC_ALIAS = {"si_interposer_hbm": "si_interposer"}
TECH["organic_c4"]["power_delivery_grid"] = P(
    "data/pdn/nangate45_c4_thick_top_grid.yaml", "",
    "Zhang et al., WEED 2012, Table 3: a 5 um thick, 6 um wide top metal at 30 um pitch for C4 power delivery (the "
    "ORFS NanGate45 grid alone misses the static IR budget at 130 um bump pitch); docs/results/packaging_gaps.md")

HEADLINE = ("bump_pitch", "io_density", "wire_line_space_layers", "max_size", "energy_pj_per_bit", "latency",
            "thermal", "power_delivery", "cost")


def main():
    src = json.loads(SRC.read_text())
    out = {"schema": "vlsr.packaging.technologies/1",
           "description": ("Packaging technologies: published values (each a verbatim quote from a source read "
                           "2026-12-20, data/packaging/sources_read.json; quote_verified false where the quote came "
                           "from search-result text or a PDF whose extraction differs) and the nominal link geometry "
                           "and thermal stack our physics uses (badge published or assumption)."),
           "method": src.get("method_notes"),
           "technologies": {}}
    for key, t in TECH.items():
        pub = {}
        for field in HEADLINE:
            rows = src["technologies"].get(SRC_ALIAS.get(key, key), {}).get(field) or []
            if not rows:
                nf = {k.split(".", 1)[1]: v for k, v in src["not_found"].items() if k.startswith(key + ".")}
                pub[field] = {"value": None, "status": "not published",
                              "searched": next((v for k, v in nf.items() if k.startswith(field)), "no entry")}
                continue
            entries = [dict(r, quote_verified="CAVEAT" not in (r.get("notes") or "")) for r in rows]
            numeric = [e for e in entries if isinstance(e.get("value"), (int, float, list)) or (
                isinstance(e.get("value"), str) and e["value"].strip()
                and not e["value"].lower().startswith(("qualitative", "not "))
                and any(ch.isdigit() for ch in e["value"]))]
            nums = [e for e in numeric if not isinstance(e["value"], str)]
            head = next((e for e in nums if e["quote_verified"]),
                        next((e for e in numeric if e["quote_verified"]), numeric[0] if numeric else entries[0]))
            pub[field] = {"value": head.get("value") if numeric else None, "unit": head.get("unit"),
                          "status": "published" if numeric else "qualitative only",
                          "headline": head, "all": entries}
        for k, v in src["not_found"].items():
            if k.startswith(key + "."):
                pub.setdefault("_not_found", {})[k.split(".", 1)[1]] = v
        out["technologies"][key] = {**t, "published": pub}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

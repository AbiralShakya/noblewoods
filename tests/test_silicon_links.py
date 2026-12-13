"""characterize_link: physically sane, monotonic, validated parameters, no silent fallbacks (fast, no ngspice)."""

import dataclasses
import math

import pytest

from noblewoods.spec import LinkModel, hardware_from_dict
from silicon.links import characterize_link, characterize_link_detailed, crowbar_pj, optimal_stage_effort
from silicon.tech import ELMORE, card_available, load_tech, preset_names

TECHS = ("45nm_freepdk45_vtl", "45nm_ptm", "22nm_ptm", "45nm_legacy")


def E(tech="45nm_ptm", **kw) -> float:
    return characterize_link("x", tech, **kw).energy_pj_per_bit


def test_presets_ship_and_are_calibrated():
    assert set(TECHS) <= set(preset_names())
    for t in TECHS:
        s = load_tech(t)
        assert s.units.source.startswith("spice:"), t          # FO4 & friends measured, not typed in
        assert s.units.fit_rms_rel["alpha_power_fo4"] < 0.03, t
        assert s.card.sha256                                    # every card is pinned by its hash
        if card_available(s.card.files):                        # PTM cards are fetched, not shipped
            assert s.card.text()                                # present -> matches its hash
    assert "origin unknown" in load_tech("45nm_legacy").card.label
    assert "PTM" in load_tech("45nm_ptm").card.label and "PTM" in load_tech("22nm_ptm").card.label
    assert "FreePDK45" in load_tech("45nm_freepdk45_vtl").card.label


def test_default_45nm_is_the_freepdk45_vtl_node_matching_nangate45():
    t = load_tech("45nm")
    assert t.name == "45nm_freepdk45_vtl" and t.vdd_nom == 1.1
    assert (t.card.nmos, t.card.pmos) == ("NMOS_VTL", "PMOS_VTL")
    assert (t.unit_inv.wn_um, t.unit_inv.wp_um, t.unit_inv.l_um) == (0.415, 0.63, 0.05)     # NanGate45 INV_X1
    # cross-check card vs library: the measured INV_X1 input capacitance vs NanGate's Liberty value 1.7002 fF
    assert t.units.c_in_ff == pytest.approx(1.7002, rel=0.10)
    # process corners are the PDK's own corner cards, included instead of the nominal ones (structural)
    assert all("_ss.inc" in f for f in t.corner("SS").card_paths)


def test_second_node_trends_are_physical():
    t45, t22 = load_tech("45nm_ptm"), load_tech("22nm_ptm")
    assert t22.units.fo4_ps < t45.units.fo4_ps                  # smaller node is faster
    assert t22.units.c_in_ff < t45.units.c_in_ff                # and has smaller gates
    assert t22.vdd_nom < t45.vdd_nom
    # the same bond and the same interposer cost less energy per bit at the lower-voltage node
    for kw in (dict(kind="hybrid_bond_3d", pitch_um=4.0), dict(kind="interposer_25d", length_mm=4.0)):
        assert E("22nm_ptm", **kw) < E("45nm_ptm", **kw)
    assert t22.timing.clock_ghz > t45.timing.clock_ghz


@pytest.mark.parametrize("tech", TECHS)
@pytest.mark.parametrize("sizing", ["meet_clock", "delay_optimal"])
def test_wire_energy_and_delay_grow_with_length(tech, sizing):
    lay = load_tech(tech).roles["semi_global"]
    lens = [0.05, 0.2, 0.5, 1, 2, 3, 5, 8]
    links = [characterize_link("w", tech, kind="wire_2d", layer=lay, length_mm=L, sizing=sizing) for L in lens]
    es = [l.energy_pj_per_bit for l in links]
    assert all(b > a for a, b in zip(es, es[1:])), es
    if sizing == "delay_optimal":
        ds = [l.latency_ns for l in links]
        assert all(b > a for a, b in zip(ds, ds[1:])), ds
    assert links[-1].lane_rate_gbps <= links[0].lane_rate_gbps


def test_meet_clock_runs_at_the_clock_when_it_can_and_saves_energy():
    t = load_tech("45nm_ptm")
    for L in (0.5, 1.0, 2.0):
        _, dm = characterize_link_detailed("w", t, kind="wire_2d", layer="M6", length_mm=L)
        _, dd = characterize_link_detailed("w", t, kind="wire_2d", layer="M6", length_mm=L, sizing="delay_optimal")
        assert dm.lane_rate_gbps == pytest.approx(t.timing.clock_ghz)
        assert dm.e_total_pj <= dd.e_total_pj


def test_energy_optimal_needs_and_respects_its_delay_budget():
    with pytest.raises(ValueError):
        characterize_link("w", "45nm_ptm", kind="wire_2d", layer="M6", length_mm=2.0, sizing="energy_optimal")
    _, dd = characterize_link_detailed("w", "45nm_ptm", kind="wire_2d", layer="M6", length_mm=5.0, sizing="delay_optimal")
    _, de = characterize_link_detailed("w", "45nm_ptm", kind="wire_2d", layer="M6", length_mm=5.0,
                                       sizing="energy_optimal", max_delay_penalty=0.2)
    assert de.e_total_pj < dd.e_total_pj and de.delay_ps <= 1.2 * dd.delay_ps + 1e-6


def test_repeater_sizing_depends_on_length():
    _, short = characterize_link_detailed("w", "45nm_ptm", kind="wire_2d", layer="M6", length_mm=0.05, sizing="delay_optimal")
    _, long_ = characterize_link_detailed("w", "45nm_ptm", kind="wire_2d", layer="M6", length_mm=5.0, sizing="delay_optimal")
    assert short.n_repeaters == 1 and long_.n_repeaters > 3
    assert short.repeater_size < 0.5 * long_.repeater_size      # no 38x driver on a 50 um wire


def test_stage_effort_is_the_logical_effort_optimum():
    for g in (0.0, 1.0, 2.0):
        rho = optimal_stage_effort(g)
        assert rho * (math.log(rho) - 1.0) == pytest.approx(g, abs=1e-9)
    assert optimal_stage_effort(0.0) == pytest.approx(math.e)


def test_bond_energy_falls_with_pitch_and_vdd():
    pitches = [20.0, 15.0, 10.0, 6.0, 4.0]
    for tech in TECHS:
        es = [E(tech, kind="hybrid_bond_3d", pitch_um=p) for p in pitches]
        assert all(b < a for a, b in zip(es, es[1:])), (tech, es)
    t = load_tech("45nm_ptm")
    vlo = t.units.fit_vdd_min
    for kind, kw in (("hybrid_bond_3d", {"pitch_um": 4.0}), ("microbump_3d", {"pitch_um": 50.0}),
                     ("wire_2d", {"length_mm": 2.0}), ("interposer_25d", {"length_mm": 2.0})):
        assert E(kind=kind, vdd=vlo, **kw) < E(kind=kind, vdd=1.0, **kw), kind


def test_legacy_bond_model_rises_below_4um_because_of_its_coupling_term():
    """Documented limitation of the uncited earlier bond model (kept in 45nm_legacy): C_axial = 0.35 + 0.9/p fF grows
    at fine pitch. The FasterCap field solution used by the PTM-based presets falls with pitch all the way down."""
    leg = load_tech("45nm_legacy")
    c = {p: leg.hybrid_bond.parasitics(p).c_total_quiet_ff for p in (1.0, 4.0)}
    assert c[1.0] > c[4.0]
    assert E("45nm_legacy", kind="hybrid_bond_3d", pitch_um=1.0) > E("45nm_legacy", kind="hybrid_bond_3d", pitch_um=4.0)
    fc = load_tech("45nm_ptm")
    pitches = [20.0, 10.0, 4.0, 2.0, 1.0]
    cs = [fc.hybrid_bond.parasitics(p).c_total_quiet_ff for p in pitches]
    assert all(b < a for a, b in zip(cs, cs[1:])), cs
    assert cs[pitches.index(4.0)] == pytest.approx(1.6817, rel=1e-3)          # FasterCap stack, SiCN, 4 um
    es = [E("45nm_ptm", kind="hybrid_bond_3d", pitch_um=p) for p in pitches]
    assert all(b < a for a, b in zip(es, es[1:])), es


def test_microbump_costs_more_than_hybrid_bond_and_interposer_more_than_both():
    hb = E(kind="hybrid_bond_3d", pitch_um=10.0)
    mb = E(kind="microbump_3d", pitch_um=50.0)
    ip = E(kind="interposer_25d", length_mm=4.0)
    assert hb < mb < ip


def test_clocked_receiver_pays_clock_every_bit():
    _, d0 = characterize_link_detailed("s", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=4.0, receiver="strongarm", activity=0.0)
    _, d1 = characterize_link_detailed("s", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=4.0, receiver="strongarm", activity=1.0)
    assert d0.e_clock_pj > 0 and d0.e_clock_pj == d1.e_clock_pj
    assert d0.e_wire_pj == 0.0
    _, fs = characterize_link_detailed("f", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=4.0, activity=0.0)
    assert fs.e_clock_pj == 0.0 and fs.e_wire_pj == 0.0


def test_leakage_is_charged_over_the_real_bit_period():
    t = load_tech("45nm_legacy")   # leaky legacy card makes the effect visible
    for clock in (1.8, 0.9):
        _, d = characterize_link_detailed("a", t, kind="hybrid_bond_3d", pitch_um=4.0, clock_ghz=clock,
                                          sizing="delay_optimal")
        t_bit_ps = 1000.0 / d.lane_rate_gbps
        assert d.lane_rate_gbps == pytest.approx(clock)
        assert d.e_leak_pj == pytest.approx(d.p_leak_uw * t_bit_ps * 1e-6, rel=1e-9)   # P_leak x real bit period


def test_boundary_flops_add_energy_and_area():
    a = characterize_link("a", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=1.0)
    b = characterize_link("b", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=1.0, include_boundary_ff=True)
    assert b.energy_pj_per_bit > a.energy_pj_per_bit
    assert b.lane_area_um2 > a.lane_area_um2 >= 1.0


def test_serdes_bandwidth_is_per_physical_bond_and_rate_capped():
    t = load_tech("45nm_ptm")
    s = characterize_link("s", t, kind="serdes", pitch_um=4.0, mux_ratio=4)
    f = characterize_link("f", t, kind="hybrid_bond_3d", pitch_um=4.0)
    assert s.lane_rate_gbps <= 4 * t.timing.clock_ghz + 1e-9
    assert s.energy_pj_per_bit > f.energy_pj_per_bit                # the shift registers are paid for
    density = lambda l: l.lane_rate_gbps / l.lane_area_um2 / l.wires_per_bit
    assert density(s) <= 4.0 * density(f)                            # no 7.8x free lunch from per-lane area
    assert s.lane_area_um2 >= 2 * 4 * t.circuit("boundary_ff")["area_um2"]   # 2M flops at the bond site
    with pytest.raises(ValueError):
        characterize_link("s", t, kind="serdes", pitch_um=4.0)        # mux_ratio is required


def test_spice_only_receivers_refuse_analytical():
    for rx in ("hiraki95_cs", "zhang98_pd"):
        with pytest.raises(ValueError, match="calibrate='spice'"):
            characterize_link("z", "45nm_ptm", kind="wire_2d", length_mm=1.0, receiver=rx)


def test_lane_rate_limited_by_clock_and_margin():
    l1 = characterize_link("a", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=4.0, clock_ghz=1.0)
    assert l1.lane_rate_gbps == pytest.approx(1.0)
    _, a = characterize_link_detailed("a", "45nm_ptm", kind="wire_2d", length_mm=5.0, sizing="delay_optimal")
    _, b = characterize_link_detailed("a", "45nm_ptm", kind="wire_2d", length_mm=5.0, sizing="delay_optimal",
                                      clock_margin_ps=100.0)
    assert b.link_rate_gbps < a.link_rate_gbps


def test_vdd_outside_the_fit_range_raises():
    with pytest.raises(ValueError, match="outside the range"):
        characterize_link("x", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=4.0, vdd=0.4)


def test_derived_from_records_resolved_params_and_source_is_honest():
    l = characterize_link("bus", "45nm_legacy", kind="wire_2d", length_mm=3.0)
    assert l.derived_from["layer"] == load_tech("45nm_legacy").roles["semi_global"]
    assert l.derived_from["sizing"] == "meet_clock" and l.derived_from["tech"] == "45nm_legacy"
    assert "not SPICE-calibrated" in l.source and "origin unknown" in l.source


def test_unknown_geometry_is_not_invented():
    l, d = characterize_link_detailed("w", "22nm_ptm", kind="wire_2d", layer="routing", length_mm=1.0)
    assert l.lane_pitch_um == 0.0 and l.lane_area_um2 == 0.0 and any("no pitch" in n for n in d.notes)


@pytest.mark.parametrize("bad", [
    dict(kind="wire_2d", length_mm=1.0, signaling="serdes_4to1"),        # unknown parameter
    dict(kind="wire_2d", length_mm=1.0, receiver="serdes_4to1"),         # unknown receiver
    dict(kind="wire_2d", length_mm=1.0, layer="M99"),                    # unknown layer
    dict(kind="warp_drive", length_mm=1.0),                              # unknown kind
    dict(kind="hybrid_bond_3d"),                                         # missing pitch
    dict(kind="hybrid_bond_3d", pitch_um=30.0),                          # outside the hybrid-bond table
    dict(kind="microbump_3d", pitch_um=60.0),                            # outside the microbump table
    dict(kind="wire_2d", length_mm=1.0, max_delay_penalty=0.2),          # penalty without energy_optimal
    dict(kind="wire_2d", length_mm=1.0, calibrate="hspice"),
    dict(kind="wire_2d", length_mm=1.0, corner="SS_125C"),
])
def test_bad_parameters_raise(bad):
    with pytest.raises((ValueError, KeyError)):
        characterize_link("x", "45nm_ptm", **bad)


def test_tech_must_be_given():
    with pytest.raises(ValueError):
        characterize_link("x", "", kind="wire_2d", length_mm=1.0)


def test_yaml_derive_block_builds_links():
    hw = hardware_from_dict({
        "name": "t", "tech": "45nm_ptm",
        "compute": [{"name": "mxu", "kind": "systolic", "shape": [8, 8], "freq_ghz": 1.8, "macs_per_pe_per_cycle": {"fp8": 1}}],
        "links": {
            "bond": {"derive": {"kind": "hybrid_bond_3d", "pitch_um": 4.0, "vdd": 0.65}, "lanes": 4096},
            "bus": {"derive": {"kind": "wire_2d", "layer": "M8", "length_mm": 3.0}},
            "hbm": {"kind": "interposer_25d", "energy_pj_per_bit": 1.2, "lane_rate_gbps": 6.4, "activity": 0.5},
        },
    })
    assert hw.links["bond"].lanes == 4096 and hw.links["bond"].vdd == 0.65
    assert hw.links["bond"].bandwidth_bytes_per_s > 0
    assert hw.links["bus"].derived_from["layer"] == "M8" and hw.links["bus"].lane_pitch_um == 0.8


def test_tech_yaml_inheritance_and_node_swap(tmp_path):
    """A user tech: base preset + a different card is all it takes to swap the node."""
    p = tmp_path / "my45.yaml"
    p.write_text("base: 45nm_ptm\nname: my45\nmetal:\n  MX: {r_ohm_per_um: 1.0, c_gnd_ff_per_um: 0.1, "
                 "c_coup_each_ff_per_um: 0.02, tcr_per_k: 0.00393, pitch_um: 0.5}\nroles: {semi_global: MX, bond_landing: MX}\n"
                 "vertical: {hybrid_bond: {landing_layer: MX}, microbump: {landing_layer: MX}}\n")
    with pytest.raises(ValueError, match="calibrat"):
        load_tech(str(p))                          # its own card/units are not measured yet: no silent reuse
    t = load_tech(str(p), allow_uncalibrated=True)
    assert set(t.metal) == {"MX"} and t.card.label == load_tech("45nm_ptm").card.label


# ----------------------------------------------------------------------------------------------------------------
# Review A1: short-circuit (crowbar) energy is never negative and link energy rises with Vdd
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tech", TECHS)
def test_crowbar_is_never_negative_per_stage(tech):
    t = load_tech(tech)
    lo, hi = t.units.fit_vdd_min, t.units.fit_vdd_max
    for v in (lo, 0.5 * (lo + hi), hi):
        tau_ref = t.fo4_at(v) / ELMORE
        for f in (0.0, 0.05, 0.3, 0.9, 1.0):                   # edges at and faster than the FO4 reference edge
            assert t.crowbar_fj(4.0, f * tau_ref, v) == 0.0
        if v > t.units.vth_n + t.units.vth_p:                  # pull-up and pull-down conduct together
            assert t.crowbar_fj(4.0, 8.0 * tau_ref, v) > 0.0   # slow edges cost extra
        else:
            assert t.crowbar_fj(4.0, 8.0 * tau_ref, v) == 0.0
    # a heavier output load (slower output) suppresses the short-circuit current
    v = t.vdd_nom
    tau_ref = t.fo4_at(v) / ELMORE
    if t.units.crowbar_fj_per_ps > 0.0:
        cb = [t.crowbar_fj(1.0, 8.0 * tau_ref, v, f * tau_ref) for f in (1.0, 4.0, 16.0)]
        assert cb[0] > cb[1] > cb[2] >= 0.0, cb
    # every stage of real designs (fast bond edges, heavily loaded repeaters) contributes >= 0
    from silicon.links import full_swing_design, link_channel, resolve_params, stage_crowbar_fj

    for kw in (dict(kind="hybrid_bond_3d", pitch_um=4.0), dict(kind="wire_2d", length_mm=2.0),
               dict(kind="wire_2d", length_mm=8.0)):
        for sizing in ("delay_optimal", "meet_clock"):
            _, d = characterize_link_detailed("x", tech, sizing=sizing, **kw)
            p = resolve_params(t, kw["kind"], {k: v for k, v in kw.items() if k != "kind"})
            fs = t.circuit("full_swing")
            fd = full_swing_design(t, link_channel(t, kw["kind"], p), t.vdd_nom, d.n_repeaters, d.repeater_size,
                                   fs["rx_mult"], fs["rx_load_ff"])
            assert len(fd.stage_outputs) == len(fd.stage_inputs)
            assert all(e >= 0.0 for e in stage_crowbar_fj(t, fd, t.vdd_nom))
            assert crowbar_pj(t, fd, t.vdd_nom) >= 0.0


@pytest.mark.parametrize("tech", TECHS)
def test_link_energy_rises_monotonically_with_vdd(tech):
    """The review found bond energy non-monotonic in Vdd (VTL 4 um bond 2.81 fJ at 1.1 V vs 2.92 fJ at 1.05 V)
    from negative per-stage crowbar terms. A fixed circuit's energy per toggle must rise with Vdd over the whole fit
    range (25 mV steps). (characterize_link re-sizes at every Vdd: meet_clock may need larger drivers at low Vdd, a
    real design effect, so the fixed-circuit check is the one that isolates the energy model.)"""
    from silicon.links import full_swing_design, full_swing_toggle_energy, link_channel, resolve_params

    t = load_tech(tech)
    lo, hi = t.units.fit_vdd_min, t.units.fit_vdd_max
    n = int(round((hi - lo) / 0.025))
    vs = [lo + (hi - lo) * i / n for i in range(n + 1)]
    fs = t.circuit("full_swing")
    for kw in (dict(kind="hybrid_bond_3d", pitch_um=4.0), dict(kind="hybrid_bond_3d", pitch_um=10.0),
               dict(kind="wire_2d", length_mm=1.0), dict(kind="wire_2d", length_mm=5.0),
               dict(kind="interposer_25d", length_mm=4.0)):
        _, d = characterize_link_detailed("x", tech, **kw)                   # sized once, at vdd_nom
        ch = link_channel(t, kw["kind"], resolve_params(t, kw["kind"], {k: v for k, v in kw.items() if k != "kind"}))
        es = [sum(full_swing_toggle_energy(t, full_swing_design(t, ch, v, d.n_repeaters, d.repeater_size,
                                                                 fs["rx_mult"], fs["rx_load_ff"]), v)) for v in vs]
        assert all(b > a for a, b in zip(es, es[1:])), (kw, [round(1e3 * e, 3) for e in es])
    if tech == "45nm_freepdk45_vtl":                                         # the review's case, as characterized
        eb = [E(tech, kind="hybrid_bond_3d", pitch_um=4.0, vdd=v) for v in vs]
        assert all(b > a for a, b in zip(eb, eb[1:])), [round(1e3 * e, 3) for e in eb]
        assert E(tech, kind="hybrid_bond_3d", pitch_um=4.0, vdd=1.05) < E(tech, kind="hybrid_bond_3d", pitch_um=4.0)


@pytest.mark.parametrize("tech", TECHS)
def test_crowbar_slope_is_fitted_against_the_fo4_edge_and_load(tech):
    t = load_tech(tech)
    rep = t.calibration
    assert "fanout-4" in rep["crowbar_bench"]
    lo, hi = rep["crowbar_fit_range_tau_ps"]
    assert lo == pytest.approx(t.units.fo4_ps / ELMORE, rel=1e-6)          # anchored at the FO4 reference edge
    assert hi > lo and t.units.crowbar_fj_per_ps >= 0.0
    o_lo, o_hi = rep["crowbar_fit_range_tau_out_ps"]                          # output loads FO4 .. FO64
    assert o_lo == pytest.approx(lo, rel=1e-6) and o_hi > 10.0 * o_lo
    assert t.units.crowbar_load_c == rep["crowbar_load_c"] > 0.0
    assert 0.0 <= rep["crowbar_floor_bias_at_half_tau_ref"] < 0.2            # what the floor over-counts, stated
    assert "crowbar_linear" in t.units.fit_rms_rel and "crowbar_fit_rms_of_stage_energy" in rep


# ----------------------------------------------------------------------------------------------------------------
# Review A2: analytical timing closure carries a validated guard band
# ----------------------------------------------------------------------------------------------------------------

def test_delay_guard_band_is_applied_to_analytical_timing():
    from silicon.links import link_rate_gbps

    for tech in TECHS:
        t = load_tech(tech)
        g = t.timing.guard_frac("full_swing")
        assert g > 0.0 and t.timing.guard_frac("strongarm") > 0.0 and t.timing.guard_frac("serdes") == g
        assert link_rate_gbps(t, 300.0, t.vdd_nom, guard_frac=g) < link_rate_gbps(t, 300.0, t.vdd_nom)
        for kw in (dict(kind="wire_2d", length_mm=2.0), dict(kind="hybrid_bond_3d", pitch_um=4.0)):
            _, d = characterize_link_detailed("x", tech, **kw)
            assert d.guard_frac == g
            assert d.link_rate_gbps == pytest.approx(link_rate_gbps(t, d.delay_ps, d.vdd, guard_frac=g))
            if d.lane_rate_gbps == pytest.approx(t.timing.clock_ghz):          # claims to meet the clock ...
                t_cq_su = (t.timing.t_cq_fo4 + t.timing.t_setup_fo4) * t.fo4_at(d.vdd)
                assert d.delay_ps * (1.0 + g) + t_cq_su <= 1000.0 / t.timing.clock_ghz + 1e-9   # ... with the guard


def test_delay_guard_is_not_inherited_by_a_derived_tech(tmp_path):
    p = tmp_path / "derived.yaml"
    p.write_text("base: 45nm_freepdk45_vtl\nname: derived\n")
    t = load_tech(str(p), allow_uncalibrated=True)
    assert t.timing.delay_guard is None
    with pytest.raises(ValueError, match="guard"):
        t.timing.guard_frac("full_swing")


# ----------------------------------------------------------------------------------------------------------------
# Review A3: calibrate='spice' simulates the Miller factor it was asked for (or refuses)
# ----------------------------------------------------------------------------------------------------------------

def test_spice_bench_drives_neighbours_as_the_miller_factor_says():
    from silicon.spice_gen import link_bench

    t = load_tech("45nm_freepdk45_vtl")
    base = {"pitch_um": 4.0, "calibrate": "spice"}
    nets = {m: link_bench(t, "hybrid_bond_3d", {**base, "miller": m}) for m in (0.0, 1.0, 2.0)}
    assert {m: b.plan["neighbor_mode"] for m, b in nets.items()} == {0.0: "same", 1.0: "quiet", 2.0: "opposite"}
    quiet, same, opp = (nets[m].ngspice() for m in (1.0, 0.0, 2.0))
    assert "Vadata" not in quiet and "Vadata" in same and "Vadata" in opp
    data = [l for l in same.splitlines() if l.startswith("Vdata ")][0].split("PULSE(")[1]
    agg_same = [l for l in same.splitlines() if l.startswith("Vadata ")][0].split("PULSE(")[1]
    agg_opp = [l for l in opp.splitlines() if l.startswith("Vadata ")][0].split("PULSE(")[1]
    assert agg_same == data and agg_opp.split()[0] != data.split()[0]        # same polarity / inverted
    with pytest.raises(ValueError, match="miller"):
        characterize_link("x", "45nm_freepdk45_vtl", kind="hybrid_bond_3d", pitch_um=4.0, miller=1.5, calibrate="spice")
    with pytest.raises(ValueError, match="miller"):
        characterize_link("x", "45nm_freepdk45_vtl", kind="hybrid_bond_3d", pitch_um=4.0, miller=2.0,
                          receiver="strongarm", calibrate="spice")


# ----------------------------------------------------------------------------------------------------------------
# Review A4: the analytical path is TT only
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tech,corner", [("45nm_freepdk45_vtl", "SS"), ("45nm_freepdk45_vtl", "FF"),
                                         ("45nm_legacy", "SS_85C"), ("45nm_legacy", "FF_0C")])
def test_non_tt_corner_needs_calibrate_spice(tech, corner):
    with pytest.raises(ValueError, match="calibrate='spice'"):
        characterize_link("x", tech, kind="hybrid_bond_3d", pitch_um=4.0, corner=corner)
    assert characterize_link("x", tech, kind="hybrid_bond_3d", pitch_um=4.0, corner="TT").energy_pj_per_bit > 0


# ----------------------------------------------------------------------------------------------------------------
# Contract: energy = fixed + activity x switching; leakage per lane, not per bit
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(kind="wire_2d", length_mm=2.0), dict(kind="hybrid_bond_3d", pitch_um=4.0),
                                dict(kind="hybrid_bond_3d", pitch_um=4.0, receiver="strongarm"),
                                dict(kind="hybrid_bond_3d", pitch_um=4.0, include_boundary_ff=True),
                                dict(kind="interposer_25d", length_mm=4.0),
                                dict(kind="serdes", pitch_um=4.0, mux_ratio=4)])
def test_link_energy_splits_into_fixed_and_per_toggle_parts(kw):
    res = {}
    for a in (0.0, 0.25, 1.0):
        lm, d = characterize_link_detailed("x", "45nm_freepdk45_vtl", activity=a, sizing="delay_optimal", **kw)
        assert lm.energy_pj_per_bit == pytest.approx(lm.fixed_pj_per_bit + a * lm.switching_pj_per_toggle, rel=1e-12)
        assert lm.leakage_w_per_lane == pytest.approx(d.p_leak_uw * 1e-6 / d.wires_per_bit)
        # the per-bit figure holds no leakage; LinkDesign.e_total_pj (validation) adds it over one bit period
        assert d.e_total_pj == pytest.approx(lm.energy_pj_per_bit + d.e_leak_pj, rel=1e-9)
        res[a] = lm
    assert res[0.0].energy_pj_per_bit == pytest.approx(res[0.0].fixed_pj_per_bit)
    assert res[0.25].switching_pj_per_toggle == pytest.approx(res[1.0].switching_pj_per_toggle, rel=1e-9)
    clocked = kw.get("receiver") == "strongarm" or kw.get("include_boundary_ff") or kw["kind"] == "serdes"
    assert (res[1.0].fixed_pj_per_bit > 0.0) == bool(clocked)
    if kw["kind"] == "serdes":
        assert "silicon.serdes.clock_generation" in res[1.0].assumptions


# ----------------------------------------------------------------------------------------------------------------
# Review C6 / B4: packaging parasitics come from the FasterCap backend
# ----------------------------------------------------------------------------------------------------------------

def test_hybrid_bond_table_equals_the_fastercap_backend():
    from noblewoods.backends import fastercap as fc

    hb = load_tech("45nm_ptm").hybrid_bond
    assert hb.dielectric == "SiCN"
    assert hb.table_eps_r == fc.load_table("hybrid_bond")["materials"]["SiCN"]["eps_r"] == 4.9   # Hou et al. IRPS 2022
    assert fc.load_table("hybrid_bond")["materials"]["SiO2"]["eps_r"] == 3.9                     # the other choice
    for p in hb.table_pitch_um:
        o = fc.bond_capacitance(p, 0.5694444444 * p, dielectric="SiCN", pad_thickness_um=0.72, family="pitch_scaled_stack")
        b = hb.parasitics(p)
        assert not o["interpolated"]
        assert b.c_coup_axial_ff == pytest.approx(o["c_neighbors_fF"]["edge"], rel=2e-5)
        assert b.c_coup_diag_ff == pytest.approx(o["c_neighbors_fF"]["diagonal"], rel=2e-5)
        assert b.c_total_quiet_ff == pytest.approx(o["c_total_fF"], rel=2e-5)
        assert b.stub_len_um == 0.0                       # the landing line is inside the field solution


def test_microbump_and_rdl_are_read_from_the_fastercap_backend():
    from noblewoods.backends import fastercap as fc

    for tech in ("45nm_freepdk45_vtl", "45nm_ptm", "22nm_ptm"):
        t = load_tech(tech)
        for p in (40.0, 45.0, 50.0, 55.0):
            o = fc.microbump_capacitance(p, 0.5 * p, dielectric="underfill_zheng", bump_height_um=25.0)
            assert t.microbump.parasitics(p).c_total_quiet_ff == pytest.approx(o["c_total_fF"], rel=1e-9)
        r = fc.rdl_capacitance_per_mm(2.0, thickness_um=1.0, height_um=2.0, dielectric="SiO2", family="microstrip")
        ip = t.interposer
        assert ip.c_ff_per_um * 1000.0 == pytest.approx(r["c_total_fF_per_mm"])
        assert ip.coupling_fraction == pytest.approx(1.0 - r["c_ground_fF_per_mm"] / r["c_total_fF_per_mm"])
        assert ip.r_ohm_per_um == pytest.approx(0.0142 / 2.0)                 # Zhang et al. 2015 sheet resistance
        assert ip.bump_c_ff is None                                           # the ends are the microbump model
        assert "fastercap_source" in ip.rdl
    from silicon.tech import _interposer_fields

    rdl = {"width_um": 2.0, "thickness_um": 1.0, "height_um": 2.0, "dielectric": "SiO2", "family": "microstrip",
           "sheet_resistance_ohm": 0.0142}
    with pytest.raises(ValueError, match="derived from"):
        _interposer_fields({"rdl": rdl, "c_ff_per_um": 0.2})           # derived numbers cannot also be typed in


def test_citations_and_receiver_load_are_sourced():
    leg = load_tech("45nm_legacy")
    assert "Zheng and M. S. Bakir" in leg.hybrid_bond.source and "Lee et al" not in leg.hybrid_bond.source
    vtl = load_tech("45nm_freepdk45_vtl")
    fs = vtl.circuit("full_swing")
    assert fs["rx_mult"] == 1.0 and fs["rx_load"] == "capture_flop_d_pin"
    # the receiver load is the measured DFF_X1 D pin; NanGate45 Liberty (typical): rise 1.140290 / fall 1.062342 fF
    assert fs["rx_load_ff"] == pytest.approx(vtl.circuit("boundary_ff")["c_d_pin_ff"])
    assert fs["rx_load_ff"] == pytest.approx(0.5 * (1.140290 + 1.062342), rel=0.10)
    for tech in ("45nm_ptm", "22nm_ptm"):
        t = load_tech(tech)
        assert t.circuit("full_swing")["rx_load_ff"] == pytest.approx(t.circuit("boundary_ff")["c_d_pin_ff"])
    assert list(load_tech("45nm_ptm").corners) == ["TT"]                     # PTM publishes no corners


# ----------------------------------------------------------------------------------------------------------------
# Review C2: the calibration cache key covers everything the fit depends on
# ----------------------------------------------------------------------------------------------------------------

def test_calibration_cache_key_covers_bonds_metal_link_defaults_and_supplies():
    from silicon.calibrate import _key

    t = load_tech("45nm_freepdk45_vtl")
    k0 = _key(t, "TT")
    assert _key(load_tech("45nm_freepdk45_vtl", allow_uncalibrated=True), "TT") == k0    # measured values excluded
    hb = dataclasses.replace(t.hybrid_bond, table_eps_r=3.9)
    m6 = dataclasses.replace(t.metal["M6"], c_gnd_ff_per_um=0.06)
    variants = [dataclasses.replace(t, hybrid_bond=hb), dataclasses.replace(t, metal={**t.metal, "M6": m6}),
                dataclasses.replace(t, link_defaults={**t.link_defaults, "miller": 2.0}),
                dataclasses.replace(t, calibration_vdds=t.calibration_vdds[:-1]),
                dataclasses.replace(t, microbump=dataclasses.replace(t.microbump, pitch_max_um=50.0))]
    keys = {_key(v, "TT") for v in variants}
    assert k0 not in keys and len(keys) == len(variants)
    assert _key(dataclasses.replace(t, timing=dataclasses.replace(t.timing, delay_guard={"full_swing": 0.5})), "TT") == k0


# ----------------------------------------------------------------------------------------------------------------
# Review B1: PTM cards are fetched (sha256-checked), not shipped
# ----------------------------------------------------------------------------------------------------------------

def test_ptm_cards_are_fetched_with_their_preset_hashes(tmp_path):
    from silicon import fetch_cards

    for name, spec in fetch_cards.CARDS.items():
        for preset in spec["presets"]:
            t = load_tech(preset)
            assert t.card.path.endswith(name) and t.card.sha256 == spec["sha256"]
        assert fetch_cards.VTR_COMMIT in spec["url"]
    with pytest.raises(ValueError, match="sha256"):
        fetch_cards.fetch(["ptm45hp.pm"], dest=tmp_path, download=lambda url: b"not the card")
    assert not (tmp_path / "ptm45hp.pm").exists()                               # a bad download is never written
    import hashlib

    payload = b"* stand-in card\n"
    spec = dict(fetch_cards.CARDS["ptm22hp.pm"], sha256=hashlib.sha256(payload).hexdigest())
    old = fetch_cards.CARDS["ptm22hp.pm"]
    fetch_cards.CARDS["ptm22hp.pm"] = spec
    try:
        out = fetch_cards.fetch(["ptm22hp.pm"], dest=tmp_path, download=lambda url: payload)
        assert out[0].read_bytes() == payload
    finally:
        fetch_cards.CARDS["ptm22hp.pm"] = old


def test_missing_card_points_to_the_fetch_script_and_analytical_still_works(monkeypatch):
    from silicon import tech as tech_mod

    card = dataclasses.replace(load_tech("45nm_ptm").card, path=str(tech_mod.CARDS_DIR / "not_fetched.pm"))
    with pytest.raises(FileNotFoundError, match="fetch_cards"):
        card.text()
    monkeypatch.setattr(tech_mod, "card_available", lambda paths: False)
    tech_mod.clear_cache()
    try:
        assert characterize_link("x", "45nm_ptm", kind="hybrid_bond_3d", pitch_um=4.0).energy_pj_per_bit > 0
    finally:
        tech_mod.clear_cache()


def test_zhang98_receiver_load_is_a_parameter():
    from silicon.links import link_channel, resolve_params
    from silicon.spice_gen import zhang98_bench

    t = load_tech("45nm_freepdk45_vtl")
    ch = link_channel(t, "wire_2d", resolve_params(t, "wire_2d", {"length_mm": 1.0}))
    default = zhang98_bench(t, ch, t.vdd_nom).ngspice()
    assert f"Cload v_out 0 {t.circuit('full_swing')['rx_load_ff']:.6g}f" in default
    assert "Cload v_out 0 3f" in zhang98_bench(t, ch, t.vdd_nom, load_ff=3.0).ngspice()


def test_nangate45_wire_capacitance_is_the_fastercap_extraction():
    """metal4-metal8 C is read from the FasterCap NanGate45 BEOL table at each layer's own width / spacing in the
    environment the preset states; ground and per-neighbour coupling are kept apart for the Miller handling."""
    from noblewoods.backends import fastercap as fc
    from silicon.tech import _metal_fields

    for tech in ("45nm_freepdk45_vtl", "45nm_ptm"):
        t = load_tech(tech)
        for name in ("M4", "M6", "M7", "M8"):
            m = t.layer(name)
            assert m.fastercap["environment"] == "between"
            o = fc.wire_capacitance_per_mm(m.fastercap["layer"], m.width_um, m.pitch_um - m.width_um,
                                           environment="between")
            assert m.c_gnd_ff_per_um == pytest.approx(o["c_ground_fF_per_um"], rel=1e-12)
            assert m.c_coup_each_ff_per_um == pytest.approx(o["c_coupling_each_fF_per_um"], rel=1e-12)
            assert m.c_total_ff_per_um == pytest.approx(o["c_total_fF_per_um"], rel=1e-9)
        assert t.layer("M6").c_total_ff_per_um == pytest.approx(0.157, abs=0.001)     # was 0.114 (OpenROAD setRC)
        assert t.layer("M6").c_eff_ff_per_um(2.0) > t.layer("M6").c_eff_ff_per_um(0.0)
        assert "metal.M6" not in t.assumptions                                        # the M6 assumption is gone
    with pytest.raises(ValueError, match="fastercap"):
        _metal_fields("MX", {"width_um": 0.14, "pitch_um": 0.28, "c_gnd_ff_per_um": 0.05,
                             "fastercap": {"layer": "metal6", "environment": "between"}})

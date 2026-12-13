"""Die-to-die link budget (noblewoods.derivations.d2d_budget): each published cell is what silicon.links derives."""

import json

import pytest

from noblewoods.derivations import d2d_budget as B
from noblewoods.derivations import esd_links
from silicon.links import characterize_link, characterize_link_detailed

REL = 1e-5          # the JSON is rounded to 6 significant digits


@pytest.fixture(scope="module")
def res():
    return json.loads(B.JSON_PATH.read_text())


@pytest.fixture(scope="module")
def coupling():
    return B.coupling_inputs()


def _arm(res, label, scenario):
    return next(r for r in res["arms"] if r["label"] == label and r["scenario"] == scenario)


def test_operating_point_is_the_esd_studys(res):
    lm = characterize_link("x", esd_links.TECH, "hybrid_bond_3d", pitch_um=4.0)
    assert res["vdd"] == lm.vdd and res["activity"] == lm.activity
    assert res["clock_ghz"] == lm.derived_from["clock_ghz"] and res["sizing"] == "meet_clock"


@pytest.mark.parametrize("label,kind,geom", [
    ("hybrid_bond_3d 4 um", "hybrid_bond_3d", {"pitch_um": 4.0}),
    ("hybrid_bond_3d 1 um", "hybrid_bond_3d", {"pitch_um": 1.0}),
    ("microbump_3d 50 um", "microbump_3d", {"pitch_um": 50.0}),
    ("interposer_25d 4 mm", "interposer_25d", {"length_mm": 4.0}),
])
def test_step_a_is_the_plain_link(res, label, kind, geom):
    lm, d = characterize_link_detailed("x", esd_links.TECH, kind, **geom)
    for r in (r for r in res["arms"] if r["label"] == label):
        a = r["steps"]["a_bare"]
        assert a["pj_per_bit"] == pytest.approx(lm.energy_pj_per_bit, rel=REL)
        assert a["delay_ps"] == pytest.approx(d.delay_ps, rel=REL)
        assert a["lane_rate_gbps"] == pytest.approx(lm.lane_rate_gbps, rel=REL)
        assert a["lane_area_um2"] == pytest.approx(lm.lane_area_um2, rel=REL)


def test_cells_recomputed_from_silicon_links(res, coupling):
    """hybrid bond 4 um at CoW 5 V CDM and the interposer at 30 V: steps b, c, d by hand from silicon.links."""
    for label, kind, geom, scen, topo in (("hybrid_bond_3d 4 um", "hybrid_bond_3d", {"pitch_um": 4.0}, "cdm_5v", "grid"),
                                          ("interposer_25d 4 mm", "interposer_25d", {"length_mm": 4.0}, "cdm_30v", "line")):
        r = _arm(res, label, scen)
        tgt = B.SCENARIO[scen][0]
        esd = {"model": tgt[0], "target_v": tgt[1]}
        lb, db = characterize_link_detailed("x", esd_links.TECH, kind, esd=esd, **geom)
        assert r["steps"]["b_esd"]["pj_per_bit"] == pytest.approx(lb.energy_pj_per_bit, rel=REL)
        assert r["steps"]["b_esd"]["c_esd_ff_per_pad"] == pytest.approx(db.c_esd_ff, rel=REL)
        assert r["coupling_topology"] == lb.coupling_topology == topo
        m_d = r["miller_delay"]
        assert m_d == 2.0                                  # link_coupling.md sec. 6: worst case of real data
        lc, dc = characterize_link_detailed("x", esd_links.TECH, kind, esd=esd, miller_delay=m_d, **geom)
        assert r["steps"]["c_timing"]["pj_per_bit"] == pytest.approx(lc.energy_pj_per_bit, rel=REL)
        assert r["steps"]["c_timing"]["delay_ps"] == pytest.approx(dc.delay_ps, rel=REL)
        for fmt in B.FORMATS:
            m_e = coupling["miller_energy"][fmt][topo]["real"]
            hand = lc.fixed_pj_per_bit + lc.activity * (lc.switching_pj_per_toggle
                                                        + (m_e - lc.miller) * lc.coupling_pj_per_toggle)
            assert r["steps"]["d_data"][fmt]["pj_per_bit"] == pytest.approx(hand, rel=REL)
            # the evaluator's rescaling equals re-deriving the link with its energy Miller factor at m_E
            lm = characterize_link("x", esd_links.TECH, kind, esd=esd, miller_delay=m_d, miller=m_e, **geom)
            assert lm.energy_pj_per_bit == pytest.approx(hand, rel=1e-9)


def test_unit_miller_reproduces_step_c(res):
    for r in res["arms"]:
        c = r["steps"]["c_timing"]
        assert c["miller"] == 1.0
        assert B.evaluator_energy(c, 1.0) == pytest.approx(c["pj_per_bit"], rel=REL)


def test_random_control_is_unity_and_difference_published(res):
    for r in res["arms"]:
        for fmt, v in r["steps"]["d_data"].items():
            assert v["m_e_random_control"] == pytest.approx(1.0, abs=2e-3)
            assert v["pj_per_bit_real_minus_random"] == pytest.approx(
                v["pj_per_bit"] - v["pj_per_bit_random_control"], abs=2 * REL * v["pj_per_bit"])
        if r["kind"] == "serdes":
            assert all(v["applies"] is False for v in r["steps"]["d_data"].values())


def test_esd_never_lowers_energy_or_raises_rate(res):
    for r in res["arms"]:
        a, b = r["steps"]["a_bare"], r["steps"]["b_esd"]
        assert b["pj_per_bit"] >= a["pj_per_bit"] * (1 - REL)
        assert b["max_rate_gbps"] <= a["max_rate_gbps"] * (1 + REL)
        assert b["lane_area_um2"] >= a["lane_area_um2"] * (1 - REL)
        if r["scenario"] == "none":
            assert b == a


def test_jep196_targets_by_pitch(res):
    for r in res["arms"]:
        if r["kind"] in ("microbump_3d", "interposer_25d"):
            assert r["scenario"] == "cdm_30v"
        if r["scenario"] == "cdm_5v":
            assert r.get("pitch_um", 0) <= B.FINE_PITCH_CASE_MAX_UM


def test_pdn_share_matches_pdn_json(res):
    seen = 0
    for r in res["arms"]:
        e = r["steps"]["e_pdn"]
        if "pdn_json_pg_site_fraction" in e:
            seen += 1
            assert e["pg_site_fraction"] == pytest.approx(e["pdn_json_pg_site_fraction"], rel=REL)
        for row, cell in ((e, r["steps"]["c_timing"]), (e["ir"], e["ir"])):
            rate = cell["lane_rate_gbps"]
            pads = (1 - e["pg_site_fraction"]) / e["pad_pitch_um"] ** 2
            io = 1 / cell["cell_area_um2"]
            assert row["payload_tbps_per_mm2"] == pytest.approx(1e3 * rate * min(pads, io), rel=REL)
    assert seen >= 4


def test_pad_reservation_does_not_remove_independent_cell_area():
    assert B.payload_density(1, 2, 1, 0.25)["payload_tbps_per_mm2"] == 500
    assert B.payload_density(1, 2, 1, 0.75)["payload_tbps_per_mm2"] == 250


def test_pdn_share_refuses_stale_archive():
    pdn = B.pdn_inputs()
    for row in pdn["options"]:
        row["pg_site_fraction"] = 0.42
    with pytest.raises(ValueError, match=r"pdn.options.*pg_site_fraction"):
        B.pdn_share("interposer_25d", {"length_mm": 4.0}, pdn)


def test_published_arms_are_current(res):
    assert esd_links._round(B.build()) == res


def test_doc_tables_are_generated_from_the_json(res):
    assert B.doc_block() == B.render(res)


def test_figure_is_generated_from_the_json(res, tmp_path):
    import matplotlib

    with matplotlib.rc_context({"axes.titleweight": "bold", "figure.dpi": 160, "savefig.dpi": 160}):
        for p in B.write_figures(res, tmp_path):
            assert p.read_bytes() == (B.FIG_DIR / p.name).read_bytes(), p.name
        assert matplotlib.rcParams["figure.dpi"] == 160

"""Packaging technologies (vlsr.package_technology): hand derivations of density, wire R and lane energy, the
scale invariance the capacitance lookups rely on, the technology overlay of the silicon technology record, and the
chip spec's package.technology field. Every expected value below is derived in the comment beside it."""

import json
import math

import pytest

from vlsr import package_technology as pt
from vlsr.backends import fastercap as fc


def test_every_published_value_has_a_quote_and_every_geometry_value_a_badge():
    for key in pt.keys():
        t = pt.technology(key)
        for field, row in t["published"].items():
            if field.startswith("_"):
                continue
            if row["value"] is None:
                assert row["status"] in ("not published", "qualitative only")
                continue
            head = row["headline"]
            assert head["quote"].strip() and head["url"].strip(), (key, field)
        for name, g in t["link_geometry"].items():
            assert g["badge"] in ("published", "assumption") and g["basis"].strip(), (key, name)


def test_area_and_edge_density_from_pitch():
    # Square array: 1e6 / p^2 sites per mm^2. 10 um -> 10,000; 9 um -> 12,345.68.
    assert pt.sites_per_mm2(10) == pytest.approx(1e4, rel=1e-12)
    assert pt.densities("hybrid_bond")["sites_per_mm2"] == pytest.approx(1e6 / 81, rel=1e-12)
    # Silicon interposer: 45 um bumps, 1.2 mm field -> 1e6 x 1.2 / 2025 = 592.59 bumps per mm of edge; 2 layers at
    # 0.5 + 0.5 um -> 2000 tracks per mm. The bump field binds.
    d = pt.densities("si_interposer")
    assert d["bumps_per_mm_edge"] == pytest.approx(1.2e6 / 45 ** 2, rel=1e-12)
    assert d["tracks_per_mm_edge"] == pytest.approx(2000, rel=1e-12)
    assert d["wires_per_mm_edge"] == pytest.approx(592.5926, rel=1e-6) and d["edge_binding"] == "bump field"
    # RDL interposer: 40 um, 1.2 mm -> 750 bumps; 2 layers at 2 + 2 um -> 500 tracks: the wiring binds.
    d = pt.densities("rdl_interposer")
    assert d["wires_per_mm_edge"] == pytest.approx(500, rel=1e-12) and d["edge_binding"] == "wiring tracks"


def test_wire_resistance_and_lane_energy_by_hand():
    # R = rho / (w t): 0.01678 ohm um / (0.5 x 1 um^2) = 33.56 ohm/mm.
    assert pt.wire_r_ohm_per_mm(0.5, 1.0) == pytest.approx(33.56, rel=1e-12)
    # E = (a/2) C V^2 with a = 1/2: 100 fF at 1.1 V -> 30.25 fJ; at 0.7 V -> 12.25 fJ.
    assert pt.energy_fj(100, 1.1) == pytest.approx(30.25, rel=1e-12)
    assert pt.energy_fj(100, 0.7) == pytest.approx(12.25, rel=1e-12)
    # A lane is two contacts plus the wire: C_lane = 2 C_pad + C/mm x L.
    ln = pt.lane("si_interposer")
    assert ln["c_lane_ff"] == pytest.approx(2 * ln["pad"]["c_total_ff"]
                                            + ln["wire"]["c_total_ff_per_mm"] * 2.0, rel=1e-12)
    assert ln["hand_energy_fj"]["7nm"] == pytest.approx(ln["c_lane_ff"] * 0.49 / 4, rel=1e-12)


def test_two_dimensional_capacitance_is_scale_invariant():
    # Laplace in 2D: doubling every dimension keeps C per length. Two exact FasterCap grid points, (1,1,1) and
    # (2,2,2) um, must agree to the solver's accuracy (measured 0.09 %); tolerance 0.5 %.
    a = fc.rdl_capacitance_per_mm(1, thickness_um=1, height_um=1, dielectric=1.0)["c_total_fF_per_mm"]
    b = fc.rdl_capacitance_per_mm(2, thickness_um=2, height_um=2, dielectric=1.0)["c_total_fF_per_mm"]
    assert b == pytest.approx(a, rel=5e-3)
    # The substrate trace (10.5 x 15 um at 30 um) is solved at 1/6 scale.
    w = pt.wire_capacitance(10.5, 15, 30, 3.3)
    assert w["similarity_scale"] == pytest.approx(6, rel=1e-12)


def test_three_dimensional_capacitance_scales_with_length():
    # 3D: scaling a geometry by lambda multiplies C by lambda. 20 um pitch / 5 um high (exact grid point) x 2.6 is
    # 52 um / 13 um (13 um exact, pitch interpolated between 50 and 55): measured 0.16 %; tolerance 1 %.
    x = fc.microbump_capacitance(20, dielectric=1.0, bump_height_um=5)["c_total_fF"]
    y = fc.microbump_capacitance(52, dielectric=1.0, bump_height_um=13)["c_total_fF"]
    assert y == pytest.approx(2.6 * x, rel=1e-2)
    # The C4 bump (130 um, 65 um) is the 50 um / 25 um point scaled by 2.6 (or 26/13 at 5x): positive, finite.
    c4 = pt.bump_capacitance(130, 65, 1.0)
    assert c4["similarity_scale"] > 1 and c4["c_total_ff"] > 0


def test_overlay_puts_the_technology_geometry_into_the_silicon_record():
    from silicon.tech import load_tech

    base = load_tech("45nm").interposer
    with pt.active("rdl_interposer"):
        ip = load_tech("45nm").interposer
        # Cu 2 x 3 um: R = 0.01678 / 6 = 0.0027967 ohm/um; trace pitch 2 + 2 = 4 um; C from the table.
        assert ip.r_ohm_per_um == pytest.approx(0.01678 / 6, rel=1e-9)
        assert ip.trace_pitch_um == pytest.approx(4.0, rel=1e-9)
        assert ip.c_ff_per_um == pytest.approx(pt.wire_capacitance(2.0, 3.0, 5.0, 3.2)["c_total_ff_per_mm"] / 1000,
                                               rel=1e-9)
        assert ip.bump_pitch_um == 40 and ip.rdl_layers == 2
    # Outside the context the preset is unchanged.
    assert load_tech("45nm").interposer == base


def test_edge_escape_uses_the_technology_geometry():
    from vlsr.design_attachments import edge_signals_per_mm

    # RDL interposer: 1.2 mm field at 40 um -> 750 bumps x signal share; tracks 2 x 1000 / 4 = 500: tracks bind.
    with pt.active("rdl_interposer"):
        signals, detail = edge_signals_per_mm("45nm", "test", bump_pitch_um=40)
    share = pt.physics()["technologies"]["rdl_interposer"]["power_delivery"]["value"]["signal_site_fraction_max"]
    assert detail["signal_bumps_per_mm"] == pytest.approx(750 * share, rel=1e-9)
    assert signals == pytest.approx(min(750 * share, 500), rel=1e-9)


def test_chip_spec_names_a_package_technology():
    from pathlib import Path

    from vlsr.chipspec import ChipSpecError, compile_chip, load_spec

    spec = load_spec(Path(__file__).resolve().parents[1] / "examples/chips/nw45_final.yaml")
    spec.pop("_source")
    spec["package"] = {**(spec.get("package") or {}), "technology": "rdl_interposer"}
    chip = compile_chip(spec)
    assert chip.design_edits["package_technology"] == "rdl_interposer"
    spec["package"]["technology"] = "no_such_package"
    with pytest.raises(ChipSpecError, match=r"package\.technology"):
        compile_chip(spec)


def test_bond_layer_in_the_3d_heat_path_matches_the_one_dimensional_hand_value():
    # The bottom die's 0.5 W/mm^2 crosses the bond layer: microbump 13 um of underfill (0.5 W/m-K) is 26 K mm^2/W,
    # +13 K; hybrid bond 2 um at ~14 W/m-K is +0.07 K. Stored HotSpot results (physical/packaging/thermal.py) must show
    # the difference within 3 K of 13 K, and equal top dies within 0.5 K.
    th = {k: pt.physics()["technologies"][k]["thermal"]["value"]["tmax_c_by_junction_layer"]
          for k in ("microbump_f2f", "hybrid_bond")}
    d = th["microbump_f2f"]["bottom_device"] - th["hybrid_bond"]["bottom_device"]
    assert d == pytest.approx(13.0, abs=3.0)
    assert th["microbump_f2f"]["top_device"] == pytest.approx(th["hybrid_bond"]["top_device"], abs=0.5)


def test_ngspice_lane_energy_against_the_hand_capacitance():
    # Stored ngspice runs (physical/packaging/link_spice.py). Lanes the flop drives directly are pure C V^2 / 4 of the
    # field-solved lane capacitance (measured -10.2 % to +2.4 %); the prediction committed before the runs allowed
    # -10 % / +30 %. Tolerance here: +-15 % for direct lanes. Lanes with a driver chain add (1 + gamma) x sum(stages)
    # x C_in by hand; measured -13.6 % to +8.5 % (eight 7 nm chains fall below the prediction's -10 % edge: gamma is
    # the extracted-cell value while the chain uses schematic inverters); tolerance -15 % / +30 %.
    rows = [r for k in pt.keys() for r in pt.physics()["technologies"][k]["spice"]["value"]]
    # 8 technologies x 2 nodes x (no ESD, technology ESD) = 32 (si_interposer_hbm added 20 Dec, fresh run).
    assert len(rows) == 32 and not any("error" in r for r in rows)
    for r in rows:
        if not r["chain"]:
            assert r["e_added_fj_per_bit"] == pytest.approx(r["hand_cv2_fj"], rel=0.15), r["name"]
        assert -0.15 <= r["gap_vs_hand"] <= 0.30, (r["node"], r["name"], r["gap_vs_hand"])


def test_hbm_routing_line_by_hand():
    # Micromachines 13(7):1070 Table 1: 3 x 1 um Cu over 1 um SiO2 (eps_r 4.1). R = 0.01678 / 3 = 5.593 ohm/mm;
    # 2 layers at 3 + 3 um -> 333.3 tracks per mm of edge, fewer than the 592.6 bumps: the wiring binds.
    ln = pt.lane("si_interposer_hbm")
    assert ln["r_ohm_per_mm"] == pytest.approx(0.01678 / 3 * 1000, rel=1e-12)
    d = pt.densities("si_interposer_hbm")
    assert d["wires_per_mm_edge"] == pytest.approx(2000 / 6, rel=1e-12) and d["edge_binding"] == "wiring tracks"


def test_thick_top_metal_grid_sheet_resistance_by_hand():
    from silicon.links import grid_sheet_resistance, load_power_grid
    from silicon.tech import load_tech

    tech = load_tech("45nm")
    base = grid_sheet_resistance(tech, load_power_grid())
    thick = grid_sheet_resistance(tech, load_power_grid(str(pt._data("../pdn/nangate45_c4_thick_top_grid.yaml"))))
    # One thick layer per direction: conductance w / (rsq p) = 6 / (0.003356 x 30) = 59.59 per square, in parallel
    # with the ORFS grid's own (1 / 0.7121 in x, 1 / 12.25 in y) at the TT corner temperature.
    g = 6 / (0.003356 * 30)
    assert thick[0] == pytest.approx(1 / (g + 1 / base[0]), rel=1e-9)
    assert thick[1] == pytest.approx(1 / (g + 1 / base[1]), rel=1e-9)


def test_wide_io_lane_standby_by_hand():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    pl = pytest.importorskip("package_ladder", reason="tools/package_ladder.py is absent")
    from vlsr.chipspec import compile_chip
    from vlsr.chipspec.runner import inspect

    # The standby is checked at a stated signal fraction that leaves the die room. The ladder's stored fraction (0.235, the
    # largest the area check took when it was probed) no longer fits: nw45_final has since gained 64 pipelined dividers
    # (2.39 mm^2) and 128 port converters (0.53 mm^2), and 0.235 now needs 840.5 of the die's 840 mm^2.
    def hbm_leakage(rung, lane=True):
        s = pl.spec("nw45", rung, "fixed25", fraction=0.2)
        if not lane and rung == "wide_io":
            s["memory"]["hbm"]["wide_io"].pop("lane_standby")
        mem = inspect(compile_chip(s), str(pl.MODEL))["memory"]
        return next(m for m in (mem if isinstance(mem, list) else mem.values()) if m["name"] == "hbm")["leakage_w"]

    base, wide, old = hbm_leakage("stacked_hbm"), hbm_leakage("wide_io"), hbm_leakage("wide_io", lane=False)
    # 156.2 mm^2 x 400 sites/mm^2 (50 um) x 0.2 x (1 - 2/9 power and ground) = 9,718 -> 9,664 DQ in whole 64-bit channels.
    # Two stacks of it against the declared 2 x 2,048: 15,232 added DQ x 19.2 mW / 16 (LPDDR5 IDD2N per DQ).
    w = (1.8 * 1.2 + 1.05 * 16 + 0.9 * 0.25) / 16 * 1e-3
    assert wide == pytest.approx(base + 15232 * w, rel=1e-9)
    # Without the input the estimate scales with the pseudochannels the pins imply (19,328 / 4,096 = 4.7x the
    # standby; refresh, which scales with capacity, does not grow): more than 4x the stacked level's.
    assert 4 * base < old < 19328 / 4096 * base

"""Process-node scaling (vlsr.node_scaling): factors against hand derivations from the sourced table
(docs/predictions/process_nodes.md section 1), the 7 nm check against the stored ASAP7 / FreePDK45 pairs, and the
engine hooks (logic profile, SRAM macro, die outline, chip spec)."""
import math

import pytest

from vlsr import node_scaling as ns
from vlsr.backends import openram


# Hand: 45 nm CPP 190, H 1400, P1 140 nm, 1.1 V (NanGate45 LEF / Liberty); ASAP7 54, 270, 36 nm, 0.7 V (ASAP7 LEFs).
HAND_7 = {
    "logic_energy": math.sqrt(54 * 36 / (190 * 140)) * (0.7 / 1.1) ** 2,   # 0.2703 x 0.4050 = 0.1095
    "logic_area": 54 * 270 / (190 * 1400),                                 # 0.0548
    "leakage": 39.3e-12 / 82.5e-9,                                         # 4.76e-4
    "wire_energy": (157.2 * 2.9 / 2.5) / 157.2 * (0.7 / 1.1) ** 2,          # 0.470
    "bond_energy": (0.7 / 1.1) ** 2,                                       # 0.405
}


@pytest.mark.parametrize("cat,hand", sorted(HAND_7.items()))
def test_7nm_factors_match_hand(cat, hand):
    assert ns.scaling(7).f(cat) == pytest.approx(hand, rel=1e-9)


def test_7nm_factor_values_written_in_the_prediction():
    # The prediction file states 0.1095, 0.0548, 4.8e-4, 0.470 (3-4 significant figures).
    s = ns.scaling(7)
    assert s.f("logic_energy") == pytest.approx(0.1095, abs=5e-4)
    assert s.f("logic_area") == pytest.approx(0.0548, abs=5e-4)
    assert s.f("wire_energy") == pytest.approx(0.470, abs=1e-3)


def test_5_and_3nm_area_follow_published_density_and_bitcell():
    a7 = 54 * 270 / (190 * 1400)
    assert ns.scaling(5).f("logic_area") == pytest.approx(a7 / 1.84, rel=1e-9)          # TSMC N5 1.84x
    assert ns.scaling(3).f("logic_area") == pytest.approx(a7 / 1.84 / 1.6, rel=1e-9)    # TSMC N3E 1.6x
    assert ns.scaling(5).f("sram_area") == pytest.approx(a7 * 0.021 / 0.027, rel=1e-9)  # N5 / N7 HD cell
    assert ns.scaling(3).f("sram_area") == pytest.approx(a7 * 0.0199 / 0.027, rel=1e-9)


def test_5_and_3nm_energy_rule():
    # 5 nm: CPP 51, P1 34, 0.75 V (IRDS 2021); 3 nm: CPP 45 (TSMC), P1 32, 0.70 V (IRDS 2022).
    assert ns.scaling(5).f("logic_energy") == pytest.approx(math.sqrt(51 * 34 / 26600) * (0.75 / 1.1) ** 2, rel=1e-9)
    assert ns.scaling(3).f("logic_energy") == pytest.approx(math.sqrt(45 * 32 / 26600) * (0.70 / 1.1) ** 2, rel=1e-9)
    # IRDS 80 nm-pitch wire 198 fF/mm against the 45 nm FasterCap 157.2 fF/mm.
    assert ns.scaling(3).f("wire_energy") == pytest.approx(198 / 157.2 * (0.70 / 1.1) ** 2, rel=1e-9)


def test_45nm_is_identity_and_unknown_node_refused():
    assert all(v == 1.0 for k, v in ns.scaling(45).factors.items() if k != "vdd_v")
    with ns.use(45) as s:
        assert s is None and ns.active() is None
    with pytest.raises(ValueError, match="process.node"):
        ns.scaling(10)


def test_bands_contain_the_central_value_and_the_7nm_correction():
    for node in (7, 5, 3):
        s = ns.scaling(node)
        k = ns.model_error()
        for cat in ("logic_energy", "logic_area", "leakage", "sram_area", "wire_energy"):
            lo, hi = s.bands[cat]
            assert lo <= s.f(cat) <= hi
            assert lo <= s.f(cat) * k[cat] * (1 + 1e-12) and s.f(cat) * k[cat] <= hi * (1 + 1e-12)


def test_7nm_check_bus_and_mesh_errors_from_stored_measurements():
    rows = {(r["block"], r["quantity"]): r for r in ns.check_7nm()}
    bus = rows[("bus_14p49mm_one_hop", "fJ/bit")]
    # ASAP7 port: 408 fJ (7 nm) against 824 fJ (45 nm), measured ratio 0.4951; rule 0.4698 -> -5.1 %.
    assert bus["measured"] == pytest.approx(408 / 824, rel=1e-9)
    assert bus["error"] == pytest.approx(HAND_7["wire_energy"] / (408 / 824) - 1, rel=1e-9)
    mac = rows[("gemmini_int8_4x4", "incremental pJ/MAC")]
    # Four matched cases, ASAP7 0.162-0.172 pJ against FreePDK45 1.20-1.29 pJ: measured ratio within 0.125-0.145.
    assert 0.125 < mac["measured"] < 0.145


def test_scale_logic_touches_energy_area_leakage_only():
    s = ns.scaling(3)
    row = {"energy_pj_per_mac": {"int8": 1.0}, "leakage_w": 2.0, "area_mm2": 3.0, "freq_ghz": 0.3,
           "logic_area_estimate_mm2": 6.0,
           "internal_energy_fraction": {"energy_pj_per_mac:int8": 0.5}, "operand_ingress_bytes_per_s": 7.0,
           "powered_idle_w": {"mxu": 4.0}, "instructions": {"exp": {"issue_cycles": 1, "dynamic_pj": 5.0}},
           "vector_rates": {"fma": 4.0}}
    ns.scale_logic(row, s)
    assert row["energy_pj_per_mac"]["int8"] == pytest.approx(s.f("logic_energy"))
    assert row["leakage_w"] == pytest.approx(2.0 * s.f("leakage"))
    assert row["area_mm2"] == pytest.approx(3.0 * s.f("logic_area"))
    assert row["logic_area_estimate_mm2"] == pytest.approx(6.0 * s.f("logic_area"))
    assert row["powered_idle_w"]["mxu"] == pytest.approx(4.0 * s.f("logic_energy"))
    assert row["instructions"]["exp"]["dynamic_pj"] == pytest.approx(5.0 * s.f("logic_energy"))
    assert (row["freq_ghz"], row["internal_energy_fraction"]["energy_pj_per_mac:int8"],
            row["operand_ingress_bytes_per_s"], row["instructions"]["exp"]["issue_cycles"],
            row["vector_rates"]["fma"]) == (0.3, 0.5, 7.0, 1, 4.0)


def test_openram_macro_scaled_only_under_a_node():
    base = openram.macro("freepdk45", 512, 64, 1, "1rw")
    with ns.use(3) as s:
        scaled = openram.macro("freepdk45", 512, 64, 1, "1rw")
        raw = openram.macro("freepdk45", 512, 64, 1, "1rw", node_scaled=False)
    assert scaled["area_mm2"] == pytest.approx(base["area_mm2"] * s.f("sram_area"))
    assert scaled["read_energy_pj"] == pytest.approx(base["read_energy_pj"] * s.f("sram_energy"))
    assert scaled["leakage_w"] == pytest.approx(base["leakage_w"] * s.f("leakage"))
    assert scaled["min_period_ns"] == base["min_period_ns"]
    assert raw["area_mm2"] == base["area_mm2"] and "PREDICTIVE" in scaled["source"]
    assert openram.macro("freepdk45", 512, 64, 1, "1rw")["area_mm2"] == base["area_mm2"]


def test_die_outline_shrinks_with_contents_and_stops_at_the_shoreline():
    from vlsr.fabric import _node_die_area

    def resources(ports):
        return {"phy_landing_mm2": 10.0, "controller_core_mm2": 0.0, "controller_route_mm2": 5.0,
                "additional_phy_mm2": 0.0, "on_die_mm2": 100.0 * ns.scaling(3).f("sram_area"), "edge_ports": ports}

    profile = {"logic_area_estimate_mm2": 400.0 * ns.scaling(3).f("logic_area")}
    with ns.use(3) as s:
        die = {"area_mm2": 840.0, "role": "logic"}
        _node_die_area(die, resources([]), profile, 0.5, 0.0)
        # Controller route (5 mm2 at the node) scales as logic; the 10 mm2 PHY landing does not.
        used_node = 400 * s.f("logic_area") + 100 * s.f("sram_area") + 15
        assert die["area_mm2"] == pytest.approx(840 * used_node / (400 + 100 + 10 + 5 / s.f("logic_area")))
        assert die["node_scaling"]["limited_by"] == "contents"
        # One HBM-like device 14.2 x 11 mm beside the die with 1 mm clearance needs a side of sqrt(156.2) + 1 mm.
        die = {"area_mm2": 840.0, "role": "logic"}
        _node_die_area(die, resources([{"mm": 6.0, "outside_area_mm2": 156.2}]), profile, 0.5, 1.0)
        assert die["area_mm2"] == pytest.approx((math.sqrt(156.2) + 1.0) ** 2)
        assert die["node_scaling"]["limited_by"] == "shoreline"
        # Two stacks with their 14.2 x 11 mm outline, one per opposite edge: the side spans the 14.2 mm long side.
        die = {"area_mm2": 840.0, "role": "logic"}
        port = {"mm": 6.0, "outside_area_mm2": 156.2, "outside_outline_mm": [14.2, 11.0]}
        _node_die_area(die, resources([port, port]), profile, 0.5, 1.0)
        assert die["area_mm2"] == pytest.approx(14.2 ** 2)
        # Four stacks: two per edge with 1 mm between them -> 2 x 14.2 + 1 = 29.4 mm side.
        die = {"area_mm2": 840.0, "role": "logic"}
        _node_die_area(die, resources([port] * 4), profile, 0.5, 1.0)
        assert die["area_mm2"] == pytest.approx(29.4 ** 2)


def test_chip_spec_accepts_nodes_and_refuses_others():
    from vlsr.chipspec import ChipSpecError, compile_chip

    spec = {"chip": "t", "base": "design:interposer_25d", "process": {"node": 3}}
    assert compile_chip(spec).design_edits["node_nm"] == 3
    assert "node_nm" not in compile_chip({**spec, "process": {"node": 45}}).design_edits
    with pytest.raises(ChipSpecError, match="process.node"):
        compile_chip({**spec, "process": {"node": 10}})


def test_good_die_cost_by_node_and_stitching():
    from vlsr.dollar_model import Die, good_die_cost

    d7 = good_die_cost(Die("x", 100.0, 7))
    assert d7["d0"] == 0.09                                    # TSMC N7, Technology Symposium 2020
    d45 = good_die_cost(Die("x", 100.0, 45))
    assert d45["d0"] == 0.1
    # Negative binomial by hand: Y = (1 + A D0 / alpha)^-alpha, A = 1 cm2, D0 0.09, alpha 2.
    assert d7["yield_"] == pytest.approx((1 + 0.09 / 2) ** -2, rel=1e-12)
    with pytest.raises(ValueError, match="reticle"):
        good_die_cost(Die("big", 1000.0, 5))
    big = good_die_cost(Die("big", 1000.0, 5), stitched=True)
    assert big["reticle_fields"] == 2 and big["stitch_yield"] == pytest.approx(0.99)
    assert big["yield_"] == pytest.approx((1 + 10.0 * 0.10 / 2) ** -2 * 0.99, rel=1e-12)

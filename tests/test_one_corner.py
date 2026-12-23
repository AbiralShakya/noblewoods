"""Options that came out of closing the circuit review: HBM standby and interface, an SRAM cell that reads."""
import pytest
import test_engine_fixes as fixes

from vlsr import hbm_phy, sram_cell
from vlsr.dram_published_energy import MEASURED_IDLE, measured_hbm_standby


# the deeper cells fit this die only beside the tiles, loaded at 16 rows a clock
TILES = {**fixes.CHIP, "compute": {**fixes.CHIP["compute"], "arrays": {**fixes.CHIP["compute"]["arrays"], "weight_load": {"rows_per_cycle": 16, "mode": "broadcast"}}}}


def level(name, **options):
    return next(m for m in fixes.hardware(**options).memory if m.name == name)


def test_hbm_standby_comes_from_the_measured_boards():
    low, high = (measured_hbm_standby(b, 64)[0] for b in ("per_stack", "per_channel_high"))
    assert low == pytest.approx(sum(MEASURED_IDLE["w"]) / 3 / 6 - 32 * MEASURED_IDLE["refresh_w_per_pseudochannel"])
    assert 5.8 < low < 6.4 and 14 < high < 15


@pytest.mark.parametrize("name", hbm_phy.PJ_PER_BIT)
def test_hbm_interface_is_charged_and_survives_resizing(name):
    from vlsr.link_resizing import resized_link
    plain, charged = (fixes.hardware(**o).link("hbm_attachment") for o in ({}, {"hbm_phy": name}))
    extra = hbm_phy.PJ_PER_BIT[name]
    assert charged.energy_pj_per_bit - plain.energy_pj_per_bit == pytest.approx(extra)
    for miller in (0.0, 2.0):
        assert resized_link(charged, miller)[0].energy_pj_per_bit - resized_link(plain, miller)[0].energy_pj_per_bit == pytest.approx(extra)


def test_hbm_interface_takes_die_area():
    """10 mm2 for 4,096 lanes: the deeper chip with 16 MiB of shared SRAM no longer fits, and says why."""
    assert hbm_phy.LANE_MM2 * 4096 == pytest.approx(10.24)
    with pytest.raises(ValueError, match="additional PHY 10.2"):
        fixes.hardware(TILES, weight_load="dot_tiles", corner="library_deeper", expert_weights="streamed", sram_cell="wide", hbm_phy="soi32")


def test_wider_cell_costs_area_energy_and_leakage():
    plain, wide, one = level("local"), level("local", sram_cell="wide"), level("local", sram_cell="wide_1v1")
    assert wide.leakage_w / plain.leakage_w == pytest.approx(sram_cell.LEAK["wide"])
    assert plain.energy_pj_per_bit < wide.energy_pj_per_bit < one.energy_pj_per_bit < 1.2 * plain.energy_pj_per_bit
    assert wide.area_mm2 / plain.area_mm2 == pytest.approx(1.046, abs=.002)


def test_library_corner_clocks_the_die_at_its_slowest_routed_block():
    from vlsr.array_corrections import LIBRARY_NS
    arrays = lambda **o: next(u for u in fixes.hardware(TILES, weight_load="dot_tiles", **o).compute if u.kind == "systolic")
    for name, periods in LIBRARY_NS.items():
        unit = arrays(corner=name)
        assert unit.freq_ghz == pytest.approx(1 / max(periods.values()))
    plain, deeper = arrays(), arrays(corner="library_deeper")
    assert deeper.area_mm2 > plain.area_mm2 and deeper.energy_pj_per_mac["bf16"] > plain.energy_pj_per_mac["bf16"]
    assert deeper.energy_pj_per_mac["int8"] == plain.energy_pj_per_mac["int8"]


def test_a_die_held_near_its_limit_is_priced():
    """A uniform temperature has no mesh error, so no finer mesh is asked for."""
    chip = {**fixes.CHIP, "thermal": {"mode": "fixed", "junction_c": 85}}
    row = fixes.compile_chip(chip).evaluate(str(fixes.REPO / "examples/chips/qwen4_35b_a3b_config.json"), 1, 4096, phase="decode")
    assert row["feasible"] and row["energy_j_per_token"] > 0

"""Opt-in array shape, weight buffering and dataflow (vlsr/array_design.py) against hand values."""
import copy
from types import SimpleNamespace

import pytest
import yaml

from vlsr import array_design as ad
from vlsr._resources import resource_path
from vlsr.chipspec import ChipSpecError, compile_chip, runner

MODEL = str(resource_path("examples", "chips", "qwen4_35b_a3b_config.json"))
LOAD = {"rows_per_cycle": 32, "mode": "broadcast"}


def spec(**arrays):
    s = yaml.safe_load(resource_path("examples", "chips", "nw45_vlsr.yaml").read_text())
    s["thermal"] = {"mode": "fixed", "junction_c": 25}
    if arrays:
        s["compute"]["arrays"] = arrays
    return s


def hardware(**arrays):
    return runner.hardware_spec(compile_chip(spec(**arrays)), MODEL, 1, 4096)


def design(shape=(64, 64), dataflow="weight_stationary", buffer="pipelined", mode="broadcast", rows=32):
    return {"shape": list(shape), "dataflow": dataflow, "buffer": buffer, "mode": mode, "rows_per_cycle": rows,
            "accumulator": True, "bus": None}


def test_files_without_the_fields_never_reach_the_module():
    for name in ("nw45_vlsr", "nw7_vlsr", "nw45_final"):
        assert "array_design" not in compile_chip(resource_path("examples", "chips", f"{name}.yaml")).design_edits


def test_stating_todays_array_gives_todays_hardware():
    today = hardware()
    stated = hardware(count=8, shape=[64, 64], weight_load=LOAD, accumulator="hand", dataflow="weight_stationary")

    def bare(unit):
        d = copy.deepcopy(vars(unit))
        d.pop("assumptions"), d.pop("source")
        return d
    assert [bare(u) for u in stated.compute] == [bare(u) for u in today.compute]
    assert {k: v.bandwidth_bytes_per_s for k, v in stated.links.items()} == {
        k: v.bandwidth_bytes_per_s for k, v in today.links.items()}
    gate = lambda hw: hw.meta["fabric"]["logic"]["array_clock_gating"]
    assert gate(stated) == gate(today)


def test_a_tall_array_by_hand():
    u = hardware(count=8, shape=[128, 32], weight_load=LOAD, accumulator="hand").compute[0]
    assert tuple(u.shape) == (128, 128) and u.systolic_columns_by_format == {"int8": 32, "bf16": 16}
    # int8: 127 rows + 31 columns. bf16 has two registers inside each multiplier-adder: 128 x 3 + 15 + 1.
    assert u.systolic_fill_cycles_by_format == {"int8": 158, "bf16": 400}
    assert u.count * u.shape[1] * u.shape[0] * u.macs_per_pe_per_cycle["int8"] == 32768


def test_regions_merge_when_arrays_are_few_and_never_split():
    many = hardware(count=32, shape=[32, 32], weight_load=LOAD, accumulator="hand")
    assert next(m for m in many.memory if m.name == "local").addressable_regions == 8
    hw = hardware(count=2, shape=[128, 128], weight_load=LOAD, accumulator="hand")
    base = hardware()
    for tier in ("local", "sram"):
        new, old = (next(m for m in h.memory if m.name == tier) for h in (hw, base))
        assert new.addressable_regions == 2 and old.addressable_regions == 8
        assert (new.capacity_bytes, new.bandwidth_bytes_per_s) == (old.capacity_bytes, old.bandwidth_bytes_per_s)
        assert new.energy_pj_per_bit > old.energy_pj_per_bit            # a region four times as big has longer wires


def test_broadcast_loader_matches_the_stored_hand_entries():
    import json
    stored = json.loads(ad.HAND.read_text())["broadcast"]
    for rows, area in stored["area_mm2_per_array"].items():
        assert ad.loader_area_mm2((64, 64), int(rows)) == pytest.approx(area, rel=1e-12)
    # Twice the height, twice the wire; the write itself does not change.
    wire, write = stored["wire_pj_per_weight"]["int8"], stored["write_pj_per_weight"]["int8"]
    assert ad.loader_pj("int8", (128, 32)) == pytest.approx(write + wire, rel=0.02)
    assert ad.loader_layers(32) == pytest.approx(1.40, abs=0.01)


def test_registers_by_hand():
    # int8: 8 + 2 x 32 against 2 x 8 + 32. bf16, three sums in flight: 16 + 6 x 32 against 2 x 16 + 32.
    assert ad.os_register_bits("int8", 0) == 24 and ad.os_register_bits("bf16", 2) == 144
    base = ad.mesh("int8", (64, 64))
    single = ad.adjust_mesh(base, design(buffer="single"))
    assert base["area_mm2_cells"] - single["area_mm2_cells"] == pytest.approx(4096 * 8 * 4.522e-6, rel=1e-9)
    moving = ad.adjust_mesh(base, design(dataflow="output_stationary"))
    assert moving["energy_pj_per_mac"] - base["energy_pj_per_mac"] == pytest.approx(base["weight_shift_pj_per_write"])


def test_output_stationary_panel_cycles_by_hand():
    from vlsr.mappers.base import Panel
    u = hardware(count=8, shape=[64, 64], dataflow="output_stationary").compute[0]
    assert u.dataflow == "output_stationary"
    fake = lambda *a: (Panel(64, 64, 1, 0.0, 0.0, {}), 0, 0, {})
    cycles = lambda **op: ad._output_stationary_cycles(fake)(
        SimpleNamespace(**op), u, "output_stationary", 64, 64)[0].array_cycles
    # 16 panels on 8 arrays: two each, so half the 126-cycle fill per panel; K = 2,048 hides the 64-cycle drain.
    assert cycles(compute_fmt="int8", count=1, m=64, n=1024, k=2048) == 2048 + 63
    # bf16 holds three sums per PE: draining 64 rows takes 192 cycles, longer than K = 128. 32 panels, four each.
    assert cycles(compute_fmt="bf16", count=1, m=64, n=1024, k=128) == 192 + 224 / 4


def test_scope_is_undone():
    import vlsr.logic as logic
    from vlsr.backends import openroad
    from vlsr.mappers import systolic
    before = logic.logic_profile, openroad.matrix_mesh, systolic._panel
    with pytest.raises(RuntimeError), ad.scope(design()):
        assert openroad.matrix_mesh is not before[1]
        raise RuntimeError
    assert (logic.logic_profile, openroad.matrix_mesh, systolic._panel) == before


def test_block_scaling_against_routed_meshes():
    rows = ad.check_against_routed()
    macro = [r for r in rows if r["kind"] == "macro"]
    assert {(r["format"], *r["mesh"]) for r in macro} == {("int8", n, n) for n in (16, 32, 64)} | {
        ("bf16", n, n) for n in (16, 32)}
    assert max(abs(r["area"]) for r in macro) < 0.1 and max(abs(r["power"]) for r in macro) < 2.2
    assert all(-6.1 < r["period"] < 0 for r in macro)          # our clock is 2 to 6% too fast, more as bf16 grows
    assert max(abs(r["energy_per_mac"]) for r in rows if r["kind"] == "flat") < 2.1


@pytest.mark.parametrize("arrays, word", [
    ({"shape": [100, 64]}, "power of two"), ({"shape": [512, 64]}, "power of two"), ({"shape": 64}, "rows, columns"),
    ({"dataflow": "row_stationary"}, "sliding filter row"), ({"dataflow": "nearest"}, "dataflow"),
    ({"shape": [128, 128], "weight_load": {"rows_per_cycle": 64, "mode": "broadcast"}}, "widest loader we routed"),
    ({"weight_load": {"rows_per_cycle": 2, "mode": "shift_chain"}}, "shift_chain"),
    ({"weight_load": {"buffer": "triple"}}, "buffer"), ({"shape": [64, 64], "colour": 1}, "colour"),
    ({"bus_bytes_per_cycle": 0}, "bus_bytes"),
])
def test_refusals(arrays, word):
    with pytest.raises(ChipSpecError, match=word):
        compile_chip(spec(**arrays))


def test_output_stationary_builds_no_weight_loader():
    stated = compile_chip(spec(dataflow="output_stationary", weight_load=LOAD)).design_edits["array_design"]
    assert stated["mode"] is None and ad.array_cost(stated)["loader_mm2"] == 0


def test_256_square_does_not_fit_the_die():
    with pytest.raises(ValueError, match="only 840"):
        hardware(count=1, shape=[256, 256], weight_load=LOAD, accumulator="hand")

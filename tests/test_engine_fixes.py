"""The opt-in corrections of vlsr/accuracy.py: off they change nothing, and on each one does what its evidence says."""
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

from vlsr import accuracy, rack
from vlsr import dram_timing as dt
from vlsr.chipspec import ChipSpecError, compile_chip, runner

REPO = Path(__file__).resolve().parents[1]
CHIP = yaml.safe_load((REPO / "examples/chips/nw45_vlsr.yaml").read_text())
HBM_READS = {"hbm_row_limits": "per_pseudochannel", "hbm_pages": "shared", "hbm_objects": "contiguous",
             "hbm_controller_energy": "by_activation"}
EXPERT = 3 << 20


def hardware(chip=CHIP, **options):
    import vlsr.design as dm
    import vlsr.packaging_compare as pc
    chip = compile_chip({**chip, "accuracy": options} if options else dict(chip))
    path = chip.base_path.with_name("interposer_25d.yaml")
    with runner._design_scope(chip.design_edits):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str((REPO / "examples/chips/qwen4_35b_a3b_config.json").resolve()))
        return dm._load_design_hardware(d["hardware"])


def hbm(**options):
    return next(m for m in hardware(**options).memory if m.name == "hbm")


def share(level, pattern, size=1 << 30):
    if pattern == "stream":
        return dt.dram_bandwidth(level, "stream", stream_bytes=float(size))["fraction_of_rated"]
    return dt.dram_bandwidth(level, "random", row_bytes=float(size), random_allocations=(float(size) * max(64, (1 << 26) // size),))["fraction_of_rated"]


@pytest.fixture(scope="module")
def base():
    return hardware()


# ---------------------------------------------------------------- off by default

def test_off_by_default_and_refused_when_wrong(base):
    assert "accuracy" not in compile_chip(dict(CHIP)).design_edits
    assert all(accuracy.choice(name) is None for name in accuracy.OPTIONS)
    text = json.dumps(base.to_dict(), default=str)
    assert not any(field in text for field in ("weight_arrival", "wave_row_cycles_by_format", "fold_drain_basis", "column_cadence_ns"))
    for bad in ({"weight_load": "fast"}, {"no_such_fix": "on"}, ["weight_load"]):
        with pytest.raises(ChipSpecError):
            compile_chip({**CHIP, "accuracy": bad})
    with accuracy.scope({"weight_load": "skewed"}):
        assert accuracy.choice("weight_load") == "skewed"
    assert accuracy.choice("weight_load") is None


# ---------------------------------------------------------------- weight loading

@pytest.mark.parametrize("rows,columns,per_clock,hop", [(8, 8, 4, 1), (8, 8, 1, 1), (8, 4, 4, 3)])
def test_register_simulation_finds_the_spacing(rows, columns, per_clock, hop):
    from vlsr.derivations.weight_load_sim import least_spacing
    from vlsr.weight_arrival import spacing
    load = rows // per_clock
    assert least_spacing(rows, columns, per_clock, hop, "together")[0] == spacing(columns, per_clock, hop, load)
    assert least_spacing(rows, columns, per_clock, hop, "skewed")[0] == load


@pytest.mark.parametrize("columns,hop,expected", [(64, 1, 95), (32, 3, 125)])
def test_full_size_broadcast_spacing(columns, hop, expected):
    from vlsr.derivations.weight_load_sim import run
    from vlsr.weight_arrival import spacing
    assert spacing(columns, 32, hop, 2) == expected
    starts = [hop * (g * 32 + 31) + columns - 1 - expected for g in range(2)]
    assert run(64, columns, 32, hop, expected, "together", starts, tiles=6).all()
    assert not run(64, columns, 32, hop, expected - 1, "together", starts, tiles=6).all()


def test_gemmini_chain_needs_one_clock_a_row():
    from vlsr.derivations.weight_load_sim import chain
    assert [chain(8, 8, p) for p in (7, 8, 9)] == [False, True, True]


def test_loader_reaches_the_mappers_and_its_registers_are_paid_for(base):
    from vlsr.weight_arrival import delay_words, load_cycles
    now, drawn = base.unit("mxu"), hardware(weight_load="together").unit("mxu")
    assert [load_cycles(u, 64, f) for u in (now, drawn) for f in ("int8", "bf16")] == [2, 2, 95, 125]
    assert drawn.area_mm2 == now.area_mm2 and drawn.energy_pj_per_mac == now.energy_pj_per_mac
    assert delay_words(32, 16, 3) == sum(c + 3 * i for i in range(16) for c in range(32))
    with pytest.raises(ValueError, match="only 840.0 mm"):               # 32 rows a clock: the registers do not fit
        hardware(weight_load="skewed")
    chip = {**CHIP, "compute": {**CHIP["compute"], "arrays": {**CHIP["compute"]["arrays"], "weight_load": {"rows_per_cycle": 16, "mode": "broadcast"}}}}
    plain, skewed = hardware(chip).unit("mxu"), hardware(chip, weight_load="skewed").unit("mxu")
    assert load_cycles(skewed, 64, "bf16") == load_cycles(plain, 64, "bf16") == 4
    bits = 8 * delay_words(64, 16, 1) + 16 * delay_words(32, 16, 3)
    assert (skewed.area_mm2 - plain.area_mm2) / 8 > bits * 4.522e-6       # flip-flops alone, before their placement density
    assert skewed.stationary_write_energy_pj["int8"] > 4 * plain.stationary_write_energy_pj["int8"]
    assert skewed.leakage_w > plain.leakage_w


# ---------------------------------------------------------------- HBM reads

def test_expert_reads_open_whole_pages_and_reach_stream_rate():
    before, after = hbm(), hbm(**HBM_READS)
    assert dt.gather_layout(before, EXPERT)["activations"] == 12288 and dt.gather_layout(after, EXPERT)["activations"] == 3072
    assert dt.gather_layout(after, 256)["activations"] == 1               # a lone stripe still opens a row
    assert share(before, "random", EXPERT) == pytest.approx(0.36, abs=0.01)
    assert share(after, "random", EXPERT) == pytest.approx(share(after, "stream"), rel=0.01)
    assert share(after, "stream") == share(before, "stream")               # these four change no stream


def stored():
    return {(r["timing"], r["tccdr"], r["mapping"], r["queue"], r["pattern"]): r["share"]
            for r in json.loads((REPO / "vlsr/backends/ramulator_data/hbm4.json").read_text())["rows"]}


def test_closed_form_against_ramulator():
    """The fast path beside the runs with the same row budgets. It is always the faster of the two."""
    table = stored()
    for gap in (2, 3):
        level = hbm(**HBM_READS, hbm_bank_groups=f"stack_id_gap_{gap}")
        assert level.dram_timing["timings_ns"]["tRFC_all"] == 490.0          # 48 GiB in twelve dice: 32 Gibit each
        for pattern, worst in (("read", 0.07), ("runs_24576", 0.07), ("runs_8192", 0.10), ("runs_256", 0.14), ("runs_128", 0.03), ("runs_1024", 0.26)):
            size = int(pattern.partition("_")[2] or 0)
            ours = share(level, "stream") if not size else share(level, "random", size * (128 if size > 256 else 1))
            assert 0 < ours / table["engine", gap, "page", 128, pattern] - 1 < worst, (gap, pattern)


def test_ramulator_timing_prices_real_steps_as_their_own_runs_do():
    """memory.hbm.timing: ramulator looks shares up. The largest request groups of three real steps were also simulated whole."""
    table, groups = stored(), json.loads((REPO / "physical/ramulator/hbm_requests.json").read_text())["groups"]
    for gap, name in ((3, "ramulator"), (2, "ramulator_gap_2")):
        chip = {**CHIP, "memory": {**CHIP["memory"], "hbm": {**CHIP["memory"]["hbm"], "timing": name}}}
        level = next(m for m in hardware(chip).memory if m.name == "hbm")
        errors = []
        for users, found in groups.items():
            for i, g in enumerate(found):
                if g["pattern"] == "random":
                    out = dt.dram_bandwidth(level, "random", row_bytes=g["row_bytes"], random_allocations=tuple(g["allocations"]))
                else:
                    parts = tuple(dt.DirectionBytes(*a) for a in g["allocations"])
                    out = dt.dram_bandwidth(level, "stream", stream_allocations=parts,
                                            read_fraction=sum(p.read_bytes for p in parts) / sum(p.bytes for p in parts))
                assert out["binding"] in ("simulated HBM4", "finite channel stripe")
                errors.append(abs(out["wire_fraction_of_rated"] / table["ramulator", gap, "page", 128, f"step_{users}_{i}"] - 1))
        assert statistics.median(errors) < 0.01 and max(errors) < 0.05
    with pytest.raises(ValueError, match="leave hbm_bank_groups out"):
        hbm(hbm_timing="ramulator", hbm_bank_groups="stack_id_gap_2")


def test_writes_survive_in_the_stored_runs():
    """Without physical/ramulator/readwrite_trace_addr.patch the controller merges them: a write stream then reads 0.04."""
    table = stored()
    assert table["ramulator", 3, "page", 128, "write"] > 0.8 and table["ramulator", 3, "page", 128, "mix_50"] > 0.5


def test_controller_energy_follows_opened_rows():
    from vlsr.mappers.base import LevelTraffic
    before, after = hbm(), hbm(**HBM_READS)
    read = LevelTraffic(read_bytes=float(EXPERT), random=True, row_bytes=float(EXPERT))
    dq = dt.DirectionBytes(float(EXPERT), 0.0)
    per_burst = [dt.controller_energy_pj(level, read, dq) / (EXPERT / 32) for level in (before, after)]
    assert per_burst[0] == pytest.approx(415.79, abs=0.01)
    assert per_burst[1] == pytest.approx(7.69 + (415.79 - 7.69) / 32, abs=0.01)


# ---------------------------------------------------------------- the rest of the chip

def test_bus_width_and_repeaters(base):
    from vlsr.bus_clock import option
    lanes = {name: h.links["logic_controller_to_bank"].lanes for name, h in (
        ("now", base), ("m8", hardware(bus_cross_section="m8")), ("both", hardware(bus_cross_section="m8_m10")))}
    side_um = math.sqrt(840) * 1000
    assert lanes["now"] * 0.8 > side_um                                    # 41 mm of wires through a 29 mm side
    assert lanes["m8"] == math.floor(side_um / 2 / 0.8) // 8 * 8
    assert lanes["both"] * 0.8 / 1.5 < side_um / 2 + 1
    assert option(1, "coupled") == option(1)
    assert option(2, "coupled")["energy_factor"] / option(2)["energy_factor"] == pytest.approx(1.046, abs=0.001)
    with pytest.raises(ValueError, match="7 nm wire"):
        hardware(bus_cross_section="asap7_m9")


def test_glitches_and_drain(base):
    now, fixed = base.unit("mxu"), hardware(array_glitches="counted", array_drain="by_format").unit("mxu")
    assert fixed.energy_pj_per_mac["int8"] - now.energy_pj_per_mac["int8"] == pytest.approx(1.4246, abs=1e-3)
    assert fixed.energy_pj_per_mac["bf16"] / now.energy_pj_per_mac["bf16"] == pytest.approx(1.901, abs=1e-3)
    assert fixed.fold_drain_basis == "by_format" and fixed.fill_drain_cycles("bf16") == 224


def test_power_gate_breaks_even_later_at_7nm():
    spec = {**CHIP, "process": {"node": 7}}
    modes = {}
    for name, extra in (("now", {}), ("node", {"accuracy": {"power_gate_breakeven": "by_node"}})):
        chip, doc = compile_chip({**spec, **extra}), {}
        import vlsr.packaging_compare as pc
        doc = pc._design(str(chip.base_path.with_name("interposer_25d.yaml")), "decode", "shared", None, 1)
        runner._mutate(doc, chip, "m")
        modes[name] = doc["hardware"]["logic"]["array_power_modes"]["t_breakeven_s"]
    assert modes == {"now": 3.93e-07, "node": pytest.approx(5.895e-06)}


def test_long_package_wire_is_a_line():
    from silicon.links import characterize_link_detailed
    from silicon.tech import load_tech
    from vlsr import package_technology as pt
    from vlsr.stack.steps.interposer import ENGINE_LINK
    rate = {}
    for name, how in (("elmore", nullcontext()), ("solved", accuracy.scope({"package_wires": "solved"}))):
        with how, pt.active("organic_c4"):
            tech = load_tech("45nm")
            for mm in (2, 15):
                d = characterize_link_detailed("x", tech, "interposer_25d", length_mm=mm, bump_pitch_um=tech.interposer.bump_pitch_um, **ENGINE_LINK)[1]
                rate[name, mm] = d.link_rate_gbps
                if mm == 15:
                    flight = mm * math.sqrt(float(tech.interposer.rdl["dielectric"])) / 0.2998
                    assert (d.delay_ps > flight) == (name == "solved")      # Elmore's edge arrives faster than light does
    assert rate["elmore", 15] > 8 and rate["solved", 15] <= 3 and rate["solved", 2] > 8


# ---------------------------------------------------------------- rack, optics, heat

def test_nvlink5_latency_scored_on_the_points_left_out():
    data = json.loads((REPO / "data/rack/gb200_allreduce.json").read_text())

    def errors(curve):
        out = []
        for g, times in data["all_reduce_us"][curve].items():
            for size, us in zip(data["bytes"], times):
                if (g, size) not in (("2", 128), ("64", 128)):             # the two it was fitted on
                    out.append(abs(rack.flat("all_reduce", size, int(g), rack.levels("nvl72", int(g))[0], curve)["seconds"] * 1e6 / us - 1))
        return statistics.median(out)
    ring, tree = errors("ring"), errors("tree")
    with accuracy.scope({"nvlink5_latency": "fitted"}):
        assert rack.nvlink5_terms() == pytest.approx((2.894, 2.313), abs=0.001)
        assert ring > 1.3 and errors("ring") < 0.15
        assert errors("tree") > tree > 0.5                                 # the tree form is wrong on this machine either way


def test_published_switch_count():
    derived = rack.levels("nvl72", 72)[0]
    with accuracy.scope({"switch_chips": "published"}):
        stated = rack.levels("nvl72", 72)[0]
    assert (derived.switches, stated.switches) == (41, 18)
    assert stated.switches * 7.2e12 == pytest.approx(72 * 1.8e12)
    assert stated.bytes_per_s == derived.bytes_per_s and any("ASSUMPTION" in note for note in stated.notes)


def test_measured_ring_optics():
    from vlsr import optical_link as ol
    now = ol.link(112)
    with accuracy.scope({"optics": "measured_ring"}):
        ring, mzm = ol.link(112), ol.link(112, "mzm")
    assert ring["losses_db"]["modulator"] == pytest.approx(6.9)
    assert ring["parts_pj_per_bit"]["laser"] / now["parts_pj_per_bit"]["laser"] == pytest.approx(10 ** 0.49)
    assert ring["parts_pj_per_bit"]["ring_heater"] == pytest.approx(2 * now["parts_pj_per_bit"]["ring_heater"])
    assert mzm["losses_db"] == ol.link(112, "mzm")["losses_db"]


def test_bond_heat_values():
    from vlsr.bond_heat import MEASURED, layer
    assert layer(["interposer_25d"]) is None
    assert layer(["hybrid_bond_3d"])["value"] == 0.95 and layer(["hybrid_bond_3d", "microbump_3d"])["value"] == 8.0
    assert all(row["range"][0] <= row["value"] <= row["range"][1] and "doi" in row["source"] for row in MEASURED.values())


# ---------------------------------------------------------------- the reviews' findings

def moe(streamed=False):
    from vlsr.ir import Scenario
    from workloads.builders import build_workload
    from workloads.hf import load_config
    with accuracy.scope({"expert_weights": "streamed"} if streamed else {}):
        return build_workload(load_config(str(REPO / "examples/chips/qwen4_35b_a3b_config.json")), Scenario(phase="decode", batch=16, seq_len=4096))


def test_streamed_experts_are_read_once_by_the_products_that_use_them():
    held, streamed = moe(), moe(streamed=True)
    read = lambda graph: sum(a.read_bytes for op in graph.ops for a in op.accesses if a.tensor.cls == "weight")
    assert any(op.name.endswith("experts.select") for op in held.ops) and not any(op.name.endswith("experts.select") for op in streamed.ops)
    assert read(streamed) == pytest.approx(read(held))
    products = [op for op in streamed.ops if op.name.startswith("L0.experts.gate_up")]
    assert sum(a.read_bytes for op in products for a in op.accesses if a.tensor.cls == "weight") > 2e8      # bytes that had no owner before
    from vlsr.array_corrections import stream_buffer
    assert stream_buffer(2)["bytes"] == 2 * 32 * 128 * 32 and 15 < stream_buffer(2)["area_mm2"] < 25


def test_dataflow_order_refuses_a_fetch_without_an_output():
    from vlsr import kernel_concurrency as kc
    from vlsr.evaluate import EvaluationError, _operation_dependencies
    kc._STATE.update(dependencies="dataflow")
    try:
        with pytest.raises(EvaluationError, match="experts.select"):
            list(_operation_dependencies(moe(), False))
        list(_operation_dependencies(moe(streamed=True), False))
    finally:
        kc._STATE.clear()


def test_one_corner_and_one_sram_clock(base):
    sram = lambda h: next(m for m in h.memory if m.name == "local").bandwidth_bytes_per_s
    slow, clocked = hardware(corner="slow"), hardware(sram_clock="array")
    for unit in ("mxu", "vpu"):
        assert base.unit(unit).freq_ghz / slow.unit(unit).freq_ghz == pytest.approx(1.92)
    assert sram(base) / sram(slow) == pytest.approx(1.92)
    assert sram(clocked) / sram(base) == pytest.approx(base.unit("mxu").freq_ghz / 0.5)
    assert slow.unit("mxu").energy_pj_per_mac == base.unit("mxu").energy_pj_per_mac
    assert base.unit("mxu").freq_ghz / hardware(corner="slow_library").unit("mxu").freq_ghz == pytest.approx(3.495, abs=0.001)


def test_dot_product_tiles_fit_at_the_full_load_rate(base):
    from vlsr.weight_arrival import delay_words, load_cycles, tile_delay_words
    tiles = hardware(weight_load="dot_tiles").unit("mxu")                  # the skewed loader does not fit at 32 rows; this does
    assert load_cycles(tiles, 64, "int8") == 2 and tiles.energy_pj_per_mac["int8"] < base.unit("mxu").energy_pj_per_mac["int8"]
    assert tile_delay_words(32, 64) * 7 < delay_words(64, 32, 1)
    gates, spice = (hardware(weight_load="dot_tiles", array_glitches=g).unit("mxu").energy_pj_per_mac["int8"] for g in ("counted", "spice"))
    assert gates > spice > hardware(array_glitches="spice").unit("mxu").energy_pj_per_mac["int8"]      # it glitches more than the cell it replaces


def test_published_sram_energy_at_7nm():
    from vlsr import node_scaling
    rule = {n: node_scaling.scaling(n).f("sram_energy") for n in (7, 5)}
    with accuracy.scope({"node_sram_energy": "published"}):
        assert node_scaling.scaling(7).f("sram_energy") == pytest.approx(0.75)
        assert node_scaling.scaling(5).f("sram_energy") / 0.75 == pytest.approx(rule[5] / rule[7])
    assert 0.75 / rule[7] > 5

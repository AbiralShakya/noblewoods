"""What the architecture study (docs/studies/architecture.md) rests on: hand counts, events, and the published runs."""
import math
import random

import pytest

from vlsr import accuracy, dollar_model, rack
from vlsr.ideas import add, dataflow, nest as N, operation, price
from vlsr.ideas.library import study_architecture_chiplets as chiplets
from vlsr.ideas.library import study_architecture_fleet as fleet
from vlsr.ideas.library import study_architecture_tiled as tiled
from vlsr.ideas.machine import mesh
from vlsr.ideas.memory import hardware
from vlsr.thermal import select_operating_point


# ---- one operation -------------------------------------------------------------------

def test_an_operation_carries_the_bytes_of_its_shape():
    op = operation("p", m=3, n=5, k=7, fmt="bf16", count=2)
    assert [a.read_bytes + a.write_bytes for a in op.accesses] == [3 * 7 * 2 * 2, 7 * 5 * 2 * 2, 3 * 5 * 2 * 2]
    assert op.flops == 2 * 3 * 5 * 7 * 2
    assert [a.tensor.cls for a in op.accesses] == ["activation", "weight", "activation"]


def test_wrong_operations_say_what_was_expected():
    with pytest.raises(ValueError, match="bfp8.*give input_bytes"):
        operation("p", 8, 8, 8, "bfp8")
    with pytest.raises(ValueError, match="at least 1"):
        operation("p", 0, 8, 8)
    with pytest.raises(ValueError, match="at least one operation"):
        price("tenstorrent_wormhole_n150", [])


def test_a_product_on_a_preset_takes_its_multiplications():
    found = price("tenstorrent_wormhole_n150", [operation("p", 2048, 2048, 2048)])
    assert found.time_s == pytest.approx(2048 ** 3 / (72 * 1024 * 1e9), rel=0.003)
    assert found.operations[0]["bound_by"] == "compute:fpu"


# ---- what the count of a nest got wrong ----------------------------------------------

def _events(turns, load, work, leave):
    """One output tile that every turn adds to; inputs are double buffered; the output leaves when the last turn is done."""
    arrived = started = ended = 0.0
    for k in range(turns):
        arrived = (max(arrived, started) if k else 0.0) + load
        started = max(arrived, ended)
        ended = started + work
    return ended + leave


@pytest.mark.parametrize("seed", range(40))
def test_an_output_many_turns_add_to_leaves_once_at_the_end(seed):
    draw = random.Random(seed)
    turns, load, work, leave = draw.choice((2, 3, 8, 16)), draw.choice((1, 3, 10, 30)), draw.choice((2, 8, 20, 40)), draw.choice((1, 20, 200))
    problem = N.Problem({"R": turns, "E": work}, {"A": N.Tensor("A", N.index("R"), load), "C": N.Tensor("C", N.index("R"), 0.0)} | {"C": N.Tensor("C", (), leave, True, leave)})
    box = N.Machine({"far": N.Level("far", 1e18, 1.0), "near": N.Level("near", 1e18, 1e18)})
    steps, _ = N.resolve([{"level": "far", "for": [["R", "rest"]]}, {"level": "near", "for": [["E", "rest"]]}], problem.dims)
    assert N.analyse(steps, problem, box, homes={"A": "far", "C": "far"}).cycles == pytest.approx(_events(turns, load, work, leave))


@pytest.mark.parametrize("ramp", (0, 2))
def test_a_chain_of_adders_pays_every_hop(ramp):
    net = N.Network("m", "line", {"x": 8}, 4, hop=20, ramp=ramp, add=1)
    _, reach, _ = N._line(net, "C", 64, {"x": 8}, {"x": False}, True, 64)
    assert reach == 7 * (2 * ramp + 20 + 1)
    array = N.Network("a", "line", {"y": 8}, 4, add=1, through=True)                      # in an array a sum moves down a row in the clock that adds
    assert N._line(array, "C", 64, {"y": 8}, {"y": False}, True, 64)[1] == 7


@pytest.mark.parametrize("hop,each", ((1, 64), (20, 64), (20, 8), (5, 100)))
def test_the_farthest_stop_is_served_first_and_may_still_be_last(hop, each):
    stops, width = 8, 4
    net = N.Network("m", "line", {"x": stops}, width, hop=hop)
    busy, reach, _ = N._line(net, "A", each, {"x": stops}, {"x": True}, False, each * stops)
    arrivals = [(sent + 1) * each / width + hop * (stops - sent) for sent in range(stops)]
    assert busy + reach == pytest.approx(max(arrivals))


def test_a_size_below_one_turn_is_one_turn_and_zero_is_refused():
    assert N.evaluate_size("32 * 128 / lanes", {"lanes": 1 << 20}, "here") == 1
    with pytest.raises(N.NestError, match="more than 0"):
        N.evaluate_size("M - 8", {"M": 8}, "here")


def test_a_part_added_to_a_board_adds_its_leakage_to_the_boards_one_figure():
    before = hardware({"extends": "tenstorrent_blackhole_p150"})
    after = hardware(add(before, mesh("noc", 4, 4, bytes_per_clock=32, stop_mm=1.0)))
    alone = hardware(add({"extends": "tenstorrent_wormhole_n150"}, mesh("noc", 4, 4, bytes_per_clock=32, stop_mm=1.0)))["memory"][-1]["leakage_w"]
    assert alone > 0
    assert after["memory"][-1]["leakage_w"] == 0
    assert after["package"]["static_power_w"] - before["package"]["static_power_w"] == pytest.approx(alone)


def test_a_sum_without_a_format_is_pointed_out():
    chip = chiplets.package(1, (1, 1))
    how = chiplets.nest("res3a_branch1", (1, 1, 1), (4, 4, 1))
    said = price(dataflow(chip, "res3a_branch1", how), [chiplets.layer("res3a_branch1")]).operations[0]["notes"]
    del chip["compute"][0]["accumulator_fmt"]
    unsaid = price(dataflow(chip, "res3a_branch1", how), [chiplets.layer("res3a_branch1")]).operations[0]["notes"]
    assert any("accumulator_fmt" in n for n in unsaid) and not any("accumulator_fmt" in n for n in said)


# ---- the questions -------------------------------------------------------------------

def test_chiplets_scale_as_the_hand_count_and_not_as_the_silicon():
    one, many = (chiplets.best("res3a_branch1", c)["cycles"] for c in (1, 32))
    work = 28 * 28 * 512 * 256 / (16 * 64)
    assert work <= one < 1.01 * work and work / 32 <= many < 1.2 * work / 32
    assert chiplets.FIG7["res3a_branch1"][32] > 7 * many / one                           # eight times too fast: the study's finding
    near, far = (chiplets.best("res4a_branch1", 4, waits=True, hop=h)["cycles"] for h in (1, 5))
    assert 1.8 < far / near < chiplets.FIG9[-1]


def test_sixteen_nanometres_follow_the_cell_and_the_bit():
    from vlsr import node_scaling
    f = node_scaling.scaling(16).factors
    assert f["logic_area"] == pytest.approx(90 * 576 / (190 * 1400))
    assert f["logic_energy"] == pytest.approx(math.sqrt(90 * 64 / (190 * 140)) * (0.8 / 1.1) ** 2)
    assert f["sram_area"] == pytest.approx(54 * 270 / (190 * 1400) * 0.070 / 0.027)
    found = {(r["quantity"], r["what"]): r["error"] for r in chiplets.parts()}
    assert all(abs(found[key]) < 0.35 for key in found if any(w in key[1] for w in ("weights", "inputs", "global")))       # memories agree with the chip, the router and the multipliers do not
    assert abs(found["energy, pJ", "sums, a clock"]) < 0.05 and found["energy, pJ", "multiply-add"] > 0.9


def test_synchronization_from_one_layer_carries_to_others():
    rows = {(r["layer"], r["chiplets"]): r for r in chiplets.beside_scaling()}
    for layer in ("res2a_branch2b", "res3a_branch1"):
        for count in (4, 8, 32):
            r = rows[layer, count]
            assert 0.6 < float(r["synchronized"]) / r["measured"] < 1.6
        assert float(rows[layer, 32]["free overlap"]) < rows[layer, 32]["measured"] / 10


def test_the_split_dies_cost_what_the_yield_formula_says():
    good = lambda area: math.floor(math.pi * 147 ** 2 / area - math.pi * 294 / math.sqrt(2 * area)) * (1 + 0.1 * area / 100 / 2) ** -2
    assert [r for r in chiplets.dollars() if r["defects/cm2"] == 0.1][0]["four small / one large"] == pytest.approx(4 * good(777) / good(213))


def test_three_measured_parts_carry_the_tiled_chip_to_other_sizes_and_formats():
    known = tiled.characterize("n150")
    assert known["launch_us"] == pytest.approx(7.7, abs=0.1) and known["unpack_bytes_per_clock"] == pytest.approx(46.2, abs=0.2)
    chip = tiled.characterized("n150", "SRAM")
    for fmt, size in (("bfp8", (1024, 2048, 2048)), ("bfp8", (3072, 3072, 3072)), ("bf16", (2048, 2048, 2048)), ("bfp4", (2048, 3072, 3072))):      # none of them characterized it
        assert (("SRAM", fmt, size) not in tiled.CALIBRATED["n150"])
        assert tiled.microseconds(chip, *size, fmt) == pytest.approx(tiled.MEASURED["n150", "SRAM"][fmt][size], rel=0.06)


def test_the_published_energy_is_the_servers_rating_times_the_time():
    watts = {(r["server"], r["request"]): r["kW it implies"] for r in fleet.measured()}
    assert watts["A100", "coding"] == pytest.approx(watts["A100", "conversation"], rel=0.01)
    assert watts["H100", "coding"] / watts["A100", "coding"] == pytest.approx(fleet.RATED_W["H100"] / fleet.RATED_W["A100"], rel=0.01)


# ---- refusals and the clock ----------------------------------------------------------

def test_a_rack_that_does_not_exist_is_refused_before_the_chip_is_simulated(monkeypatch):
    monkeypatch.setattr(rack, "chip_baseline", lambda *a, **k: pytest.fail("simulated"))
    row, = rack.sweep("any", "nvidia_a100_sxm4_80gb", topology="nv4_a100", strategy="tp", gpus=(8,))
    assert "at most 4 chips" in row["skipped"]


def test_a_node_without_a_price_names_those_that_have_one():
    with pytest.raises(KeyError, match="16, 28, 45"):
        dollar_model.good_die_cost(dollar_model.Die("d", 200, 14))


@pytest.mark.parametrize("best", (0.99, 0.86, 0.75, 0.51, 0.3, 0.13))
def test_the_fine_clock_search_ends_just_under_the_limit(best):
    tested = []

    def assess(schedule, clock):
        tested.append(clock)
        return {"status": "within modeled junction limit", "board_limit_exceeded": clock > best}

    halved, _, _ = select_operating_point(lambda c: c, assess, 1.0, floor=None, policy="throttle")
    with accuracy.scope({"clock_search": "fine"}):
        tested.clear()
        fine, schedule, detail = select_operating_point(lambda c: c, assess, 1.0, floor=None, policy="throttle")
    assert halved <= fine <= best and best - fine <= halved / 64
    assert schedule == fine and fine in tested and detail["clock_domain"]["binding"] == ["power limit"]
    assert halved == 2.0 ** math.floor(math.log2(best))                                 # off by default

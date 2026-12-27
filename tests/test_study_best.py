"""The search of vlsr.study, and the parts somebody can bring besides an SRAM macro. Each part put back as ours changes nothing."""
import pytest

import vlsr
from vlsr.study import run_all

CHIP, MODEL = "nw45_vlsr_realistic", "qwen4_35b_a3b"
SAID = {"source": "invented for this test", "kind": "estimate"}


@pytest.fixture(scope="module")
def base():
    return vlsr.study(CHIP, MODEL)


def test_the_search_finds_the_best_of_the_fixed_area_study(base):
    """Sixteen splits that hold D of docs/results/fixed_area.md: 491.3 tokens/s."""
    found = base.best("area", over={"array.load_rows": [8, 16], "local_sram.ports": [256, 512], "lanes": [1024, 2560], "shared_sram.size": ["2MiB", "15MiB"]}, confirm=8)
    first = found.first["as it is"]
    assert first.set == {"array.load_rows": 16, "local_sram.ports": 512, "lanes": 2560, "shared_sram.size": 2 << 20} and first.tokens_per_s["as it is"] == pytest.approx(491.3, abs=0.05)
    assert all(p.used_mm2 <= 840 for p in found.points) and found.tried == 16 and any(p is first for p in found.frontier)
    speeds = [p.tokens_per_s["as it is"] for p in sorted(found.frontier, key=lambda p: p.used_mm2)]
    assert speeds == sorted(speeds)                              # along the frontier more area is more speed


def test_a_budget_in_watts_holds_by_the_engine(base):
    found = base.best("watts", most=60, over={"local_sram.ports": [256, 512], "lanes": [512, 1024]}, confirm=4)
    assert found.points and all(p.watts <= 60 for p in found.points)
    with pytest.raises(vlsr.StudyError, match="most"):
        base.best("watts", over=["lanes"])


def test_arrays_without_numbers_for_a_shape_are_refused_by_name(base):
    row = {"rows": 64, "columns": 64, "load_rows": 8, "area_mm2": 26.8, "leakage_w": 0.3}
    mine = base.replace("array", {"name": "slices", "shapes": [row], **SAID})
    with pytest.raises(vlsr.StudyError, match="no numbers for 64 rows, 64 columns, 16"):
        mine.change(chip={"array.load_rows": 16}).run()
    with pytest.raises(vlsr.StudyError, match="leakage_w"):
        base.replace("array", {"name": "slices", "shapes": [{k: v for k, v in row.items() if k != "leakage_w"}], **SAID})
    assert mine.run().used_mm2 < base.run().used_mm2 - 200 and mine.run().tokens_per_s == base.run().tokens_per_s


def test_our_own_cell_brought_back_and_a_faster_one(base):
    from vlsr.ideas.circuits import installed
    own = installed(CHIP)["mac:bf16"]
    cell = {"name": "ours", "node": own.node, "library": own.library, "period_ns": own.values["period_ns"]["typical"], **{k: own.values[k] for k in ("energy_pj", "idle_pj", "leakage_w", "area_um2")}, **SAID}
    a, same, fast, factor = run_all([base, base.replace("cell", cell, at="mac:bf16"), base.replace("cell", {**cell, "period_ns": 0.8 * cell["period_ns"]}, at="mac:bf16"), base.change(chip={"mac_bf16.period": 0.8})])
    assert (same.tokens_per_s, same.watts) == pytest.approx((a.tokens_per_s, a.watts), rel=1e-9)
    assert fast.tokens_per_s == pytest.approx(factor.tokens_per_s, rel=1e-9) and fast.raw["clock"]["set_by"] == "lane"
    with pytest.raises(vlsr.StudyError, match="mac:int8"):
        base.replace("cell", cell)


def test_a_kernels_own_time(base):
    op = next(o for o in base.run().operations if o["name"] == "state_fused")
    mine = base.replace("kernel time", {"name": "bench", "operation": "state_fused", "ms": 500 * op["time_s"], **SAID})
    assert mine.run().step_s == pytest.approx(base.run().step_s - op["time_s"] / 2) and "a time that was given" in str(mine.why(base))
    with pytest.raises(vlsr.StudyError, match="state_fused"):
        base.replace("kernel time", {"name": "bench", "operation": "state_fuse", "ms": 1, **SAID}).run()


def test_another_memory_and_rates_that_are_only_factors(base):
    memory = {"name": "slow", "capacity": "96GiB", "bytes_per_s": "400GB/s", "read_pj_bit": 4, "write_pj_bit": 4, "latency_ns": 60, "standby_w": 5, "streaming": 0.85, "random": 0.4, "granule": 32, **SAID}
    slow, bus, same = run_all([base.replace("memory", memory), base.change(chip={"bus.bandwidth": 1.5}), base.change(chip={"bus.clocks": 3})])
    assert slow.tokens_per_s < 0.8 * base.run().tokens_per_s and bus.tokens_per_s == pytest.approx(same.tokens_per_s, rel=1e-3)
    with pytest.raises(vlsr.StudyError, match="0.85 and not 85"):
        base.replace("memory", {**memory, "streaming": 85})


def test_state_out_of_the_way_of_the_sums():
    """docs/results/two_port_macro.md: 64 users ran slower than 16 because the state took the partial sums' place."""
    sixteen, before, after = run_all([vlsr.study(CHIP, "qwen3_5_2b", users=16), vlsr.study(CHIP, "qwen3_5_2b", users=64), vlsr.study(CHIP, "qwen3_5_2b", users=64).change(chip={"state.in": "HBM"})])
    assert before.tokens_per_s < sixteen.tokens_per_s < after.tokens_per_s

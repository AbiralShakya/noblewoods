"""vlsr/working_room.py: which comes first in the die's SRAM, and what the report says about it."""
from types import SimpleNamespace

import pytest

from vlsr import working_room
from vlsr.evaluate import plan_residency
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.spec import hardware_from_dict

KIB = 1024


def machine(sram_kib):
    source = {"source": "test"}
    return hardware_from_dict({
        "name": "two memories", "tech": "", "source": "test",
        "compute": [{"name": "vpu", "kind": "vector", "count": 1, "freq_ghz": 1.0, "vector_rates": {"fma": 1.0}, "flops_per_cycle": 2.0, "energy_pj_per_flop": 1.0, "executes": ["vector"], **source}],
        "memory": [{"name": "sram", "capacity": f"{sram_kib}KiB", "bandwidth": "100GB/s", "energy_pj_per_bit": 0.1, "technology": "sram", "location": "on_die", "scope": "per_chip", **source},
                   {"name": "dram", "capacity": "1GiB", "bandwidth": "10GB/s", "energy_pj_per_bit": 4.0, "technology": "hbm3", "location": "package_25d", "scope": "per_chip", "staged_through": [], **source}],
        "links": {}, "fusion": {"patterns": ["none"]}, "system": {"chips": 1}})


def step():
    """Three layers with 32 KiB of state each, one buffer of 16 KiB that all three write and read in turn."""
    state = [Tensor(f"state{i}", "recurrent_state", 32 * KIB, "fp32", shared_across_batch=False) for i in range(3)]
    buffer = Tensor("buffer", "activation", 16 * KIB, "bf16", shared_across_batch=False)
    ops = [Op(f"L{i}", "vector", "decode", 2.0, "fp32", (Access(s, s.bytes, s.bytes), Access(buffer, buffer.bytes, buffer.bytes)), m=1, n=1, vector_ops={"fma": 1.0}, layer=i) for i, s in enumerate(state)]
    return Workload("toy", "decode", 1, 1, 1, ops)


def homes(sram, room=None):
    return plan_residency(machine(sram), step(), working_room=room)[0]


def test_state_first_leaves_the_buffer_outside():
    h = homes(64)
    assert [h[f"state{i}"] for i in range(3)] == ["sram", "sram", "dram"] and h["buffer"] == "dram"


def test_working_room_first():
    h = homes(64, {"sram": 0.0})
    assert h["buffer"] == "sram" and sorted(h[f"state{i}"] for i in range(3)) == ["dram", "dram", "sram"]
    assert homes(64, {"sram": 20 * KIB})["state0"] == "dram"                     # 48 KiB left, 20 kept for sums
    assert set(homes(64, {"sram": float("inf")}).values()) == {"sram", "dram"} and homes(64, {"sram": float("inf")})["buffer"] == "sram"


def test_state_takes_the_room_when_nothing_else_can_hold_it():
    hw = machine(64)
    only = [m for m in hw.memory if m.name == "sram"]
    from dataclasses import replace
    wl = step()
    wl = Workload("toy", "decode", 1, 1, 1, wl.ops[:1])
    home = plan_residency(replace(hw, memory=only), wl, working_room={"sram": float("inf")})[0]
    assert home == {"state0": "sram", "buffer": "sram"}


def report(seconds, free=0.0, taken=0.0, state=64.0):
    level = SimpleNamespace(name="sram", capacity_bytes=64.0 * KIB, used_bytes=64.0 * KIB - free, reserved_staging_bytes=0.0, reserved_scratch_bytes=taken)
    record = lambda name, cls, where, size: SimpleNamespace(tensor=name, cls=cls, level=where, charged_bytes=size, is_transient=False)  # noqa: E731
    return SimpleNamespace(feasible=True, step_time_s=seconds, levels=[level], provenance={}, warnings=[],
                           residency=[record("s0", "recurrent_state", "sram", state * KIB), record("s1", "recurrent_state", "dram", 1.0)])


def chosen(monkeypatch, times):
    monkeypatch.setattr(working_room, "_applies", lambda *a: True)
    hw = SimpleNamespace(memory=[SimpleNamespace(name="sram"), SimpleNamespace(name="dram")], meta={})

    def price(_working_room=None, **_):
        return report(times[0], free=496.0) if _working_room is None else report(times[1], taken=256.0 * KIB / 8) if _working_room["sram"] == float("inf") else report(times[2], taken=256.0 * KIB / 8, state=32.0)
    with working_room.scope("faster"):
        return working_room.choose(price, hw, None, {})


@pytest.mark.parametrize("times,kept", [((1.0, 1.1, 0.5), 1.0), ((1.0, 0.9, 0.8), 0.8), ((1.0, 0.8, 0.85), 0.8), ((1.0, 1.0, 1.0), 1.0)])
def test_never_slower_than_state_first(monkeypatch, times, kept):
    assert chosen(monkeypatch, times).step_time_s == kept


def test_the_report_names_the_cliff(monkeypatch):
    r = chosen(monkeypatch, (1.0, 0.9, 0.8))
    text, = r.warnings
    assert "25.0% longer" in text and "496 bytes were free" in text and "32.0 KiB" in text and "31.5 KiB more" in text
    assert r.provenance["placement_order"]["memories"]["sram"]["state_moved_out_bytes"] == 32 * KIB
    assert not chosen(monkeypatch, (1.0, 0.96, 0.95)).warnings                    # under 10%: in the provenance only


def test_the_new_order_is_off_unless_a_chip_file_asks_for_it(monkeypatch):
    """The default prices a step once, state first, and says nothing of it: every published number is made so."""
    from repro.fixed_area.study import design
    from vlsr.chipspec import compile_chip
    monkeypatch.setattr(working_room, "_applies", lambda *a: pytest.fail("asked"))
    asked = []
    assert working_room.choose(lambda **o: asked.append(o) or "one", None, None, {"a": 1}) == "one" and asked == [{"a": 1}]

    def edits(order):
        s = design()
        s["memory"] = {**(s.get("memory") or {}), "placement_order": order}
        return compile_chip(s).design_edits
    assert "placement_order" not in compile_chip(design()).design_edits and "placement_order" not in edits("state_first")
    assert edits("faster")["placement_order"] == "faster"
    with pytest.raises(ValueError, match="placement_order"):
        edits("sums_first")


def test_the_published_step_of_our_base_chip_and_what_the_option_makes_of_it():
    """Qwen4-35B-A3B, 16 users, AccelForge: 305.6 tokens a second as published, 337.6 with the option or with state and caches pinned to the HBM."""
    from vlsr.mappers.accelforge import accelforge_available
    if not accelforge_available():
        pytest.skip("needs AccelForge")
    import yaml
    from repro.fixed_area.study import ROOT
    from vlsr.chipspec import compile_chip, runner
    spec, model, rate = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text()), str(ROOT / "data/models/qwen4_35b_a3b/config.json"), []
    for memory in ({}, {"placement_order": "faster"}, {"placement": [{"class": c, "level": "hbm"} for c in ("recurrent_state", "kv_cache")]}):
        s = {**spec, "memory": {**(spec.get("memory") or {}), **memory}}
        rate.append(runner.evaluate(compile_chip(s), model, 16, 4096, "decode", options={"estimate_range": False})["tokens_per_s"])
    assert rate == pytest.approx([305.64, 337.60, 337.60], abs=0.01)


def test_the_reported_case_and_a_gpu():
    """Both orders are priced on our base chip; an H100 is not asked."""
    from repro.fixed_area.study import ROOT, design
    from vlsr.chipspec import compile_chip, runner
    spec = design(mapper="analytic")
    spec.setdefault("memory", {})["placement_order"] = "faster"
    chip, model = compile_chip(spec), str(ROOT / "data/models/qwen3_5_2b/config.json")
    r = runner.evaluate(chip, model, 64, 4096, "decode", keep_result=True, options={"estimate_range": False})
    order = r["result"]["report"]["provenance"]["placement_order"]
    assert order["today_over_kept"] >= 1.0 and order["reason"]
    from vlsr.presets import resolve_hardware_path
    from vlsr.spec import load_hardware
    assert not working_room._applies(load_hardware(resolve_hardware_path("nvidia_h100_sxm")), step(), {})


def test_where_sums_may_live_is_stated_and_checked():
    from repro.fixed_area.study import design
    from vlsr.chipspec import compile_chip
    from vlsr.mappers import sum_home

    def chip(value):
        s = design()
        s["compute"]["arrays"]["sums_in"] = value
        return compile_chip(s).design_edits["sums_in"]
    assert chip("beside") == {"memory": "beside", "clocks": 0, "pj_per_bit": 0.0, "bytes_per_clock": None}
    assert chip({"memory": "shared", "clocks": 4, "pj_per_bit": 0.2, "bytes_per_clock": 512})["clocks"] == 4
    assert "sums_in" not in compile_chip(design()).design_edits                   # says nothing: priced as before
    for wrong in ("near", {"memory": "beside", "clocks": 4}, {"memory": "shared", "clocks": -1}, {"memory": "shared", "pj": 1}, {"memory": "shared", "bytes_per_clock": 0}):
        with pytest.raises(ValueError, match="sums_in"):
            chip(wrong)
    ours, theirs = (SimpleNamespace(capabilities=SimpleNamespace(reserves_tiled_scratch=mine)) for mine in (True, False))
    assert sum_home.allowed(ours, ["local", "sram"]) == ["local", "sram"] and sum_home.path(ours, SimpleNamespace(name="sram")) is None      # says nothing
    with sum_home.scope(sum_home.SumHome("beside")):
        assert sum_home.allowed(ours, ["local", "sram"]) == ["local"] and sum_home.allowed(theirs, ["rf", "smem"]) == ["rf", "smem"]
    with sum_home.scope(sum_home.SumHome("shared")):
        assert sum_home.allowed(ours, ["local", "sram"]) == ["local", "sram"]


def test_a_longer_path_lengthens_the_wait_for_a_sum():
    from vlsr.mappers.sum_readback import sums, turns
    with sums(1):
        assert turns(10, 1, 16, 64, "int8", 1).cycles == 9 * 80 + 16                 # 66 clocks, in whole tiles of 16
        assert turns(10, 1, 16, 64, "int8", 1, path=20).cycles == 9 * 96 + 16


def test_the_path_is_charged():
    """Qwen3-8B on the base chip, AccelForge: free, the shared SRAM's ports are worth 1.17 times; a slow and dear path is not taken for speed and costs energy where it is."""
    from vlsr.mappers.accelforge import accelforge_available
    if not accelforge_available():
        pytest.skip("needs AccelForge")
    from repro.fixed_area.study import ROOT, design
    from vlsr.chipspec import compile_chip, runner
    model, rows = str(ROOT / "data/models/qwen3_0p6b/config.json"), {}
    for name, home in (("beside", "beside"), ("free", "shared"), ("dear", {"memory": "shared", "pj_per_bit": 1.0}), ("narrow", {"memory": "shared", "bytes_per_clock": 64})):
        s = design()
        s["compute"]["arrays"]["sums_in"] = home
        rows[name] = runner.evaluate(compile_chip(s), model, 16, 1024, "decode", keep_result=True, options={"estimate_range": False})
    rate = {k: r["tokens_per_s"] for k, r in rows.items()}
    assert rate["free"] > 1.05 * rate["beside"] and rate["narrow"] == pytest.approx(rate["beside"], rel=0.01)
    assert rows["dear"]["energy_j_per_token"] > rows["free"]["energy_j_per_token"]
    report = rows["free"]["result"]["report"]
    assert report["provenance"]["partial_sums"]["by_memory"]["sram"]["products"] and any("no RTL or layout" in w for w in report["warnings"])

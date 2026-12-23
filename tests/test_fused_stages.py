"""accuracy.fused_stages: products beside their own SRAM traffic, element work after them. One array moved word by word, then the engine against hand arithmetic."""
from pathlib import Path

import pytest
import yaml

from vlsr.derivations.fused_stage_sim import Tile, alone, run

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tile, binds", [
    (Tile(1024, 384, 32 * 4, 64 * 2, lane_clocks=0.5, lane_bytes=128), "array"),     # bf16: 384 bytes an array clock against 402
    (Tile(1024, 64, 32 * 4, 0), "array"),                                            # input from HBM: 256 bytes
    (Tile(4096, 64, 64 * 4, 64, depth=126, lane_clocks=0.5, lane_bytes=256), "sram")])     # INT8: 576 bytes do not fit, the array waits
def test_one_array_takes_the_larger_of_the_two(tile, binds):
    got, parts = run(tile), alone(tile)
    assert parts[binds] == max(parts["array"], parts["sram"])
    assert got["matrix"] == pytest.approx(parts[binds], rel=0.005)
    assert got["matrix"] < 0.65 * (parts["array"] + parts["sram"])


def test_tiles_do_not_change_it():
    """Two tiles in turn, each with its element work after it: the sum of max(array, SRAM) and the lanes."""
    tile = Tile(1024, 64, 32 * 4, 64 * 2, lane_clocks=2.0, lane_bytes=128)
    parts = alone(tile)
    assert run(tile, tiles=2)["total"] == pytest.approx(2 * (max(parts["array"], parts["sram"]) + parts["lanes"]), rel=0.01)


def test_a_sum_is_never_read_before_it_is_written():
    """Few rows and a deep pipeline: the next pass waits for the last one's sums. (Real plans put other tiles in the gap.)"""
    tile = Tile(16, 8, 128, 0)
    ratio = 0.5 / 0.3186743148502231
    assert run(tile)["matrix"] >= 8 * tile.depth * ratio


def step(tmp_path, monkeypatch, on, phase="train_fwd", batch=1, context=1024):
    import vlsr.asserted
    from vlsr import split_step
    monkeypatch.setattr(vlsr.asserted, "sensitivities", lambda *a, **k: {})
    spec = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr.yaml").read_text())
    spec["thermal"] = {"mode": "fixed", "junction_c": 25}
    if on:
        spec["accuracy"] = {"fused_stages": "in_series"}
    path = tmp_path / f"chip{on}.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    _, result = split_step._simulate(str(ROOT / "data/models/qwen3_0p6b/config.json"), str(path), split_step.StepEdit(),
                                     dict(phase=phase, batch=batch, context=context, build=None, options=None, precision=None))
    return {op["name"]: op for op in result["report"]["ops"]}


def test_engine_against_the_rule(tmp_path, monkeypatch):
    off, on = (step(tmp_path, monkeypatch, value) for value in (False, True))
    assert off.keys() == on.keys()
    for name, op in on.items():
        terms = op["terms_s"]
        if op["kind"] != "fused":
            assert op["time_s"] == off[name]["time_s"], name
            continue
        lanes = sum(v for k, v in terms.items() if k.startswith("compute:vpu"))
        moved = max(v for k, v in terms.items() if k.startswith(("memory:", "link:", "logic_ingress:")))
        if name.endswith("gemm_epilogue"):
            assert op["time_s"] == pytest.approx(max(terms["compute:mxu"], moved) + lanes, rel=0.01), name
        assert op["time_s"] <= off[name]["time_s"] and op["energy_j"] == off[name]["energy_j"]
    gate = "L5.mlp.gate_up.gemm_epilogue"
    assert off[gate]["time_s"] == pytest.approx(on[gate]["time_s"] + on[gate]["terms_s"]["memory:local"], rel=0.01)       # what the default adds


def test_a_planned_kernel_splits_the_port_the_same_way(tmp_path, monkeypatch):
    """In a prefill the mapper plans the product and its gate as one. The staged rule gave the whole port to the gate; the products move nearly all of it."""
    off, on = (step(tmp_path, monkeypatch, value, phase="prefill") for value in (False, True))
    gate = "L5.mlp.gate_up.gemm_epilogue"
    terms = on[gate]["terms_s"]
    array, port, lanes = terms["compute:mxu"], terms["memory:local"], terms["compute:vpu"]
    assert off[gate]["time_s"] == pytest.approx(array + port, rel=0.01)
    assert max(array, port) * 0.95 < on[gate]["time_s"] < max(array, port) + lanes * 1.01

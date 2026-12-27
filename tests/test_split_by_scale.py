"""repro/split_by_scale: the equation's answers come out again, the controls say what docs/results/split_by_scale.md says, and its table is the stored one."""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "repro/split_by_scale"
_spec = importlib.util.spec_from_file_location("split_by_scale_run", HERE / "scale_splits.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


@pytest.fixture(autouse=True)
def buffer_as_it_was():
    """A chip of repro/array_area sets the size of the refresh buffer for its whole process; the next test must not inherit it."""
    from vlsr import array_corrections
    held = array_corrections.REQUESTS
    yield
    array_corrections.REQUESTS = held


def stored(name):
    return json.loads((HERE / f"{name}.json").read_text())


def test_a_rank_of_64_has_4_experts_of_32_tokens_and_the_equation_gives_its_stored_time():
    point = ("qwen4_35b_a3b", "decode", "ep 64")
    (_, edit), = run.edits(*point)
    ops, collectives = run.graph(*point, edit)
    expert = next(op for op in ops if op.name == "L0.experts.gate_up")
    assert (expert.m, expert.count) == (32, 4) and collectives[0][:3] == ("all_to_all", 262144.0, 64)
    _, cells = run._cells("D")
    assert run.total(cells, ops)[0] == pytest.approx(stored("equation")[" | ".join((*point, "D"))]["chip_s"], rel=1e-9)


def test_the_network_only_makes_a_difference_smaller():
    slow, fast = 0.040, 0.020
    n = run.tie(slow, fast)
    assert (slow + n) / (fast + n) == pytest.approx(1.03) and run.tie(0.0201, 0.020) == 0.0


def test_the_controls():
    c = {k: v["chip_s"] for k, v in stored("controls").items()}
    q4 = lambda phase, scale, name, mapper="analytic": c[f"qwen4_35b_a3b | {phase} | {scale} | {name} | {mapper}"]
    loader = {scale: q4("decode", scale, "D, old loader") / q4("decode", scale, "D") for scale in ("1 chip", "ep 8", "ep 16", "ep 64")}
    assert loader["1 chip"] > 1.14 > loader["ep 8"] > 1.05 and max(loader["ep 16"], loader["ep 64"]) < 1.01
    for scale in ("1 chip", "tp 8", "tp 16"):               # the wait for a sum: nothing on A and D, at most 3% on E
        assert all(q4("decode", scale, n) == pytest.approx(q4("decode", scale, n + run.NO_WAIT), rel=1e-3) for n in ("A", "D"))
        assert 1 <= q4("decode", scale, "E") / q4("decode", scale, "E" + run.NO_WAIT) < 1.03
    # half as many ports again are all that a forward pass can use: sums ask for M clocks and activations for M / 2 more
    assert q4("train_fwd", "1 chip", "1.5 times the ports") == pytest.approx(q4("train_fwd", "1 chip", "ports"), rel=1e-3)


def test_the_page_has_the_stored_gains():
    page = (HERE.parents[1] / "docs/results/split_by_scale.md").read_text()
    rows = {tuple(x.strip() for x in line.strip("|").split("|"))[0]: line for line in page.splitlines() if line.startswith("|")}
    engine = stored("engine")
    one, two = run.gains(engine, " | analytic"), run.gains(engine, " | accelforge")
    names = {"decode": "decode", "train_fwd": "forward", "train_bwd": "backward"}
    for point in run.points():
        line = rows[f"{run.MODELS[point[0]]}, {names[point[1]]}, {point[2]}"].replace("*", "")
        for split in ("D", "E"):
            assert f"{one[point][split]:.2f}, {two[point][split]:.2f}" in line, (point, split, line)

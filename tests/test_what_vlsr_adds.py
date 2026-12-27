"""The frozen spreadsheet of docs/results/what_vlsr_adds.md: its terms by hand, its stored answers again, and the scores that the page quotes."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / "repro/what_vlsr_adds"


def load(name):
    spec = importlib.util.spec_from_file_location(f"what_vlsr_adds_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sheet = load("step_sheet")
CHIP = dict(hz=1e9, sums=8, arrays=8, rows=64, columns={"int8": 64, "bf16": 32}, load=8, fill={"int8": 126, "bf16": 224}, row_clocks={"int8": 1, "bf16": 3}, local=2048.0, shared=4096.0, shared_bytes=2**24,
            bus=6792.0, hbm=16781.0, gap=103.0, gap_every=647.0, buffer=2**18, banks=64, rate={"fma": 16.0, "mul": 16.0, "exp2": 4.0}, late={"fma": 5, "mul": 5, "exp2": 11},
            pj_mac={"int8": 1.0, "bf16": 1.0}, pj_load={"int8": 1.0, "bf16": 1.0}, pj_lane={"fma": 1.0, "mul": 1.0, "exp2": 1.0}, pj_local=1.0, pj_shared=1.0, pj_hbm=1.0, standing_w=1.0)


def product(m, n, k, count=1, weights=0.0, name="L0.in_proj"):
    w = SimpleNamespace(tensor=SimpleNamespace(name="w", cls="weight", bytes=weights, transient=False), read_bytes=weights, write_bytes=0.0)
    return SimpleNamespace(name=name, kind="matmul", compute_fmt="int8", m=m, n=n, k=k, count=count, accesses=(w,), fusion_kind=None)


def test_the_frozen_arithmetic_is_the_one_whose_answers_were_committed_before_the_engine_ran():
    """The text of the frozen file from its first constant on, now a part of vlsr/estimate.py."""
    text = (HERE.parents[1] / "vlsr/estimate.py").read_text()
    frozen = text[text.index("HBM_STREAM = "):text.index("\n\n\n# ---------------------------------------------------------------- the second version")] + "\n"
    assert hashlib.sha256(frozen.encode()).hexdigest() == FROZEN


@pytest.mark.parametrize("change, clocks", [({}, 32), ({"local": 4096.0}, 16), ({"local": 4096.0, "load": 2}, 32), ({"rows": 128, "arrays": 4}, 16)])
def test_a_dense_tile_of_16_tokens(change, clocks):
    c = {**CHIP, **change}
    tiles = 2048 // c["rows"] * 128 / c["arrays"]
    got, row, *_ = sheet.product(product(16, 8192, 2048), c)
    assert got == pytest.approx(tiles * clocks + 126)


def test_the_loader_the_wait_and_the_bus_bind_where_they_should():
    assert sheet.product(product(1, 1024, 2048, 8), CHIP)[0] == 512 * 8 + 126                          # one token: 64 rows, 8 a clock
    one = sheet.product(product(1, 4, 8192), {**CHIP, "arrays": 1, "sums": 1})                                     # a single block waits for its own sum
    assert one[0] == 127 * 66 + 8 + 126 and max(one[1], key=one[1].get) == "wait"
    fed = sheet.product(product(1, 1024, 2048, 8, 2.0**24), {**CHIP, "load": 64, "gap": 0.0})
    assert fed[0] == pytest.approx(2**24 / 6792 + 126) and max(fed[1], key=fed[1].get) == "bus"
    slow = sheet.product(product(1, 1024, 2048, 8, 2.0**24), {**CHIP, "load": 64})
    assert slow[0] - 126 == pytest.approx(2**24 / 6792 * 647 / (647 - (103 - 2**18 / 6792)))      # refresh, less what the buffer holds


def test_stored_answers_come_out_again():
    run = load("sheet_or_engine")
    kept = json.loads((HERE / "sheet.json").read_text())
    for name in ("base", "4 lanes x2.5"):
        _, spec, sums = run.designs()[name]
        hw, ops, tokens = run.inputs(spec, "qwen3_5_2b", "decode", 16)
        assert tokens / sheet.total(sheet.chip(hw, sums), ops)[0] == pytest.approx(kept[f"{name} | qwen3_5_2b decode 16"]["rate"], rel=1e-9)


def test_the_page_quotes_the_stored_scores():
    run, score = load("sheet_or_engine"), load("score_sheet")
    one, two, engine = (json.loads((HERE / f"{n}.json").read_text()) for n in ("sheet", "fitted", "engine"))
    page = (HERE.parents[1] / "docs/results/what_vlsr_adds.md").read_text()
    starts = {n: v[0] for n, v in run.designs().items()}
    rows = score.points(one, engine, starts)
    n, same, opposite = score.counts(rows)
    assert f"| **All** | **{n:,}** | **{same:,} ({same / n:.0%})** | **{opposite}** |" in page
    for name, answers in (("Frozen", one), ("Fitted", two)):
        got = [score.counts([r for r in score.points(answers, engine, starts) if r[3] == m]) for m in ("analytic", "accelforge")]
        assert next(line for line in page.splitlines() if line.startswith(f"| {name} |")).endswith(" | ".join(f"{b:,} of {a:,}, {c}" for a, b, c in got) + " |")


FROZEN = "50078dd918f73ac7af17a759922636dc7ac7564d0ba05c99ed7cb54553aeb710"

"""End to end: Qwen4-35B-A3B on the 45 nm chip spec (examples/chips/nw45_final.yaml).

The five anchors were run on the full simulator through the chip-spec compiler and are cached in
tests/data/firstanswer/anchor_cache (summaries only). They must reproduce the stored sweep
(tests/data/firstanswer/nw45_stored_sweep.json, exact simulator runs of the same chip spec) within 3 %. Every other feasible cell of the
stored sweep is predicted by the re-timing model; its error is stated and bounded."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/firstanswer"
STORED = {(c["batch"], c["context"]): c for c in json.loads((DATA / "nw45_stored_sweep.json").read_text())["cells"]}
MODEL = ROOT / "examples/chips/qwen4_35b_a3b_config.json"


@pytest.fixture(scope="module")
def grid(monkeypatch_module):
    from noblewoods.chipspec import compile_chip
    from noblewoods.firstanswer import grid as fill
    monkeypatch_module.setenv("NOBLEWOODS_CACHE", str(DATA / "anchor_cache"))
    chip = compile_chip(ROOT / "examples/chips/nw45_final.yaml")
    return fill(chip, str(MODEL), run_missing=False, log=lambda *a: None)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_anchors_reproduce_stored_sweep_within_3pct(grid):
    for a in grid["anchors"]:
        s = STORED[(a["batch"], a["context"])]
        assert a["feasible"] == s["feasible"]
        assert a["tokens_per_s"] == pytest.approx(s["tokens_per_s"], rel=0.03)
        assert a["energy_j_per_token"] == pytest.approx(s["energy_j_per_token"], rel=0.03)


def test_stated_error_elsewhere(grid):
    errs = []
    for c in grid["cells"]:
        s = STORED.get((c["batch"], c["context"]))
        if not s or "anchor" in c["source"]:
            continue
        if not s["feasible"]:
            assert c.get("infeasible"), (c["batch"], c["context"])
            continue
        assert not c.get("infeasible"), (c["batch"], c["context"])
        errs.append((abs(c["tokens_per_s"] / s["tokens_per_s"] - 1), abs(c["energy_j_per_token"] / s["energy_j_per_token"] - 1)))
    t = [e[0] for e in errs]; j = [e[1] for e in errs]
    print(f"\nre-timed cells vs stored sweep ({len(errs)}): tok/s mean {100 * sum(t) / len(t):.1f} % max {100 * max(t):.1f} %; "
          f"J/token mean {100 * sum(j) / len(j):.1f} % max {100 * max(j):.1f} %")
    assert len(errs) >= 8
    assert sum(t) / len(t) < 0.06 and max(t) < 0.12
    assert sum(j) / len(j) < 0.08 and max(j) < 0.13

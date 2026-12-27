"""The workbench's numbers are the command line's."""
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from vlsr import workbench as W

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("smollm2_135m", "qwen3_0p6b", "qwen3_5_2b")
DESIGNS = 12


def told(*command, stdin=None):
    done = subprocess.run([sys.executable, "-m", *command], input=stdin, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1", "VLSR_TILE_WORKERS": "1"})
    return json.loads(done.stdout[done.stdout.index("{"):] if stdin is None else done.stdout.strip().splitlines()[-1])


def drawn(rng):
    """A design made at random, and one the die has room for."""
    while True:
        changed = {}
        for k in rng.sample([k for k in W.KNOBS if k["kind"] != "gain"], rng.randint(1, 4)):          # an assumed gain is no part of a chip file: test_workbench_knobs.py
            if k["kind"] == "choice":
                changed[k["id"]] = rng.choice(k["choices"])
            elif k["kind"] == "factor":
                changed[k["id"]] = round(rng.uniform(0.5, 1.4), 2)
            else:
                changed[k["id"]] = rng.randrange(k["min"], min(k["max"], 4 * k["step"] * 8) + 1, k["step"])
        state = {"chip": rng.choice(W.names()[:3]), "model": rng.choice(MODELS), "users": rng.choice((1, 4, 16)), "context": 512, "split": rng.choice(("tp", "dp")), "set": changed}
        if not W.prepared(state)[3]:
            return state


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Twelve designs, each by the workbench and by the command line, all at once."""
    rng, folder = random.Random(20261226), tmp_path_factory.mktemp("designs")
    states = [drawn(rng) for _ in range(DESIGNS)]

    def one(job):
        i, state = job
        s, _, spec, _ = W.prepared(state)
        path = folder / f"{i}.yaml"
        path.write_text(W.file_text(state)[0])
        # Same file, so what the page offers to download is what was run.
        assert yaml.safe_load(path.read_text()) == spec
        return s, spec, str(path)
    ready = [one(j) for j in enumerate(states)]

    def both(job):
        s, spec, path = job
        ours = told("vlsr.workbench", stdin=json.dumps(W.request(s, spec)))
        command = told("vlsr.cli", "run", s["model"], path, "--batch", str(s["users"]), "--context", str(s["context"]), "--exact", "--json")
        return ours, command
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as pool:
        return list(zip(ready, pool.map(both, ready)))


@pytest.mark.parametrize("i", range(DESIGNS))
def test_a_run_is_what_vlsr_run_says(runs, i):
    (state, _, _), (ours, command) = runs[i]
    point = command["points"][0]
    assert ours["ok"] and point["feasible"], (state, ours.get("reason"), point.get("error"))
    one = ours["one"]
    assert one["tokens_per_step"] / one["step_s"] == pytest.approx(point["tokens_per_s"], rel=1e-9), state
    assert one["energy_j_per_step"] / one["tokens_per_step"] == pytest.approx(point["energy_j_per_token"], rel=1e-9), state
    assert ours["die"]["used_mm2"] <= ours["die"]["of_mm2"]


@pytest.mark.parametrize("i", range(0, DESIGNS, 4))
def test_the_rows_of_many_chips_are_what_follow_and_rack_say(runs, i):
    (state, spec, path), (ours, _) = runs[i]
    base = W.base_file(state["chip"])
    found = W.table(state, ours, ours, spec, spec, "simulation")
    rows, skipped = {r["id"]: r for r in found["rows"]}, {r["chips"]: r["why"] for r in found["skipped"]}
    assert base["base"] == spec["base"]
    point = ("--context", str(state["context"]), "--batch", str(state["users"]), "--json")
    with ThreadPoolExecutor(2) as pool:
        rack = pool.submit(told, "vlsr.cli", "rack", state["model"], path, "--gpus", "8,64", "--topology", "nvl72", "--strategy", state["split"], *point)
        follow = pool.submit(told, "vlsr.cli", "follow", "embedding", "--faster", "20%", "--model", state["model"], "--chip", path, "--phase", "generating", "--chips", "8,64", "--split", state["split"], *point)
        rack, follow = rack.result(), follow.result()
    by_rack = {r["gpus"]: r for r in rack["rows"]}
    by_follow = {r["chips"]: r for r in follow["levels"]}
    for n in (8, 64):
        if "skipped" in by_rack[n]:                     # more chips than attention has heads, say: all three say why
            assert skipped[n] == by_rack[n]["skipped"] == by_follow[n]["skipped"] and f"scale.{n}" not in rows
            continue
        assert rows[f"scale.{n}"]["before"] == pytest.approx(1e3 * by_rack[n]["step_s"], rel=1e-9)
        assert rows[f"scale.{n}"]["before"] == pytest.approx(1e3 * by_follow[n]["step_s_before"], rel=1e-9)


def test_every_design_has_an_estimate_of_the_stated_kind(runs):
    for (state, _, _), (ours, _) in runs:
        said = W.estimate(state)
        assert said["ok"] and said["kind"] == "estimate", (state, said.get("reason"))
        rows = {r["id"]: r for r in said["rows"]}
        assert {r["kind"] for r in rows.values()} == {"estimate"}
        assert said["die"]["used_mm2"] == pytest.approx(ours["die"]["used_mm2"], rel=1e-3), "the silicon is counted once, the same way"


def test_a_change_of_ports_is_followed_from_the_tile_to_the_rack():
    """Twice the sum ports on the hybrid model. No engine number is typed here: a mend of the engine moves them."""
    s, (of, base), spec, _ = W.prepared({"set": {"local.ports": 512}})
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda x: told("vlsr.workbench", stdin=json.dumps(W.request(s, x))), (base, spec))
    a, b = W.named(W.request(of, base), a), W.named(W.request(s, spec), b)
    found = W.table(s, a, b, base, spec, "simulation")
    rows, before, after = {r["id"]: r for r in found["rows"]}, W.values(base), W.values(spec)
    sums = lambda v: 8 * s["users"] * v["array.columns"] / (8 * v["local.ports"] / v["array.count"])
    dense, expert = rows["tile.dense"], rows["tile.expert"]
    assert (dense["before"], dense["after"]) == tuple(max(s["users"], v["array.rows"] / v["array.load_rows"], sums(v)) for v in (before, after))
    assert dense["limit_before"] == "sum ports" and expert["before"] == expert["after"] and expert["limit_after"] == "weight loader"
    assert rows["layer.experts"]["limit_before"] == "weight loader", "the engine's arrays are named by the term that sets the tile"
    assert rows["layer.experts"]["ratio"] == pytest.approx(1, abs=0.01) and rows["layer.dense"]["ratio"] > rows["chip.tokens_per_s"]["ratio"] > 1
    assert sum(r["before"] for i, r in rows.items() if i.startswith("layer.")) == pytest.approx(rows["step.decode"]["before"], rel=0.02), "the layers are the step"
    ratios = [rows[i]["ratio"] for i in ("tile.dense", "layer.dense", "step.decode", "scale.8", "scale.64")]
    assert ratios == sorted(ratios, reverse=True), "less is left at every level"

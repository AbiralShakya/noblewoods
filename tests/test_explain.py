"""Traceability check for the final design's stored runs (qwen4_circuits/data/qc_runs.json: qc_both_b1, qc_both_b16).

Asserts, at batch 1 and 16: the explained total equals the stored total to 1e-9 relative (energy, tokens/s, and every
component from its per-op records or power x time); every constant in the chain has a registry entry. Prints the share
of J/token resting on each provenance status. Reads stored run records only; never runs the simulator."""
import json
import os
from pathlib import Path

import pytest

from noblewoods import explain as E

RUNS = Path(os.environ.get("NW_QC_RUNS", Path.home() / "noblewoods-report/qwen4_circuits/data/qc_runs.json"))
FINAL = ("qc_both_b1", "qc_both_b16")
pytestmark = pytest.mark.skipif(not RUNS.exists(), reason=f"stored run records not found at {RUNS}")


@pytest.fixture(scope="module")
def reg():
    return E.load_registry()


@pytest.mark.parametrize("tag", FINAL)
def test_energy_total_reproduces(tag, reg):
    run = E.load_run(str(RUNS), tag)
    ex = E.explain(run, "energy_j_per_token", reg)
    assert abs(ex["recomputed"] - run["energy_j_per_token"]) <= 1e-9 * run["energy_j_per_token"]
    for c in ex["components"]:
        assert abs(c["recomputed_j_per_token"] - c["stored_j_per_token"]) <= 1e-9 * max(c["stored_j_per_token"], 1e-30)


@pytest.mark.parametrize("tag", FINAL)
def test_tokens_per_s_reproduces(tag, reg):
    run = E.load_run(str(RUNS), tag)
    ex = E.explain(run, "tokens_per_s", reg)
    assert abs(ex["recomputed"] - run["tokens_per_s"]) <= 1e-9 * run["tokens_per_s"]


@pytest.mark.parametrize("tag", FINAL)
def test_every_constant_registered(tag, reg):
    run = E.load_run(str(RUNS), tag)
    for comp in run["energy_j_per_token_by_component"]:
        ids = reg["component_constants"].get(comp)
        assert ids, f"{comp} has no registry mapping"
        for i in ids:
            e = reg["by_id"].get(i)
            assert e is not None, f"{comp}: {i} not in the registry"
            assert e["status"] in reg["statuses"]
            assert e.get("tool"), f"{i}: no tool recorded"


def test_unknown_component_fails_loudly(reg):
    run = E.load_run(str(RUNS), FINAL[0])
    with pytest.raises(E.ExplainError):
        E.explain(run, "no_such_component", reg)
    broken = dict(run, energy_j_per_token=run["energy_j_per_token"] * (1 + 1e-6))
    with pytest.raises(E.ExplainError):
        E.explain(broken, "energy_j_per_token", reg)


def test_status_shares(reg, capsys):
    rows = []
    for tag in FINAL:
        run = E.load_run(str(RUNS), tag)
        s = E.status_shares(run, reg)
        tot = sum(s.values())
        assert abs(tot - run["energy_j_per_token"]) <= 1e-9 * tot
        rows.append((tag, run["energy_j_per_token"], s))
    with capsys.disabled():
        print("\nshare of J/token by provenance status")
        print(f"{'status':24s} " + " ".join(f"{t:>22s}" for t, _, _ in rows))
        for st in reg["statuses"]:
            print(f"{st:24s} " + " ".join(f"{s[st]*1e3:9.2f} mJ ({s[st]/j*100:5.1f} %)" for _, j, s in rows))

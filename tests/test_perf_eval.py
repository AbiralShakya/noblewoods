"""The crossing-sizing probe omits output-only diagnostics without changing any published result."""
import contextlib
import json
from pathlib import Path

import pytest

import vlsr.evaluate as evaluate_module
from vlsr.design import evaluate_config
from vlsr.ui_engine import model_path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "hardware": {"extends": "fabric_hbm"},
    "workload": {"model": str(model_path("llama3_2_1b")), "phase": "decode", "batch": 1,
                 "context": 4096, "parallelism": {"tp": 4}},
    "options": {"estimate_range": False},
}


def _evaluate(monkeypatch, probe):
    monkeypatch.setattr(evaluate_module, "crossing_sizing_probe", probe)
    return json.dumps(evaluate_config(json.loads(json.dumps(CONFIG)), config_dir=ROOT), sort_keys=True, default=repr)


def test_probe_result_matches_full_probe(monkeypatch):
    skipped = _evaluate(monkeypatch, evaluate_module.crossing_sizing_probe)
    full = _evaluate(monkeypatch, contextlib.nullcontext)
    assert skipped == full
    result = json.loads(skipped)
    assert any(row["path"].startswith("clock_handoff.") for row in result["results"]["default_assumptions"])


def test_probe_skips_handoff_arms_and_dram_summary(monkeypatch):
    from vlsr import dram_timing

    calls = []
    original = dram_timing.summarize_dram_service

    def counted(*args, **kwargs):
        calls.append(evaluate_module._crossing_probe.get())
        return original(*args, **kwargs)

    monkeypatch.setattr(dram_timing, "summarize_dram_service", counted)
    _evaluate(monkeypatch, evaluate_module.crossing_sizing_probe)
    if not calls:
        pytest.skip("this configuration prices no timed DRAM")
    assert calls and not any(calls)
    assert not evaluate_module._crossing_probe.get()

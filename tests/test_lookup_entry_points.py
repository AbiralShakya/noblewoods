"""A step the chip's memory refuses only because of an n-gram table runs with the table in host memory, the same from every entry point; nothing else changes."""
import dataclasses
import json
from pathlib import Path

import pytest

from vlsr import fixed_plan, lookup_tables
from vlsr.mappers.base import CapacityError
from vlsr.presets import load_preset
from vlsr.run import make_scenario, run_point
from workloads.builders import build_workload
from workloads.hf import load_config

ROOT = Path(__file__).resolve().parents[1]
QWEN4 = str(ROOT / "data/models/qwen4_35b_a3b/config.json")
A100, NO_LINK = "nvidia_a100_sxm4_80gb", "google_tpu_v5p"          # 95 GB, and no source for its link to the host
BF16 = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")
NOTE = "n-gram table, 41 GB, in host memory"


@pytest.fixture(autouse=True)
def one_step_each(monkeypatch):
    import vlsr.asserted
    import vlsr.estimate_range
    monkeypatch.setattr(vlsr.asserted, "sensitivities", lambda *a, **k: {})
    monkeypatch.setattr(vlsr.estimate_range, "estimate_range", lambda *a, **k: {})


def step(batch=16, context=4096, precision=BF16, phase="decode"):
    return build_workload(load_config(QWEN4), make_scenario(phase, batch, context, dict(precision)))


def test_the_command_line_python_and_the_workbench_agree(tmp_path):
    """tokens/s alone would not show a different step here: launching the kernels takes longer than running them in any format. J/token does."""
    import vlsr
    from vlsr import ui_engine
    from vlsr.cli import main
    card = vlsr.run(QWEN4, A100, batch=16, context=4096, precision=BF16)
    assert card.feasible and card.notes[0] == NOTE

    out = tmp_path / "run.json"
    assert main(["run", "--hw", A100, "--model", QWEN4, "--phase", "decode", "--batch", "16", "--seq", "4096", "--json-out", str(out)]) == 0
    whole = json.loads(out.read_text())["results"][0]
    line, running = whole["report"], whole["running_chips"]
    (read,) = line["provenance"]["lookup_tables"]["reads"]
    assert read["rows"] == 256 and read["waited_s"] == 0 and any(NOTE in warning for warning in line["warnings"])

    shown = ui_engine.run_point({"hardware": {"extends": A100}, "workload": {"model": QWEN4, "phase": "decode", "batch": 16, "context": 4096, "precision": BF16}}, "fast", ".")
    assert shown["memory_note"] == NOTE

    assert card.tokens_per_s == shown["tokens_per_s"]
    assert line["tokens_per_s"] == pytest.approx(card.tokens_per_s, rel=1e-9)
    assert card.energy_j_per_token == shown["j_per_token"]
    # 1.5% apart until vlsr run built the recurrent update as the one kernel the preset declares, as the others did: L1 traffic, not temperature.
    assert running["j_per_token"] == pytest.approx(card.energy_j_per_token, rel=1e-9)


def test_the_overview_row_carries_the_note(monkeypatch):
    """From the engine's summary to the row, through the filter in between."""
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from vlsr import ui_server
    summary = {"feasible": True, "tokens_per_s": 80.0, "j_per_token": 1.0, "chips": 1, "installed_chips": 1, "memory_note": NOTE}

    async def evaluated(state, request, *a, **k):
        import yaml
        return ui_server.build_response(summary, yaml.safe_load(request.config_yaml), [], {}, {}, "fast", "key")
    monkeypatch.setattr(ui_server, "evaluate_config", evaluated)
    with TestClient(ui_server.create_app(hosted=False)) as client:
        body = client.post("/api/frontier", json={"model": QWEN4, "batches": [16], "chips": [A100]}).json()
        (row,) = body["series"][0]["points"]
        assert row["memory_note"] == NOTE and row["throughput_tps"] == 80.0
        del summary["memory_note"]
        (row,) = client.post("/api/frontier", json={"model": QWEN4, "batches": [16], "chips": [A100]}).json()["series"][0]["points"]
        assert row["memory_note"] is None


def test_a_chip_without_a_link_still_refuses_with_the_advice():
    import vlsr
    card = vlsr.run(QWEN4, NO_LINK, batch=16, context=4096, precision=BF16)
    assert not card.feasible and not card.notes
    assert "n-gram lookup table 41.0 GB" in card.infeasible


def test_a_step_that_fits_is_untouched(monkeypatch):
    hw, wl = load_preset(A100), step(precision=dict.fromkeys(BF16, "int8"))
    monkeypatch.setattr(lookup_tables, "off_chip", lambda *a: pytest.fail("a step that fits moved its table"))
    ours = run_point(hw, wl)[0]
    monkeypatch.setattr(lookup_tables, "served", lambda evaluate, hw, wl, options: (evaluate(wl), None))
    plain = run_point(hw, wl)[0]
    assert dataclasses.asdict(ours) == dataclasses.asdict(plain) and "lookup_tables" not in ours.summary()


def refuse_above(limit, seen):
    def evaluate(wl):
        seen.append(wl)
        if sum(t.bytes for t in wl.tensors().values() if t.cls != "activation") > limit:
            raise CapacityError("too large")
        return "report"
    return evaluate


def test_who_may_leave_the_chip():
    hw, wl = load_preset(A100), step()
    report, reads = lookup_tables.served(refuse_above(80e9, []), hw, wl, {})
    assert report == "report" and [r["table_bytes"] for r in reads] == [160_003_584 * 256]
    for options, chip, limit in (({}, NO_LINK, 80e9), ({"placement": {"x": "hbm"}}, A100, 80e9), ({}, A100, 1e9)):
        seen = []
        with pytest.raises(CapacityError, match="too large"):
            lookup_tables.served(refuse_above(limit, seen), load_preset(chip), wl, options)
        assert len(seen) == (2 if limit == 1e9 else 1)                      # only the last one was worth a second try
    with lookup_tables.on_chip_only(), pytest.raises(CapacityError):
        lookup_tables.served(refuse_above(80e9, []), hw, wl, {})


def test_the_note_gives_a_split_model_s_share():
    done = {"reads": [{}, {}], "off_chip_bytes": 50.7e9}
    assert lookup_tables.size_text(done) == "n-gram tables, 51 GB, in host memory"
    assert lookup_tables.size_text({**done, "chips": 4}) == "n-gram tables, 51 GB a chip, in host memory"


def test_a_replay_of_the_plan_makes_the_same_choice():
    hw, wl = load_preset(A100), step()
    first, plan = fixed_plan.capture_product(lambda: run_point(hw, wl, {"provenance": False})[0])
    again = plan.replay()
    assert again.step_time_s == first.step_time_s and again.chip_energy_j == first.chip_energy_j
    assert again.provenance["lookup_tables"]["text"] == NOTE

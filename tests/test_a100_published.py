"""The blind test on published A100 changes: the page says what the frozen files give, and the faults it found stay fixed."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "repro" / "a100_published"
spec = importlib.util.spec_from_file_location("a100_published_judge", HERE / "judge.py")
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)


def test_the_sealed_answers_and_the_frozen_predictions_are_the_ones_recorded():
    rules = (HERE / "RULES.md").read_text()
    for name in ("answers.json", "predictions.json", "score.py"):
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() in rules


def test_the_page_quotes_the_blind_score_first():
    rows = judge.load()
    assert judge.score(rows, 3) == (pytest.approx(1.47, abs=0.005), pytest.approx(6.83, abs=0.01), 6, 15, 18)
    assert judge.score(rows, 4) == (pytest.approx(1.53, abs=0.005), pytest.approx(8.71, abs=0.01), 5, 18, 18)
    page = (ROOT / "docs" / "results" / "a100_published.md").read_text()
    assert page.index("a factor of 1.47, against 1.53") < page.index("x 1.25")


def test_the_second_page_quotes_its_score_and_says_the_set_was_easier():
    rows = judge.load(folder=judge.SECOND)
    assert judge.score(rows, 3) == (pytest.approx(1.25, abs=0.005), pytest.approx(1.93, abs=0.01), 9, 17, 17)
    assert judge.score(rows, 4) == (pytest.approx(1.28, abs=0.005), pytest.approx(6.54, abs=0.01), 8, 16, 17)
    rules = (judge.SECOND / "RULES.md").read_text()
    assert hashlib.sha256((judge.SECOND / "predictions.json").read_bytes()).hexdigest() in rules
    assert "mostly an easier set" in (ROOT / "docs" / "results" / "a100_published_2.md").read_text()


def test_a_small_all_reduce_over_eight_a100s_uses_the_measured_latency():
    """6.94 + 6.76 x 7 = 54.3 us by the fit on 2 to 4 GPUs; 2 x 7 ring steps of 10.38 us were 145."""
    from vlsr.backends.builtin import stated_collective_stack
    from vlsr.presets import load_preset
    terms = stated_collective_stack(load_preset("nvidia_a100_sxm4_80gb").system.interconnect, "all_reduce", 8)
    assert terms["fixed_latency_s"]["all_reduce"]["8"] == pytest.approx(54.26e-6)


def test_weight_only_int8_reads_half_the_weights():
    """Qwen3-8B, one user: HBM sets the step, the linear layers' bytes halve and the products stay in bf16. Between half and all of bf16's time."""
    import vlsr
    bf16, int8 = (vlsr.run("qwen3_8b", "nvidia_a100_sxm4_80gb", batch=1, context=1024, format=f).tokens_per_s for f in ("bf16", "int8-weights"))
    assert 1 < int8 / bf16 < 2


def test_a_run_studies_its_stated_inputs_only_when_asked(monkeypatch, capsys):
    """The study prices the run again for each stated input: half an hour on a prompt whose own price takes seconds."""
    import vlsr.evaluate
    from vlsr.asserted import STUDY
    from vlsr.cli import main
    seen = []
    monkeypatch.setattr(vlsr.evaluate, "sensitivity", lambda *a, **k: seen.append(STUDY.get()) or {})
    args = ["run", "--hw", "nvidia_a100_sxm4_80gb", "--model", "smollm2_135m", "--phase", "decode", "--batch", "1", "--seq", "256", "--mapper", "analytic", "--json", "--no-cache"]
    assert main(args) == 0 and not seen and STUDY.get()
    assert '"asserted"' in capsys.readouterr().out

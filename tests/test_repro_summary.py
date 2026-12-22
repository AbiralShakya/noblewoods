"""repro/summary.py compares a final-design run with the expectation of the contraction mapper the run recorded."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / "repro/expected.json").read_text())


def _summary(tmp_path, mapper, expected=None):
    want = EXPECTED["final_design"]["by_contraction_mapper"]["analytic"]
    rows = [{"batch": int(b[1:]), "contraction_mapper": mapper, **want[b]} for b in ("b1", "b16")]
    (tmp_path / "final_design.json").write_text(json.dumps(rows))
    b300 = EXPECTED["b300"]
    (tmp_path / "b300.json").write_text(json.dumps({
        "b1": {"tokens_per_s": b300["b1_tokens_per_s"]}, "b16": {"tokens_per_s": b300["b16_tokens_per_s"]},
        "kernel_gmean_error": b300["kernel_gmean_error"], "kernel_median_error": b300["kernel_median_error"]}))
    (tmp_path / "circuits.json").write_text(json.dumps({"options": []}))
    expected_path = ROOT / "repro/expected.json"
    if expected is not None:
        expected_path = tmp_path / "expected.json"
        expected_path.write_text(json.dumps(expected))
    subprocess.run([sys.executable, str(ROOT / "repro/summary.py"), str(tmp_path), str(expected_path)],
                   check=True, capture_output=True)
    return (tmp_path / "SUMMARY.md").read_text()


def test_a_run_is_compared_with_its_own_mappers_entry(tmp_path):
    text = _summary(tmp_path, "analytic")
    assert "Contraction mapper of this run: analytic" in text
    assert "| final design b1 tok/s (analytic) |" in text and "+0.000 %" in text


def test_a_mapper_without_an_entry_is_not_compared_with_another(tmp_path):
    expected = json.loads(json.dumps(EXPECTED))
    expected["final_design"]["by_contraction_mapper"].pop("accelforge", None)
    text = _summary(tmp_path, "accelforge", expected)
    assert "accelforge (no recorded expectation for it)" in text
    assert "final design b1 tok/s" not in text

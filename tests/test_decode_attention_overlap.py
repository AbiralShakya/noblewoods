"""fusion.overlap.attention on the H100: the option file, and the times it gives by hand (docs/results/decode_attention_overlap.md)."""
import json

import pytest

from vlsr.run import make_scenario, run
from vlsr.ui_engine import model_path
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def attention(tmp_path, hw, **kw):
    path = Path(str(model_path("llama3_1_8b")))
    config = json.loads((path / "config.json" if path.is_dir() else path).read_text())
    config["num_hidden_layers"] = 1
    (tmp_path / "config.json").write_text(json.dumps(config))
    r = run(hw, str(tmp_path / "config.json"), [make_scenario("decode", 64, 2048)], options={"mapper": "analytic"}, build={"sampling_implementation": "gumbel_max"}, **kw)["results"][0]["report"]
    return next(k for k in r["ops"] if k["name"].endswith(".attention"))


def test_the_option_drops_only_the_wait_before_compute(tmp_path):
    before = attention(tmp_path, "nvidia_h100_sxm")
    after = attention(tmp_path, str(ROOT / "examples/systems/calibrated/h100_tiled_attention.yaml"))
    same = attention(tmp_path, "nvidia_h100_sxm", overrides={"fusion.overlap.attention": "tiled"})
    assert same["time_s"] == after["time_s"]
    terms = lambda k: {n: t for n, t in k["terms_s"].items() if n != "memory_completion"}      # noqa: E731
    assert terms(before) == terms(after) and before["bytes_by_level"] == after["bytes_by_level"]
    compute = sum(t for n, t in before["terms_s"].items() if n.startswith("compute:"))
    hbm = 64 * 2048 * 2 * 8 * 128 * 2 / (3.35e12 * 0.931)                                       # keys and values, 8 heads of 128, bf16, at the stream rate
    assert before["time_s"] == pytest.approx(hbm + compute, rel=0.02)
    assert after["time_s"] == pytest.approx(hbm, rel=0.02)

"""The depth term of a chunked Gated DeltaNet prefill (hardware meta recurrent_chunk_loop)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAIN = ROOT / "examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml"
DEPTH = ROOT / "examples/systems/calibrated/a100_recurrent_prefill.yaml"


def loop(tmp_path, hw, batch, tokens, overrides=None):
    from vlsr.run import make_scenario, run
    text = json.loads((ROOT / "data/models/qwen3_5_2b/config.json").read_text())
    text["text_config"].update(num_hidden_layers=1, layer_types=["linear_attention"])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(text))
    out = run(str(hw), str(path), [make_scenario("prefill", batch, tokens, dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16"))], overrides=overrides,
              options={"launch_mode": "graph", "exclude_terms": ["launch"], "mapper": "analytic"}, build={"gdn_chunk_size": 64, "sampling_implementation": "gumbel_max"})["results"][0]
    if "error" in out:
        raise ValueError(out["error"])
    ops = {k["name"]: k for k in out["report"]["ops"]}
    return ops["L0.chunk_state_k"]["time_s"] + ops["L0.chunk_state_update"]["time_s"], ops["L0.chunk_state_update"]["bound_by"]


def test_the_loop_takes_chunks_times_the_time_of_one_whatever_the_batch(tmp_path):
    for batch in (1, 2):
        seconds, bound = loop(tmp_path, DEPTH, batch, 2048)
        assert seconds == pytest.approx(32 * 1.87e-6, rel=0.01) and bound == "chunk_depth"


def test_it_is_off_unless_stated(tmp_path):
    seconds, bound = loop(tmp_path, PLAIN, 1, 2048)
    assert seconds < 0.4 * 32 * 1.87e-6 and bound != "chunk_depth"


def test_a_bad_declaration_is_refused(tmp_path):
    with pytest.raises(ValueError, match="recurrent_chunk_loop"):
        loop(tmp_path, DEPTH, 1, 2048, {"meta.recurrent_chunk_loop.chunk_us": -1})

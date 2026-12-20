"""build.pipeline_token_ids (local opt-in, nw_train_par): Qwen4's n-gram layer gets the step's token IDs across
pipeline boundaries; off by default (refused as before)."""
from pathlib import Path

import pytest

from noblewoods.ir import Parallelism, Scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

CFG = Path(__file__).parent / "fixtures" / "hf_configs" / "qwen4_35b_a3b" / "config.json"


def _stages(on, counts, batch=4):
    cfg = load_config(str(CFG))
    sc = Scenario(phase="decode", batch=batch, seq_len=1024, parallelism=Parallelism(pp=len(counts)))
    return [build_workload(cfg, sc, BuildOptions(pipeline_token_ids=on), pp_stage=i, layer_counts=counts)
            for i in range(len(counts))]


def _ids(w):
    return [o for o in w.ops if o.kind == "collective" and o.name.endswith("pp.send_ids")]


def test_ids_sent_only_up_to_the_ngram_stage():
    cfg = load_config(str(CFG))
    ng = min(i for i, l in enumerate(cfg.layers) if l.ngram is not None)      # Qwen4: layer 1 (ple_layer_ids [2])
    n = len(cfg.schedule)
    counts = (1, ng, n - 1 - ng)                                                # stage 1 starts at layer 1
    st = _stages(True, counts)
    assert len(_ids(st[0])) == 1 and _ids(st[0])[0].collective_bytes == 4 * 4  # 4 tokens x int32
    assert not _ids(st[1]) and not _ids(st[2])


def test_ngram_in_first_stage_needs_no_ids():
    st = _stages(True, (20, 20))
    assert not _ids(st[0])


def test_off_by_default():
    assert BuildOptions().pipeline_token_ids is False
    st = _stages(False, (1, 39))
    assert not _ids(st[0])

"""build.sparse_table_updates (local opt-in, nw_train_par): only gathered table rows get a gradient and an AdamW
update; off by default (dense nn.Embedding semantics)."""
from pathlib import Path

import pytest

from noblewoods.ir import Scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

CFG = Path(__file__).parent / "fixtures" / "hf_configs" / "qwen4_35b_a3b" / "config.json"
S = 512


def _w(on):
    cfg = load_config(str(CFG))
    return build_workload(cfg, Scenario(phase="train", batch=1, seq_len=S, optimizer="adamw"),
                          BuildOptions(gdn_chunk_size=64, sparse_table_updates=on))


def _opt_bytes(w, key):
    return sum(a.read_bytes + a.write_bytes for o in w.ops if o.phase == "optimizer" and key in o.name for a in o.accesses)


def test_ngram_rows_only():
    dense, sparse = _w(False), _w(True)
    ng = next(o for o in sparse.ops if o.name.endswith("ple.table.adamw_rows"))
    rows = S * 16                                      # tokens x (ngram_size - 1) x heads_per_ngram rows gathered
    assert ng.m == rows and ng.n == 128
    assert _opt_bytes(sparse, "ple.table") < _opt_bytes(dense, "ple.table") / 1000
    assert not [o for o in sparse.ops if o.name.endswith("ple.gather.grad_zero")]
    assert [o for o in dense.ops if o.name.endswith("ple.gather.grad_zero")]


def test_other_weights_unchanged():
    dense, sparse = _w(False), _w(True)
    key = "L0.moe.experts.gate_up.adamw"
    assert _opt_bytes(dense, key) == pytest.approx(_opt_bytes(sparse, key))


def test_off_by_default():
    assert BuildOptions().sparse_table_updates is False

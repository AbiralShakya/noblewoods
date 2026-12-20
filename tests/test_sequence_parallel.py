"""build.sequence_parallel (local opt-in, nw_train_par): block all-reduces become reduce-scatter + all-gather with
the same bytes, between-block hyper-connection work divides by tp, and indivisible token counts are refused."""
from pathlib import Path

import pytest

from noblewoods.ir import Parallelism, Scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

CFG = Path(__file__).parent / "fixtures" / "hf_configs" / "qwen4_35b_a3b" / "config.json"


def _build(sp, tp=4, batch=1, seq=256, phase="prefill"):
    cfg = load_config(str(CFG))
    return build_workload(cfg, Scenario(phase=phase, batch=batch, seq_len=seq, parallelism=Parallelism(tp=tp)),
                          BuildOptions(gdn_chunk_size=64, sequence_parallel=sp))


def _coll(w):
    out = {}
    for o in w.ops:
        if o.kind == "collective":
            out.setdefault(o.collective, []).append(o)
    return out


def test_block_allreduce_bytes_preserved():
    off, on = _coll(_build(False)), _coll(_build(True))
    blocks_off = [o for o in off["all_reduce"] if o.name.split(".")[-1] == "tp_allreduce" and
                  o.name.split(".")[-2].split("L")[-1] not in ("ce", "embed", "ple")]
    rs = on["reduce_scatter"]
    assert len(rs) == len([o for o in off["all_reduce"] if any(f".{k}.tp_allreduce" in "." + o.name for k in ("attn", "gdn", "moe", "mlp"))])
    assert sum(o.collective_bytes for o in rs) == pytest.approx(
        sum(o.collective_bytes for o in off["all_reduce"] if any(f".{k}.tp_allreduce" in "." + o.name for k in ("attn", "gdn", "moe", "mlp"))))
    gathers = len(on["all_gather"]) - len(off.get("all_gather", []))
    assert gathers == len(rs)


def test_hc_work_divides_by_tp():
    hc = lambda w: sum(o.flops for o in w.ops if "_hc." in o.name)
    assert hc(_build(True, tp=4)) == pytest.approx(hc(_build(False, tp=4)) / 4, rel=1e-9)


def test_off_by_default_and_tp1_unchanged():
    assert BuildOptions().sequence_parallel is False
    a, b = _build(False, tp=1), _build(True, tp=1)
    assert len(a.ops) == len(b.ops)


def test_indivisible_tokens_refused():
    with pytest.raises(ValueError, match="sequence_parallel"):
        _build(True, tp=4, batch=1, seq=1, phase="decode")

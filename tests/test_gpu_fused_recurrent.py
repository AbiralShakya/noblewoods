"""The recurrent-state decode update as one fused kernel, chosen by the hardware's fusion declaration.

Hand derivation (docs/predictions/gpu_fused_recurrent_state.md): Qwen3.5-2B has 18 linear-attention layers with
16 value heads and a 128 x 128 fp32 state each, 16 x 128 x 128 x 4 = 1,048,576 B per layer per sequence. A fused
decode kernel reads the state once and writes it once: at batch 4, 4 MiB read and 4 MiB written per layer, the same
as vLLM's fused_recurrent_gated_delta_rule_packed_decode_kernel (one tl.load and one tl.store of the state tile).
"""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from vlsr.design import _source_and_scenario
from vlsr.gpu_sampler import RECURRENT_DECODE_FUSION
from vlsr.ir import Scenario
from vlsr.run import load_hw
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

CFG = Path(__file__).parent / "fixtures" / "hf_configs" / "qwen3_5_2b" / "config.json"
STATE_PER_LAYER_PER_SEQ = 16 * 128 * 128 * 4      # value heads x dk x dv x fp32 bytes


def _state_bytes(wl):
    """(read, write) bytes of the recurrent-state tensors summed over all ops."""
    read = write = 0.0
    for op in wl.ops:
        for a in op.accesses:
            if a.tensor.name.endswith(".gdn_state"):
                read += a.read_bytes
                write += a.write_bytes
    return read, write


def test_fused_decode_moves_the_state_once():
    cfg = load_config(str(CFG))
    batch, layers = 4, 18
    expected = batch * layers * STATE_PER_LAYER_PER_SEQ
    fused = build_workload(cfg, Scenario(phase="decode", batch=batch, seq_len=4096), BuildOptions(gdn_fused_decode=True))
    assert _state_bytes(fused) == pytest.approx((expected, expected), rel=1e-12)
    recurrent = [op for op in fused.ops if op.fusion_group and op.fusion_group.endswith("gdn_recurrent")]
    assert len(recurrent) == layers                     # one kernel per linear-attention layer
    # The five-pass lowering touches the persistent state once each way too; its extra traffic is the transient
    # copy (decay writes it, kv_mem / update / readout / store read it), which the fused kernel does not have.
    unfused = build_workload(cfg, Scenario(phase="decode", batch=batch, seq_len=4096), BuildOptions())
    transient = sum(a.read_bytes + a.write_bytes for op in unfused.ops for a in op.accesses
                    if a.tensor.name.endswith("gdn_state_work"))
    # per layer: decay writes S; kv_mem reads S; update reads and writes S; readout reads S; store reads S -> 6 S
    assert transient == pytest.approx(6 * expected, rel=1e-12)


def _build_for(hw, phase):
    cfg = {"model": str(CFG), "phase": phase, "batch": 4, "context": 4096, "build": {"gdn_chunk_size": 64}}
    source, _ = _source_and_scenario(("test fused recurrent", phase, hw.name, id(hw)), cfg, Path.cwd(), hardware=hw)
    return source.build


def test_hardware_declaration_chooses_the_lowering():
    hw = load_hw("nvidia_a100_sxm4_80gb")
    assert RECURRENT_DECODE_FUSION in hw.fusion.patterns
    assert _build_for(hw, "decode").get("gdn_fused_decode") is True
    assert "gdn_fused_decode" not in _build_for(hw, "prefill")
    plain = replace(hw, fusion=replace(hw.fusion, patterns=("attn",)))
    assert "gdn_fused_decode" not in _build_for(plain, "decode")


@pytest.mark.parametrize("room, once", [(262144.0, True), (2000.0, False)])
def test_a_large_head_is_updated_a_value_column_at_a_time(tmp_path, room, once):
    """A 256 x 256 FP32 head is 256 KiB and with its vectors just misses a 256 KiB region. The update of a value column takes that column, q, k and one number of v and of the output:
    2,052 bytes by hand (256 x 4 + 2 x 256 x 2 + 2 x 2). So the state is read once and written once, unless not even that fits."""
    raw = json.loads(CFG.read_text())
    (raw.get("text_config") or raw).update(linear_key_head_dim=256, linear_value_head_dim=256)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    wl = build_workload(load_config(str(tmp_path / "config.json")), Scenario(phase="decode", batch=1, seq_len=4096), BuildOptions(gdn_fused_decode=True, recurrent_tile_capacity_bytes=room))
    recurrent = [op for op in wl.ops if op.fusion_group and op.fusion_group.endswith("gdn_recurrent")]
    assert (len(recurrent) == 18) is once
    if once:
        assert _state_bytes(wl) == pytest.approx((4 * 18 * STATE_PER_LAYER_PER_SEQ,) * 2, rel=1e-12)

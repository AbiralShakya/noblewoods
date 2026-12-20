from collections import Counter
from pathlib import Path

import pytest

from noblewoods.ir import Parallelism, Scenario
from noblewoods.layer_pipeline import PipelineSpec, compile_stages
from noblewoods.mappers.base import EvaluationError
from noblewoods.run import ModelSource
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config
from workloads.ngram_hash import _bucket, _multiply, _tokens_in_segment, _xor, hash_work

_PLE_MODEL = Path(__file__).resolve().parent / "fixtures" / "hf_configs" / "qwen4_35b_a3b"


@pytest.mark.parametrize("token_ids, eos, expected_tokens", [
    ((2**31 - 1, 2**31 - 5, 31, 17), 9, (2**31 - 1, 2**31 - 5, 31, 17)),
    ((9, 2**31 - 5, 9, 17), 9, (9, 2**31 - 5, 9, 9)),
])
def test_ngram_hash_on_routed_signed_int32_lanes(monkeypatch, token_ids, eos, expected_tokens):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "physical/openroad/sim"))
    from vector_model import lane_result

    vocab = 2**31
    multipliers = ((2**63 - 1) // vocab, 2**32 - 5, 2**31 + 1, 2**31 - 1)
    moduli = ((2, 3), (5, 7), (11, 2147483587))
    counts = Counter()

    def issue(opcode, a, b):
        counts[opcode] += 1
        return lane_result(opcode, a & 0xffffffff, b & 0xffffffff, 0, 0)

    def limbs(value):
        return value & (2**30 - 1), (value >> 30) & (2**30 - 1), (value >> 60) & 7

    tokens = _tokens_in_segment(issue, token_ids, eos)
    assert tuple(tokens) == expected_tokens
    products = [
        _multiply(issue, token, [limbs(multiplier << bit) for bit in range(31)])
        for token, multiplier in zip(tokens, multipliers)
    ]
    assert products == [limbs(token * multiplier) for token, multiplier in zip(tokens, multipliers)]
    mixed = products[0]
    expected_mix = tokens[0] * multipliers[0]
    offset = 0
    for index, heads in enumerate(moduli, start=1):
        mixed = tuple(_xor(issue, a, b) for a, b in zip(mixed, products[index]))
        expected_mix ^= tokens[index] * multipliers[index]
        for prime in heads:
            assert _bucket(issue, mixed, prime, offset) == expected_mix % prime + offset
            offset += prime
    modeled_counts, dependency, _ = hash_work(vocab, len(tokens), len(moduli[0]))
    assert counts == modeled_counts
    assert set(dependency) == set(counts)


def test_training_scatter_reads_forward_int32_addresses():
    config = load_config(str(_PLE_MODEL))
    scenario = Scenario(phase="train", batch=1, seq_len=4, optimizer="adamw")
    # The fixture interleaves Gated DeltaNet layers; training uses the HF/FLA chunked kernel length.
    ops = {op.name: op for op in build_workload(config, scenario, BuildOptions(gdn_chunk_size=64)).ops}
    for name in ("embed", "L1.ple.gather"):
        indices, = (a for a in ops[name].accesses if a.tensor.address_index and a.read_bytes)
        assert indices.tensor.fmt == "int32"
        assert not indices.tensor.transient
        assert indices in ops[f"{name}.bwd_scatter_add"].accesses


def test_pipeline_training_requires_ngram_token_id_boundary():
    scenario = Scenario(phase="train", batch=1, seq_len=4, optimizer="adamw",
                        parallelism=Parallelism(pp=2))
    with pytest.raises(EvaluationError, match=r"workload\.parallelism\.pp: .*token-ID boundary.*use pp=1"):
        compile_stages(ModelSource(str(_PLE_MODEL)), scenario, PipelineSpec("gpipe"), installed=2)


@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_serving_hash_reads_current_token_ids_and_feeds_gather_addresses(phase):
    config = load_config(str(_PLE_MODEL))
    scenario = Scenario(phase=phase, batch=2, seq_len=16)
    # The fixture interleaves Gated DeltaNet layers; prefill uses the HF/FLA chunked kernel length.
    ops = {op.name: op for op in build_workload(config, scenario, BuildOptions(gdn_chunk_size=64)).ops}
    hashing, lookup = ops["L1.ple.hash"], ops["L1.ple.gather"]
    reads = {a.tensor.name: a for a in hashing.accesses if a.read_bytes}
    writes = {a.tensor.name: a for a in hashing.accesses if a.write_bytes}
    # Every hash word is a signed INT32 lane word: no 64-bit operand, state or result.
    assert hashing.compute_fmt == "int32"
    assert {a.tensor.fmt for a in hashing.accesses} == {"int32"}
    ids = reads["input_ids"]
    assert ids.tensor.address_index and ids.read_bytes == ids.tensor.bytes == 4 * scenario.batch * (
        scenario.seq_len if phase == "prefill" else 1)
    assert "L1.ple_hash_operands" in reads
    context = "L1.ple_token_context"
    assert context in writes and (context in reads) == (phase == "decode")
    work, dependency, _ = hash_work(config.vocab_size, config.layers[1].ngram.ngram_size,
                                    config.layers[1].ngram.heads_per_ngram)
    assert hashing.vector_dependency == dependency
    assert set(hashing.vector_ops) == set(work)
    indices, = (a for name, a in writes.items() if name != context)
    assert indices.tensor.address_index
    assert any(a.tensor == indices.tensor and a.read_bytes == indices.write_bytes for a in lookup.accesses)


def test_serving_hash_prices_on_exact_routed_integer_lanes():
    from dataclasses import replace

    from noblewoods.evaluate import evaluate
    from noblewoods.ir import Workload
    from noblewoods.spec import hardware_from_dict
    from test_rate_hardware import _rates
    from test_routed_compute import _lanes

    config = load_config(str(_PLE_MODEL))
    hashing = next(op for op in build_workload(config, Scenario(phase="decode", batch=1, seq_len=16)).ops
                   if op.name == "L1.ple.hash")
    hw = hardware_from_dict(_rates(_lanes()))
    lanes = hw.unit("lanes")
    assert lanes.exact_vector_instructions
    report = evaluate(hw, Workload("hash", "decode", 1, 1, 1, [replace(hashing, accesses=())]),
                      include_latency=False)
    expected = sum(count * lanes.energy_pj_per_vector_op[opcode] for opcode, count in hashing.vector_ops.items())
    assert report.energy_by_component["compute:lanes"] == pytest.approx(expected * 1e-12, rel=1e-12)
    assert report.ops[0].units == ["lanes"]

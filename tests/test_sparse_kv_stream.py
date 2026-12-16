import json
import os
from math import ceil

import numpy as np
import pytest

from noblewoods.cache_stream import affine_line_demand, compile_program
from noblewoods.sparse_kv_stream import (SelectionModel, SparseKVGeometry, decode_step, decode_stream, expand,
                                         extents, select_groups, selected_positions, span_bytes)


@pytest.fixture(scope="module")
def qwen4():
    from noblewoods.derivations.kv_tier import model_geometry

    return model_geometry()[0]


def test_geometry_reads_the_config(qwen4):
    # config.json: indexer_budget 2048, indexer_compress_ratio 4, indexer_head_dim 128, indexer_kv_heads 1,
    # num_key_value_heads 2, head_dim 256, one full_attention layer in four of 40, bf16.
    assert (qwen4.layers, qwen4.kv_heads, qwen4.head_dim, qwen4.kv_bytes) == (10, 2, 256, 2)
    assert (qwen4.index_kv_heads, qwen4.index_head_dim, qwen4.compress_ratio, qwen4.budget_tokens) == (1, 128, 4, 2048)
    assert qwen4.token_bytes == 2 * 2 * 256 * 2 and qwen4.group_key_bytes == 256 and qwen4.group_budget == 512


def test_reference_docstring_example():
    # select_compression_indices docstring: group_size=2, budget=2, tokens A B C D E (padding removed):
    # complete groups [AB, CD], group 1 selected -> ranks [2, 3], tail rank [4].
    groups = select_groups([0.1, 0.9], budget_tokens=2, compress_ratio=2)
    assert groups == (1,)
    assert selected_positions(groups, context=5, compress_ratio=2) == (2, 3, 4)


def test_topk_limits_and_ties():
    # Fewer complete groups than the group budget: all are kept (k = min(budget, candidates)).
    assert select_groups([0.3, 0.2], budget_tokens=16, compress_ratio=4) == (0, 1)
    # Equal scores keep the lower index first (stable descending sort).
    assert select_groups([1.0, 1.0, 1.0], budget_tokens=8, compress_ratio=4) == (0, 1)
    assert select_groups([], budget_tokens=8, compress_ratio=4) == ()


def test_selection_models_bracket(qwen4):
    rng = np.random.default_rng(1)
    complete = 1024
    recent = select_groups(SelectionModel(1.0).scores(complete, 512, rng), 2048, 4)
    assert recent == tuple(range(512, 1024))
    uniform = select_groups(SelectionModel(0.0).scores(complete, 512, rng), 2048, 4)
    assert len(set(uniform)) == 512 and uniform != recent
    half = select_groups(SelectionModel(0.5).scores(complete, 512, rng), 2048, 4)
    assert set(range(1024 - 256, 1024)) <= set(half) and len(half) == 512
    with pytest.raises(ValueError, match="local_fraction"):
        SelectionModel(1.5)


@pytest.mark.parametrize("context", [4096, 4097, 4099, 131072])
def test_step_bytes_by_hand(qwen4, context):
    g = qwen4
    programs, positions = decode_stream(g, SelectionModel(0.0), context, 1, np.random.default_rng(0))
    totals = span_bytes(programs[0])
    complete = context // 4
    tail = context % 4
    k_read, k_written = totals["sparse0.k"]
    assert k_read == (min(complete, 512) * 4 + tail) * 2 * 256 * 2     # selected positions x heads x row
    assert k_written == 2 * 256 * 2                                     # the new token, both heads
    index_read, index_written = totals["sparse0.index_k"]
    assert index_read == complete * 256
    assert index_written == (256 if tail == 0 else 0)                   # a group completes every 4th token
    assert set(totals) == set(extents(g, positions))


def test_short_context_reads_every_position(qwen4):
    # Below the budget every complete group is selected: the query reads the whole cache.
    programs, positions = decode_stream(qwen4, SelectionModel(0.0), 1001, 1, np.random.default_rng(0))
    assert span_bytes(programs[0])["sparse3.v"][0] == 1001 * 2 * 256 * 2


def test_lowered_line_demand_matches_the_expanded_spans(qwen4):
    small = SparseKVGeometry(2, 2, 16, 2, 1, 16, 2, 4, 16)
    programs, positions = decode_stream(small, SelectionModel(0.0), 130, 2, np.random.default_rng(3))
    sizes = extents(small, positions)
    line = 64
    expected = sum((offset + size - 1) // line - offset // line + 1
                   for _, offset, size, _ in expand(programs[-1]))
    assert sum(requests for _, requests, _, _ in affine_line_demand(programs[-1], sizes, line)) == expected
    source, references = compile_program(programs[-1], sizes, line, warmup=programs[0])
    assert "#pragma scop" in source and any(ref.warmup for ref in references)


def test_invalid_selections_are_rejected(qwen4):
    small = SparseKVGeometry(1, 1, 8, 2, 1, 8, 2, 4, 8)
    with pytest.raises(ValueError, match="distinct complete groups"):
        decode_step(small, 12, [(3,)], 12)
    with pytest.raises(ValueError, match="one selection per sparse layer"):
        decode_step(small, 12, [], 12)
    with pytest.raises(ValueError, match="budget_tokens"):
        SparseKVGeometry(1, 1, 8, 2, 1, 8, 2, 4, 2)


def test_replay_limits(qwen4):
    pytest.importorskip("cachesim")
    from noblewoods.derivations.kv_tier import replay

    small = SparseKVGeometry(2, 2, 32, 2, 1, 32, 2, 4, 64)
    context = 512
    footprint = small.footprint_bytes(context)
    big = 1 << (ceil(footprint * 2).bit_length())
    model = SelectionModel(0.0)
    # Everything fits: only the appended rows, which write-allocate, can miss.
    fits = replay(small, model, context, big, line=64, ways=16)["counts"]
    assert fits["kv.read"]["misses"] == 0 and fits["index.read"]["misses"] == 0
    assert fits["kv.write"]["misses"] == fits["kv.write"]["requests"]
    # One set of 16 lines holds less than one step: every read line beyond the appended row misses.
    tiny = replay(small, model, context, 64 * 16, line=64, ways=16)["counts"]
    appended = tiny["kv.write"]["requests"]
    assert tiny["kv.read"]["misses"] >= tiny["kv.read"]["requests"] - appended
    # More capacity never adds misses for a fully associative LRU cache (stack inclusion).
    previous = None
    for lines in (64, 256, 1024, 4096):
        counts = replay(small, model, context, 64 * lines, line=64, ways=lines)["counts"]
        misses = sum(row["misses"] for row in counts.values())
        assert previous is None or misses <= previous
        previous = misses


@pytest.mark.skipif(not os.environ.get("NOBLEWOODS_HAYSTACK"), reason="requires the pinned HayStack executable")
def test_haystack_reproduces_the_replay():
    from noblewoods.derivations.kv_tier import HAYSTACK_PATH, haystack_check

    result = haystack_check(json.loads(HAYSTACK_PATH.read_text()), budget_s=600.0)
    assert result["agree"], result


def test_replay_exports_bind_the_loaded_simulator_and_result(monkeypatch, tmp_path, capsys):
    from base64 import urlsafe_b64encode
    from errno import ENOSPC
    from hashlib import sha256
    from importlib.metadata import PathDistribution
    from pathlib import Path
    import sys
    from types import ModuleType

    from noblewoods.derivations import kv_tier

    pin = json.loads(kv_tier.REPLAY_PIN.read_text())
    metadata = tmp_path / "simulator.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: {pin['distribution']}\nVersion: {pin['version']}\n")
    source_receipt = metadata / "direct_url.json"
    source_metadata = json.dumps({"archive_info": {"hashes": {"sha256": pin["sdist_sha256"]}}})
    source_receipt.write_text(source_metadata)
    installed = PathDistribution(metadata)
    monkeypatch.setattr(kv_tier, "distribution", lambda name: installed)

    simulator = ModuleType("cachesim")
    simulator.cache = ModuleType("cachesim.cache")
    simulator.backend = ModuleType("cachesim.backend")
    records, expected_hashes = [], {}
    for role, module in (("package", simulator), ("cache", simulator.cache), ("backend", simulator.backend)):
        path = tmp_path / role
        payload = role.encode()
        path.write_bytes(payload)
        module.__file__ = str(path)
        digest = sha256(payload)
        expected_hashes[role] = digest.hexdigest()
        wheel_hash = urlsafe_b64encode(digest.digest()).decode().rstrip("=")
        records.append(f"{role},sha256={wheel_hash},{len(payload)}\n")
        monkeypatch.setitem(sys.modules, module.__name__, module)
    (metadata / "RECORD").write_text("".join(records))

    original_measure = kv_tier.measure
    monkeypatch.setattr(kv_tier, "measure", lambda: original_measure(contexts=()))
    monkeypatch.setattr(kv_tier, "_replay_flat", lambda *args: {})
    for command, attribute in (("measure", "JSON_PATH"), ("haystack-request", "HAYSTACK_PATH")):
        output_path = tmp_path / f"{command}.json"
        monkeypatch.setattr(kv_tier, attribute, output_path)
        kv_tier.main([command])
        saved = output_path.read_bytes()
        result = json.loads(saved)
        receipt = result["replay_provenance"]
        assert receipt["command"] == command
        assert receipt["installed_sha256"] == expected_hashes
        assert receipt["sdist_sha256"] == pin["sdist_sha256"]
        assert receipt["generator_sha256"] == sha256(Path(kv_tier.__file__).read_bytes()).hexdigest()
        expected = receipt.pop("record_sha256")
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        assert sha256(encoded.encode("ascii")).hexdigest() == expected

        backend = tmp_path / "backend"
        backend.write_bytes(b"different backend")
        with pytest.raises(SystemExit) as rejected:
            kv_tier.main([command])
        assert rejected.value.code == 1
        assert "loaded simulator backend differs from the installed build" in capsys.readouterr().err
        assert output_path.read_bytes() == saved
        backend.write_bytes(b"backend")

        source_receipt.write_text("{")
        with pytest.raises(SystemExit) as rejected:
            kv_tier.main([command])
        assert rejected.value.code == 1
        assert "invalid simulator installation metadata" in capsys.readouterr().err
        assert output_path.read_bytes() == saved
        source_receipt.write_text(source_metadata)

        write_text = Path.write_text

        def interrupted_write(path, data, *args, **kwargs):
            write_text(path, data[:1], *args, **kwargs)
            raise OSError(ENOSPC, "no space for complete result")

        with monkeypatch.context() as writing:
            writing.setattr(Path, "write_text", interrupted_write)
            with pytest.raises(SystemExit) as rejected:
                kv_tier.main([command])
        assert rejected.value.code == 1
        assert "no space for complete result" in capsys.readouterr().err
        assert output_path.read_bytes() == saved
        assert not list(tmp_path.glob(f".{output_path.name}.*"))


def test_scan_overtakes_fetch_at_the_closed_form_context(qwen4):
    from dataclasses import asdict

    from noblewoods.derivations.kv_tier import derived

    # S_x = 2 r K h_kv d / (h_I d_I) = 2 * 4 * 2048 * 2 * 256 / (1 * 128) = 65536 tokens.
    value = derived({"geometry": asdict(qwen4), "recurrent_state_bytes": 0})["scan_equals_fetch_context"]
    assert value == 65536
    programs, _ = decode_stream(qwen4, SelectionModel(0.0), 65536, 1, np.random.default_rng(0))
    totals = span_bytes(programs[0])
    assert totals["sparse0.index_k"][0] == totals["sparse0.k"][0] + totals["sparse0.v"][0]


def test_placement_spacing_keeps_allocations_disjoint():
    from noblewoods.derivations.kv_tier import _bases

    sizes = {"a": 100, "b": 300, "c": 64}
    for gap in (0, 1, 5):
        bases, end = _bases(sizes, 64, gap)
        spans = sorted((bases[n], bases[n] + s) for n, s in sizes.items())
        assert all(base % 64 == 0 for base in bases.values())
        assert all(left[1] + gap * 64 <= right[0] for left, right in zip(spans, spans[1:]))


def test_recorded_selections_drive_the_stream(tmp_path):
    from hashlib import sha256

    from noblewoods.derivations.kv_tier import recorded_selections
    from noblewoods.sparse_kv_stream import RecordedSelection

    small = SparseKVGeometry(2, 1, 8, 2, 1, 8, 2, 4, 8)
    window = np.full((2, 3, 2), -1, dtype=np.int32)   # layers x steps x group budget; contexts 18, 19, 20
    window[0] = [[0, 3], [1, 2], [2, 4]]
    window[1] = [[2, -1], [0, -1], [1, 3]]
    path = tmp_path / "selection.npz"
    source_digest = sha256(b"source").hexdigest()
    np.savez_compressed(path, text_20=window, meta=json.dumps({
        "model_dir": str(tmp_path / "model"), "reference_file_sha256": source_digest,
    }))
    (recorded,), metadata = recorded_selections(path)
    assert isinstance(recorded, RecordedSelection)
    assert metadata == {
        "reference_file_sha256": source_digest, "trace_sha256": sha256(path.read_bytes()).hexdigest(),
    }
    programs, positions = decode_stream(small, recorded, 20, 3, np.random.default_rng(0))
    assert recorded.groups(1, 19) == (0,)
    # Context 20: layer 0 reads groups 2 and 4 (8 positions, no tail), layer 1 groups 1 and 3.
    assert span_bytes(programs[-1])["sparse0.k"][0] == 8 * 8 * 2
    with pytest.raises(ValueError, match="no recorded selection"):
        recorded.groups(0, 17)

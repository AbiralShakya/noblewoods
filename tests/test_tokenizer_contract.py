"""The shared-token serving protocol uses the verifier's encoded IDs and EOS."""

import json
from dataclasses import replace

import pytest

from noblewoods.run import ModelSource
from noblewoods.tokenizer import verify_tokenizers


VOCAB = {"<s>": 0, "letter": 1, "</s>": 2, "alternate": 3, "occupied": 4}
UNSET = object()


def _write(path, data):
    path.write_text(json.dumps(data))


def _model(directory, *, eos=2, generation=UNSET, tokenizer_config=None, sentencepiece=False):
    directory.mkdir()
    config = {
        "model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 5, "max_position_embeddings": 128,
    }
    if eos is not UNSET:
        config["eos_token_id"] = eos
    config_path = directory / "config.json"
    _write(config_path, config)
    if generation is not UNSET:
        _write(directory / "generation_config.json", {"eos_token_id": generation})
    if tokenizer_config is not None:
        _write(directory / "tokenizer_config.json", tokenizer_config)
    if sentencepiece:
        pieces = [text.encode("utf-8") for text in VOCAB]
        piece_messages = [bytes([10, len(piece)]) + piece for piece in pieces]
        (directory / "tokenizer.model").write_bytes(
            b"".join(bytes([10, len(message)]) + message for message in piece_messages)
        )
    else:
        _write(directory / "tokenizer.json", {"model": {"type": "BPE", "vocab": VOCAB, "merges": []}})
    return ModelSource(str(config_path))


@pytest.mark.parametrize("origin", ["tokenizer_config.json", "added_tokens.json", "tokenizer.json"])
def test_an_added_token_cannot_remap_an_existing_id(tmp_path, origin):
    draft = _model(tmp_path / "draft")
    target = _model(tmp_path / "target")
    path = tmp_path / "target" / origin
    if origin == "tokenizer_config.json":
        _write(path, {"eos_token": "alternate-eos", "added_tokens_decoder": {"4": {"content": "alternate-eos"}}})
    elif origin == "added_tokens.json":
        _write(path, {"alternate-eos": 4})
    else:
        asset = json.loads(path.read_bytes())
        asset["added_tokens"] = [{"id": 4, "content": "alternate-eos", "special": True}]
        _write(path, asset)
    with pytest.raises(ValueError, match="ID 4.*already mapped to 'occupied'"):
        verify_tokenizers(draft, target, assume_compatible=True)


def test_additional_id_on_only_one_side_is_a_known_mismatch(tmp_path):
    draft = _model(tmp_path / "draft")
    target = _model(tmp_path / "target", tokenizer_config={"added_tokens_decoder": {"5": {"content": "new"}}})
    with pytest.raises(ValueError, match="effective vocabulary entries differ"):
        verify_tokenizers(draft, target, assume_compatible=True)


def test_eos_token_metadata_cannot_contradict_numeric_id(tmp_path):
    draft = _model(tmp_path / "draft")
    target = _model(tmp_path / "target", tokenizer_config={"eos_token": {"content": "alternate"}})
    with pytest.raises(ValueError, match="EOS token 'alternate' maps to ID 3.*contradicting"):
        verify_tokenizers(draft, target, assume_compatible=True)


def test_generation_eos_override_cannot_discard_the_declared_model_eos(tmp_path):
    draft = _model(tmp_path / "draft")
    target = _model(tmp_path / "target", eos=2, generation=3)
    with pytest.raises(ValueError, match=r"effective EOS IDs \[3\] exclude declared EOS IDs \[2\]"):
        verify_tokenizers(draft, target, assume_compatible=True)


def test_generation_can_extend_a_shared_canonical_eos(tmp_path):
    draft = _model(tmp_path / "draft", generation=[2, 3])
    target = _model(tmp_path / "target", generation=[3, 2, 2],
                    tokenizer_config={"eos_token": "</s>"})
    result = verify_tokenizers(draft, target)
    assert result["status"] == "verified"
    assert result["eos_token_ids"] == ([2, 3], [2, 3])


def test_missing_effective_eos_requires_explicit_assumption(tmp_path):
    draft = _model(tmp_path / "draft", eos=UNSET)
    target = _model(tmp_path / "target", eos=UNSET, generation=3)
    with pytest.raises(ValueError, match="draft generation EOS IDs unavailable"):
        verify_tokenizers(draft, target)
    result = verify_tokenizers(draft, target, assume_compatible=True)
    assert result["status"] == "asserted"
    assert result["eos_token_ids"] == (None, [3])


def test_known_tokenizer_eos_can_contradict_another_models_generation_eos(tmp_path):
    draft = _model(tmp_path / "draft", eos=UNSET, tokenizer_config={"eos_token": "</s>"})
    target = _model(tmp_path / "target", eos=UNSET, generation=3)
    with pytest.raises(ValueError, match="target EOS IDs exclude EOS IDs declared"):
        verify_tokenizers(draft, target, assume_compatible=True)


def test_effective_maps_can_match_across_representations(tmp_path):
    draft = _model(tmp_path / "draft", sentencepiece=True)
    target = _model(tmp_path / "target", tokenizer_config={
        "eos_token": "</s>", "added_tokens_decoder": {"2": {"content": "</s>"}},
    })
    result = verify_tokenizers(draft, target)
    assert result["status"] == "verified"
    assert result["matched_tokenizer_sha256"] == {}
    assert len(result["effective_token_map_sha256"]) == 64


def test_added_id_conflict_is_detected_in_sentencepiece(tmp_path):
    draft = _model(tmp_path / "draft", sentencepiece=True)
    target = _model(tmp_path / "target", sentencepiece=True, tokenizer_config={
        "added_tokens_decoder": {"4": {"content": "alternate-eos"}},
    })
    with pytest.raises(ValueError, match="ID 4.*already mapped to 'occupied'"):
        verify_tokenizers(draft, target, assume_compatible=True)


@pytest.mark.parametrize("known", ["mapped token", "EOS"])
def test_known_ids_must_fit_unpadded_scores_even_when_compatibility_is_asserted(tmp_path, known):
    sources = [_model(tmp_path / side, eos=4 if known == "EOS" else 2) for side in ("draft", "target")]
    for source in sources:
        source.cfg = replace(source.model_config(), unpadded_vocab_size=4)
        if known == "EOS":
            # EOS is still known when both tokenizer assets are unavailable.
            (source.local_path.parent / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match=rf"draft {known} ID 4 is outside the valid score range \[0, 4\)"):
        verify_tokenizers(*sources, assume_compatible=True)


def test_different_storage_padding_accepts_the_same_effective_token_ids(tmp_path):
    draft = _model(tmp_path / "draft")
    target = _model(tmp_path / "target")
    config = json.loads(target.local_path.read_text())
    _write(target.local_path, {**config, "vocab_size": 8, "unpadded_vocab_size": 5})
    assert verify_tokenizers(draft, target)["status"] == "verified"


@pytest.mark.parametrize("width", [0, 6, 4.5, True])
def test_unpadded_score_width_must_fit_the_embedding_table(tmp_path, width):
    draft = _model(tmp_path / "draft")
    target = _model(tmp_path / "target")
    draft.cfg = replace(draft.model_config(), unpadded_vocab_size=width)
    with pytest.raises(ValueError, match=r"draft .*unpadded_vocab_size must be a positive integer.*vocab_size \(5\)"):
        verify_tokenizers(draft, target, assume_compatible=True)

"""Verify the token-ID and EOS contract for target-encoded speculative rounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from http import HTTPStatus
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError

from noblewoods.mappers import EvaluationError
from noblewoods.spec import load_yaml

if TYPE_CHECKING:
    from noblewoods.run import ModelSource


_ASSETS = {"tokenizer.json": "tokenizer JSON", "tokenizer.model": "SentencePiece",
           "spiece.model": "SentencePiece", "sentencepiece.bpe.model": "SentencePiece"}

@lru_cache
def _wire_schema() -> dict:
    return load_yaml(Path(__file__).with_name("presets") / "tokenizer" / "wire.yaml")


def _json(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise EvaluationError(f"invalid tokenizer metadata in {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvaluationError(f"expected an object in tokenizer metadata {path.name}")
    return data


def _varint(data: memoryview, offset: int, wire_schema: dict) -> tuple[int, int]:
    value = 0
    payload_bits = wire_schema["varint_payload_bits"]
    max_bits = wire_schema["max_varint_bits"]
    limit = 1 << payload_bits
    for shift in range(0, max_bits, payload_bits):
        if offset >= len(data):
            raise ValueError("truncated variable-length integer")
        byte = data[offset]
        offset += 1
        value |= (byte % limit) << shift
        if byte < limit:
            if value.bit_length() > max_bits:
                break
            return value, offset
    raise ValueError("variable-length integer exceeds its wire width")


def _fields(data: memoryview, wire_schema: dict):
    """Read length-delimited fields and skip the other scalar wire types."""
    offset = 0
    fixed_sizes = wire_schema["fixed_wire_sizes"]
    while offset < len(data):
        tag, offset = _varint(data, offset, wire_schema)
        field_number, wire = divmod(tag, 1 << wire_schema["wire_type_bits"])
        if not field_number:
            raise ValueError("invalid field number")
        if wire == wire_schema["wire_varint"]:
            _, offset = _varint(data, offset, wire_schema)
        elif wire == wire_schema["wire_bytes"]:
            length, start = _varint(data, offset, wire_schema)
            offset = start + length
            if offset > len(data):
                raise ValueError("truncated length-delimited field")
            yield field_number, data[start:offset]
        elif wire in fixed_sizes:
            offset += fixed_sizes[wire]
            if offset > len(data):
                raise ValueError("truncated fixed-width field")
        else:
            raise ValueError("unsupported wire type")


def _sentencepiece_entries(data: bytes, name: str):
    """Read pieces in model order, which defines their IDs."""
    schema = _wire_schema()
    wire = schema["protobuf"]
    model_pieces = schema["sentencepiece"]["model_pieces_field"]
    piece_text = schema["sentencepiece"]["piece_text_field"]
    try:
        pieces = (piece for number, piece in _fields(memoryview(data), wire) if number == model_pieces)
        for index, piece in enumerate(pieces):
            text = [field.tobytes().decode("utf-8") for number, field in _fields(piece, wire)
                    if number == piece_text]
            if len(text) != 1:
                raise ValueError("each piece needs one text field")
            yield text[0], index
    except (ValueError, UnicodeError) as exc:
        raise EvaluationError(f"invalid SentencePiece asset {name}: {exc}") from exc


def _content(value, source: str) -> str:
    if isinstance(value, dict):
        value = value.get("content")
    if not isinstance(value, str) or not value:
        raise EvaluationError(f"{source} needs nonempty token content")
    return value


def _token_id(value, source: str, *, string_key: bool = False) -> int:
    if string_key and isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        try:
            value = int(value)
        except ValueError as exc:
            raise EvaluationError(f"{source} contains an invalid token ID") from exc
    if type(value) is not int or value < 0:
        raise EvaluationError(f"{source} needs non-negative integer token IDs")
    return value


@dataclass
class TokenMap:
    by_token: dict[str, int] = field(default_factory=dict)
    by_id: dict[int, str] = field(default_factory=dict)

    def add(self, token, index, source: str) -> None:
        token = _content(token, source)
        index = _token_id(index, source)
        known_id = self.by_token.get(token)
        known_token = self.by_id.get(index)
        if known_id is not None and known_id != index:
            raise EvaluationError(f"speculative tokenizer mismatch: {source} maps {token!r} to ID {index}, "
                                  f"also declared at ID {known_id}")
        if known_token is not None and known_token != token:
            raise EvaluationError(f"speculative tokenizer mismatch: {source} maps ID {index} to {token!r}, "
                                  f"already mapped to {known_token!r}")
        self.by_token[token] = index
        self.by_id[index] = token


def _json_entries(asset: dict, name: str):
    model = asset.get("model")
    if not isinstance(model, dict):
        raise EvaluationError(f"{name} needs a tokenizer JSON model definition")
    vocab = model.get("vocab")
    if isinstance(vocab, dict) and vocab:
        yield from vocab.items()
    elif isinstance(vocab, list) and vocab and model.get("type") == "Unigram":
        for index, entry in enumerate(vocab):
            if not isinstance(entry, list) or len(entry) != 2:
                raise EvaluationError(f"{name} Unigram records need a piece and score")
            yield entry[0], index
    else:
        raise EvaluationError(f"{name} needs a nonempty tokenizer vocabulary")
    added = asset.get("added_tokens", [])
    if not isinstance(added, list):
        raise EvaluationError(f"{name} added_tokens must be a list")
    for entry in added:
        yield _content(entry, name), entry.get("id") if isinstance(entry, dict) else None


def _asset(path: Path, kind: str, mapping: TokenMap) -> str:
    if kind == "tokenizer JSON":
        asset = _json(path)
        entries = _json_entries(asset, path.name)
        data = json.dumps(asset, sort_keys=True, separators=(",", ":")).encode()
    else:
        data = path.read_bytes()
        entries = _sentencepiece_entries(data, path.name)
    parsed = TokenMap()
    for token, index in entries:
        parsed.add(token, index, path.name)
    if not parsed.by_id:
        raise EvaluationError(f"{path.name} has no tokenizer vocabulary")
    for token, index in parsed.by_token.items():
        mapping.add(token, index, path.name)
    return hashlib.sha256(data).hexdigest()


def _eos_ids(config: dict, source: str) -> set[int] | None:
    if "eos_token_id" not in config:
        return None
    value = config["eos_token_id"]
    if value is None:
        return set()
    values = value if isinstance(value, list) else [value]
    return {_token_id(item, f"{source} eos_token_id") for item in values}


def _effective_eos(model: dict, generation: dict, tokenizer: dict, special: dict,
                   mapping: TokenMap, has_vocab: bool) -> tuple[list[int] | None, str | None, set[int]]:
    model_ids = _eos_ids(model, "model configuration")
    generation_ids = _eos_ids(generation, "generation configuration")
    tokenizer_ids = _eos_ids(tokenizer, "tokenizer configuration")
    special_ids = _eos_ids(special, "special-token map")
    eos = generation_ids if generation_ids is not None else model_ids
    declared = [_content(meta["eos_token"], label)
                for meta, label in ((tokenizer, "tokenizer configuration"), (special, "special-token map"))
                if meta.get("eos_token") is not None]
    if len(set(declared)) > 1:
        raise EvaluationError("speculative tokenizer mismatch: EOS token content differs across tokenizer metadata")
    token = declared[0] if declared else None
    slot = mapping.by_token.get(token) if token is not None else None
    if has_vocab and token is not None and slot is None:
        raise EvaluationError(f"speculative tokenizer mismatch: EOS token {token!r} has no vocabulary ID")
    if slot is not None:
        for ids in (model_ids, tokenizer_ids, special_ids):
            if ids is not None and slot not in ids:
                raise EvaluationError(f"speculative tokenizer mismatch: EOS token {token!r} maps to ID {slot}, "
                                      f"contradicting declared EOS IDs {sorted(ids)}")
    required_sets = [ids for ids in (model_ids, tokenizer_ids, special_ids) if ids is not None]
    if slot is not None:
        required_sets.append({slot})
    if tokenizer_ids is not None and special_ids is not None and tokenizer_ids != special_ids:
        raise EvaluationError("speculative tokenizer mismatch: EOS IDs differ across tokenizer metadata")
    if eos is not None:
        for ids in required_sets:
            if not ids <= eos:
                raise EvaluationError(f"speculative tokenizer mismatch: effective EOS IDs {sorted(eos)} "
                                      f"exclude declared EOS IDs {sorted(ids - eos)}")
    for ids in required_sets + ([eos] if eos is not None else []):
        if has_vocab and (missing := ids - mapping.by_id.keys()):
            raise EvaluationError(f"speculative tokenizer mismatch: EOS IDs {sorted(missing)} are absent from the vocabulary")
    return (sorted(eos) if eos is not None else None), token, set().union(*required_sets)


@dataclass
class Evidence:
    assets: dict[str, str]
    mapping: TokenMap
    eos_ids: list[int] | None
    eos_token: str | None
    required_eos: set[int]
    unavailable: str | None


def _assets(source: ModelSource, explicit: str | Path | None) -> Evidence:
    from workloads.hf import HubCacheMiss, _hub_fetch, _network_failure

    model_path = source.local_path
    local_dir = model_path.parent if model_path.is_file() else model_path if model_path.is_dir() else None
    provenance = source.model_config().provenance
    revision = provenance.get("revision")
    pinned = isinstance(revision, str) and re.fullmatch(r"[0-9a-fA-F]{40}", revision)
    repo = provenance.get("repo_id")
    unavailable = None
    if not local_dir and not (pinned and repo):
        unavailable = "model revision could not be resolved to an immutable tokenizer version"

    def find(name: str) -> Path | None:
        nonlocal unavailable
        if local_dir is not None:
            candidate = model_path if name == "config.json" and model_path.is_file() else local_dir / name
            return candidate if candidate.is_file() else None
        if unavailable:
            return None
        try:
            return _hub_fetch(repo, name, revision)
        except HubCacheMiss as exc:
            raise HubCacheMiss(f"workload.model {source.ref!r} (workload.revision {revision!r}) tokenizer metadata "
                               f"cannot be read offline: {exc}") from None
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = exc.code if isinstance(exc, HTTPError) else getattr(response, "status_code", None)
            if _network_failure(exc) or isinstance(exc, URLError) or status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN, HTTPStatus.TOO_MANY_REQUESTS):
                unavailable = f"tokenizer metadata could not be read at the model revision ({status or type(exc).__name__})"
                return None
            raise

    model = _json(find("config.json"))
    generation = _json(find("generation_config.json"))
    hashes: dict[str, str] = {}
    mapping = TokenMap()
    for name, kind in _ASSETS.items():
        if kind not in hashes:
            path = find(name)
            if path is not None:
                hashes[kind] = _asset(path, kind, mapping)
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise EvaluationError(f"tokenizer file {str(path)!r} does not exist")
        kind = "tokenizer JSON" if path.suffix == ".json" else "SentencePiece" if path.suffix == ".model" else None
        if kind is None:
            raise EvaluationError("a tokenizer file must be a tokenizer JSON or a SentencePiece .model")
        digest = _asset(path, kind, mapping)
        if kind in hashes and hashes[kind] != digest:
            raise EvaluationError(f"tokenizer file for {source.ref!r} disagrees with its model's {kind} asset")
        hashes[kind] = digest

    tokenizer = _json(find("tokenizer_config.json"))
    special = _json(find("special_tokens_map.json"))
    for token, index in _json(find("added_tokens.json")).items():
        mapping.add(token, index, "added_tokens.json")
    decoder = tokenizer.get("added_tokens_decoder", {})
    if not isinstance(decoder, dict):
        raise EvaluationError("tokenizer_config.json added_tokens_decoder must be an object")
    for index, value in decoder.items():
        source_field = "tokenizer_config.json added_tokens_decoder"
        mapping.add(_content(value, source_field), _token_id(index, source_field, string_key=True), source_field)
    eos_ids, eos_token, required_eos = _effective_eos(model, generation, tokenizer, special, mapping, bool(hashes))
    return Evidence(hashes, mapping, eos_ids, eos_token, required_eos, unavailable)


def _score_width(source: ModelSource, role: str) -> int:
    try:
        return source.model_config().score_vocab_size
    except ValueError as error:
        raise EvaluationError(f"speculative {role} model configuration: {error}") from error


def verify_tokenizers(draft: ModelSource, target: ModelSource, *, draft_file: str | Path | None = None,
                      target_file: str | Path | None = None, assume_compatible: bool = False) -> dict:
    """Require equal effective token IDs and EOS; allow an explicit assertion for missing evidence."""
    if type(assume_compatible) is not bool:
        raise EvaluationError("workload.draft.assume_compatible_tokenizers must be true or false")
    draft_width, target_width = _score_width(draft, "draft"), _score_width(target, "target")
    if draft_width != target_width:
        raise EvaluationError("speculative draft and target must produce scores for the same valid vocabulary; "
                              f"their output widths are {draft_width} and {target_width}")
    left, right = _assets(draft, draft_file), _assets(target, target_file)
    for token in left.mapping.by_token.keys() & right.mapping.by_token.keys():
        if left.mapping.by_token[token] != right.mapping.by_token[token]:
            raise EvaluationError(f"speculative tokenizer mismatch: token {token!r} maps to different IDs")
    for index in left.mapping.by_id.keys() & right.mapping.by_id.keys():
        if left.mapping.by_id[index] != right.mapping.by_id[index]:
            raise EvaluationError(f"speculative tokenizer mismatch: ID {index} maps to different tokens")
    if (left.assets and right.assets and not (left.unavailable or right.unavailable)
            and left.mapping.by_id != right.mapping.by_id):
        raise EvaluationError("speculative tokenizer mismatch: effective vocabulary entries differ")
    declared_eos = (left.eos_ids, right.eos_ids)
    if None not in declared_eos and left.eos_ids != right.eos_ids:
        raise EvaluationError("speculative tokenizer mismatch: draft and target EOS IDs differ")
    for name, known, other in (("draft", left, right), ("target", right, left)):
        eos_ids = known.required_eos.union(known.eos_ids or ())
        for kind, ids in (("EOS", eos_ids), ("mapped token", known.mapping.by_id)):
            invalid = next((index for index in ids if index >= draft_width), None)
            if invalid is not None:
                raise EvaluationError(f"speculative tokenizer mismatch: {name} {kind} ID {invalid} is outside "
                                      f"the valid score range [0, {draft_width})")
        if known.eos_ids is not None and not other.required_eos <= set(known.eos_ids):
            raise EvaluationError(f"speculative tokenizer mismatch: {name} EOS IDs exclude EOS IDs "
                                  "declared by the other tokenizer")
    if left.eos_token is not None and right.eos_token is not None and left.eos_token != right.eos_token:
        raise EvaluationError("speculative tokenizer mismatch: draft and target EOS token content differs")
    matches = {kind: digest for kind, digest in sorted(left.assets.items()) if right.assets.get(kind) == digest}
    evidence = {
        "input_protocol": "Both models receive the same target-encoded token IDs. The round uses no draft-side "
                          "BOS insertion or per-model padding.",
        "eos_token_ids": declared_eos,
        "matched_tokenizer_sha256": matches,
    }
    reasons = [reason for reason in (left.unavailable, right.unavailable) if reason]
    for name, data in (("draft", left), ("target", right)):
        if not data.assets:
            reasons.append(f"{name} base vocabulary unavailable")
        if data.eos_ids is None:
            reasons.append(f"{name} generation EOS IDs unavailable")
    if not reasons:
        token_map = json.dumps(left.mapping.by_id, sort_keys=True, separators=(",", ":")).encode()
        return {**evidence, "status": "verified", "effective_token_map_sha256": hashlib.sha256(token_map).hexdigest()}
    if not assume_compatible:
        raise EvaluationError("speculative tokenizer identity unavailable: "
                              + ", ".join(reasons)
                              + ". Provide tokenizer assets and EOS metadata, "
                                "or set assume_compatible_tokenizers: true for a conditional estimate.")
    return {**evidence, "status": "asserted", "unavailable": reasons}

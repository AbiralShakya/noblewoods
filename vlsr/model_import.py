"""Hugging Face models brought into the workbench by name or link.

The server process does the lookup and keeps the configuration in the local Hub cache; evaluation workers stay offline
and read it from there. An imported model is named by ``org/repo@commit``, so a design that uses it gives the same
answer after the repository changes, and the command line reads the same name.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from workloads.hub import (HubError, HubNotFoundError, HubReference, HubReferenceError, HubUnavailableError,
                           looks_like_url, parse_hub_reference)

MAX_IMPORTED = 64
_lock = threading.Lock()
_fetches: Dict[HubReference, threading.Lock] = {}        # one download per reference, however often it is asked for
_commits: Dict[HubReference, str] = {}                   # what a branch meant when this process first read it
_imported: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


class ModelImportError(Exception):
    """Why a model was not imported: one sentence, a stable code, the HTTP status, and whether trying again can help."""

    def __init__(self, message: str, *, code: str, status: int, retryable: bool = False):
        super().__init__(message)
        self.code, self.status, self.retryable = code, status, retryable


def _refusal(error: BaseException) -> ModelImportError:
    text = re.sub(r"\s+", " ", str(error)).strip().removeprefix("workload.model: ")
    if isinstance(error, HubError):
        return ModelImportError(text, code=error.code, status=error.status, retryable=error.retryable)
    if isinstance(error, FileNotFoundError):        # HubCacheMiss: the Hub is switched off
        return ModelImportError("Hugging Face access is off (HF_HUB_OFFLINE is set) and this model is not in the local "
                                "cache", code="unavailable", status=503)
    if isinstance(error, NotImplementedError):
        said = re.search(r"not (?:supported|modell?ed)", text) is not None
        return ModelImportError(text if said else f"This model is not supported yet: {text}", code="unsupported_model",
                                status=422)
    return ModelImportError(text[:600], code="invalid_config", status=400)


def bundled_model(ref: HubReference, models) -> Optional[Mapping[str, Any]]:
    """The bundled model a reference names, unless it asks for another revision than the bundled one."""
    return next((m for m in models if m["hf_repo"].lower() == ref.repo_id.lower()
                 and ref.revision in (None, "main", m["revision"])), None)


def _write_source(folder: Path, repo_id: str, revision: str) -> None:
    """Record where the cached files came from, as the bundled configurations do."""
    from workloads.hf import _SOURCE_SIDECAR, _write_atomic

    files = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
             for name in ("config.json", "hf_quant_config.json") if (folder / name).is_file()}
    source = {"repo_id": repo_id, "revision": revision, "files_sha256": files}
    _write_atomic(folder / _SOURCE_SIDECAR, (json.dumps(source, indent=1) + "\n").encode())


def cached_directory(ref: HubReference) -> Optional[Path]:
    """The directory of an earlier import, found without the network."""
    from workloads.hf import _SOURCE_SIDECAR, _own_cache

    commit = ref.revision if re.fullmatch(r"[0-9a-f]{40}", ref.revision or "") else _commits.get(ref)
    folder = _own_cache(ref.repo_id) / commit if commit else None
    return folder if folder is not None and (folder / _SOURCE_SIDECAR).is_file() else None


def model_directory(ref: HubReference) -> Path:
    """A directory with the model's configuration at one commit, downloaded when it is not cached. Raises HubError."""
    from workloads.hf import _own_cache, _write_atomic, fetch_hub_config

    with _lock:
        fetch = _fetches.setdefault(ref, threading.Lock())
    try:
        with fetch:
            folder = cached_directory(ref)
            if folder is not None:
                return folder
            found = fetch_hub_config(ref)
            if found.unresolved:
                raise HubUnavailableError("Hugging Face can't be reached; check the network connection and try again")
            folder = _own_cache(found.repo_id) / found.revision
            for path in (found.config, found.quant_config):
                if path is not None and path.parent != folder:      # from the standard Hugging Face cache
                    _write_atomic(folder / path.name, path.read_bytes())
            _write_source(folder, found.repo_id, found.revision)
            _commits[ref] = found.revision
            return folder
    finally:
        with _lock:
            _fetches.pop(ref, None)


def _entry(model_id: str, name: str, cfg) -> Dict[str, Any]:
    from workloads.describe import architecture_kind, is_moe

    tables = sum(layer.ngram.n_rows * layer.ngram.row_dim for layer in cfg.layers if layer.ngram is not None)
    digits = lambda n: round(n / 1e9, 2) if n >= 1e8 else round(n / 1e9, 4)  # noqa: E731
    return {"id": model_id, "path": model_id, "name": name, "params_b": digits(cfg.text_params() - tables),
            "active_params_b": digits(cfg.active_params()), "is_moe": is_moe(cfg), "kind": architecture_kind(cfg),
            "featured": False, "imported": True, "aliases": [re.sub(r"[\s_-]+", " ", name).strip().lower()],
            "unmodeled_fields": list(cfg.provenance.get("unrecognized_fields") or [])[:20]}


def _read(path: Path):
    from workloads.hf import load_config

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # unknown fields are returned in the entry
        return load_config(str(path))


def _local(text: str) -> Optional[Path]:
    """A config.json on this machine, for a reference that looks like a path and is not a Hub name."""
    path = Path(text).expanduser()
    if looks_like_url(text) or not (path.is_absolute() or text.startswith(".") or text.endswith(".json")):
        return None
    if ".." in path.parts:
        raise HubReferenceError("The path contains '..'; give the full path of the config.json")
    if path.is_dir():
        path = path / "config.json"
    if path.suffix != ".json" or not path.is_file():
        raise HubNotFoundError("No config.json was found at that path")
    return path.resolve()


def import_model(source: str, bundled) -> Dict[str, Any]:
    """The catalog entry of the model ``source`` names; raises :class:`ModelImportError`."""
    try:
        text = source.strip() if isinstance(source, str) else source
        path = _local(text) if isinstance(text, str) and text else None
        if path is not None:
            cfg = _read(path)
            declared = json.loads(path.read_text(encoding="utf-8")).get("_name_or_path")
            name = path.parent.name if path.name == "config.json" else path.name.removesuffix(".json").removesuffix(".config")
            entry = _entry(str(path), declared.rsplit("/", 1)[-1] if isinstance(declared, str) and declared else name, cfg)
        else:
            ref = parse_hub_reference(text)
            known = bundled_model(ref, bundled)
            if known is not None:
                return dict(known)
            folder = model_directory(ref)
            origin = json.loads((folder / "_source.json").read_text(encoding="utf-8"))
            repo, commit = origin["repo_id"], origin["revision"]
            organization, _, name = repo.partition("/")
            entry = {**_entry(f"{repo}@{commit}", name, _read(folder)), "lab": organization, "hf_repo": repo,
                     "revision": commit}
            entry["aliases"].append(repo.lower())
    except (HubError, NotImplementedError, ValueError, OSError) as error:
        raise _refusal(error) from None
    with _lock:
        _imported[entry["id"]] = entry
        _imported.move_to_end(entry["id"])
        while len(_imported) > MAX_IMPORTED:
            _imported.popitem(last=False)
    return dict(entry)


def imported_models() -> List[Dict[str, Any]]:
    with _lock:
        return [dict(entry) for entry in _imported.values()]


def hub_reference(model: Any, revision: Any = None) -> Optional[HubReference]:
    """``workload.model`` as a Hub reference, or None when it is a file, a bundled id or a ``local:`` name."""
    if not isinstance(model, str) or ("/" not in model):
        return None
    try:
        ref = parse_hub_reference(model)
    except HubReferenceError:
        if looks_like_url(model):
            raise
        return None
    if isinstance(revision, str) and revision:
        if ref.revision not in (None, revision):
            raise HubReferenceError("workload.model and workload.revision name two different revisions")
        ref = HubReference(ref.repo_id, revision)
    return ref


_REFERENCE = re.compile(r"(?<!\S)[\"'(<]*((?:https?://|huggingface\.co/)[^\s\"'<>)]+"
                        r"|[A-Za-z0-9][\w.-]*/[\w.-]+(?:@[\w./-]+)?)", re.ASCII | re.I)


def find_reference(text: str) -> Optional[Tuple[str, Tuple[int, int]]]:
    """The first Hub link or ``org/repo`` name in a question, with its span. ``ui/src/hub.ts`` reads the same way."""
    for match in _REFERENCE.finditer(text):
        found = match.group(1).rstrip(".,;:?!")
        if looks_like_url(found) or _named_like_a_model(found):
            return found, (match.start(1), match.start(1) + len(found))
    return None


_NOT_A_MODEL = re.compile(r"(?:batch|context|ctx|tp|pp|prefill|decode|int|bf|fp|nvfp|mxfp|hbm|ddr|lpddr|gddr|tok|tokens?"
                          r"|[abh]\d|mi\d|tpu|nw\d)[\w.]*(?:-\w+)?", re.I)


def _named_like_a_model(text: str) -> bool:
    """Tell ``org/repo`` from ``prefill/decode``, ``int8/bf16`` and ``A100/H100``."""
    owner, _, name = text.partition("@")[0].partition("/")
    return (re.search(r"[A-Za-z]{2}", owner) is not None and re.search(r"[-_.\d]", name) is not None and len(name) >= 3
            and not _NOT_A_MODEL.fullmatch(owner) and not _NOT_A_MODEL.fullmatch(name))

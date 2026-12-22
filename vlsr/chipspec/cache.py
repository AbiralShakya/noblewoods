"""Anchor cache: full simulator runs on disk, keyed by the chip spec's hash and the model file's hash.

Layout: <root>/<spec hash>/<model hash>/<phase>_b<batch>_n<context>.json (+ .ops.json.gz with the per-op ledger).
Root: $VLSR_CACHE, else ~/.cache/vlsr/anchors."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Optional


def root() -> Path:
    return Path(os.environ.get("VLSR_CACHE", Path.home() / ".cache/vlsr/anchors")).expanduser()


def model_hash(model) -> str:
    p = Path(model).expanduser()
    if p.is_dir():
        p = p / "config.json"
    return hashlib.sha256(json.dumps(json.loads(p.read_text()), sort_keys=True).encode()).hexdigest()[:16]


def path(spec_hash: str, model, phase: str, batch: int, context: int, base: Optional[Path] = None) -> Path:
    return (base or root()) / spec_hash / model_hash(model) / f"{phase}_b{int(batch)}_n{int(context)}.json"


def load(p: Path, with_ops: bool = False):
    if not p.exists():
        return None
    row = json.loads(p.read_text())
    if with_ops:
        q = p.with_suffix(".ops.json.gz")
        row["ops"] = json.loads(gzip.decompress(q.read_bytes())) if q.exists() else None
    return row


def write_atomic(p: Path, data: bytes) -> None:
    """Replace ``p`` with ``data`` in one step, as ``vlsr.rack.write_atomic`` does for text: a run reading the cache
    while another fills it sees the old file or the new one, never a part of either."""
    p = Path(os.path.realpath(p))
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        part.write_bytes(data)
        os.replace(part, p)
    finally:
        part.unlink(missing_ok=True)


def save(p: Path, row: dict) -> None:
    ops = row.get("ops")
    # The ledger goes first: a reader that finds the row finds its ledger too.
    if ops is not None:
        write_atomic(p.with_suffix(".ops.json.gz"), gzip.compress(json.dumps(ops, default=str).encode()))
    write_atomic(p, json.dumps({k: v for k, v in row.items() if k != "ops"}, default=str).encode())

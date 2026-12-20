"""Anchor cache: full simulator runs on disk, keyed by the chip spec's hash and the model file's hash.

Layout: <root>/<spec hash>/<model hash>/<phase>_b<batch>_n<context>.json (+ .ops.json.gz with the per-op ledger).
Root: $NOBLEWOODS_CACHE, else ~/.cache/noblewoods/anchors."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Optional


def root() -> Path:
    return Path(os.environ.get("NOBLEWOODS_CACHE", Path.home() / ".cache/noblewoods/anchors")).expanduser()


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


def save(p: Path, row: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ops = row.pop("ops", None)
    p.write_text(json.dumps(row, default=str))
    if ops is not None:
        p.with_suffix(".ops.json.gz").write_bytes(gzip.compress(json.dumps(ops, default=str).encode()))
        row["ops"] = ops

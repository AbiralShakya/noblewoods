"""Capture step for the link-coupling statistics.

The capture runs a pinned language model forward pass and needs the private validation
environment (PyTorch and Hugging Face Transformers), so it is not part of this distribution.
Its output, the measured statistics, is committed in data/derivations/link_coupling*.json and is
what the evaluator reads.
"""
from __future__ import annotations

from typing import Any

_MESSAGE = ("the link-coupling capture step needs the private validation environment; "
            "the committed statistics in data/derivations/link_coupling*.json are its output")


def capture_forward(model_dir: str, text: str, n_tokens: int, log: Any = print):
    raise RuntimeError(_MESSAGE)


def capture_texts(model_dir: str, out_dir: str, n_tokens: int = 512, log: Any = print) -> None:
    raise RuntimeError(_MESSAGE)

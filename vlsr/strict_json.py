"""RFC 8259 JSON text: NaN and the infinities, which JSON cannot hold and strict parsers refuse, are written as null."""

from __future__ import annotations

import json
import math
from typing import Any, Optional


def finite(value: Any) -> Any:
    """``value`` with every NaN and infinity as None, and NumPy scalars as Python numbers."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if getattr(value, "shape", None) == () and hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def dumps(value: Any, indent: Optional[int] = None) -> str:
    return json.dumps(finite(value), indent=indent, default=str, allow_nan=False)

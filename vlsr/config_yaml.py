"""Parse a YAML text once per process: sweeps and evaluations read the same few configuration files again and again."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import Any

import yaml

PARSED_TEXTS = 64


@lru_cache(maxsize=PARSED_TEXTS)
def _parsed(text: str, loader: type) -> Any:
    from vlsr.safe_yaml import load

    return load(text, loader)


def parse_yaml(text: str, loader: type = yaml.SafeLoader) -> Any:
    """What ``yaml.load(text, Loader=loader)`` returns, as the caller's own copy. The key is the text, not the file, so
    an edited file is parsed afresh. A refused text is not remembered: its error is raised anew, with its position."""
    return deepcopy(_parsed(text, loader))

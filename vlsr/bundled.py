"""Names for the inputs that ship with VLSR, so a command finds them from any directory.

A wheel keeps the examples, chip specs and model configs inside the package, where nobody would type their paths. The
command line therefore also accepts

  a chip spec      nw45_final_fast                     (examples/chips)
  a design         hbm_decode, fabric_hbm              (examples/design, and the presets of vlsr design --list)
  a model          qwen3_8b                            (data/models, the ids the workbench and the MCP server use)
  any of them      examples/design/hbm_decode.yaml     (the path a source checkout has)

What exists under the working directory always wins, and a name that matches nothing is returned as it was given, for
the command to refuse in its own words.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path, PurePath
from typing import Any, Dict, Optional

from vlsr._resources import resource_path

_SHIPPED = ("examples", "data")


@lru_cache(maxsize=None)
def models() -> Dict[str, Dict[str, Any]]:
    """The bundled models by id (data/models/catalog.json)."""
    catalog = json.loads(resource_path("data", "models", "catalog.json").read_text(encoding="utf-8"))
    return {row["id"]: row for row in catalog["models"]}


def model_for_repo(repo_id: str) -> Optional[Dict[str, Any]]:
    """The bundled model of a Hub repository. The Hub ignores case in a repository id, and so does this."""
    return next((row for row in models().values() if row["hf_repo"].lower() == repo_id.lower()), None)


def _shipped_path(ref: str) -> Optional[Path]:
    parts = PurePath(ref).parts
    if parts and parts[0] in _SHIPPED and ".." not in parts:
        path = resource_path(*parts)
        return path if path.is_file() else None
    return None


def _named(ref: str, *folder: str) -> Optional[Path]:
    if not ref or PurePath(ref).name != ref:
        return None
    path = resource_path(*folder, f"{ref}.yaml")
    return path if path.is_file() else None


def _locate(ref: Any, find) -> Any:
    if not isinstance(ref, str) or not ref or Path(ref).expanduser().exists():
        return ref
    path = _shipped_path(ref) or find(ref)
    return ref if path is None else str(path)


def chip(ref: Any) -> Any:
    """A chip spec's path for its name. Hardware presets keep theirs: the commands look those up themselves."""
    from vlsr.api import preset_names

    return _locate(ref, lambda name: None if name in preset_names() else _named(name, "examples", "chips"))


def model(ref: Any) -> Any:
    """A bundled model's config.json for its id. A Hub id is left alone: it means the revision on the Hub."""
    return _locate(ref, lambda name: resource_path(models()[name]["path"]) if name in models() else None)


def design(ref: Any) -> Any:
    from vlsr.design import _rate_paths, system_paths

    return _locate(ref, lambda name: _named(name, "examples", "design") or system_paths().get(name)
                   or _rate_paths().get(name))

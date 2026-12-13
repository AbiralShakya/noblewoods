"""Hardware presets shipped with Noble Woods (``noblewoods/presets/hw/*.yaml``).

Every literature constant used by the evaluator lives in one of these files with a
``source:`` string; reports carry those strings forward.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

HW_DIR = Path(__file__).resolve().parent / "hw"


def list_presets() -> List[str]:
    return sorted(p.stem for p in HW_DIR.glob("*.yaml"))


def preset_path(name: str) -> Path:
    p = HW_DIR / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"no hardware preset {name!r}; available: {list_presets()}")
    return p


def resolve_hardware_path(ref: Union[str, Path]) -> Path:
    """A file path if it exists, else a preset name (with or without .yaml)."""
    p = Path(ref)
    if p.exists():
        return p
    name = p.stem if p.suffix in (".yaml", ".yml") else str(ref)
    real = HW_DIR / "real" / f"{name}.yaml"
    return real if real.is_file() else preset_path(name)


def load_preset(name: str):
    from noblewoods.spec import load_hardware

    return load_hardware(preset_path(name))

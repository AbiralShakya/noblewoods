"""Hardware presets shipped with VLSR (``vlsr/presets/hw/*.yaml``).

Every literature constant used by the evaluator lives in one of these files with a
``source:`` string; reports carry those strings forward.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

HW_DIR = Path(__file__).resolve().parent / "hw"


def list_presets() -> List[str]:
    """The designs and reference chips in ``presets/hw``; ``vlsr.list_presets()`` adds the real chips of ``hw/real``."""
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
    """The compiled :class:`vlsr.HardwareSpec` of a preset (``vlsr.list_presets()``)."""
    from vlsr.spec import load_hardware

    real = HW_DIR / "real" / f"{name}.yaml"
    if real.is_file():
        return load_hardware(real)
    try:
        return load_hardware(preset_path(name))
    except FileNotFoundError:
        if (HW_DIR / f"{name}.yaml").is_file():     # a file the preset itself names
            raise
        from vlsr.api import preset_names

        raise FileNotFoundError(f"no hardware preset {name!r}; available: {', '.join(preset_names())}") from None

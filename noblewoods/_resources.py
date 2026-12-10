"""Locate characterization assets in a source checkout or installed distribution."""

from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent
_PACKAGED_DATA = _PACKAGE_ROOT / "_data"
RESOURCE_ROOT = _PACKAGED_DATA if _PACKAGED_DATA.is_dir() else _PACKAGE_ROOT.parent


def resource_path(*parts: str) -> Path:
    return RESOURCE_ROOT.joinpath(*parts)

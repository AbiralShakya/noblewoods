"""Locate characterization assets in a source checkout or installed distribution."""

from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent
_PACKAGED_DATA = _PACKAGE_ROOT / "_data"
RESOURCE_ROOT = _PACKAGED_DATA if _PACKAGED_DATA.is_dir() else _PACKAGE_ROOT.parent


def resource_path(*parts: str) -> Path:
    return RESOURCE_ROOT.joinpath(*parts)


def distribution_version() -> str:
    """The installed version, or a source checkout's from its pyproject.toml."""
    import re
    from importlib import metadata

    try:
        return metadata.version("vlsr")
    except metadata.PackageNotFoundError:
        pyproject = _PACKAGE_ROOT.parent / "pyproject.toml"
        match = re.search(r'^version = "([^"]+)"', pyproject.read_text(), re.M) if pyproject.is_file() else None
        return match.group(1) if match else "unknown"

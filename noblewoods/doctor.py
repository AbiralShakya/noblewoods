"""Installation check (``vlsr doctor``): what this installation can run, and how to add what is missing.

Each check reports ``ok`` (works), ``optional`` (an optional tool or extra is absent; the evaluator uses its
fallback), ``warn`` (a declared dependency is missing, so one feature is unavailable) or ``fail`` (the core
evaluator cannot run). The exit status is 1 only when a check fails.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional, Sequence

OK, OPTIONAL, WARN, FAIL = "ok", "optional", "warn", "fail"

# Inputs the evaluator reads at run time, relative to the resource root (source checkout or installed _data).
_PACKAGED_DATA = (
    "data/process_nodes/*.json",
    "data/techpacks/*.yaml",
    "data/openroad/*_characterization.json",
    "data/openram/freepdk45.json",
    "data/derivations/*.json",
    "examples/design/*.yaml",
)
_PACKAGE_DATA = (
    "presets/hw/*.yaml",
    "presets/memory/*.yaml",
    "circuit_library.json",
    "constants_registry.json",
    "backends/ramulator_data/*.json",
)


@dataclass
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""


def _version(distribution: str) -> Optional[str]:
    from importlib import metadata

    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def check_python() -> Check:
    version = platform.python_version()
    if sys.version_info < (3, 10):
        return Check("Python", FAIL, version, "Noble Woods needs Python 3.10 or newer")
    note = "" if sys.version_info >= (3, 12) else " (AccelForge needs 3.12+)"
    return Check("Python", OK, f"{version} ({platform.python_implementation()}){note}")


# Declared dependencies the evaluator imports only for one feature, and that feature.
_FEATURE_DEPENDENCIES = {
    "numba": "on-die tagged cache replay",
    "joblib": "parallel design workers and AccelForge projection caching",
    "matplotlib": "plots",
}


def check_core() -> Check:
    missing = [name for name in ("numpy", "yaml") if importlib.util.find_spec(name) is None]
    if missing:
        return Check("Core evaluator", FAIL, "missing " + ", ".join(missing),
                     "reinstall the package: pip install noblewoods")
    try:
        importlib.import_module("noblewoods.design")
        importlib.import_module("noblewoods.evaluate")
    except Exception as error:     # noqa: BLE001 (any import failure is the finding)
        return Check("Core evaluator", FAIL, f"import failed: {type(error).__name__}: {error}",
                     "reinstall the package: pip install noblewoods")
    version = _version("noblewoods") or "source checkout"
    detail = f"noblewoods {version}, numpy {_version('numpy')}"
    absent = [name for name in _FEATURE_DEPENDENCIES if importlib.util.find_spec(name) is None]
    if absent:
        lost = "; ".join(f"{name} ({_FEATURE_DEPENDENCIES[name]})" for name in absent)
        return Check("Core evaluator", WARN, f"{detail}; missing {lost}",
                     "reinstall the package's dependencies: pip install noblewoods")
    return Check("Core evaluator", OK, detail)


def check_packaged_data() -> Check:
    from noblewoods._resources import RESOURCE_ROOT, _PACKAGE_ROOT

    missing = [pattern for pattern in _PACKAGED_DATA if not any(RESOURCE_ROOT.glob(pattern))]
    missing += [f"noblewoods/{pattern}" for pattern in _PACKAGE_DATA if not any(_PACKAGE_ROOT.glob(pattern))]
    origin = "installed package" if RESOURCE_ROOT.name == "_data" else "source checkout"
    if missing:
        return Check("Packaged data", FAIL, f"{origin}; missing " + ", ".join(missing),
                     "reinstall the package; a wheel carries these inputs under noblewoods/_data")
    presets = len(list((_PACKAGE_ROOT / "presets" / "hw").glob("*.yaml")))
    return Check("Packaged data", OK, f"{origin}; {presets} hardware presets, characterization tables present")


def check_hotspot() -> Check:
    from noblewoods.backends import hotspot_installed

    if hotspot_installed():
        try:
            from noblewoods.backends.hotspot import find_binary

            exe, manifest = find_binary()
            return Check("HotSpot", OK, f"{exe.name} {manifest.get('version', '')}".strip())
        except Exception:      # noqa: BLE001
            return Check("HotSpot", OK, "installed")
    return Check("HotSpot", OPTIONAL, "not installed; designs without a thermal model use the power-density screen",
                 "third_party/hotspot/install.sh, then set NOBLEWOODS_HOTSPOT to the binary")


def check_accelforge() -> Check:
    from noblewoods.mappers.accelforge import ACCELFORGE_COMMIT, accelforge_available

    if accelforge_available():
        return Check("AccelForge", OK, f"{_version('accelforge')} at {ACCELFORGE_COMMIT[:10]}")
    installed = _version("accelforge")
    if installed:
        return Check("AccelForge", OPTIONAL, f"{installed} installed, but not the pinned commit; analytic mapper used",
                     'pip install "noblewoods[mapping]" (Python 3.12+)')
    return Check("AccelForge", OPTIONAL, "not installed; analytic mapper used",
                 'pip install "noblewoods[mapping]" (Python 3.12+)')


def check_ramulator() -> Check:
    from importlib import resources

    tables = sorted(path.name for path in resources.files("noblewoods.backends").joinpath("ramulator_data").iterdir()
                    if path.name.endswith(".json"))
    if not tables:
        return Check("Ramulator tables", FAIL, "no DRAM timing tables packaged", "reinstall the package")
    binary = shutil.which("ramulator2")
    detail = f"{len(tables)} DRAM timing tables packaged"
    detail += f"; ramulator2 on PATH" if binary else "; ramulator2 not on PATH (needed only to regenerate tables)"
    return Check("Ramulator tables", OK, detail)


def check_ngspice() -> Check:
    exe = shutil.which("ngspice")
    if exe is None:
        return Check("ngspice", OPTIONAL, "not on PATH; needed only to re-derive circuit characterizations",
                     "install ngspice from your package manager")
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    version = next((word for word in out.split() if word.startswith("ngspice-")), "found")
    return Check("ngspice", OK, version)


def _extra(name: str, modules: Sequence[str], extra: str, purpose: str) -> Callable[[], Check]:
    def check() -> Check:
        missing = [module for module in modules if importlib.util.find_spec(module) is None]
        if missing:
            return Check(name, OPTIONAL, f"{purpose} unavailable (missing {', '.join(missing)})",
                         f'pip install "noblewoods[{extra}]"')
        return Check(name, OK, f"{purpose} available")
    return check


CHECKS: List[Callable[[], Check]] = [
    check_python, check_core, check_packaged_data, check_hotspot, check_accelforge, check_ramulator, check_ngspice,
    _extra("Web interface", ("fastapi", "uvicorn"), "ui", "vlsr ui"),
    _extra("MCP server", ("mcp",), "mcp", "vlsr mcp"),
]


def run_checks() -> List[Check]:
    results = []
    for check in CHECKS:
        try:
            results.append(check())
        except Exception as error:     # noqa: BLE001 (a broken probe is itself a finding)
            name = check.__name__.removeprefix("check_").replace("_", " ")
            results.append(Check(name, FAIL, f"check failed: {type(error).__name__}: {error}"))
    return results


def format_table(results: Sequence[Check]) -> str:
    width = max(len(result.name) for result in results)
    lines = []
    for result in results:
        lines.append(f"  {result.name:<{width}}  {result.status:<8}  {result.detail}")
        if result.hint and result.status != OK:
            lines.append(f"  {'':<{width}}  {'':<8}  to add: {result.hint}")
    failed = sum(result.status == FAIL for result in results)
    lines.append("")
    lines.append("Core evaluator ready." if not failed else f"{failed} check(s) failed: the core evaluator cannot run.")
    return "\n".join(lines)


def main(as_json: bool = False) -> int:
    results = run_checks()
    failed = any(result.status == FAIL for result in results)
    if as_json:
        print(json.dumps({"ok": not failed, "checks": [asdict(result) for result in results]}, indent=1))
    else:
        print(format_table(results))
    return 1 if failed else 0

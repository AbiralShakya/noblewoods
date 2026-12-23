"""Installation check (``vlsr doctor``): what this installation can run, and how to add what is missing.

Each check reports ``ok`` (works), ``optional`` (an optional tool or extra is absent; the evaluator uses its
fallback), ``warn`` (a declared dependency is missing, so one feature is unavailable) or ``fail`` (the core
evaluator cannot run). The exit status is 1 only when a check fails.

``preflight`` is the same knowledge applied to one chip before a command runs it.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Sequence, Union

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
        return Check("Python", FAIL, version, "VLSR needs Python 3.10 or newer")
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
                     "reinstall the package: pip install vlsr")
    try:
        importlib.import_module("vlsr.design")
        importlib.import_module("vlsr.evaluate")
    except Exception as error:     # noqa: BLE001 (any import failure is the finding)
        return Check("Core evaluator", FAIL, f"import failed: {type(error).__name__}: {error}",
                     "reinstall the package: pip install vlsr")
    version = _version("vlsr") or "source checkout"
    detail = f"vlsr {version}, numpy {_version('numpy')}"
    absent = [name for name in _FEATURE_DEPENDENCIES if importlib.util.find_spec(name) is None]
    if absent:
        lost = "; ".join(f"{name} ({_FEATURE_DEPENDENCIES[name]})" for name in absent)
        return Check("Core evaluator", WARN, f"{detail}; missing {lost}",
                     "reinstall the package's dependencies: pip install vlsr")
    return Check("Core evaluator", OK, detail)


def check_packaged_data() -> Check:
    from vlsr._resources import RESOURCE_ROOT, _PACKAGE_ROOT

    missing = [pattern for pattern in _PACKAGED_DATA if not any(RESOURCE_ROOT.glob(pattern))]
    missing += [f"vlsr/{pattern}" for pattern in _PACKAGE_DATA if not any(_PACKAGE_ROOT.glob(pattern))]
    origin = "installed package" if RESOURCE_ROOT.name == "_data" else "source checkout"
    if missing:
        return Check("Packaged data", FAIL, f"{origin}; missing " + ", ".join(missing),
                     "reinstall the package; a wheel carries these inputs under vlsr/_data")
    presets = len(list((_PACKAGE_ROOT / "presets" / "hw").glob("*.yaml")))
    detail = f"{origin}; {presets} hardware presets, characterization tables present"
    specs, broken = _chip_specs(RESOURCE_ROOT / "examples" / "chips")
    if specs:
        detail += f", {specs - len(broken)} of {specs} chip specs compile"
    if broken:
        return Check("Packaged data", WARN, f"{detail}; " + "; ".join(broken),
                     "fix the listed spec in examples/chips; the message names the field and what is supported")
    return Check("Packaged data", OK, detail)


def _chip_specs(root: Path) -> tuple[int, List[str]]:
    """How many chip specs the catalog holds, and what stops each one that does not compile."""
    from vlsr.chipspec import compile_chip

    paths, broken = sorted(root.glob("*.yaml")), []
    for path in paths:
        try:
            compile_chip(str(path))
        except Exception as error:     # noqa: BLE001 (any compile failure is the finding)
            broken.append(f"{path.name}: {str(error)[:120]}")
    return len(paths), broken


def check_hotspot() -> Check:
    from vlsr.backends import hotspot_installed

    if hotspot_installed():
        try:
            from vlsr.backends.hotspot import find_binary

            exe, manifest = find_binary()
            name = f"{exe.name} {manifest.get('version', '')}".strip()
            return Check("HotSpot", OK, f"{name} (manifest ok, {len(manifest.get('patches', []))} patches)")
        except Exception:      # noqa: BLE001
            return Check("HotSpot", OK, "installed")
    fallback = "designs without a thermal model use the power-density screen"
    if stated := os.environ.get("VLSR_HOTSPOT"):
        return Check("HotSpot", OPTIONAL, f"VLSR_HOTSPOT={stated} is not usable ({_hotspot_problem()}); {fallback}",
                     "point VLSR_HOTSPOT at PREFIX/bin/hotspot of a third_party/hotspot/install.sh build, or unset it")
    return Check("HotSpot", OPTIONAL, f"not installed; {fallback}",
                 "in a source checkout on Ubuntu 24.04, run third_party/hotspot/install.sh, then set VLSR_HOTSPOT to "
                 "the binary; or use the full Docker image")


def _hotspot_problem() -> Optional[str]:
    """Why the pinned HotSpot cannot run here, or None when it can."""
    from vlsr.backends.hotspot import find_binary

    try:
        find_binary()
    except Exception as error:     # noqa: BLE001 (absent, stale or unreadable: the message is the finding)
        return str(error).split(". ")[0]
    return None


def check_accelforge() -> Check:
    from vlsr.mappers.accelforge import ACCELFORGE_COMMIT, accelforge_available

    if accelforge_available():
        return Check("AccelForge", OK, f"{_version('accelforge')} at {ACCELFORGE_COMMIT[:10]}")
    installed = _version("accelforge")
    if installed:
        return Check("AccelForge", OPTIONAL, f"{installed} installed, but not the pinned commit; analytic mapper used",
                     'pip install "vlsr[mapping]" (Python 3.12+)')
    return Check("AccelForge", OPTIONAL, "not installed; analytic mapper used",
                 'pip install "vlsr[mapping]" (Python 3.12+)')


def check_ramulator() -> Check:
    from importlib import resources

    tables = sorted(path.name for path in resources.files("vlsr.backends").joinpath("ramulator_data").iterdir()
                    if path.name.endswith(".json"))
    if not tables:
        return Check("Ramulator tables", FAIL, "no DRAM timing tables packaged", "reinstall the package")
    from vlsr import hbm4_live
    detail = f"{len(tables)} DRAM timing tables packaged; Ramulator itself "
    detail += "installed for other HBM4 settings" if hbm4_live.installed() else f"not installed (only for HBM4 settings outside the tables: {hbm4_live.INSTALL})"
    return Check("Ramulator tables", OK, detail)


def check_ngspice() -> Check:
    exe = shutil.which("ngspice")
    openroad = ("openroad on PATH" if shutil.which("openroad") else
                "openroad not on PATH (needed only to re-characterize routed blocks)")
    if exe is None:
        return Check("ngspice", OPTIONAL,
                     f"not on PATH; needed only to re-derive circuit characterizations; {openroad}",
                     "install ngspice from your package manager")
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    version = next((word for word in out.split() if word.startswith("ngspice-")), "found")
    return Check("ngspice", OK, f"{version}; {openroad}")


# What ``vlsr ui`` cannot start without: each distribution and the modules that provide it (python-multipart, which the
# upload routes need, renamed its module in 0.0.13).
UI_MODULES = {"fastapi": ("fastapi",), "uvicorn": ("uvicorn",), "python-multipart": ("python_multipart", "multipart")}


def missing_ui_modules() -> List[str]:
    return [name for name, modules in UI_MODULES.items()
            if all(importlib.util.find_spec(module) is None for module in modules)]


def check_web_interface() -> Check:
    if missing := missing_ui_modules():
        return Check("Web interface", OPTIONAL, f"vlsr ui unavailable (missing {', '.join(missing)})",
                     'pip install "vlsr[ui]"')
    return Check("Web interface", OK, "vlsr ui available")


def _extra(name: str, modules: Sequence[str], extra: str, purpose: str) -> Callable[[], Check]:
    def check() -> Check:
        missing = [module for module in modules if importlib.util.find_spec(module) is None]
        if missing:
            return Check(name, OPTIONAL, f"{purpose} unavailable (missing {', '.join(missing)})",
                         f'pip install "vlsr[{extra}]"')
        return Check(name, OK, f"{purpose} available")
    return check


CHECKS: List[Callable[[], Check]] = [
    check_python, check_core, check_packaged_data, check_hotspot, check_accelforge, check_ramulator, check_ngspice,
    check_web_interface,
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
    if optional := sum(result.status == OPTIONAL for result in results):
        lines.append(f"{optional} optional item(s) not installed; add one only if you want what it provides.")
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


class SetupError(RuntimeError):
    """This environment cannot run what was asked; the message says how to fix it."""


def preflight(chip: Union[str, Path, Mapping[str, Any]]) -> None:
    """Raise SetupError, naming the fix, when this environment cannot run a chip through the simulator.

    A chip that names no mapper is not refused for a missing AccelForge: it runs on the analytic mapper, as
    ``vlsr doctor`` reports. A chip spec on a design base is refused without HotSpot unless it holds a fixed junction
    temperature: its power and energy need the thermal solve, so the run would only end as unqualified."""
    from vlsr.api import _is_chip_spec, _read

    data, _ = _read(chip)
    if not data:
        return            # a preset name, or a path the command itself reports as missing
    options, thermal = data.get("options"), data.get("thermal")
    options = options if isinstance(options, Mapping) else {}
    thermal = thermal if isinstance(thermal, Mapping) else {}
    if options.get("mapper") == "accelforge":
        from vlsr.mappers.base import is_available

        if not is_available("accelforge"):
            raise SetupError(
                "options.mapper: accelforge needs the pinned AccelForge, which is not installed in this environment. "
                'Install it on Python 3.12+ (pip install "vlsr[mapping]", or the lock environment: python -m pip '
                "install --build-constraint constraints-accelforge-build.txt -r requirements-lock.txt), or name the "
                "analytic mapper (options.mapper: analytic), whose results differ")
    solved = (_is_chip_spec(data) and str(data["base"]).startswith("design:")
              and thermal.get("mode", "solved") == "solved")
    if solved and (problem := _hotspot_problem()):
        raise SetupError(
            f"{data['chip']} uses full-physics thermal (the HotSpot coupled solve), but HotSpot is not usable here: "
            f"{problem}. Either build it (third_party/hotspot/install.sh, then set VLSR_HOTSPOT to the binary), or run "
            "in fast mode: add `thermal: {mode: fixed, junction_c: 25}` to the chip spec. "
            "`vlsr doctor` checks the whole setup")

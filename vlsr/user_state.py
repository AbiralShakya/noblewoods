"""What VLSR keeps outside its own package, and ``vlsr cache`` to list and remove it.

Three kinds of entry live under ``~/.vlsr``, ``~/.cache/vlsr`` and ``~/.local/share/vlsr``:

  cache   written by VLSR and rebuilt or downloaded again on demand
  saved   presets saved from the workbench, which nothing can rebuild
  tool    third-party tools somebody installed there (OpenRAM, LLMCompass, ASTRA-sim)

``vlsr cache clear`` removes the first kind, and ``--all`` the other two as well. Only the entries named here are
touched: a file somebody else put in one of these directories stays. So does a location an environment variable names,
which may be shared between machines or hold other files; it is listed, with the variable, for its owner to remove.

This module imports only the standard library, so the workbench's discovery file can be read without the ui extra.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

CACHE, SAVED, TOOL = "cache", "saved", "tool"
DISCOVERY_STARTUP_S = 120       # a server announces itself before its port opens


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str
    path: Path
    holds: str
    variable: Optional[str] = None      # the environment variable that moved it from its default place

    @property
    def present(self) -> bool:
        return self.path.exists() or self.path.is_symlink()


def state_dir() -> Path:
    return Path.home() / ".vlsr"


def cache_dir() -> Path:
    return Path.home() / ".cache" / "vlsr"


def tools_dir() -> Path:
    return Path.home() / ".local" / "share" / "vlsr"


def discovery_file() -> Path:
    return state_dir() / "ui_server.json"


def entries() -> List[Entry]:
    """Every place VLSR writes, at its default location and wherever the environment moved it."""
    cache, state = cache_dir(), state_dir()
    rows = [
        Entry("anchors", CACHE, cache / "anchors", "simulator runs reused by vlsr run"),
        Entry("models", CACHE, cache / "hf", "Hugging Face configs and tokenizer metadata"),
        Entry("calibration", CACHE, cache / "silicon_calibration", "fitted transistor calibrations"),
        Entry("calibration (old)", CACHE, cache / "silicon_calibration.json", "fitted transistor calibrations"),
        Entry("cards", CACHE, cache / "cards", "downloaded transistor model cards"),
        Entry("ramulator hbm4", CACHE, cache / "ramulator_hbm4", "Ramulator runs of HBM4 settings outside the stored table"),
        Entry("attention tiles", CACHE, cache / "attention_tiles", "attention tiles AccelForge has counted"),
        Entry("timeloop", CACHE, cache / "timeloop", "Timeloop mapper results"),
        Entry("workbench", CACHE, discovery_file(), "address of the running vlsr ui"),
        Entry("presets", SAVED, state / "presets", "presets saved from the workbench"),
        Entry("ramulator2", TOOL, tools_dir() / "ramulator2", "Ramulator 2.1"),
        Entry("openram", TOOL, state / "openram", "OpenRAM environment"),
        Entry("third party", TOOL, cache / "third_party", "LLMCompass"),
        Entry("astrasim", TOOL, tools_dir() / "astrasim", "ASTRA-sim"),
    ]
    # An environment variable adds its own location: the default one may still hold what earlier runs left.
    moved = [
        ("VLSR_CACHE", "", "anchors", CACHE),
        ("VLSR_HF_CACHE", "", "models", CACHE),
        ("VLSR_CACHE_DIR", "silicon_calibration", "calibration", CACHE),
        ("VLSR_CACHE_DIR", "cards", "cards", CACHE),
        ("VLSR_HOTSPOT_CACHE", "", "hotspot", CACHE),
        ("VLSR_PRESETS_DIR", "", "presets", SAVED),
    ]
    holds = {row.name: row.holds for row in rows} | {"hotspot": "HotSpot temperature fields"}
    known = {_absolute(row.path) for row in rows}
    for variable, below, name, kind in moved:
        value = os.environ.get(variable)
        if not value:
            continue
        path = Path(value).expanduser() / below
        if _absolute(path) not in known:
            rows.append(Entry(name, kind, path, holds[name], variable))
    return rows


def _absolute(path: Path) -> str:
    return os.path.abspath(path)


def size(path: Path) -> Dict[str, int]:
    """Bytes and files under ``path``. A link counts as itself, and a file that vanishes meanwhile as nothing."""
    total = files = 0
    if path.is_symlink() or path.is_file():
        found: Iterator[Path] = iter((path,))
    else:
        found = (Path(folder) / name for folder, _, names in os.walk(path) for name in names)
    for item in found:
        try:
            total += item.lstat().st_size
        except OSError:
            continue
        files += 1
    return {"bytes": total, "files": files}


def live_server(path: Path) -> Optional[Dict[str, Any]]:
    """The other server that ``path`` names, if it still runs. The process must exist and, once it has had time to
    start, its port must answer: after a crash or a reboot the recorded pid can belong to an unrelated process."""
    import socket
    from urllib.parse import urlsplit

    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        pid, address = int(info["pid"]), urlsplit(info["url"])
        host, port, age = address.hostname, address.port, time.time() - path.stat().st_mtime
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if pid <= 0 or pid == os.getpid() or not host or not port:
        return None
    if os.name == "posix":      # elsewhere os.kill would end the process
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, OverflowError):
            return None
        except PermissionError:
            pass
        if 0 <= age < DISCOVERY_STARTUP_S:
            return info
    try:
        with socket.create_connection((host, port), timeout=1):
            return info
    except OSError:
        return None


def _removable(entry: Entry, everything: bool) -> bool:
    return entry.variable is None and (everything or entry.kind == CACHE)


def report() -> Dict[str, Any]:
    rows = [{**asdict(entry), "path": str(entry.path), "present": entry.present, **size(entry.path)}
            for entry in entries()]
    server = live_server(discovery_file())
    return {"entries": rows, "bytes": sum(row["bytes"] for row in rows), "files": sum(row["files"] for row in rows),
            "clearable_bytes": sum(row["bytes"] for row, entry in zip(rows, entries()) if _removable(entry, False)),
            "running_workbench": server}


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)    # a link goes, what it points to stays


def _drop_empty(folder: Path) -> None:
    if not folder.is_symlink():
        try:
            folder.rmdir()
        except OSError:                 # absent, or somebody else's files are in it
            pass


def clear(*, everything: bool = False, dry_run: bool = False) -> Dict[str, Any]:
    """Remove the caches (and with ``everything`` the saved presets and tools). A running workbench stops it before
    anything is removed: it is using these files, and its address must stay findable."""
    server = live_server(discovery_file())
    if server is not None:
        return {"ok": False, "dry_run": dry_run, "removed": [], "kept": [], "failed": [], "bytes": 0,
                "running_workbench": server}
    removed, kept, failed = [], [], []
    for entry in entries():
        if not entry.present:
            continue
        row = {"name": entry.name, "kind": entry.kind, "path": str(entry.path), "variable": entry.variable,
               **size(entry.path)}
        if not _removable(entry, everything):
            kept.append(row)
            continue
        if not dry_run:
            try:
                _remove(entry.path)
            except OSError as error:
                failed.append({**row, "error": str(error)})
                continue
        removed.append(row)
    if not dry_run:
        for folder in (state_dir(), cache_dir(), tools_dir()):
            _drop_empty(folder)
    return {"ok": not failed, "dry_run": dry_run, "removed": removed, "kept": kept, "failed": failed,
            "bytes": sum(row["bytes"] for row in removed), "running_workbench": None}


def human(count: float) -> str:
    for unit in ("B", "KB", "MB"):
        if count < 1000:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1000
    return f"{count:.1f} GB"


def _why_kept(row: Dict[str, Any]) -> str:
    if row["variable"]:
        return f"{row['variable']} puts it here; remove it yourself if nothing else uses it"
    return "saved by you; --all removes it" if row["kind"] == SAVED else "an installed tool; --all removes it"


def main(action: str, *, as_json: bool = False, everything: bool = False, dry_run: bool = False) -> int:
    if action == "info":
        answer = report()
        if as_json:
            print(json.dumps(answer, indent=1))
            return 0
        shown = [row for row in answer["entries"] if row["present"]]
        if not shown:
            print(f"VLSR has stored nothing under {state_dir()} or {cache_dir()}.")
            return 0
        name, path = (max(len(row[key]) for row in shown) for key in ("name", "path"))
        for row in shown:
            note = f" (from {row['variable']})" if row["variable"] else ""
            print(f"  {row['name']:<{name}}  {row['kind']:<5}  {human(row['bytes']):>8}  {row['path']:<{path}}  "
                  f"{row['holds']}{note}")
        print(f"\n{human(answer['bytes'])} in {answer['files']} file(s); vlsr cache clear frees "
              f"{human(answer['clearable_bytes'])}.")
        if server := answer["running_workbench"]:
            print(f"A workbench is running at {server['url']} (process {server['pid']}).")
        return 0

    answer = clear(everything=everything, dry_run=dry_run)
    if as_json:
        print(json.dumps(answer, indent=1))
        return 0 if answer["ok"] else 1
    if server := answer["running_workbench"]:
        print(f"vlsr cache clear: a workbench is running at {server['url']} (process {server['pid']}); stop it first "
              f"(Ctrl+C in its terminal, or kill {server['pid']}). Nothing was removed.", file=sys.stderr)
        return 1
    for row in answer["removed"]:
        print(f"  {'would remove' if dry_run else 'removed'}  {human(row['bytes']):>8}  {row['path']}")
    for row in answer["kept"]:
        print(f"  kept     {human(row['bytes']):>8}  {row['path']}  ({_why_kept(row)})")
    for row in answer["failed"]:
        print(f"vlsr cache clear: could not remove {row['path']}: {row['error']}", file=sys.stderr)
    if not answer["removed"] and not answer["failed"]:
        print("Nothing to clear.")
    elif answer["removed"]:
        print(f"{'Would free' if dry_run else 'Freed'} {human(answer['bytes'])}.")
    return 0 if answer["ok"] else 1

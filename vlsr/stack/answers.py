"""Finished answers for the chip the Circuits tab opens on, so that its first page does not wait for the engine.

    python -m vlsr.stack.answers build        runs every (model, phase, context) below and writes vlsr/stack/answers/

``files.json`` there names every file of VLSR that was read while the answers were made, program and data, each with its hash, and the mapper's version.
``find`` gives an answer only while all of them are as they were, and only for the very same request; otherwise the engine runs. So an answer is what a run
would print now, and changing one line of the engine or one number of its data retires them all. ``tests/test_stack_answers.py`` runs some again and compares.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from vlsr._resources import RESOURCE_ROOT, resource_path

INSTALLED = RESOURCE_ROOT.name == "_data"       # a wheel leaves out raw records that a checkout reads only to check a table against them

FOLDER = Path(__file__).resolve().parent / "answers"
PACKAGE = Path(__file__).resolve().parent.parent
BATCH = 16
POINTS = [("decode", 2048), ("decode", 4096), ("decode", 16384), ("decode", 32768), ("prefill", 2048), ("prefill", 4096)]
# Settings of the server that no engine result depends on. With any other VLSR_ variable set the engine runs.
HARMLESS = {"VLSR_WORKERS", "VLSR_HOST", "VLSR_PORT", "VLSR_UI_URL", "VLSR_NO_DISCOVERY", "VLSR_ALLOWED_HOSTS", "VLSR_CORS_ORIGINS", "VLSR_TILE_WORKERS", "VLSR_HOSTED"}
_hashes: Dict[Path, Tuple[Tuple[int, int], str]] = {}


def _place(name: str) -> Path:
    return PACKAGE.parent / name if name.startswith(("vlsr/", "silicon/", "workloads/")) else RESOURCE_ROOT / name


def _hash(path: Path) -> Optional[str]:
    try:
        stat = path.stat()
        stamp = stat.st_mtime_ns, stat.st_size
        if _hashes.get(path, (None,))[0] != stamp:
            _hashes[path] = stamp, hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        return _hashes[path][1]
    except OSError:
        return None


def _mapper() -> str:
    from importlib import metadata
    try:
        return metadata.version("accelforge")
    except metadata.PackageNotFoundError:
        return "none"


def _name(request: Dict[str, Any]) -> str:
    """The request, whatever the comments and the layout of its chip file."""
    import yaml
    request = {**request, "spec": yaml.safe_load(request["spec"])}
    return hashlib.sha256(json.dumps(request, sort_keys=True, default=str).encode()).hexdigest()[:20] + ".json.gz"


def current() -> bool:
    """Whether every file the answers were made from is as it was."""
    try:
        made = json.loads((FOLDER / "files.json").read_text())
    except (OSError, ValueError):
        return False
    return made["mapper"] == _mapper() and unchanged(made["files"])


def unchanged(files: Dict[str, str]) -> bool:
    return all(found == was or (found is None and INSTALLED and name.startswith("data/openram/runs/")) for name, was in files.items() for found in [_hash(_place(name))])


def other_settings() -> bool:
    """Whether a VLSR_ variable is set that a result may depend on."""
    return any(k.startswith("VLSR_") and k not in HARMLESS and v for k, v in os.environ.items())


def find(request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        path = FOLDER / _name(request)
    except Exception:               # not a chip file: the engine says what is wrong with it
        return None
    if not path.is_file() or other_settings() or not current():
        return None
    try:
        return json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, ValueError):
        return None


def requests() -> List[Dict[str, Any]]:
    from vlsr.stack import opening_spec
    models = sorted(p.parent.name for p in resource_path("data", "models").glob("*/config.json"))
    return [{"spec": opening_spec(), "model": m, "phase": phase, "batch": BATCH, "context": context} for m in models for phase, context in POINTS]


def watch() -> set:
    """Every file this process opens from now on."""
    seen: set = set()

    def hook(event, arguments):
        if event == "open" and isinstance(arguments[0], (str, bytes, os.PathLike)):
            seen.add(os.path.realpath(os.fsdecode(arguments[0])))

    sys.addaudithook(hook)
    return seen


def files(seen: set) -> Dict[str, Optional[str]]:
    """Those of them that are VLSR's, and the modules it loaded, each with its hash. pyproject.toml is read for the version alone, and a wheel has none: with it in the list, no
    installed copy ever used a stored answer (until 27 December 2026)."""
    root, out = PACKAGE.parent, {}
    for path in map(Path, seen | {os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}):
        if path.is_file() and path.is_relative_to(root) and "__pycache__" not in path.parts and path.suffix != ".pyc" and path.name not in ("answers.py", "pyproject.toml") and not any(part.endswith(".egg-info") for part in path.parts):
            out[path.relative_to(root).as_posix()] = _hash(path)
    return out


def _traced(request: Dict[str, Any]) -> Dict[str, Any]:
    """The answer, and the files of VLSR read on the way. Runs in a process of its own."""
    seen = watch()
    from vlsr.stack import finite, point
    try:
        out = finite(point.answer(request))
    except Exception as error:
        return {"refused": str(error)[:200]}
    return {"answer": json.loads(json.dumps(out, default=str)), "files": files(seen)}


def build(models: Iterable[str] = (), workers: int = 4) -> int:
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    chosen = [r for r in requests() if not models or r["model"] in models]
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("VLSR_")}, "HF_HUB_OFFLINE": "1", "VLSR_TILE_WORKERS": "2"}

    def one(request):
        run = subprocess.run([sys.executable, "-m", "vlsr.stack.answers", "trace"], input=json.dumps(request), capture_output=True, text=True, env=env)
        try:
            found = json.loads(run.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            found = {"refused": (run.stderr.strip().splitlines() or ["no answer"])[-1][:200]}
        print(request["model"], request["phase"], request["context"], found.get("refused") or "kept", flush=True)
        return request, found

    with ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(one, chosen))
    kept = [(r, f) for r, f in found if "answer" in f]
    files: Dict[str, str] = {}
    for _, f in kept:
        for name, was in f["files"].items():
            if files.setdefault(name, was) != was:
                raise SystemExit(f"{name} changed while the answers were made: build them again")
    FOLDER.mkdir(exist_ok=True)
    for old in FOLDER.glob("*.json.gz"):
        old.unlink()
    for request, f in kept:
        (FOLDER / _name(request)).write_bytes(gzip.compress(json.dumps(f["answer"], separators=(",", ":")).encode(), mtime=0))
    (FOLDER / "files.json").write_text(json.dumps({"mapper": _mapper(), "files": dict(sorted(files.items()))}, indent=1) + "\n")
    print(len(kept), "answers,", len(files), "files")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["trace"]:
        print(json.dumps(_traced(json.loads(sys.stdin.read()))))
    elif sys.argv[1:2] == ["build"]:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("models", nargs="*")
        options = parser.parse_args(sys.argv[2:])
        raise SystemExit(build(options.models, options.workers))
    else:
        print(__doc__)

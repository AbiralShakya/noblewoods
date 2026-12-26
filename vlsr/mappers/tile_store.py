"""Attention tiles that AccelForge has already counted, kept on disk and counted side by side.

One tile of attention takes AccelForge about a sixth of a second and a long prompt has several hundred, so its first run took minutes. A tile's action counts depend on its
arguments alone and are only ever added up: nothing about the next tile depends on them. So the tiles a kernel can ask for are listed first (``wanted``), those not known are
counted in several processes, and the search then runs as it always did and finds them here. Its answers are the same to the last bit.

Kept in ``~/.cache/vlsr/attention_tiles``, one file for each AccelForge version and source of the counting code; ``vlsr cache clear`` removes it. ``VLSR_NO_CACHE=1`` neither
reads nor writes it. ``VLSR_TILE_WORKERS`` sets the processes, 1 for none.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

KEEP = 4096                     # tiles held in memory
MOST_BYTES = 256 * 2 ** 20      # a file past this is begun again
WORTH = 6                       # fewer unknown tiles than this are counted here, one after another
_listing: ContextVar[Optional[List[tuple]]] = ContextVar("attention_tiles_listed", default=None)


def _disabled() -> bool:
    return os.environ.get("VLSR_NO_CACHE", "").strip().lower() not in ("", "0", "false", "no")


@lru_cache(maxsize=1)
def _file() -> Path:
    from importlib.metadata import version
    from vlsr.user_state import cache_dir
    here = Path(__file__).parent
    code = hashlib.sha256(b"".join((here / name).read_bytes() for name in ("attention.py", "accelforge.py", "tile_store.py")))
    return cache_dir() / "attention_tiles" / f"{version('accelforge')}-{code.hexdigest()[:16]}.jsonl"


def _name(arguments: tuple) -> str:
    return hashlib.sha256(repr(arguments).encode()).hexdigest()


def _plain(value: Any):
    """A count as JSON keeps it exactly, or TypeError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        value = value.item() if hasattr(value, "item") else value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{type(value).__name__} is not a count")
    return int(value) if isinstance(value, int) else float(value)


def _row(name: str, counts: Dict[tuple, Any]) -> str:
    return json.dumps([name, [[*key, _plain(count)] for key, count in counts.items()]], separators=(",", ":")) + "\n"


@lru_cache(maxsize=1)
def _kept() -> Dict[str, Dict[tuple, Any]]:
    """What the file holds. A line cut short by a full disk or a killed run is skipped."""
    found: Dict[str, Dict[tuple, Any]] = {}
    try:
        with open(_file(), encoding="utf-8") as lines:
            for line in lines:
                try:
                    name, rows = json.loads(line)
                    found[name] = {tuple(row[:-1]): row[-1] for row in rows}
                except (ValueError, TypeError, IndexError):
                    continue
    except (OSError, UnicodeDecodeError):
        pass
    return found


def _keep(counted: Dict[str, Dict[tuple, Any]]) -> None:
    try:
        text = "".join(_row(name, counts) for name, counts in counted.items()).encode()
    except TypeError:
        return
    _kept().update(counted)
    path = _file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > MOST_BYTES:
            path.unlink()
        handle = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(handle, text)          # one write, so that two runs do not mix their lines
        finally:
            os.close(handle)
    except OSError:                         # a cache that cannot be written is only slower
        pass


def stored(count: Callable[..., Dict[tuple, Any]]) -> Callable[..., Dict[tuple, Any]]:
    """``count`` with its answers kept in memory and on disk. A refusal is not kept: it is worded for its caller."""
    memory: "OrderedDict[tuple, Dict[tuple, Any]]" = OrderedDict()

    @wraps(count)
    def ask(*arguments):
        listing = _listing.get()
        if listing is not None:
            listing.append(arguments)
            return {}
        if arguments in memory:
            memory.move_to_end(arguments)
            return memory[arguments]
        name = None if _disabled() else _name(arguments)
        found = _kept().get(name) if name else None
        if found is None:
            found = count(*arguments)
            if name:
                _keep({name: found})
        memory[arguments] = found
        if len(memory) > KEEP:
            memory.popitem(last=False)
        return found

    def cache_clear():
        memory.clear()

    ask.count, ask.memory, ask.cache_clear = count, memory, cache_clear
    return ask


@contextmanager
def _list():
    token = _listing.set([])
    try:
        yield _listing.get()
    finally:
        _listing.reset(token)


def wanted(builders) -> List[tuple]:
    """The tiles these calls would ask for, each once. The counts they get meanwhile are empty, so what they return or raise means nothing."""
    with _list() as listing:
        for build in builders:
            try:
                build()
            except Exception:
                continue
    return list(dict.fromkeys(listing))


_ask: Optional[Callable] = None


def _count_one(arguments):
    try:
        return arguments, _ask.count(*arguments)
    except Exception:                       # the search meets the same refusal and words it
        return arguments, None


def _processes() -> int:
    import multiprocessing
    stated = os.environ.get("VLSR_TILE_WORKERS", "").strip()
    if stated.isdigit():
        return max(1, int(stated))
    if multiprocessing.current_process().daemon:
        return 1
    spare = max(1, (os.cpu_count() or 2) - 2)
    return min(spare, 8 if multiprocessing.parent_process() is None else 2)          # a worker of somebody's pool has company


def prepare(ask, builders) -> None:
    """Count the tiles ``builders`` will ask for, several at a time. Whatever goes wrong here only leaves them to be counted one by one."""
    global _ask
    workers = _processes()
    if workers < 2:
        return
    kept = {} if _disabled() else _kept()
    missing = [a for a in wanted(builders) if a not in ask.memory and (not kept or _name(a) not in kept)]
    if len(missing) < WORTH:
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    if "fork" not in multiprocessing.get_all_start_methods():
        return
    _ask = ask
    try:
        # Largest first: the last tile should not be the longest.
        missing.sort(key=lambda a: -float(a[0]) * a[1])
        with ProcessPoolExecutor(min(workers, len(missing)), mp_context=multiprocessing.get_context("fork")) as pool:
            counted = {arguments: found for arguments, found in pool.map(_count_one, missing, chunksize=1) if found is not None}
    except Exception:
        return
    finally:
        _ask = None
    for arguments, found in counted.items():
        ask.memory[arguments] = found
    while len(ask.memory) > KEEP:
        ask.memory.popitem(last=False)
    if not _disabled() and counted:
        _keep({_name(arguments): found for arguments, found in counted.items()})

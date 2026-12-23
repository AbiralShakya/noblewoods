"""One-chip steps already simulated in this process, for studies that put the same step on many racks.

A sweep over chip counts, topologies, strategies or collective algorithms splits one simulated step again and again
(``vlsr.rack``, ``vlsr.roofline``). The step takes many seconds and the split microseconds, so the last few steps are
kept, pickled: every caller gets its own copy, equal to a fresh run to the last bit.

Only a step whose inputs can all be named is kept: an installed preset or a chip spec that rests on an installed base,
with a model read from a local file. Any other chip (a design or hardware YAML may name further files) is simulated
every time. ``VLSR_NO_CACHE=1`` turns the memo off, as it does the stored results.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Mapping, Optional

STEPS = 32
_steps: "OrderedDict[tuple, Any]" = OrderedDict()
_lock = Lock()


def clear() -> None:
    with _lock:
        _steps.clear()


def _stamps(paths) -> tuple:
    return tuple((str(path), (stat := path.stat()).st_mtime_ns, stat.st_size) for path in sorted(paths))


def _chip_key(chip: Any) -> Optional[tuple]:
    from vlsr import api

    if isinstance(chip, str) and chip in api.preset_names():
        return "preset", chip
    data, _ = api._read(chip)
    if data is None or not api._is_chip_spec(data) or str(data["base"]).startswith("file:"):
        return None
    from vlsr.chipspec import compile_chip

    compiled = compile_chip(chip)       # reads the block cards in, so the hash covers their numbers
    spec = {key: value for key, value in compiled.spec.items() if key != "_source"}
    return "spec", compiled.hash, compiled.mapper, json.dumps(spec, sort_keys=True)


def _key(kind: str, model: str, chip: Any, point: Mapping[str, Any]) -> Optional[tuple]:
    """Everything the step depends on, or None when that cannot be told."""
    from vlsr import api, backends, design, node_scaling, package_technology, spec, techpack
    from vlsr.engine_behaviour import tag
    from vlsr.lookup_tables import kept_on_chip
    from vlsr.presets import HW_DIR
    from vlsr.rack import cache_disabled

    path = Path(str(model)).expanduser()
    from vlsr.ideas import active
    if cache_disabled() or active() or not path.is_file():
        return None
    try:
        chip_key = _chip_key(chip)
        if chip_key is None:
            return None
        return (kind, chip_key, str(path.resolve()), hashlib.sha256(path.read_bytes()).hexdigest(),
                _stamps(path.resolve().parent.glob("*.json")),      # a quantization file beside the config
                json.dumps(point, sort_keys=True), _stamps(HW_DIR.rglob("*.yaml")),
                tag(), kept_on_chip(), design.default_contraction_mapper(), backends.DEFAULT_THERMAL_MODEL,
                repr(techpack.active()), package_technology.current(), repr(node_scaling.active()),
                tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("VLSR_"))),
                # vlsr.roofline and vlsr.chipspec.runner swap the loader while they evaluate a changed chip.
                api.run, design.evaluate_config, design._load_design_hardware, spec.hardware_from_dict)
    except (OSError, KeyError, ValueError, TypeError):    # the simulator words the refusal
        return None


def remembered(kind: str, model: str, chip: Any, point: Mapping[str, Any], simulate: Callable[[], Any]) -> Any:
    """``simulate()``, or a copy of what it returned for the same inputs. A step that raises is not kept."""
    key = _key(kind, model, chip, point)
    if key is None:
        return simulate()
    with _lock:
        stored = _steps.get(key)
        if stored is not None:
            _steps.move_to_end(key)
    if stored is not None:
        return deepcopy(stored)
    step = simulate()
    stored = deepcopy(step)
    with _lock:
        _steps[key] = stored
        _steps.move_to_end(key)
        while len(_steps) > STEPS:
            _steps.popitem(last=False)
    return step

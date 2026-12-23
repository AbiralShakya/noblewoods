"""Corrections to the engine, each a named option that is off unless a chip file asks for it.

    accuracy: {weight_load: skewed, array_drain: by_format}

Leaving the section out, or leaving a name out of it, changes nothing: every stored result reproduces bit for bit.
``OPTIONS`` says what each one corrects; docs/results/engine_fixes.md gives the evidence and the effect.

A choice is read once, while the hardware is compiled, and written into the record it changes (a compute unit, a DRAM timing
record, a link). Everything after that, caches included, sees it as part of the hardware.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Dict, Mapping, Optional

# name: (choices, what it corrects, where the evidence is)
OPTIONS: Dict[str, tuple] = {
    "weight_load": (("together", "skewed"),
                    "How a broadcast weight load meets the activation wave. together: the drawn circuit, a row's weights "
                    "written in all columns in one clock, which spaces tiles by columns + rows per clock. skewed: delay "
                    "registers that keep today's spacing, with their area, energy and leakage.",
                    "vlsr/weight_arrival.py, vlsr/derivations/weight_load_sim.py"),
    "array_drain": (("by_format",),
                    "Fill and drain of the matrix array in every mapper from its own format: 224 clocks for the bf16 mesh, "
                    "whose multiplier-adder is three clocks deep, not 126.", "vlsr/mappers/systolic.py"),
    "array_glitches": (("counted",),
                       "Switching of the multiplier-adders before they settle, which the routed blocks' zero-delay activity leaves "
                       "out. INT8 is our measurement with cell delays; bf16 borrows the ratio of our E4M3 cell.",
                       "data/number_formats/nangate45_format_blocks.json, vlsr/array_corrections.py"),
}
HBM = ("hbm_timing", "hbm_row_limits", "hbm_pages", "hbm_objects", "hbm_controller_energy", "hbm_bank_groups")
_active: ContextVar[Mapping[str, str]] = ContextVar("accuracy_options", default={})


def check(options: Any) -> Dict[str, str]:
    """The stated options, or ValueError naming what is allowed."""
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ValueError("accuracy: give a mapping of option to choice")
    for name, value in options.items():
        if name not in OPTIONS:
            raise ValueError(f"accuracy.{name}: unknown option (supported: {', '.join(OPTIONS)})")
        if value is not None and value not in OPTIONS[name][0]:
            raise ValueError(f"accuracy.{name}: {value!r} (supported: {', '.join(OPTIONS[name][0])})")
    return {name: value for name, value in options.items() if value is not None}


def choice(name: str) -> Optional[str]:
    """What the running evaluation asked for, or None for today's behaviour."""
    return _active.get().get(name)


@contextmanager
def scope(options: Optional[Mapping[str, str]]):
    token = _active.set(check(options))
    try:
        if any(choice(name) for name in ("weight_load", "array_drain", "array_glitches")):
            from vlsr.array_corrections import installed
        else:
            installed = nullcontext
        if choice("package_wires"):
            from vlsr.package_lines import installed as solved_lines
        else:
            solved_lines = nullcontext
        with installed(), solved_lines():
            yield
    finally:
        _active.reset(token)

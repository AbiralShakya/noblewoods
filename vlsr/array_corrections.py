"""Opt-in corrections written into the matrix array's compiled record (vlsr/accuracy.py: weight_load, array_drain, array_glitches)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from functools import lru_cache

from vlsr import accuracy
from vlsr._resources import resource_path

# Format -> (block measured with and without cell delays, how its glitch energy is carried over)
GLITCH_BLOCK = {"int8": ("g32", "added"), "bf16": ("fp8", "ratio")}


@lru_cache(maxsize=1)
def _blocks():
    return json.loads(resource_path("data", "number_formats", "nangate45_format_blocks.json").read_text())["blocks"]


def glitch_pj(fmt, pj_per_mac):
    """Glitch energy of one multiply-add. The INT8 block is the same Gemmini-shaped cell, so its difference is added. Ours has no bf16 run
    with delays: the E4M3 cell's ratio is borrowed. Cell delays only, no wire delays, in Icarus: a glitch narrower than a gate's own
    delay is dropped, and wires could add or absorb some."""
    name, how = GLITCH_BLOCK[fmt]
    still, moving = _blocks()[name]["pj_per_mac"], _blocks()[name]["pj_per_mac_with_glitches"]
    return moving - still if how == "added" else pj_per_mac * (moving / still - 1)


def _edit(p):
    m = p["compute"][0]
    if m["kind"] != "systolic":
        return p
    if basis := accuracy.choice("array_drain"):
        m["fold_drain_basis"] = basis
    if load := accuracy.choice("weight_load"):
        from vlsr.weight_arrival import edit_profile
        p = edit_profile(p, load)
    if accuracy.choice("array_glitches"):
        m["energy_pj_per_mac"] = {f: v + (glitch_pj(f, v) if f in GLITCH_BLOCK else 0.0) for f, v in m["energy_pj_per_mac"].items()}
        m["assumptions"]["energy_pj_per_mac"] = (m["assumptions"].get("energy_pj_per_mac", "") + " Glitches are added: measured for INT8, "
                                                 "the E4M3 cell's ratio for bf16 (vlsr/array_corrections.py).").strip()
    return p


@contextmanager
def installed():
    import vlsr.logic as logic
    saved = logic.logic_profile
    logic.logic_profile = lambda *a, **k: _edit(saved(*a, **k))
    try:
        yield
    finally:
        logic.logic_profile = saved

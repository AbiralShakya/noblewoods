"""Chips of any die size, filled with 64x64 arrays in two ways (docs/results/die_size.md). A simulation; no chip exists."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
import study  # noqa: E402

HELD_IN_HBM = {"qwen4_35b_a3b": ("recurrent_state", "kv_cache"), "qwen3_8b": ("kv_cache",)}    # a rule for a class the model lacks is refused


def chip(die, arrays, stacks=2, ports=32, load=8, lanes=1.0, model=None, node=45, declared=None, regions=None):
    """``ports``: sum ports an array (8 bytes each); ``load``: rows of weights a clock; ``lanes``: times 128 vector lanes an array.
    Every array brings 256 KiB of local and 256 KiB of shared SRAM; one array on two stacks brings 512 of local, for the stacks' read windows. The controllers' wires are a quarter of the die's side, as in the published chip.
    ``regions``: of the SRAM; an array reaches the ports of one region only, so there is one an array unless said otherwise.
    ``model``: keep its state and caches in HBM, so the shared SRAM is free (without it the engine's own plan).
    ``declared``: at 7 nm the engine shrinks a 45 nm outline; this is that outline."""
    regions = regions or arrays
    s = study.design(arrays=arrays, load=load, ports=ports * arrays, local=arrays / 4, shared=arrays / 4, vector=max(1, round(lanes * arrays)), regions=regions)
    o = s.setdefault("overrides", {})
    o.update({"hardware.tiers.local.regions": regions, "hardware.tiers.local.active_banks_per_region": ports * arrays // regions, "hardware.tiers.local.size": f"{arrays * 256 * (2 if arrays < stacks else 1)}KiB",
              "hardware.tiers.sram.regions": regions, "hardware.tiers.sram.active_banks_per_region": 64 * arrays // regions, "hardware.tiers.sram.size": f"{arrays * 256}KiB",
              "hardware.dies.logic.area_mm2": float(declared or die)})
    s["memory"]["hbm"]["stacks"] = stacks
    s["floorplan"]["controller_length_mm"] = round(die ** 0.5 / 4, 3)
    if model:
        s["memory"]["placement"] = [{"class": c, "level": "hbm"} for c in HELD_IN_HBM[model]]
    if node != 45:
        s["process"], s["clock"] = {"node": node}, {"basis": "asap7_signoff"}
    return s

"""Chips of any die size, filled with 64x64 arrays in two ways (docs/results/die_size.md). A simulation; no chip exists."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
import study  # noqa: E402

STATE_IN_HBM = [{"class": "recurrent_state", "level": "hbm"}, {"class": "kv_cache", "level": "hbm"}]


def chip(die, arrays, stacks=2, ports=32, load=8, lanes=1.0, state="hbm", node=45, declared=None):
    """``ports``: sum ports an array (8 bytes each); ``load``: rows of weights a clock; ``lanes``: times 128 vector lanes an array.
    Every array brings 256 KiB of local and 256 KiB of shared SRAM. The controllers' wires are a quarter of the die's side, as in the published chip.
    ``declared``: at 7 nm the engine shrinks a 45 nm outline; this is that outline."""
    s = study.design(arrays=arrays, load=load, ports=ports * arrays, local=arrays / 4, shared=arrays / 4, vector=max(1, round(lanes * arrays)), regions=arrays)
    o = s.setdefault("overrides", {})
    o.update({"hardware.tiers.local.regions": arrays, "hardware.tiers.local.active_banks_per_region": ports, "hardware.tiers.local.size": f"{arrays * 256}KiB",
              "hardware.tiers.sram.regions": arrays, "hardware.tiers.sram.active_banks_per_region": 64, "hardware.tiers.sram.size": f"{arrays * 256}KiB",
              "hardware.dies.logic.area_mm2": float(declared or die)})
    s["memory"]["hbm"]["stacks"] = stacks
    s["floorplan"]["controller_length_mm"] = round(die ** 0.5 / 4, 3)
    if state == "hbm":
        s["memory"]["placement"] = STATE_IN_HBM
    if node != 45:
        s["process"], s["clock"] = {"node": node}, {"basis": "asap7_signoff"}
    return s

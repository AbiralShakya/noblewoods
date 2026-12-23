"""How many of a chip's arrays a step uses: chip spec ``compute: {arrays: {in_use: best}}``. Off unless asked for.

By default every step uses every array. That can make a chip slower than the same chip with fewer arrays, for two reasons.

* Local SRAM is one pool, shared by all arrays: its bytes and its ports do not grow with their number. An array reaches
  the ports of one region of it, and the base design cuts it into 8. Four arrays merge the regions to four and reach every
  port. Five cannot divide the ports evenly, stay at 8 regions, and reach five of them: 62% of the bytes and bandwidth.
* Two waves of work overlap only when both fit in that SRAM. More arrays make a wave larger.

With ``best`` the chip keeps its arrays, and the step is priced with n of them in use, for n from half of them to all.
The SRAM is wired for that n: n equal regions, with the ports and macros that do not divide evenly left idle. The step is
also priced with every array and the base design's regions, so the answer is never slower than without the option. The
fastest is kept. Wiring is fixed when a chip is built, so one n serves the whole step, not one for each operation, and a
chip meant for several models would have to settle on one.

An idle array keeps its area (the chip must fit with all of them) and its whole leakage, and the part of its clock a gate
cannot stop. A power gate would save most of that leakage; it is not credited. The bus and the clock tree are priced as
those of a chip with n arrays, so the longer wires past the idle ones are left out.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import replace

_chosen: "OrderedDict[tuple, tuple]" = OrderedDict()      # the point -> (arrays in use, rewired), for a report's hardware


def counts(installed: int):
    """The numbers tried: half the arrays to all of them. A smaller number wires fewer regions and never came out ahead."""
    return range(installed, max(1, math.ceil(installed / 2)) - 1, -1)


def wire(tiers, count: int) -> None:
    """Cut each on-die SRAM into one region an array where its ports or macros do not divide evenly: what is left over stays
    idle. With at least as many arrays as regions the base design's cut stands."""
    from vlsr.presets.tile_derivations import SRAM_MACRO_KB
    from vlsr.spec import parse_bytes

    for tier in tiers:
        regions, active = tier.get("regions", 0), tier.get("active_banks_per_region", 0)
        if tier.get("attachment") != "on_die" or not regions or count >= regions:
            continue
        macro = SRAM_MACRO_KB * 1024
        macros = int(parse_bytes(tier["size"]) // macro)
        tier.update(regions=count, active_banks_per_region=regions * active // count, size=f"{macros // count * count * SRAM_MACRO_KB}KiB")


def _with(chip, count, wired=True):
    edits = {k: v for k, v in chip.design_edits.items() if k != "arrays_in_use"}
    return replace(chip, design_edits={**edits, "array_count": count, "arrays_wired": count if wired else None})


def _key(chip, model, batch, context, phase):
    return chip.hash, str(model), int(batch), int(context), phase


def _idle_watts(chip, model, batch, context, phase, installed, used) -> float:
    """Leakage of the arrays and vector lanes left idle, and the clock their gates cannot stop."""
    from vlsr.array_design import BASE, mesh
    from vlsr.chipspec.runner import hardware_spec

    if installed == used:
        return 0.0
    everything, part = (hardware_spec(_with(chip, n), model, batch, context, phase) for n in (installed, used))
    leak = [sum(unit.leakage_w or 0.0 for unit in hw.compute) for hw in (everything, part)]
    matrix = next(unit for unit in everything.compute if unit.kind == "systolic")
    shape = tuple((chip.design_edits.get("array_design") or {}).get("shape") or BASE)
    ungated = 1.0
    if "arrays" in (chip.design_edits.get("power") or {}).get("clock_gating", ""):
        import json
        from vlsr.chipspec.runner import HERE
        gate = json.loads((HERE / "data/power_modes.json").read_text())["array_clock_gating"]
        ungated = 1 - gate["gateable_fraction"] * (1 - gate["gated_fj_per_cycle"] / gate["enabled_fj_per_cycle"])
    clock = sum(mesh(fmt, shape)["idle_pj_per_cycle"] for fmt in ("int8", "bf16")) * matrix.freq_ghz * 1e-3
    return max(0.0, leak[0] - leak[1]) + (installed - used) * clock * ungated


def best(evaluate, chip, model, batch, context, phase, **options):
    """The fastest of the step's rows over ``counts``, with the idle arrays' energy added and ``arrays_in_use`` stated."""
    installed = int(chip.design_edits.get("array_count", 8))
    rows = {}
    for count in counts(installed):
        rows[count] = row = evaluate(_with(chip, count), model, batch, context, phase, **options)
        if count == installed and not row.get("step_time_s") and "mm²" in str(row.get("error")):
            return row                  # the die does not hold the arrays that are installed

    def ok(row):
        return bool(row.get("feasible") and row.get("step_time_s"))

    base, wired = evaluate(_with(chip, installed, False), model, batch, context, phase, **options), True
    if ok(base) and (not ok(rows[installed]) or base["step_time_s"] < rows[installed]["step_time_s"]):
        rows[installed], wired = base, False
    ran = {count: row for count, row in rows.items() if ok(row)}
    if not ran:
        return rows[installed]
    used = min(ran, key=lambda count: (ran[count]["step_time_s"], count))
    row = dict(ran[used])
    watts = _idle_watts(chip, model, batch, context, phase, installed, used)
    if watts and row.get("energy_j_per_token"):
        extra = watts / row["tokens_per_s"]
        row["energy_j_per_token"] += extra
        parts = dict(row.get("energy_j_per_token_by_component") or {})
        row["energy_j_per_token_by_component"] = {**parts, "static:idle_arrays": extra}
    row.update(arrays_in_use=used, arrays_installed=installed, idle_arrays_w=watts, chip=chip.name, spec_hash=chip.hash,
               tokens_per_s_by_arrays={count: r.get("tokens_per_s") for count, r in rows.items()})
    _chosen[_key(chip, model, batch, context, phase)] = used, wired or used != installed
    while len(_chosen) > 64:
        _chosen.popitem(last=False)
    return row


def chosen(chip, model, batch, context, phase):
    """The chip as the last evaluation of this point used it, for a report that reads the hardware beside the step."""
    from pathlib import Path

    for ref in (model, Path(str(model)).expanduser().resolve()):
        if (found := _chosen.get(_key(chip, ref, batch, context, phase))) is not None:
            return _with(chip, *found)
    return _with(chip, int(chip.design_edits.get("array_count", 8)))

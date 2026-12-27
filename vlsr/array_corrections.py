"""Opt-in corrections written into the matrix array's compiled record (vlsr/accuracy.py: weight_load, array_drain, array_glitches, expert_weights)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from functools import lru_cache

from vlsr import accuracy
from vlsr._resources import resource_path

# Format -> (block measured with and without cell delays, how its glitch energy is carried over)
GLITCH_BLOCK = {"int8": ("g32", "added"), "bf16": ("fp8", "ratio")}
# Of the transitions gate-level simulation adds to the 156.2 a clock the INT8 multiplier and adder need, the share SPICE keeps when partial swings count at
# their size: (273.7 - 156.2) / (439.0 - 156.2). One weight, 8 clocks, no wires.
SPICE_SHARE = (273.7 - 156.2) / (439.0 - 156.2)

# Slow over typical period. ``slow`` is what the bus was sized with (vlsr/bus_clock.py). Our FreePDK45 low-threshold cards give 1.95 for an inverter at fanout 4,
# 0.99 V and 125 C against 1.1 V and 25 C; 2.02 at 0.95 V. ``slow_library``: our routed INT8 block, 7.41 against 2.12 ns. NanGate45's slow library (0.95 V, 125 C) slows a
# lone inverter 3.1 times and a full adder 3.4: its transistors are slower to begin with (22.1 ps against 11.5, typical) and have a higher threshold, so
# they lose more. The two are different transistors, not different corners.
CORNER = {"slow": 1.92, "slow_library": 7.41 / 2.12}


# Slow-corner periods of blocks routed against NanGate45's slow and fast libraries together (repro/circuit_corner/mc_route.sh, docs/results/one_corner.md), ns.
# ``library``: today's pipelines. ``library_deeper``: one more register in the bf16 multiply-add and in the vector lane's, faster adders in both, casts with one register
# a stage (6.21 ns; CVFPU's take 7.96). The lane's divider takes 6.40.
# sram: the 4 KiB macro's typical 1.953 ns times its access delay at slow devices, 0.9 V and 125 C over typical (sram_corner.py).
LIBRARY_NS = {"library": {"int8": 7.41, "bf16": 8.35, "lane": 10.77}, "library_deeper": {"int8": 6.08, "bf16": 6.79, "lane": 6.65}}
SRAM_FACTOR = {"library": 1149 / 480, "library_deeper": 1149 / 480}
# What the deeper pipelines cost, over today's: the two routed 2 x 2 bf16 blocks and the two routed lanes. A fourth clock a row lengthens the bf16 drain by its rows.
# The lane is a third of a lane's cells and a quarter of its clock energy; the divider and integer unit are as they were.
# INT8 routed for the slow library is 9% larger (10% for the dot-product tile) at the same energy.
DEEPER = {"int8": {"area": 26337 / 24213, "idle": 1.0, "mac": 1.0, "clocks_per_row": 0},
          "bf16": {"area": 26353 / 23306, "idle": 4.14 / 2.92, "mac": 7.35 / 7.02, "clocks_per_row": 1},
          "lane": {"area": 1.031, "idle": 1.084}}


def corner_factor():
    """Slow over typical period of the SRAM macros, and of every block where one factor is stated for the die."""
    name = accuracy.choice("corner")
    return SRAM_FACTOR[name] if name in SRAM_FACTOR else CORNER.get(name, 1.0)


# Reads of one tensor come back from HBM out of order. Until they are in order they wait: as many bytes as the controller of each channel keeps in flight,
# 128 requests (what the stored Ramulator runs queue) of 32 bytes. Every channel refreshes at the same moment here. The arrays then run on what the
# buffer holds, and wait when it is empty (accuracy.hbm_refresh_gap; docs/results/array_rtl.md). The buffer takes HBM's full rate in and gives it out, more ports than SRAM macros of
# this capacity have, so it is priced in flip-flops at the routed arrays' density. Latches would take about half.
CHANNELS_PER_STACK, REQUESTS, REQUEST_BYTES = 32, 128, 32


def stream_buffer(stacks):
    """Bytes, area, leakage and energy per weight byte (one write, one read) of the reorder buffer."""
    from vlsr.backends import openroad
    block = next(b for b in openroad.block_library()["blocks"] if b["format"] == "int8")
    real, size = block["measured"]["real"], stacks * CHANNELS_PER_STACK * REQUESTS * REQUEST_BYTES
    if accuracy.choice("hbm_refresh_gap") == "counted_512k":
        size *= 2
    cells = 8 * size * block["assembly"]["edge_register_area_um2"] / 1e6
    return {"bytes": size, "cell_mm2": cells, "area_mm2": cells * block["core_area_um2"] / block["cell_area_um2"],
            "leakage_w": real["leakage_w"] * cells / (block["cell_area_um2"] / 1e6), "pj_per_byte": 2 * real["weight_shift_pj_per_write"]}


@lru_cache(maxsize=1)
def _blocks():
    return json.loads(resource_path("data", "number_formats", "nangate45_format_blocks.json").read_text())["blocks"]


def glitch_pj(fmt, pj_per_mac):
    """Glitch energy of one multiply-add. The INT8 block is the same Gemmini-shaped cell, so its difference is added. Ours has no bf16 run
    with delays: the E4M3 cell's ratio is borrowed. Cell delays only, no wire delays, in Icarus: a glitch narrower than a gate's own
    delay is dropped, and wires could add or absorb some."""
    name, how = GLITCH_BLOCK[fmt]
    still, moving = _blocks()[name]["pj_per_mac"], _blocks()[name]["pj_per_mac_with_glitches"]
    extra = moving - still if how == "added" else pj_per_mac * (moving / still - 1)
    return extra * (SPICE_SHARE if accuracy.choice("array_glitches") == "spice" else 1.0)


@lru_cache(maxsize=1)
def _zeros():
    return json.loads(resource_path("data", "number_formats", "int8_zeros.json").read_text())["cells"]["g32"]


def zeros_factor(data):
    """(switching, glitches) of an INT8 multiply-add with these activations over one without zeros, both from the cell the glitches were measured on."""
    now, was = _zeros()[data], _zeros()["no_zeros"]
    still, moving = "pj_per_mac", "pj_per_mac_with_glitches"
    return now[still] / was[still], (now[moving] - now[still]) / (was[moving] - was[still])


def _edit(p, hbm_stacks):
    m = p["compute"][0]
    if m["kind"] != "systolic":
        return p
    if basis := accuracy.choice("array_drain"):
        m["fold_drain_basis"] = basis
    if load := accuracy.choice("weight_load"):
        from vlsr.weight_arrival import edit_profile
        p = edit_profile(p, load)
    if accuracy.choice("expert_weights"):
        from vlsr.ir import FORMAT_BITS
        held = stream_buffer(hbm_stacks)
        m["area_mm2"] += held["area_mm2"]
        p["logic_area_estimate_mm2"] += held["area_mm2"]
        m["leakage_w"] += held["leakage_w"]
        for field in ("stationary_write_energy_pj", "weight_load_pj_per_pe"):       # every weight from HBM passes it
            m[field] = {f: v + held["pj_per_byte"] * FORMAT_BITS[f] / 8 for f, v in m[field].items()}
        m["assumptions"]["stream_buffer"] = (f"Derived: {held['bytes'] // 1024} KiB of registers put HBM reads back in order for the arrays, "
                                             f"{held['area_mm2']:.1f} mm2, not laid out (vlsr/array_corrections.py).")
    if accuracy.choice("array_feeding"):
        from vlsr.array_feeding import edit_profile as feed
        p = feed(p)
    if data := accuracy.choice("int8_zeros"):
        m["energy_pj_per_mac"] = {f: v * (zeros_factor(data)[0] if f == "int8" else 1.0) for f, v in m["energy_pj_per_mac"].items()}
    if accuracy.choice("array_glitches"):
        extra = {f: glitch_pj(f, v) for f, v in m["energy_pj_per_mac"].items() if f in GLITCH_BLOCK}
        if accuracy.choice("weight_load") == "dot_tiles" and "int8" in extra:
            from vlsr.weight_arrival import DOT_TILE       # its adder tree has no register in front of it
            extra["int8"] = DOT_TILE["glitch_pj"] * (SPICE_SHARE if accuracy.choice("array_glitches") == "spice" else 1.0)
        if data := accuracy.choice("int8_zeros"):
            extra["int8"] = extra.get("int8", 0.0) * zeros_factor(data)[1]
        m["energy_pj_per_mac"] = {f: v + extra.get(f, 0.0) for f, v in m["energy_pj_per_mac"].items()}
        m["assumptions"]["energy_pj_per_mac"] = (m["assumptions"].get("energy_pj_per_mac", "") + " Glitches are added: measured for INT8, "
                                                 "the E4M3 cell's ratio for bf16 (vlsr/array_corrections.py).").strip()
    return p


@contextmanager
def installed(hbm_stacks=2):
    import vlsr.logic as logic
    from vlsr.backends import openroad
    saved, slower = (logic.logic_profile, openroad.matrix_mesh, logic.vector_bank), corner_factor()
    logic.logic_profile = lambda *a, **k: _edit(saved[0](*a, **k), hbm_stacks)
    periods = LIBRARY_NS.get(accuracy.choice("corner"))
    feeding = accuracy.choice("array_feeding")
    if periods or slower != 1 or feeding:                  # every routed period; energies stay typical
        deeper = DEEPER if accuracy.choice("corner") == "library_deeper" else None

        def mesh(*a, **k):
            row = dict(saved[1](*a, **k))
            row["fmax_ghz"] = 1 / periods[row["format"]] if periods else row["fmax_ghz"] / slower
            if feeding:
                from vlsr.array_feeding import period_ratio
                row["fmax_ghz"] /= period_ratio(row["rows"])
            if deeper:
                more = deeper[row["format"]]
                for key, by in (("area_mm2", "area"), ("area_mm2_cells", "area"), ("leakage_w", "area"), ("idle_pj_per_cycle", "idle"), ("energy_pj_per_mac", "mac")):
                    row[key] *= more[by]
                row["fill_drain_cycles"] += more["clocks_per_row"] * row["rows"]
            return row

        def bank(*a, **k):
            row, source = saved[2](*a, **k)
            row = {**row, "certified_period_ps": periods["lane"] * 1e3 if periods else row["certified_period_ps"] * slower}
            if deeper:
                for key, by in (("core_area_um2", "area"), ("cell_area_um2", "area"), ("leakage_w", "area"), ("idle_pj_per_cycle", "idle")):
                    row[key] = row[key] * deeper["lane"][by]
            return row, source
        openroad.matrix_mesh, logic.vector_bank = mesh, bank
    try:
        yield
    finally:
        logic.logic_profile, openroad.matrix_mesh, logic.vector_bank = saved

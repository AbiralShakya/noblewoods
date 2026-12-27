"""Corrections to the engine, each a named option.

    accuracy: {weight_load: skewed, array_drain: by_format}

``accuracy: corrected`` turns on every one that applies; ``{use: corrected, corner: library}`` does and then changes one, and ``{use: corrected, corner: null}`` leaves one out.
Leaving the section out, or leaving a name out of it, gives the engine's defaults. An option whose default has changed keeps the old behaviour under a name of its own
(``clock_search: halving``).
``OPTIONS`` says what each one corrects; docs/results/engine_fixes.md gives the evidence and the effect.

A choice is read once, while the hardware is compiled, and written into the record it changes (a compute unit, a DRAM timing
record, a link). Everything after that, caches included, sees it as part of the hardware.
"""
from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from threading import RLock
from typing import Any, Dict, Mapping, Optional

# name: (choices, what it corrects, where the evidence is)
OPTIONS: Dict[str, tuple] = {
    "corner": (("slow", "slow_library", "library", "library_deeper"),
               "One process corner for the whole die. Arrays, vector lanes and SRAM are clocked at typical periods while the bus is sized "
               "for the slow corner. slow: 1.92 times the period, the factor the bus was sized with (our SPICE). slow_library: 3.5 "
               "times, the routed INT8 block in NanGate45's own slow library. library: each block's own period, routed against that library's slow and fast "
               "corners. library_deeper: the same with one more register in the bf16 multiply-add and the vector lane, and their cost.",
               "vlsr/array_corrections.py, docs/results/one_corner.md"),
    "weight_load": (("together", "skewed", "dot_tiles"),
                    "How a broadcast weight load meets the activation wave. together: the drawn circuit, a row's weights "
                    "written in all columns in one clock, which spaces tiles by columns + rows per clock. skewed: delay "
                    "registers that keep today's spacing, with their area, energy and leakage. dot_tiles: INT8 in routed 8x8 dot-product "
                    "tiles that take a new set of weights at once, bf16 skewed.",
                    "vlsr/weight_arrival.py, vlsr/derivations/weight_load_sim.py"),
    "array_drain": (("by_format",),
                    "Fill and drain of the matrix array in every mapper from its own format: 224 clocks for the bf16 mesh, "
                    "whose multiplier-adder is three clocks deep, not 126.", "vlsr/mappers/systolic.py"),
    "hbm_timing": (("ramulator", "ramulator_gap_2"),
                   "HBM4 service from Ramulator 2.1's own HBM4 model, simulated and stored, in place of the closed form. In a chip file: "
                   "memory.hbm.timing. ramulator has reads from different stack IDs 3 clocks apart, the standard's minimum; "
                   "ramulator_gap_2 has 2, which a published part meets.", "vlsr/backends/ramulator_data/hbm4.json, "
                   "physical/ramulator/hbm4_sweep.py"),
    "hbm_row_limits": (("per_pseudochannel",),
                       "tRRD and tFAW bind each pseudochannel on its own, as JEDEC and Ramulator have them; the row command bus "
                       "the two share is counted instead.", "vlsr/hbm_accuracy.py, physical/ramulator/hbm4_groups.py"),
    "hbm_pages": (("shared",),
                  "Consecutive stripes of one object in a pseudochannel share a 1 KiB page: one activation a page, not one a "
                  "256-byte stripe.", "vlsr/hbm_accuracy.py"),
    "hbm_objects": (("contiguous",),
                    "Reads of an object longer than two pages in each pseudochannel alternate bank groups like a stream, not at "
                    "random.", "vlsr/hbm_accuracy.py"),
    "hbm_controller_energy": (("by_activation",),
                              "The controller energy of a gather splits into a part per burst and a part per opened row. The measured "
                              "trace opened a row for every burst.", "vlsr/presets/fabric/controller_characterization.yaml"),
    "hbm_bank_groups": (("stack_id_gap_2", "stack_id_gap_3"),
                        "HBM4 with two bank groups of eight banks in each stack ID (JESD270-4A), 12 dice high. The number is tCCDR in "
                        "clocks, the gap between reads from different stack IDs.", "vlsr/hbm_accuracy.py, docs/results/engine_fixes.md"),
    "hbm_refresh_gap": (("counted", "counted_512k"),
                        "Products that stream weights from HBM wait when all channels refresh and the stream buffer runs dry. The HBM's share of its "
                        "pins already pays for refresh, but a kernel limited by the arrays or the bus never saw the gap. counted: behind the 256 KiB "
                        "buffer of expert_weights. counted_512k: behind twice that, in the area, leakage and energy too. Needs expert_weights.",
                        "vlsr/hbm_accuracy.py, docs/results/array_rtl.md"),
    "hbm_data": (("zeros", "hbm2_pattern", "h200"),
                 "What the bits of the HBM are. Left out: random data, the static transfer plus what random data add on an H200 (0.58 pJ a bit inside the stack, 0.21 at its pins, which our link "
                 "pays). zeros: all-zero data, which is what the currents were measured with and what this engine charged until 23 December 2026. hbm2_pattern: the source's ratio from HBM2 chips. "
                 "h200: all that the memory power of an H200 rises by, a third of which no part explains.", "vlsr/dram_published_energy.py, docs/studies/circuits.md"),
    "hbm_standby": (("per_stack", "per_channel", "per_channel_high"),
                    "Standby of an HBM stack from the memory power three idle H200s report (35 to 45 W for six HBM3E stacks), not from a model's current. "
                    "per_stack: an HBM4 stack idles like an HBM3E one, 6.1 W and refresh. per_channel: twice the channels, twice the power, 12.2 W. "
                    "per_channel_high: 14.4 W, from the hungriest board.", "vlsr/dram_published_energy.py, docs/results/one_corner.md"),
    "hbm_phy": (("intel4", "soi32", "soi45"),
                "The circuits that serialize, clock and sample 8 Gb/s a wire at the die edge, charged on every bit that crosses. The engine charges the wire and its driver "
                "only. intel4: 0.5 pJ a bit, an HBM3 PHY measured at 7.2 Gb/s. soi32: 1.4, a measured 12 Gb/s parallel link in 32 nm. soi45: 5.3, a "
                "measured 10 Gb/s silicon-interposer link in 45 nm over 4 cm, ten times our reach.", "vlsr/hbm_phy.py, docs/results/one_corner.md"),
    "expert_weights": (("streamed",),
                       "The chosen experts' weights go from HBM into the arrays while the products run. Today they are fetched whole "
                       "first, into storage the die does not have (320 MB a layer at 16 users). The buffer that puts HBM's replies "
                       "back in order is in the area, leakage and energy.", "vlsr/array_corrections.py, workloads/builders.py"),
    "expert_tokens": (("distribution", "busiest_rank"),
                      "How many tokens each touched expert gets. Left out: all the rounded average. An array takes at least its loading time for a tile, so the time of an "
                      "expert is a maximum and the average is not enough. distribution: the binomial number that independent tokens give. busiest_rank: the same on one chip; where "
                      "experts are dealt over chips, the chip with the most tokens, which the others wait for.",
                      "workloads/expert_routing.py, docs/results/expert_tokens.md"),
    "sum_readback": (("counted",),
                     "A partial sum can be read back only after it has left the array and been written: 3 clocks a row for BF16, 1 for "
                     "INT8, and 2 more. Folds of one block wait for it unless other blocks or separate sums fill the time.",
                     "vlsr/mappers/sum_readback.py, docs/results/attention_rtl.md (RTL of one array)"),
    "sram_clock": (("array",),
                   "On-die SRAM serves one read or write a port each array clock (318.7 MHz), not each 500 MHz clock of its own with a "
                   "crossing nobody charges.", "vlsr/fabric.py"),
    "sram_bitline": (("drawn", "sensed"),
                     "The macros' bit lines with their metal and the drains of the cells on them, which OpenRAM's netlist leaves out. drawn: the macro as OpenRAM lays it out, whole swing: "
                     "16.9 pJ for a 64-bit read, not 7.7, and 2.5 ns a cycle, not 2.0. sensed: the same loads, the word line closed after 0.2 V, as other macros do: 6.7.",
                     "vlsr/sram_bitline.py, docs/studies/circuits.md"),
    "sram_leakage": (("high_threshold", "low_power_40nm"),
                     "Held SRAM leaks 11,034 pW a bit here (general-purpose transistors, 1.0 V, 50 C); macros published for low leakage at 65 to 14 nm, 5 to 840. high_threshold: our cell with "
                     "the kit's high-threshold transistors, 3,018 pW with the periphery as it is, half the read current, written at -0.1 V; it reads in every corner. low_power_40nm: 328 pW and 454 MHz, a measured "
                     "32 KiB macro in a low-power process.", "vlsr/sram_cell.py, docs/studies/circuits.md"),
    "sram_cell": (("wide", "wide_1v1"),
                  "A 6T cell that can be read in every corner. OpenRAM's cell fails about 190 of 18 MiB's bits with fast n, slow p transistors at 85 C. Both widen the "
                  "pull-downs from 205 to 300 nm, 7% more cell. wide: 1.0 V, level shifters into 1.1 V logic, spare rows for writes in the cold slow-n corner. wide_1v1: "
                  "one 1.1 V supply, no shifters and no spares, more energy and leakage.", "vlsr/sram_cell.py, repro/circuit_corner/sram_assist.py"),
    "fused_stages": (("in_series",),
                     "A product fused with element work (a gate, a softmax): the products' own SRAM traffic runs beside the array, and the "
                     "vector lanes start when it is done. Without it every read of the kernel ends before any compute starts.",
                     "vlsr/derivations/fused_stage_sim.py, docs/results/fused_stages.md"),
    "int8_zeros": (("quarter_zeros", "half_zeros", "three_quarters_zeros", "half_relu", "three_quarters_relu"),
                   "The activations have no zeros, as in most language models. The INT8 cell was simulated again with a share of them zero, at random or cut as a ReLU cuts them.",
                   "data/number_formats/int8_zeros.json, docs/results/tpu_v1_power.md"),
    "array_glitches": (("counted", "spice"),
                       "Switching of the multiplier-adders before they settle, which the routed blocks' zero-delay activity leaves "
                       "out. INT8 is our measurement with cell delays; bf16 borrows the ratio of our E4M3 cell. spice keeps 42% of "
                       "it: gate-level simulation turns partial swings into full ones.",
                       "data/number_formats/nangate45_format_blocks.json, vlsr/array_corrections.py"),
    "array_feeding": (("laid_out",),
                      "What feeding an array costs beside its cells and its loader: the triangle of registers that skews the activations, the registers and selects at the sums' SRAM, and "
                      "the period of a laid-out slice with all of it, as a ratio to the 64-row one. Measured on INT8 slices of 64 and 128 rows, extended to the array's width and to bf16.",
                      "vlsr/array_feeding.py, docs/results/array_layout.md"),
    "bus_repeaters": (("coupled",),
                      "Controller-to-bank bus repeaters sized to close at the slow corner while both neighbours switch the other way.",
                      "vlsr/bus_clock.py, vlsr/stack/steps/_wire_spice.py (ngspice)"),
    "bus_cross_section": (("m8", "m8_m10", "asap7_m9"),
                          "The bus must cross the die edge where the HBM controllers sit: at most half the tracks of these layers on one "
                          "die side. asap7_m9 is for 7 nm: 0.16 um wires at 0.32 um pitch; with bus_edge a 5 nm chip may borrow it.", "vlsr/fabric_routes.py"),
    "bus_edge": (("outline", "stacks"),
                 "Where the bus starts at the die's edge. Left out: along one whole side, at a scaled node of the 45 nm die before it shrank. outline: one whole side of the die as it is. "
                 "stacks: under the memory stacks and out of the ends of their controllers, on each side that carries one. Needs bus_cross_section. Not in corrected, whose stored results are older.",
                 "vlsr/bus_edge.py, docs/results/edge_wires.md"),
    "clock_search": (("fine", "halving"),
                     "How a die over its power or junction limit finds its clock. fine, the default since engine behaviour 9: the fastest clock that meets the limit, to 1/128 of the "
                     "rated one. halving: half the clock, then a quarter, as before; a design 1% over lost half its speed. Boards with a stated limit always solved their clock.",
                     "vlsr/thermal.py, docs/results/clock_search.md"),
    "power_gate_breakeven": (("by_node",),
                             "At 7 nm, the break-even time of the array power gate solved for ASAP7 at 27 C (5.9 us), not the 45 nm one.",
                             "data/techpacks/asap7.yaml, lever.power_gate_header.sram.TT_0.7V_27C"),
    "node_chain": (("from_7nm", "asap5"),
                   "5 and 3 nm reached from the routed 7 nm blocks and not by the rule from 45 nm all the way, which makes a 5 nm SRAM 1.6 times as large as a 7 nm one, with a "
                   "tenth of its leakage. asap5: the same at 5 nm with ASAP5's logic area, 0.366 of ASAP7's by our own synthesis and not 0.54 as published.", "vlsr/node_scaling.py, docs/studies/circuits.md"),
    "node_sram_energy": (("published",),
                         "SRAM energy at 7 nm from Google's table (8 KB: 10 pJ at 45 nm, 7.5 at 7 nm), not from sqrt(area) V^2, which is "
                         "about six times lower.", "vlsr/node_scaling.py"),
    "package_wires": (("solved",),
                      "Lanes on an interposer or package solved as coupled lossy lines, with time of flight, reflections and an eye that "
                      "must stay open, in place of the Elmore delay.", "vlsr/package_lines.py"),
    "nvlink5_latency": (("fitted",),
                        "Collective latency of the 72-GPU domain fitted on two GB200 measurements, not carried over from four A100s.",
                        "vlsr/rack.py, data/rack/gb200_allreduce.json"),
    "switch_chips": (("published",),
                     "18 NVLink 5 switch chips for 72 GPUs, as NVIDIA states, not 41 derived from the older chip's ports. Their power "
                     "stays an assumption.", "data/rack/components.yaml"),
    "copper_loss": (("by_length",),
                    "Copper lanes in a rack priced at the loss of a cable of the rack's own length at the rate of the switch's lanes, not at "
                    "15 dB for every link.", "vlsr/rack.py, data/rack/components.yaml"),
    "optics": (("measured_ring", "modulation_amplitude"),
               "measured_ring: a measured ring's loss at its bias point and heater, and the clocking and digital energy an engine built from "
               "parts leaves out. modulation_amplitude: the same, and the receiver's sensitivity, stated as optical modulation amplitude, is met "
               "by the distance between the modulator's outer levels and not by the laser's steady power.", "vlsr/optical_link.py"),
    "bond_heat": (("measured",),
                  "Heat resistance of the layer between bonded dies as measured: 8.0 mm2K/W for 50 um microbumps with underfill, 0.95 for "
                  "a hybrid bond. The engine uses 5.0 for both.", "vlsr/bond_heat.py"),
}
NETWORK = ("nvlink5_latency", "switch_chips", "copper_loss", "optics")          # read while a rack is priced, after the chip is simulated
HBM = ("hbm_timing", "hbm_row_limits", "hbm_pages", "hbm_objects", "hbm_controller_energy", "hbm_bank_groups", "hbm_refresh_gap")
# One evaluation at a time in a process: a chip's corrections replace functions of the engine while it runs, and a second thread would correct them again. Run several in processes.
TURN = RLock()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=TURN._at_fork_reinit)          # a child forked while another thread had its turn starts free


def alone(function):
    """The function, holding this process's turn."""
    @wraps(function)
    def held(*args, **kwargs):
        with TURN:
            return function(*args, **kwargs)
    return held


_active: ContextVar[Mapping[str, str]] = ContextVar("accuracy_options", default={})


# ``accuracy: corrected``: every correction that has evidence and applies to one chip with a systolic array beside HBM. A chip file without them is priced
# with ideal hardware in each of these places. By node, since a wire and a cell belong to one. The bit line is ``drawn``, since area, leakage and period are those of the macro as
# drawn; ``sensed`` is a better macro nobody here has laid out. HBM needs no word: random data are what it is priced with.
_CORRECTED = {"corner": "slow", "sram_clock": "array", "weight_load": "skewed", "expert_weights": "streamed", "array_drain": "by_format", "array_glitches": "spice",
              "hbm_controller_energy": "by_activation", "bus_repeaters": "coupled", "package_wires": "solved", "fused_stages": "in_series", "sum_readback": "counted",
              "hbm_refresh_gap": "counted"}
_CORRECTED_AT = {45: {"bus_cross_section": "m8_m10", "sram_bitline": "drawn"}, 7: {"bus_cross_section": "asap7_m9", "node_sram_energy": "published", "power_gate_breakeven": "by_node"}}


def corrected(node_nm: Any = 45) -> Dict[str, str]:
    return {**_CORRECTED, **_CORRECTED_AT.get(node_nm, {})}


def node_of(spec: Mapping[str, Any]) -> int:
    """The node a chip file names: ``nangate45`` and nothing are 45, ``asap7`` is 7."""
    import re
    digits = re.findall(r"\d+", str((spec.get("process") or {}).get("node") or 45))
    return int(digits[-1]) if digits else 45


def ideal(spec: Mapping[str, Any]) -> Dict[str, str]:
    """The corrections a chip file leaves out, each with what is ideal without it."""
    stated = check(spec.get("accuracy"), node_nm=node_of(spec))
    out = {name: OPTIONS[name][1] for name in corrected(node_of(spec)) if name not in stated}
    if stated.get("hbm_data") == "zeros":                  # the one choice that takes a correction out again
        out["hbm_data"] = OPTIONS["hbm_data"][1]
    return out


def check(options: Any, node_nm: Any = 45) -> Dict[str, str]:
    """The stated options, or ValueError naming what is allowed. ``corrected``, or ``use: corrected`` among others that then win, stands for all of ``corrected()``."""
    if options is None:
        return {}
    if options == "corrected":
        return corrected(node_nm)
    if isinstance(options, Mapping) and "use" in options:
        if options["use"] != "corrected":
            raise ValueError(f"accuracy.use: {options['use']!r} (supported: corrected)")
        own = check({k: v for k, v in options.items() if k != "use"})
        return {**{k: v for k, v in corrected(node_nm).items() if options.get(k, v) is not None}, **own}          # null takes one correction out
    if not isinstance(options, Mapping):
        raise ValueError("accuracy: give corrected, or a mapping of option to choice")
    for name, value in options.items():
        if name not in OPTIONS:
            raise ValueError(f"accuracy.{name}: unknown option (supported: {', '.join(OPTIONS)})")
        if value is not None and value not in OPTIONS[name][0]:
            raise ValueError(f"accuracy.{name}: {value!r} (supported: {', '.join(OPTIONS[name][0])})")
    return {name: value for name, value in options.items() if value is not None}


def choice(name: str) -> Optional[str]:
    """What the running evaluation asked for, or None for today's behaviour."""
    return _active.get().get(name)


def network_of(chip: Any) -> Dict[str, str]:
    """The network options a chip file states (a path or a mapping); a preset's name states none."""
    from vlsr import api
    data, _ = api._read(chip)
    stated = (data or {}).get("accuracy") if data is not None and api._is_chip_spec(data) else None
    return {name: value for name, value in check(stated, node_of(data or {})).items() if name in NETWORK}


@contextmanager
def network(chip: Any):
    """A chip file's network options, for the rack its chips stand in. What the caller already asked for wins."""
    asked = _active.get()
    token = _active.set({**network_of(chip), **asked})
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def scope(options: Optional[Mapping[str, str]], *, hbm_stacks: int = 2):
    """``hbm_stacks`` sizes the reorder buffer of ``expert_weights``."""
    with TURN:
        token = _active.set(check(options))
        try:
            if any(choice(name) for name in ("weight_load", "array_drain", "array_glitches", "int8_zeros", "expert_weights", "corner")):
                from vlsr.array_corrections import installed
            else:
                installed = nullcontext
            if choice("package_wires"):
                from vlsr.package_lines import installed as solved_lines
            else:
                solved_lines = nullcontext
            with installed(**({"hbm_stacks": hbm_stacks} if installed is not nullcontext else {})), solved_lines():
                yield
        finally:
            _active.reset(token)

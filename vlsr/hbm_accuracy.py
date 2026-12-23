"""Opt-in corrections to the HBM read model (vlsr/accuracy.py, names starting ``hbm_``).

What each one is, and the rule or number behind it:

* ``hbm_row_limits``: JESD238A Table 93 and JESD270-4A Table 108 give tRRD and tFAW to a pseudochannel, and Ramulator 2.1 applies both at
  that level for HBM3 and HBM4 (python/ramulator/dram/hbm3.py and hbm4.py, level="PseudoChannel"). The engine multiplied them by two. What
  the pair does share is the row command bus: 1.5 clocks for an ACT and 0.5 for a PRE (command_cycles in the same files).
* ``hbm_pages`` and ``hbm_objects``: addresses that follow one another fill a page before they leave it, and the next page is in another
  bank group. That is how the engine already prices a stream; a 3 MiB expert is a stream 24 KiB long in each of 128 pseudochannels.
* ``hbm_timing``: the share of the pins' time that carries data comes from Ramulator 2.1's HBM4 model (the ``rows`` of
  vlsr/backends/ramulator_data/hbm4.json: stock row timings, 128 requests queued, our page mapping), looked up by how many bytes in a row one
  pseudochannel reads and by the share of reads. It brings the two-group device with it. The closed form stays as the fast path. The stored runs are
  8 Gb/s pins and twelve 32 Gibit dice; another pin rate, height or die is run in the installed Ramulator and kept (vlsr/hbm4_live.py).
* ``hbm_bank_groups``: two groups of eight banks in each stack ID; tCCDS 2 clocks, tCCDL max(4 clocks, 2.5 ns); tCCDR, between stack IDs,
  tCCDS + 1 clock or tCCDS + 2: SPIRE-HBM, IEEE CAL 25(2) 2026, doi 10.1109/LCA.2026.3705360, quoting JESD270-4A. A real part meets
  tCCDR = 2 clocks up to 9.4 Gb/s: Samsung, ISSCC 2026 15.6, doi 10.1109/ISSCC49663.2026.11409139. 12 dice high: 3 stack IDs; tRFCab 450 ns
  with 24 Gb dice and 490 ns with 32 Gb, every 3,900 ns (JESD270-4A Table 108 as Ramulator's hbm4.py transcribes it). Read here in those two, not in the
  standard itself.

How far the closed form is from the table: docs/results/engine_fixes.md.
"""
from __future__ import annotations

import copy
import json
import math
from functools import lru_cache

ROW_BUS_CLOCKS = 1.5 + 0.5
GROUPS, BANKS = 2, 8                            # in each stack ID, four dice
TCCD_S_CLOCKS, TCCD_L_CLOCKS, TCCD_L_NS = 2, 4, 2.5
DICE = 12
TREFI_NS = 3900.0
TRFC_NS = {24: {4: 360.0, 8: 410.0, 12: 450.0, 16: 490.0}, 32: {4: 400.0, 8: 450.0, 12: 490.0, 16: 530.0}}      # by Gibit a die, then dice
GAPS = {"stack_id_gap_2": 2, "stack_id_gap_3": 3, "ramulator": 3, "ramulator_gap_2": 2}
SMALLEST_RUN = 256                                      # bytes a pseudochannel; below it a lone transfer is latency, not a rate


def column_cadence_ns(short, long, gap, groups, stack_ids):
    """Least time per read burst: stay in one stack ID, or alternate between them, whichever is quicker."""
    stay = max(short, long / groups)
    alternate = max(((groups - 1) * short + gap) / groups, long / (groups * stack_ids))
    return min(stay, alternate) if stack_ids > 1 else stay


def apply(memory, choices, dice=None):
    """Write the chosen corrections into one HBM tier's compiled record. ``dice``: how many the tier states, 12 where it states none."""
    record = memory.get("dram_timing")
    if not choices or not record or not str(record["technology"]).startswith("hbm"):
        return
    record = memory["dram_timing"] = copy.deepcopy(record)
    record["accuracy"] = dict(choices)
    if "hbm_timing" in choices and "hbm_bank_groups" in choices:
        raise ValueError("accuracy: hbm_timing already has the two-group device; leave hbm_bank_groups out")
    if kind := choices.get("hbm_timing") or choices.get("hbm_bank_groups"):
        if record["technology"] != "hbm4":
            raise ValueError("accuracy.hbm_timing and hbm_bank_groups: the two-group organization is HBM4's")
        capacity = record["instance_capacity_bytes"] or 0
        dice = dice or DICE
        die_gibit = capacity * 8 / dice / (1 << 30)
        if dice not in TRFC_NS.get(die_gibit, ()):
            raise ValueError(f"accuracy: two-group HBM4 is given for 4, 8, 12 or 16 dice of 24 or 32 Gibit a stack; this one holds {capacity / (1 << 30):g} GiB in {dice}")
        stack_ids = dice // 4
        clock, t = record["clock_ns"], record["timings_ns"]
        t["tCCD_S"] = TCCD_S_CLOCKS * clock
        t["tCCD_L"] = math.ceil(max(TCCD_L_CLOCKS * clock, TCCD_L_NS) / clock - 1e-9) * clock
        t["tCCD_write_S"], t["tCCD_write_L"] = t["tCCD_S"], t["tCCD_L"]
        t["tRFC_all"], t["tREFI"] = TRFC_NS[die_gibit][dice], TREFI_NS
        org = record["organization"]
        org["bank_groups"], org["banks_per_pseudochannel"] = GROUPS * stack_ids, GROUPS * stack_ids * BANKS
        if "modeled_rows_per_bank_from_capacity" in org:
            org["modeled_rows_per_bank_from_capacity"] = record["instance_capacity_bytes"] / (
                org["page_bytes"] * org["pseudochannels_per_instance"] * org["banks_per_pseudochannel"])
        if "tREFI_bank_command" in t:
            t["tREFI_bank_command"] = TREFI_NS / org["banks_per_pseudochannel"]
        record["column_cadence_ns"] = {
            "read": column_cadence_ns(t["tCCD_S"], t["tCCD_L"], GAPS[kind] * clock, GROUPS, stack_ids),
            "write": column_cadence_ns(t["tCCD_S"], t["tCCD_L"], t["tCCD_S"], GROUPS, stack_ids)}
        memory["assumptions"]["dram_timing.bank_groups"] = (
            f"{stack_ids} stack IDs of {GROUPS} bank groups of {BANKS} banks, reads from different stack IDs {GAPS[kind]} clocks apart "
            "(vlsr/hbm_accuracy.py); array timings are still this engine's budgets.")
    if "hbm_refresh_gap" in choices:
        from vlsr import accuracy, array_corrections
        if accuracy.choice("expert_weights") != "streamed":
            raise ValueError("accuracy.hbm_refresh_gap: the gap is measured behind the stream buffer of expert_weights: streamed; state that too")
        record["refresh_gap"] = {"tRFC_ns": record["timings_ns"]["tRFC_all"], "tREFI_ns": record["timings_ns"]["tREFI"], "refill_ns": REFILL_NS,
                                 "buffer_bytes": array_corrections.stream_buffer(round(memory["capacity_bytes"] / record["instance_capacity_bytes"]))["bytes"]}
    if "hbm_timing" in choices:
        from vlsr import hbm4_live
        device = (round(record["pin_rate_gbps"] * 1000), dice, int(die_gibit))
        stored = device == hbm4_live.STORED
        found = shares(GAPS[kind]) if stored else curves(hbm4_live.rows(*device, GAPS[kind]))
        record["accuracy"]["hbm_pages"] = "shared"          # the runs open whole pages; energy counts the same openings
        record["simulated"] = {"reads": found[0], "mix": found[1], "refresh_blocked_fraction": TRFC_NS[die_gibit][dice] / TREFI_NS}
        memory["assumptions"]["dram_timing.simulated"] = (
            "Share of the pins' time that carries data: Ramulator 2.1, HBM4_8000Mbps row timings (its own guesses at vendor values), 128 requests queued "
            + ("(vlsr/backends/ramulator_data/hbm4.json)." if stored else
               f"(run on this computer for {device[0] / 1000:g} Gb/s and {dice} dice of {device[2]} Gibit, row timings held in ns; vlsr/hbm4_live.py)."))


# Bytes on their way from HBM hold a place in the buffer but cannot be used yet: 100 ns of latency and 32 KiB tiles' worth of service (the array in RTL,
# repro/architecture_review/array_rtl.py).
REFILL_NS = 130.0


def refresh_wait_s(gap, read_bytes, seconds, service_s):
    """Seconds a kernel of ``seconds`` waits for HBM's refreshes beyond what its stream buffer covers. None where HBM is the limit already: its share of the
    pins has refresh in it."""
    if not read_bytes or not seconds or service_s >= seconds * (1 - gap["tRFC_ns"] / gap["tREFI_ns"]):
        return 0.0
    covered = max(0.0, gap["buffer_bytes"] / (read_bytes / seconds) * 1e9 - gap["refill_ns"])
    return seconds * max(0.0, gap["tRFC_ns"] - covered) / gap["tREFI_ns"]


def row_bus_ns(record):
    """Row commands of every pseudochannel on the channel's one row bus, per activation of each."""
    return ROW_BUS_CLOCKS * record["clock_ns"] * record["organization"]["pseudochannels_per_channel"]


def on(record, name):
    return name in record.get("accuracy", ())


def runs(record, channel_run_bursts, rows):
    """Bursts of ``rows`` contiguous objects in one pseudochannel, as whole runs: {length: copies}."""
    total = sum(n * copies for n, copies in channel_run_bursts.items())
    stripes = sum(channel_run_bursts.values())
    rows = max(1, int(rows))
    if stripes <= rows:
        return channel_run_bursts
    length, extra = divmod(total, rows)
    return {n: c for n, c in ((length + 1, extra), (length, rows - extra)) if n and c}


@lru_cache(maxsize=None)
def table():
    from vlsr.backends import ramulator
    return json.loads(ramulator._data_root().joinpath("hbm4.json").read_text())


@lru_cache(maxsize=None)
def shares(gap, timing="ramulator", mapping="page", queue=128):
    """([bytes in a row, share] of reads, [share of reads, share relative to a read stream]) from the stored runs."""
    return curves([r for r in table()["rows"] if (r["timing"], r["tccdr"], r["mapping"], r["queue"]) == (timing, gap, mapping, queue)])


def curves(found):
    """The two lines of ``shares`` through one device's runs."""
    rows = {r["pattern"]: r["share"] for r in found}
    reads = sorted((int(name[5:]), share) for name, share in rows.items() if name.startswith("runs_"))
    longest = 4 * reads[-1][0]                               # the endless stream, four experts' worth
    mix = sorted((int(name[4:]) / 100, share / rows["read"]) for name, share in rows.items() if name.startswith("mix_"))
    return [*reads, (longest, rows["read"])], [(0.0, rows["write"] / rows["read"]), *mix, (1.0, 1.0)]


def _between(points, x):
    if x <= points[0][0]:
        return points[0][1]
    for (left, low), (right, high) in zip(points, points[1:]):
        if x <= right:
            return low + (high - low) * (x - left) / (right - left)
    return points[-1][1]


def simulated_share(record, pieces, read_fraction, refresh_blocked):
    """Share of the pins for ``pieces``, (bytes in a row, bytes in all) in one pseudochannel; None where the closed form stays."""
    found = record.get("simulated")
    if not found or sum(size for _, size in pieces) < SMALLEST_RUN:
        return None
    reads = [(math.log2(run), share) for run, share in found["reads"]]
    if len(pieces) == 1:
        run_share = _between(reads, math.log2(max(pieces[0][0], 1)))
    else:
        time = sum(size / _between(reads, math.log2(max(run, 1))) for run, size in pieces if size)
        run_share = sum(size for _, size in pieces) / time
    share = run_share * _between(found["mix"], read_fraction)
    return share * (1 - refresh_blocked) / (1 - found["refresh_blocked_fraction"])      # the same unless the refresh rate was changed


def endless_share(record, read_fraction):
    """A stream with no end, for callers that state none."""
    return record["simulated"]["reads"][-1][1] * _between(record["simulated"]["mix"], read_fraction)

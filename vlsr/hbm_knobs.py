"""HBM memory-system knobs (docs/results/hbm_service_rate.md). Defaults reproduce the stored numbers.

* column spacing: "design_budget" (default: the controller's generic 4-command-clock tCCD_S budget,
  presets/memory/dram_timing.yaml command_budget_cycles) or "jedec_hbm3" (2 clocks: JESD238A Table 93's HBM3 tCCD_S,
  applied to HBM4 because HBM4's value is not in our sources), set on the installed timing record.
* controller slice: "litedram_1x" (default: the routed LiteDRAM slice, one 32 B burst per 0.5 GHz cycle) or
  "2x_burst" (two bursts per controller cycle). The 2x slice is an ESTIMATE from the characterized one: the burst
  datapath doubled, command scheduling and control shared; the datapath share of the slice is taken as one half
  (assumption, not characterized), so area and standby x 1.5 and per-burst activity unchanged (the same bits move)."""

COLUMN_SPACING = ("design_budget", "jedec_hbm3")
CONTROLLER_SLICES = ("litedram_1x", "2x_burst")
JEDEC_HBM3_TCCD_S_CLOCKS = 2
DATAPATH_SHARE = 0.5


def apply_column_spacing(record, kind, path):
    """A copy of a DRAM timing record with tCCD_S (and its write twin) at 2 of the record's clocks."""
    if kind not in COLUMN_SPACING:
        raise ValueError(f"{path}: choose one of {', '.join(COLUMN_SPACING)}")
    import copy
    record = copy.deepcopy(record)
    t = JEDEC_HBM3_TCCD_S_CLOCKS * record["clock_ns"]
    record["timings_ns"]["tCCD_S"] = t
    if "tCCD_write_S" in record["timings_ns"]:
        record["timings_ns"]["tCCD_write_S"] = t
    record["column_spacing"] = (f"jedec_hbm3: tCCD_S = {JEDEC_HBM3_TCCD_S_CLOCKS} clocks = {t:g} ns (JEDEC JESD238A "
                                "Table 93, HBM3's value applied to HBM4: HBM4's is not in our sources)")
    return record


def widen_controller_slice(pipe, kind, path):
    if kind not in CONTROLLER_SLICES:
        raise ValueError(f"{path}: choose one of {', '.join(CONTROLLER_SLICES)}")
    pipe = dict(pipe)
    from vlsr.dram_timing import BITS_PER_BYTE
    burst_bytes = pipe.get("controller_burst_bytes") or 32
    import math
    one = math.ceil(burst_bytes * BITS_PER_BYTE / pipe["burst_port_bits"]) / pipe["clock_ghz"]
    scale = 1 + DATAPATH_SHARE
    pipe["burst_interval_ns"] = one / 2
    for k in ("area_mm2", "standby_w"):
        if k in pipe:
            pipe[k] = pipe[k] * scale
    statement = (f"ESTIMATE: two bursts per controller cycle ({one / 2:g} ns per 32 B burst); burst datapath doubled, "
                      f"command scheduling and control shared; datapath taken as {DATAPATH_SHARE:.0%} of the routed "
                      f"LiteDRAM slice (assumption), so area and standby x {scale:g}, per-burst activity unchanged.")
    return pipe, statement

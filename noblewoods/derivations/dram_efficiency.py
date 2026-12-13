"""DRAM bandwidth efficiencies, HBM idle power and the SeDRAM (3D DRAM) stand-ins, derived and validated.

The constants
-------------
The DRAM levels of the presets carry one scalar each for ``stream_efficiency`` (0.907, one H100
blog measurement reused for every HBM), ``random_access_efficiency`` (0.539, one Ramulator gather
point at 2048 B rows), ``leakage_w`` (2.78 W per HBM3 stack, an earlier Ayna table) and, for the 3D
tile's SeDRAM die, LPDDR5X stand-ins for everything but the bandwidth (stream 0.887, random 0.847,
3.043 pJ/bit, 0.154 W).

What this module does
---------------------
1. Bandwidth fraction vs access pattern from the cached Ramulator 2.1 tables
   (``noblewoods/backends/ramulator_data``), in three variants:

   * ``raw``: Ramulator's simulated fraction (its controller: FR-FCFS, 128-entry queues, MOP4CLXOR);
   * ``anchored``: the backend's H200 anchor (HBM3/HBM3E: a 2-point fit to measured H200 STREAM read
     and copy, Ramulator only gives the read-fraction trend between them);
   * ``measured``: the cross-GPU mean of measured HBM streaming fractions at each read fraction
     (A100, H100, H200; :data:`MEASURED_YAML`), piecewise linear in read fraction, with random
     access = that stream fraction x Ramulator's gather/stream ratio for the row's per-channel chunk.

   Every variant is validated on held-out GPUs (:func:`validate_stream`: leave-one-chip-out for
   ``measured``, H200 in-sample for ``anchored``) and the Ramulator gather/stream ratio on the
   A100 ``memory_gather`` cases (:func:`validate_gather`).
2. HBM idle power: Ayna's closed form vs H200 measured idle memory power (:func:`hbm_idle`).
3. SeDRAM: bandwidth fractions of its organization (one bank per 128 Mb channel, 128-bit data path at
   266 MHz, Wang et al. Electronics 2023) from LPDDR5 core timings in closed form
   (:func:`sedram_efficiency`); array energy from the measured SeDRAM IDD4 energy plus an activation
   term decomposed out of the Ramulator/DRAMPower/Ayna tables (:func:`sedram_energy`); idle power
   bracket (:func:`sedram_idle`).

``python -m noblewoods.derivations.dram_efficiency`` writes ``data/derivations/dram_efficiency.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

from typing import Any, Dict, List, Optional, Sequence, Tuple

from noblewoods._resources import RESOURCE_ROOT, resource_path

import yaml

from noblewoods.backends import ramulator as ram

REPO = Path(__file__).resolve().parents[2]
TABLE_DIR = REPO / "noblewoods" / "backends" / "ramulator_data"
MEASURED_YAML = resource_path("data", "derivations", "dram_measured_bandwidth.yaml")
JSON_PATH = REPO / "data" / "derivations" / "dram_efficiency.json"

HBM_TECHS = ("hbm2", "hbm2e", "hbm3", "hbm3e")
VARIANTS = ("raw", "anchored", "measured")
RECOMMENDED = "measured"           # for HBM (the only technologies with measurements); raw for the rest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    if path.is_relative_to(RESOURCE_ROOT):
        return str(path.relative_to(RESOURCE_ROOT))
    return str(path.relative_to(REPO))


# --------------------------------------------------------------------------------------
# Measured GPU streaming bandwidth (validation set)
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _measured_yaml() -> Dict[str, Any]:
    return yaml.safe_load(MEASURED_YAML.read_text())


@lru_cache(maxsize=None)
def measured_points() -> Tuple[Dict[str, Any], ...]:
    """Every measured HBM streaming fraction: chip, technology, read fraction, fraction of peak, use."""
    y = _measured_yaml()
    pts: List[Dict[str, Any]] = []
    # H200 (Ayna artifact): STREAM read (3 GPUs), copy and write (unit 1); 4.8 TB/s peak.
    h = ram.h200_measured()
    peak = h["data"]["h200_peak"]["bytes_per_s"]
    src = "noblewoods/backends/ramulator_data/h200_hbm3e_measured.json"
    pts.append(dict(chip="H200", technology="hbm3e", read_fraction=1.0, fraction=h["read_fraction_of_peak"],
                    use=True, source=f"{src} units[].read_GBps (mean of 3 GPUs) / 4.8 TB/s"))
    pts.append(dict(chip="H200", technology="hbm3e", read_fraction=0.5, fraction=h["copy_fraction_of_peak"],
                    use=True, source=f"{src} unit1_other_kernels.copy_rand / 4.8 TB/s"))
    w = h["data"]["unit1_other_kernels"]["write_const_00"]["bw_sustained_GBps"] * 1e9 / peak
    pts.append(dict(chip="H200", technology="hbm3e", read_fraction=0.0, fraction=w, use=True,
                    source=f"{src} unit1_other_kernels.write_const_00 / 4.8 TB/s"))
    # A100 PCIe CUDA-event measurement.
    rec = y["a100_pcie"]
    for cid, c in rec["stream_cases"].items():
        m = c["bytes_per_s"]
        pts.append(dict(chip=rec["chip"], technology=rec["technology"], read_fraction=c["read_fraction"],
                        fraction=m / rec["peak_bytes_per_s"], use=c["use"], why_not_used=c.get("why_not_used"),
                        source=f"{rec['source']} {cid} (CUDA-event median) / 1935 GB/s"))
    # Third-party: BabelStream A100 SXM4, Kempner STREAM H100, brian.biz H100.
    rec = y["babelstream_a100_sxm4"]
    for k, c in rec["kernels"].items():
        pts.append(dict(chip=rec["chip"], technology=rec["technology"], read_fraction=c["read_fraction"],
                        fraction=c["mbytes_per_s"] * 1e6 / rec["peak_bytes_per_s"], use=c["use"],
                        why_not_used=c.get("why_not_used"), source=f"BabelStream #137 A100-SXM4 {k}: {c['quote']}"))
    rec = y["kempner_h100_stream"]
    for k, c in rec["kernels"].items():
        pts.append(dict(chip=rec["chip"], technology=rec["technology"], read_fraction=c["read_fraction"],
                        fraction=c["percent_of_peak"] / 100, use=c["use"], source=f"Kempner STREAM H100 {k}: {c['quote']}"))
    rec = y["brian_biz_h100"]
    for k, c in rec["kernels"].items():
        pts.append(dict(chip=rec["chip"], technology=rec["technology"], read_fraction=c["read_fraction"],
                        fraction=c["fraction_of_peak"], use=c["use"], why_not_used=c.get("why_not_used"),
                        source=f"brian.biz/h100: {c['quote']}"))
    return tuple(pts)


def _rf_key(rf: float) -> float:
    return round(rf, 6)


def measured_stream(read_fraction: float, exclude_chip: Optional[str] = None) -> Dict[str, Any]:
    """Cross-GPU measured streaming fraction at ``read_fraction``.

    At each measured read fraction: the mean over chips of each chip's mean (so a chip with more
    kernels does not weigh more); between them, linear in read fraction; outside the measured range
    the nearest end (flagged ``extrapolated``)."""
    by_rf: Dict[float, Dict[str, List[float]]] = {}
    for p in measured_points():
        if not p["use"] or p["read_fraction"] is None or p["chip"] == exclude_chip:
            continue
        by_rf.setdefault(_rf_key(p["read_fraction"]), {}).setdefault(p["chip"], []).append(p["fraction"])
    grid = sorted((rf, sum(sum(v) / len(v) for v in chips.values()) / len(chips), sorted(chips))
                  for rf, chips in by_rf.items())
    xs = [g[0] for g in grid]
    x = _rf_key(read_fraction)
    if x <= xs[0] or x >= xs[-1]:
        g = grid[0] if x <= xs[0] else grid[-1]
        return {"fraction": g[1], "chips": g[2], "extrapolated": not math.isclose(x, g[0]), "grid": grid}
    for rf, v, chips in grid:
        if math.isclose(rf, x):
            return {"fraction": v, "chips": chips, "extrapolated": False, "grid": grid}
    i = max(k for k in range(len(xs)) if xs[k] < x)
    (x0, v0, c0), (x1, v1, c1) = grid[i], grid[i + 1]
    return {"fraction": v0 + (x - x0) / (x1 - x0) * (v1 - v0), "chips": sorted(set(c0) | set(c1)),
            "extrapolated": False, "grid": grid}


# --------------------------------------------------------------------------------------
# Ramulator variants
# --------------------------------------------------------------------------------------

def raw_stream(technology: str, read_fraction: float) -> Optional[float]:
    """Ramulator's simulated fraction (None below the simulated read fractions, 0.5)."""
    if read_fraction < 0.5:
        return None
    pat = "stream_read" if read_fraction == 1.0 else "stream_rw"
    return ram.access_profile(technology, pat, read_fraction=read_fraction)["simulated_fraction"]


def raw_gather(technology: str, chunk_bytes: float) -> float:
    return ram.access_profile(technology, "gather", row_bytes=max(float(chunk_bytes), 64.0))["simulated_fraction"]


def anchored_stream(technology: str, read_fraction: float) -> Optional[float]:
    """The backend's H200 anchor. HBM3/HBM3E: ramulator.access_profile itself. HBM2/HBM2E (not anchored
    in the backend): the same H200 measured/simulated factor applied to their own simulated fraction,
    to test whether the anchor transfers across technologies."""
    if read_fraction < 0.5:
        return None
    if technology in ("hbm3", "hbm3e"):
        pat = "stream_read" if read_fraction == 1.0 else "stream_rw"
        return ram.access_profile(technology, pat, read_fraction=read_fraction)["bandwidth_fraction"]
    factor, _ = ram._anchor_factor(ram.load_table("hbm3"), read_fraction, None)
    return raw_stream(technology, read_fraction) * factor


def gather_ratio(technology: str, chunk_bytes: float) -> float:
    """Ramulator gather(per-channel chunk) / Ramulator stream read: the random-access penalty."""
    return raw_gather(technology, chunk_bytes) / raw_stream(technology, 1.0)


def stream_efficiency(technology: str, read_fraction: float, variant: str = RECOMMENDED) -> float:
    if technology == "sedram":
        return sedram_efficiency()["stream"](read_fraction)
    if variant == "measured" and technology in HBM_TECHS:
        return measured_stream(read_fraction)["fraction"]
    if variant == "anchored" and technology in HBM_TECHS:
        v = anchored_stream(technology, read_fraction)
    else:
        v = raw_stream(technology, read_fraction)
    if v is None:
        raise KeyError(f"{technology}: no {variant} stream fraction at read fraction {read_fraction} "
                       f"(Ramulator tables simulate 0.5..1.0)")
    return v


def random_access_efficiency(technology: str, row_bytes: float, channel_interleave_bytes: float,
                             variant: str = RECOMMENDED) -> float:
    """Fraction of peak for gathers of ``row_bytes`` rows; a row is split over channels at
    ``channel_interleave_bytes``, so the per-channel chunk min(row, interleave) sets the penalty."""
    chunk = min(float(row_bytes), float(channel_interleave_bytes))
    if technology == "sedram":
        return sedram_efficiency()["gather"](chunk)
    if variant == "raw" or technology not in HBM_TECHS:
        return raw_gather(technology, chunk)
    return stream_efficiency(technology, 1.0, variant) * gather_ratio(technology, chunk)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------

def _err(pred: Optional[float], meas: float) -> Optional[float]:
    return None if pred is None else pred / meas - 1


def _summ(errs: Sequence[Optional[float]]) -> Dict[str, Any]:
    e = [abs(x) for x in errs if x is not None]
    return {"n": len(e), "mean_abs": sum(e) / len(e) if e else None, "max_abs": max(e) if e else None}


def validate_stream() -> Dict[str, Any]:
    """Every measured point vs raw / anchored / measured (leave-one-chip-out). Ramulator runs the
    technology of the measured chip (H200 HBM3E -> hbm3 table)."""
    rows = []
    for p in measured_points():
        rf = p["read_fraction"]
        tech = "hbm3" if p["technology"] == "hbm3e" else p["technology"]
        rfs = [1.0, 0.5] if rf is None else [rf]          # unknown kernel: report both ends
        for r in rfs:
            loo = measured_stream(r, exclude_chip=p["chip"])
            row = {"chip": p["chip"], "technology": p["technology"], "read_fraction": rf, "evaluated_at_rf": r,
                   "measured": p["fraction"], "use": p["use"], "source": p["source"],
                   "raw": raw_stream(tech, r), "anchored": anchored_stream(tech, r),
                   "anchored_in_sample": p["chip"] == "H200",
                   "measured_loo": loo["fraction"], "measured_loo_extrapolated": loo["extrapolated"]}
            for v in ("raw", "anchored", "measured_loo"):
                row[f"err_{v}"] = _err(row[v], p["fraction"])
            rows.append(row)
    used = [r for r in rows if r["use"]]
    summary = {
        "raw": _summ([r["err_raw"] for r in used]),
        "anchored_held_out": _summ([r["err_anchored"] for r in used if not r["anchored_in_sample"]]),
        "measured_loo": _summ([r["err_measured_loo"] for r in used if not r["measured_loo_extrapolated"]]),
        "measured_loo_incl_extrapolated": _summ([r["err_measured_loo"] for r in used]),
    }
    return {"rows": rows, "summary": summary}


def validate_gather(interleaves: Sequence[int] = (256, 512, 1024, 2048, 4096)) -> Dict[str, Any]:
    """A100 PCIe memory_gather (torch.index_select, random rows of a 4 GiB table, then a sequential
    write of the gathered rows) vs measured copy x Ramulator hbm2e gather/stream ratio.

    The kernel launches one 32-thread block per row; below ~1 KB rows its rate is constant in rows/s,
    i.e. bound by block issue, not by DRAM (``row_rate``), so only rows >= 1 KB test the DRAM model.
    A100's channel interleave is not published: the ratio is evaluated at several per-channel chunks."""
    rec = _measured_yaml()["a100_pcie"]
    copy = rec["stream_cases"]["memory_stream.copy.hbm.4294967296B"]["bytes_per_s"] / rec["peak_bytes_per_s"]
    loo_copy = measured_stream(0.5, exclude_chip="A100")["fraction"]
    rows = []
    for cid, case in rec["gather_cases"].items():
        seconds = case["median_s"]
        frac = case["bytes"] / seconds / rec["peak_bytes_per_s"]  # gathered read + output write
        rows.append({"case": cid, "row_bytes": case["row_bytes"], "fraction_of_peak": frac,
                     "rows_per_s": case["rows"] / seconds, "vs_measured_copy": frac / copy})
    issue_rate = max(r["rows_per_s"] for r in rows if r["row_bytes"] <= 256)   # plateau of the small rows
    for r in rows:
        r["issue_bound"] = r["rows_per_s"] >= 0.9 * issue_rate
        r["ratio_pred"] = {}
        r["err_measured_copy_x_ratio"] = {}
        r["err_loo_copy_x_ratio"] = {}
        for il in interleaves:
            ratio = gather_ratio("hbm2e", min(r["row_bytes"], il))
            r["ratio_pred"][il] = ratio
            r["err_measured_copy_x_ratio"][il] = copy * ratio / r["fraction_of_peak"] - 1
            r["err_loo_copy_x_ratio"][il] = loo_copy * ratio / r["fraction_of_peak"] - 1
        r["err_raw_gather"] = {il: raw_gather("hbm2e", min(r["row_bytes"], il)) / r["fraction_of_peak"] - 1
                               for il in interleaves}
    dram = [r for r in rows if not r["issue_bound"] and r["row_bytes"] >= 1024]
    summ = {il: _summ([r["err_measured_copy_x_ratio"][il] for r in dram]) for il in interleaves}
    summ_loo = {il: _summ([r["err_loo_copy_x_ratio"][il] for r in dram]) for il in interleaves}
    summ_raw = {il: _summ([r["err_raw_gather"][il] for r in dram]) for il in interleaves}
    # Nsight Compute DRAM bytes: bytes the A100 reads from DRAM per gathered row (minus the index).
    dram_bytes_per_row = {}
    for case in rec["gather_cases"].values():
        if "dram_bytes_read" in case:
            dram_bytes_per_row[case["row_bytes"]] = (case["dram_bytes_read"] - case["index_bytes"]) / case["rows"]
    return {"measured_copy_fraction": copy, "loo_copy_fraction": loo_copy, "rows": rows,
            "block_issue_rate_rows_per_s": issue_rate,
            "dram_bound_cases": [r["case"] for r in dram],
            "summary_measured_copy_x_ratio": summ, "summary_loo_copy_x_ratio": summ_loo,
            "summary_raw_gather": summ_raw,
            "a100_dram_read_bytes_per_row_ncu": dram_bytes_per_row,
            "note": (f"rows <= 512 B run at a constant {issue_rate:.3g} rows/s (one 32-thread block per row): "
                     "issue-bound, no DRAM information. Nsight Compute: the A100 reads 64 B from DRAM per random "
                     "row of 16-64 B (a 64 B random-read granule, not the 32 B sector)")}


# --------------------------------------------------------------------------------------
# HBM idle power
# --------------------------------------------------------------------------------------

def hbm_idle() -> Dict[str, Any]:
    """Ayna idle (precharged standby + refresh, VDD only) vs H200 measured idle memory power."""
    tab = ram.load_table("hbm3")
    per_ch = tab["idle"]["idle_w_per_channel"]
    standby = tab["results"][0]["p_precharged_standby_w_per_channel"]
    ch_per_stack = tab["definition"]["stack_channels"]
    h = ram.h200_measured()["data"]
    stacks = h["h200_peak"]["pseudo_channels"] // (2 * ch_per_stack)
    idles = [u["idle_W"] for u in h["units"]]
    meas = sum(idles) / len(idles) / stacks
    model = per_ch * ch_per_stack
    refresh_share = (per_ch - standby) / per_ch
    e2 = ram.load_table("hbm2e")
    return {
        "measured_w_per_stack": meas, "measured_range_w_per_stack": [min(idles) / stacks, max(idles) / stacks],
        "h200_stacks": stacks, "measured_units_w": idles,
        "ayna_w_per_stack": model, "ayna_w_per_channel": per_ch, "ayna_err_vs_measured": model / meas - 1,
        "ayna_standby_w_per_channel": standby, "ayna_refresh_share": refresh_share,
        "ayna_2x_refresh_w_per_stack": (per_ch + (per_ch - standby)) * ch_per_stack,
        "preset_w_per_stack": 2.78, "preset_err_vs_measured": 2.78 / meas - 1,
        "gap_w_per_stack": meas - model,
        "hbm2e_ayna_w_per_channel": e2["idle"]["idle_w_per_channel"],
        "hbm2e_ayna_w_per_stack": e2["idle"]["idle_w_per_channel"] * e2["definition"]["stack_channels"],
        "missing_in_model": [
            "VDDQ standby (DRAM-side PHY receivers, clock/strobe while not powered down): Ayna's idle closed form is VDD only",
            "VPP (word-line pump) standby: not in Ayna's current set",
            "GPU-side memory controller/PHY if nvidia-smi's memory rail includes it (scope undocumented)",
            "refresh at temperature explains at most the refresh share: doubling refresh adds "
            f"{refresh_share:.1%} (H200 idles cool, so 1x refresh applies)",
        ],
    }


# --------------------------------------------------------------------------------------
# Energy decomposition of the tables (activate vs column access)
# --------------------------------------------------------------------------------------

def _page_bits(tab: Dict[str, Any]) -> int:
    """Bits sensed by one activate: columns x width of the (pseudo-)channel a bank serves (a DDR5 rank
    of x8 devices activates the row in every device of the 32-bit sub-channel)."""
    o = tab["resolved_org"]
    width = o["channel_width"] if tab["definition"]["dram"] == "DDR5" else o["dq"]
    return int(o["column"] * width)


def energy_decomposition(standard: str) -> Dict[str, Any]:
    """Stream-read energy of a table split into activate+precharge per row opened and column read per bit."""
    tab = ram.load_table(standard)
    r = next(x for x in tab["results"] if x["pattern"]["kind"] == "stream_read")
    bits = r["reads_served"] * r["tx_bytes"] * 8
    e = r["energy"]
    if "components_J" in e:              # DRAMPower (LPDDR5X / DDR5)
        c = e["components_J"]
        acts = e["command_counts"].get("ACT2", e["command_counts"].get("ACT"))
        e_act = (c["ACT"] + c["PRE"]) * 1e12
        e_rd = c["RD"] * 1e12
        scope = r["energy_scope"]
    else:                                # Ayna (HBM)
        acts = r["row_misses"] + r["row_conflicts"]
        e_act = e["E_act_pJ"] + e["E_pre_pJ"]
        e_rd = e["E_RD_pJ"]
        scope = r["energy_scope"]
    page = _page_bits(tab)
    return {"standard": standard, "page_bits": page, "activates": acts, "reads": r["reads_served"],
            "bits_per_activate": bits / acts, "pj_per_activate": e_act / acts,
            "pj_per_page_bit": e_act / acts / page, "act_pj_per_bit_in_run": e_act / bits,
            "column_read_pj_per_bit": e_rd / bits, "incremental_pj_per_bit": r["pj_per_bit_incremental"],
            "energy_scope": scope}


# --------------------------------------------------------------------------------------
# SeDRAM
# --------------------------------------------------------------------------------------

# Organization (Wang et al., Electronics 12(5) 1077, 2023, bib:wang2023true, MDPI full text):
#   "Each 128 Mb array block is an independent memory channel with individual control and data
#    signals: row address (RA), bank active (BNKSELb), column address (CA), write control (CASWR),
#    read control (CASRD), and 128-bit read/write data line (RWDL)."
#   "the active/write/read control signals are shared between banks in conventional DRAM, but those of
#    each bank (called 'channel') are independent in SeDRAM"  -> one bank per channel
#   "The write and read clocks are 3.76 ns in period ... 34 GBps/Gb (266 MHz x 128 b x 8)"
#   IDD4: "During the IDD4W/R test, the VDD2 (1.2 v) and VDD1 (2 v) for SeDRAM with a data rate of
#    4266 Mbps and data I/O of 4096 under room temperature achieve 0.88 pJ/b and 0.49 pJ/b,
#    respectively. Even in the worst case, the power efficiency of our proposed SeDRAM is as low as
#    0.88 pJ/b."  IDD4 is page-open burst read/write (no activates), measured "with all VDD balls of
#    the SeDRAM being tested tied together".
SEDRAM = {
    "channel_bits": 128 * 2**20,          # 128 Mb per channel (= one bank)
    "channels_per_gbit": 8,
    "datapath_bits": 128,
    "clock_ns": 3.76,
    "idd4_worst_case_pj_per_bit": 0.88,   # IDD4W/R "0.88 pJ/b and 0.49 pJ/b, respectively"; 0.88 "the worst case"
    "idd4_low_pj_per_bit": 0.49,
    "page_bits_assumed": 16384,           # not published: the LPDDR4/LPDDR5 x16 2 KB page of its LPDDR4/4X array
    "source": ("bib:wang2023true, Electronics 12(5) 1077 (2023): organization Section 2.1 and 2.2.3 (p. 8); IDD4 Section 4.2 (p. 15); https://www.mdpi.com/2079-9292/12/5/1077/pdf sha256 d4b9dacead5c10e3f153e1356448063b2d4295a8298d8f8691ac7715b3c37dfe"),
}


def sedram_timing() -> Dict[str, float]:
    """Array core timings (ns) from the cached LPDDR5 table's resolved timing (Ramulator preset
    LPDDR5_6400, JESD209-5C; the LPDDR4 core values in JESD209-4 are tRCD/tRPpb 18 ns, tRAS 42 ns,
    within 5%); tREFW = 8192 x tREFI."""
    t = ram.load_table("lpddr5")["resolved_timing"]
    ck = t["tCK_ps"] / 1000
    return {"tRCD": t["nRCD"] * ck, "tRP": t["nRP"] * ck, "tRAS": t["nRAS"] * ck, "tRC": t["nRC"] * ck,
            "tRTP": t["nRTP"] * ck, "tWR": t["nWR"] * ck, "tREFI": t["nREFI"] * ck, "tREFW": 8192 * t["nREFI"] * ck}


def sedram_efficiency(page_bits: Optional[int] = None, refresh_multiplier: float = 1.0) -> Dict[str, Any]:
    """Closed-form bandwidth fractions of a one-bank channel (no bank parallelism to hide row cycles).

    A row access of D = ceil(bytes/16) x 3.76 ns of data costs
    T = max(tRAS, tRCD + D + tRTP - tCK) + tRP (reads; writes: tRCD + D + tWR + tRP); a stream reads
    whole pages. Refresh blocks the channel for one row cycle per row per tREFW:
    rows x tRC / tREFW. Mixed read/write streams: time-weighted (harmonic) mean. Assumes the logic die
    keeps every channel busy (independent requests per channel)."""
    t = sedram_timing()
    page = page_bits or SEDRAM["page_bits_assumed"]
    ck = SEDRAM["clock_ns"]
    beat = SEDRAM["datapath_bits"] // 8
    rows = SEDRAM["channel_bits"] // page
    refresh = refresh_multiplier * rows * t["tRC"] / t["tREFW"]

    def row_eff(nbytes: float, write: bool = False) -> float:
        d = math.ceil(nbytes / beat) * ck
        if write:
            tt = t["tRCD"] + d + t["tWR"] + t["tRP"]
        else:
            tt = max(t["tRAS"], t["tRCD"] + d + t["tRTP"] - ck) + t["tRP"]
        return d / tt * (1 - refresh)

    rd, wr = row_eff(page / 8), row_eff(page / 8, write=True)

    def stream(rf: float) -> float:
        return 1.0 / (rf / rd + (1 - rf) / wr)

    def gather(chunk: float) -> float:
        return row_eff(min(chunk, page / 8))

    return {"stream": stream, "gather": gather, "refresh_busy": refresh, "page_bits": page, "timing_ns": t,
            "stream_read": rd, "stream_write": wr}


def sedram_energy(page_bits: Optional[int] = None) -> Dict[str, Any]:
    """SeDRAM energy per bit read = measured IDD4 burst energy (whole device: column path, internal data
    path, the DRAM side of the hybrid-bond interface and background during the burst) + activate/precharge
    (IDD0 terms, not in IDD4) per row opened / bits read per activation.

    Reading of Wang et al., Electronics 12(5) 1077 (2023), Section 4.2, p. 15: the IDD currents are measured
    "with all VDD balls of the SeDRAM being tested tied together", so 0.88 and 0.49 pJ/b are two whole-device
    figures measured across the tied supplies.
    "During the IDD4W/R test ... achieve 0.88 pJ/b and 0.49 pJ/b, respectively" pairs them with IDD4W and
    IDD4R, and "Even in the worst case ... as low as 0.88 pJ/b" makes 0.88 the worst case; which one is the
    read is therefore ambiguous: the burst energy used is 0.88 (the worst case, both directions) and 0.49 is
    the low bracket.

    Activation is amortized at the page-hit rate of the access: a stream on SeDRAM's one-bank channel reads
    every page it opens whole (the closed form of sedram_efficiency), so ACT+PRE is charged per page bit; a
    gather of c bytes per channel opens one page per c bytes. The energy per page bit has two bases in our
    tables: HBM3 Ayna (H200-validated currents) and LPDDR5X DRAMPower (datasheet maxima of an LPDDR-class
    array). The LPDDR5X stand-in's own ACT+PRE per bit in its Ramulator run (0.38 pJ/b) is amortized over
    the 10% of a page its controller read per activation, not over the page a SeDRAM stream reads."""
    page = page_bits or SEDRAM["page_bits_assumed"]
    lp, hb = energy_decomposition("lpddr5x"), energy_decomposition("hbm3")
    act = {"hbm3_ayna": hb["pj_per_page_bit"], "lpddr5x_drampower": lp["pj_per_page_bit"]}
    idd4 = {"worst_case_0.88": SEDRAM["idd4_worst_case_pj_per_bit"], "low_0.49": SEDRAM["idd4_low_pj_per_bit"]}

    def level(act_key: str, chunk_bytes: Optional[float] = None) -> float:
        bits_per_act = page if chunk_bytes is None else min(chunk_bytes * 8, page)
        return act[act_key] * page / bits_per_act

    stream = {f"{i}+{a}": idd4[i] + level(a) for i in idd4 for a in act}
    partial_page = idd4["worst_case_0.88"] + lp["act_pj_per_bit_in_run"]
    link, lvl = idd4["worst_case_0.88"], level("hbm3_ayna")
    return {
        "page_bits": page, "activate_pj_per_page_bit": act, "idd4_pj_per_bit": idd4,
        "stream_total_pj_per_bit": stream,
        "gather_256B_total_pj_per_bit": {f"{i}+{a}": idd4[i] + level(a, 256) for i in idd4 for a in act},
        "partial_page_total_pj_per_bit": partial_page,
        "low": min(stream.values()), "high": max(list(stream.values()) + [partial_page]), "central": link + lvl,
        "wang_vlsi2023_pj_per_bit": 0.66,
        "old_total_pj_per_bit": 3.043 + 0.88,
        "recommended_split": {"sedram_if.energy_pj_per_bit": link, "dram3d.energy_pj_per_bit": lvl},
        "lpddr5x_column_read_pj_per_bit": lp["column_read_pj_per_bit"],
        "lpddr5x_act_pre_pj_per_bit_in_run": lp["act_pj_per_bit_in_run"],
        "lpddr5x_bits_per_activate_in_run": lp["bits_per_activate"],
        "hbm3_column_read_pj_per_bit": hb["column_read_pj_per_bit"],
        "activate_extra_pj_per_bit": lambda chunk: act["hbm3_ayna"] * page * (1 / min(chunk * 8, page) - 1 / page),
    }


def sedram_idle(gbit: float = 64.0) -> Dict[str, Any]:
    """Idle power bracket of a SeDRAM die of ``gbit`` binary Gbit: refresh (scales with cells) plus
    standby (periphery; SeDRAM's simple 266 MHz per-channel periphery has no published IDD2N)."""
    lp = ram.load_table("lpddr5x")
    lp_gbit = lp["resolved_org"]["die_density"] / 1024
    lp_stand = lp["results"][0]["p_precharged_standby_w_per_channel"]
    lp_ref = (lp["idle"]["idle_w_per_channel"] - lp_stand) / lp_gbit
    hb = ram.load_table("hbm3")
    hb_gbit = hb["resolved_org"]["channel_density"] / 1024
    hb_ref = (hb["idle"]["idle_w_per_channel"] - hb["results"][0]["p_precharged_standby_w_per_channel"]) / hb_gbit
    stand = lp_stand / lp_gbit
    return {
        "gbit": gbit,
        "refresh_w_per_gbit": {"lpddr5x_drampower": lp_ref, "hbm3_ayna": hb_ref},
        "standby_w_per_gbit_lpddr5x": stand,
        "floor_w": lp_ref * gbit,
        "lpddr5x_per_gbit_w": (lp_ref + stand) * gbit,
        "high_w_2x_refresh": (2 * hb_ref + stand) * gbit,
        "preset_w": 0.154,
        "preset_note": ("0.154 W = 4 x 0.0386 W counts 4 LPDDR5X channels of 16 Gb for 64 Gb, but the table's "
                        "channel is 8 Gb (LPDDR5_8Gb_x16): ramulator.sedram_level gives 2x that"),
    }


# --------------------------------------------------------------------------------------
# Preset values
# --------------------------------------------------------------------------------------

def preset_values() -> Dict[str, Any]:
    idle = hbm_idle()
    se, se_e, se_i = sedram_efficiency(), sedram_energy(), sedram_idle()
    s1 = measured_stream(1.0)["fraction"]
    s05 = measured_stream(0.5)["fraction"]
    out = {
        "tile_45nm_{2d,25d,3d_hb4um}.yaml memory.hbm (hbm3, 1 stack)": {
            "stream_efficiency": s1, "stream_read_fraction": 1.0,
            "stream_efficiency_at_rf_0.5": s05,
            "random_access_efficiency": random_access_efficiency("hbm3", 2048, 2048),
            "random_row_bytes": 2048, "channel_interleave_bytes": 2048,
            "random_access_efficiency_by_row": {rb: random_access_efficiency("hbm3", rb, rb) for rb in
                                                (64, 128, 256, 512, 1024, 2048, 4096)},
            "leakage_w": idle["measured_w_per_stack"],
            "leakage_w_ayna": idle["ayna_w_per_stack"],
            "energy_pj_per_bit_current_table": energy_decomposition("hbm3")["incremental_pj_per_bit"],
        },
        "google_tpu_v5e.yaml memory.hbm (hbm2e, 16 channels)": {
            "stream_efficiency": s1, "random_access_efficiency": random_access_efficiency("hbm2e", 2048, 2048),
            "leakage_w_ayna": 16 * ram.load_table("hbm2e")["idle"]["idle_w_per_channel"],
            "energy_pj_per_bit_current_table": energy_decomposition("hbm2e")["incremental_pj_per_bit"],
        },
        "tile_45nm_3d_hb4um.yaml memory.dram3d (sedram, 64 Gbit)": {
            "stream_efficiency": se["stream"](1.0), "random_access_efficiency": se["gather"](2048),
            "random_access_efficiency_by_row": {rb: se["gather"](rb) for rb in (32, 64, 128, 256, 512, 1024, 2048)},
            "stream_efficiency_at_rf_0.5": se["stream"](0.5),
            "energy_pj_per_bit": se_e["recommended_split"]["dram3d.energy_pj_per_bit"],
            "sedram_if.energy_pj_per_bit": se_e["recommended_split"]["sedram_if.energy_pj_per_bit"],
            "energy_total_bracket": [se_e["low"], se_e["high"]],
            "leakage_w": se_i["lpddr5x_per_gbit_w"],
            "leakage_w_bracket": [se_i["floor_w"], se_i["high_w_2x_refresh"]],
        },
    }
    return out


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not callable(v)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float):
        return round(x, 6)
    return x


def curves() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tech in ("hbm2", "hbm2e", "hbm3", "hbm3e", "ddr5", "lpddr5", "lpddr5x"):
        rfs = (0.5, 0.75, 0.9, 1.0)
        rows = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
        c = {"stream_raw": {rf: raw_stream(tech, rf) for rf in rfs},
             "gather_raw": {rb: raw_gather(tech, rb) for rb in rows}}
        if tech in HBM_TECHS:
            c["stream_anchored"] = {rf: anchored_stream(tech, rf) for rf in rfs}
            c["stream_measured"] = {rf: measured_stream(rf)["fraction"] for rf in (0.0, 0.5, 2 / 3, 0.75, 0.9, 1.0)}
            c["gather_over_stream_ratio"] = {rb: gather_ratio(tech, rb) for rb in rows}
            c["gather_measured_x_ratio"] = {rb: random_access_efficiency(tech, rb, rb) for rb in rows}
        out[tech] = c
    return out


def build() -> Dict[str, Any]:
    tables = sorted(TABLE_DIR.glob("*.json")) + sorted((TABLE_DIR / "sensitivity").glob("*.json"))
    inputs = [MEASURED_YAML,
              REPO / "noblewoods" / "presets" / "memory" / "ramulator_published.yaml"]
    se = sedram_efficiency()
    return _jsonable({
        "what": "DRAM bandwidth efficiencies vs access pattern, HBM idle power, SeDRAM stand-ins (derived + validated)",
        "code": ["noblewoods/derivations/dram_efficiency.py", "noblewoods/backends/ramulator.py"],
        "recommended_variant": {"hbm": RECOMMENDED, "ddr5/lpddr5/lpddr5x": "raw (no measurements)",
                                "sedram": "closed-form one-bank channel"},
        "preset_values": preset_values(),
        "curves": curves(),
        "validation": {"stream": validate_stream(), "gather_a100_pcie": validate_gather()},
        "hbm_idle": hbm_idle(),
        "energy_decomposition": {s: energy_decomposition(s) for s in ("hbm3", "hbm2e", "lpddr5x", "ddr5")},
        "sedram": {"organization": SEDRAM, "timing_ns": se["timing_ns"], "refresh_busy": se["refresh_busy"],
                   "stream_read": se["stream_read"], "stream_write": se["stream_write"],
                   "energy": sedram_energy(), "idle": sedram_idle(),
                   "sensitivity_page_bits": {pb: {"stream": sedram_efficiency(pb)["stream"](1.0),
                                                  "gather_64B": sedram_efficiency(pb)["gather"](64),
                                                  "gather_2048B": sedram_efficiency(pb)["gather"](2048)}
                                             for pb in (8192, 16384, 32768)},
                   "hot_2x_refresh": {"stream": sedram_efficiency(refresh_multiplier=2)["stream"](1.0)}},
        "provenance": {"tables": {_rel(p): _sha256(p) for p in tables},
                       "inputs": {_rel(p): _sha256(p) for p in inputs}},
    })


def main() -> None:
    res = build()
    JSON_PATH.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"preset_values": res["preset_values"], "stream_summary": res["validation"]["stream"]["summary"]},
                     indent=1))


if __name__ == "__main__":
    main()

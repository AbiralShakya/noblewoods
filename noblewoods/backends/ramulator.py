"""Memory-access backend: DRAM bandwidth efficiency and energy per bit from Ramulator 2.1.

Slot: memory access (``access_efficiency(level, pattern) -> (bandwidth_fraction, pj_per_bit)``),
keyed on ``MemoryLevel.technology`` ("hbm3", "hbm3e", "hbm2", "hbm2e", "ddr5", "lpddr5",
"lpddr5x"). ``emit_memory_level`` writes MemoryLevel fields for presets; ``sedram_level`` does the
same for a hybrid-bonded 3D DRAM ("sedram") scaled from published SeDRAM papers.

Numbers come from cached simulation tables shipped in this package
(``noblewoods/backends/ramulator_data/<standard>.json``, read with importlib.resources), written
by ``physical/ramulator/sweep.py``: Ramulator 2.1 (cycle-level controller + DRAM), HBM energy from
its built-in Ayna model with the currents of Ayna's H200 validation, DDR5/LPDDR5X energy from
DRAMPower 6.3.1 with vendor datasheet currents. ``run=True`` re-simulates a point with the
installed tools instead.

Energy is INCREMENTAL (spec.MemoryLevel.energy_pj_per_bit): energy per bit moved above the idle
state (precharged standby + refresh), whose power is reported separately (``idle_w_per_channel``,
MemoryLevel.leakage_w), so a step costs leakage_w x t + energy_pj_per_bit x bits.

HBM3/HBM3E bandwidth fractions are anchored to measured H200 HBM3E bandwidth (STREAM read 0.942 and
copy 0.829 of the 4.8 TB/s peak); Ramulator supplies only ratios (gather vs stream, the
read-fraction trend). Other standards use the simulated fractions directly.

Off-grid row sizes and read fractions are interpolated between simulated points (log2 in row
size, linear in read fraction) and the result says so, with a leave-one-out error estimate.
Points outside the simulated range raise; nothing falls back to a default.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from noblewoods.spec import parse_bandwidth, parse_bytes

REPO = Path(__file__).resolve().parents[2]
SWEEP = REPO / "physical" / "ramulator" / "sweep.py"

TABLE_STANDARDS = ("hbm3", "hbm2", "hbm2e", "ddr5", "lpddr5", "lpddr5x")
PATTERNS = ("stream_read", "stream_rw", "gather", "mixed")
LOCATIONS = ("on_die", "stacked_3d", "package_25d", "off_package")

# MemoryLevel.technology -> cached table and how its fractions are produced.
TECHNOLOGIES: Dict[str, Dict[str, Any]] = {
    "hbm3": {"table": "hbm3", "hbm": True, "anchor": "h200"},
    "hbm3e": {"table": "hbm3", "hbm": True, "anchor": "h200"},
    "hbm2": {"table": "hbm2", "hbm": True, "anchor": None},
    "hbm2e": {"table": "hbm2e", "hbm": True, "anchor": None},
    "ddr5": {"table": "ddr5", "hbm": False, "anchor": None},
    "lpddr5": {"table": "lpddr5", "hbm": False, "anchor": None},
    "lpddr5x": {"table": "lpddr5x", "hbm": False, "anchor": None},
}

# Published figures (the H200-class HBM3E stack capacity, the SeDRAM papers' data points, the
# pre-design 3D tier) live with their sources in noblewoods/presets/memory/ramulator_published.yaml.
PUBLISHED = ("memory", "ramulator_published.yaml")


@lru_cache(maxsize=None)
def published() -> Dict[str, Any]:
    import yaml

    p = resources.files("noblewoods.presets").joinpath(*PUBLISHED)
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _text(v: Any) -> Any:
    return " ".join(v.split()) if isinstance(v, str) else v


# H200-class HBM3E stack (MemoryLevel.technology "hbm3e"): capacity from the published-figures
# file; channels and channel width are the JESD238 organization of the hbm3 table (as HBM3).
HBM3E_H200_STACK = {
    "capacity_bytes": parse_bytes(published()["hbm3e_h200_stack"]["capacity"]),
    "source": _text(published()["hbm3e_h200_stack"]["source"]),
    "assumptions": {k: _text(v) for k, v in published()["hbm3e_h200_stack"]["assumptions"].items()},
}


# --------------------------------------------------------------------------------------
# Cached tables (package data)
# --------------------------------------------------------------------------------------

def _data_root(data_dir: Optional[str] = None):
    if data_dir:
        return Path(data_dir)
    return resources.files("noblewoods.backends").joinpath("ramulator_data")


@lru_cache(maxsize=None)
def _read_json(data_dir: Optional[str], name: str) -> Dict[str, Any]:
    p = _data_root(data_dir).joinpath(name)
    if not p.is_file():
        raise FileNotFoundError(f"no cached Ramulator table {name} in {_data_root(data_dir)}; run "
                                f"physical/ramulator/sweep.py --out noblewoods/backends/ramulator_data")
    return json.loads(p.read_text())


def load_table(standard: str, data_dir: Optional[str] = None) -> Dict[str, Any]:
    if standard not in TABLE_STANDARDS:
        raise KeyError(f"unknown DRAM table {standard!r}; have {TABLE_STANDARDS}")
    return _read_json(data_dir, f"{standard}.json")


def _technology(technology: str) -> Dict[str, Any]:
    if technology not in TECHNOLOGIES:
        raise KeyError(f"unknown memory technology {technology!r}; have {sorted(TECHNOLOGIES)} "
                       f"(3D DRAM over logic: sedram_level())")
    return TECHNOLOGIES[technology]


# --------------------------------------------------------------------------------------
# Grid lookup and interpolation
# --------------------------------------------------------------------------------------

_Q = ("bandwidth_fraction", "pj_per_bit_incremental", "pj_per_bit_with_idle")


def _results(tab: Dict[str, Any], kind: str) -> List[Dict[str, Any]]:
    return [r for r in tab["results"] if r["pattern"]["kind"] == kind]


def _rf_axis(tab: Dict[str, Any]) -> List[Tuple[float, Dict[str, Any]]]:
    """(read_fraction, result) for the streaming patterns: stream_rw points plus stream_read at 1.0."""
    pts = [(r["pattern"]["read_fraction"], r) for r in _results(tab, "stream_rw")]
    pts += [(1.0, r) for r in _results(tab, "stream_read")]
    return sorted(pts, key=lambda x: x[0])


def _row_axis(tab: Dict[str, Any]) -> List[Tuple[float, Dict[str, Any]]]:
    return sorted(((math.log2(r["pattern"]["row_bytes"]), r) for r in _results(tab, "gather")), key=lambda x: x[0])


def _interp(axis: List[Tuple[float, Dict[str, Any]]], x: float, what: str):
    xs = [a for a, _ in axis]
    for a, r in axis:
        if math.isclose(a, x, abs_tol=1e-9):
            return {q: r.get(q) for q in _Q}, None
    if not xs or x < xs[0] or x > xs[-1]:
        raise KeyError(f"{what}={x:g} is outside the simulated range [{xs[0]:g}, {xs[-1]:g}]; pass run=True")
    i = max(k for k in range(len(xs)) if xs[k] < x)
    (x0, r0), (x1, r1) = axis[i], axis[i + 1]
    w = (x - x0) / (x1 - x0)
    out = {}
    for q in _Q:
        a, b = r0.get(q), r1.get(q)
        out[q] = None if a is None or b is None else a + w * (b - a)
    return out, (x0, x1)


def _loo_error(axis: List[Tuple[float, Dict[str, Any]]], near: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """Leave-one-out: interpolate each interior grid point from its neighbours and compare.

    Returns, per quantity, the max relative error over the whole axis and (with ``near``) over
    the interior grid points that bracket a lookup. The neighbours are twice as far apart as in a
    real lookup, so these over-state the error of interpolating between adjacent points."""
    out: Dict[str, Any] = {"axis_max": {}, "bracket": {}}
    for q in _Q:
        errs = {}
        for k in range(1, len(axis) - 1):
            (x0, r0), (x, r), (x1, r1) = axis[k - 1], axis[k], axis[k + 1]
            if r.get(q) is None or r0.get(q) is None or r1.get(q) is None:
                continue
            w = (x - x0) / (x1 - x0)
            errs[x] = abs((r0[q] + w * (r1[q] - r0[q])) / r[q] - 1)
        out["axis_max"][q] = max(errs.values()) if errs else None
        if near is not None:
            local = [e for x, e in errs.items() if any(math.isclose(x, b) for b in near)]
            out["bracket"][q] = max(local) if local else None
    return out


def _lookup(tab: Dict[str, Any], pattern: str, row_bytes: Optional[float], read_fraction: float) -> Dict[str, Any]:
    """Simulated quantities for one point, interpolated on the grid where needed."""
    interp = None
    if pattern == "stream_read":
        ref = _results(tab, "stream_read")[0]
        vals = {q: ref.get(q) for q in _Q}
    elif pattern == "stream_rw":
        axis = _rf_axis(tab)
        vals, between = _interp(axis, read_fraction, "read_fraction")
        ref = axis[0][1]
        if between:
            interp = {"axis": "read_fraction", "between": list(between),
                      "leave_one_out_rel_error": _loo_error(axis, between)}
    elif pattern == "gather":
        axis = _row_axis(tab)
        vals, between = _interp(axis, math.log2(row_bytes), "log2(row_bytes)")
        ref = axis[0][1]
        if between:
            interp = {"axis": "log2(row_bytes)", "between": [2 ** between[0], 2 ** between[1]],
                      "leave_one_out_rel_error": _loo_error(axis, between)}
    elif pattern == "mixed":
        hits = [r for r in _results(tab, "mixed") if r["pattern"]["row_bytes"] == row_bytes
                and math.isclose(r["pattern"]["read_fraction"], read_fraction)]
        if not hits:
            have = [(r["pattern"]["row_bytes"], r["pattern"]["read_fraction"]) for r in _results(tab, "mixed")]
            raise KeyError(f"mixed: only {have} are simulated (too few points to interpolate); pass run=True")
        ref = hits[0]
        vals = {q: ref.get(q) for q in _Q}
    else:
        raise ValueError(pattern)
    return {"values": vals, "ref": ref, "interpolation": interp}


def _validate_args(pattern: str, row_bytes: Optional[float], read_fraction: float) -> None:
    if pattern not in PATTERNS:
        raise ValueError(f"unknown access pattern {pattern!r}; have {PATTERNS}")
    if pattern in ("gather", "mixed") and row_bytes is None:
        raise ValueError(f"pattern {pattern!r} needs row_bytes")
    if pattern == "stream_read" and read_fraction != 1.0:
        raise ValueError("stream_read is reads only; use stream_rw for a read/write mix")
    if pattern == "stream_rw" and not 0.0 < read_fraction < 1.0:
        raise ValueError("stream_rw needs 0 < read_fraction < 1")
    if pattern == "gather" and read_fraction != 1.0:
        raise ValueError("gather is reads only")


# --------------------------------------------------------------------------------------
# H200 anchor for HBM3/HBM3E fractions
# --------------------------------------------------------------------------------------

def h200_measured(data_dir: Optional[str] = None) -> Dict[str, Any]:
    m = _read_json(data_dir, "h200_hbm3e_measured.json")
    peak = m["h200_peak"]["bytes_per_s"]
    read = sum(u["read_GBps"] for u in m["units"]) / len(m["units"]) * 1e9 / peak
    copy = m["unit1_other_kernels"]["copy_rand"]["bw_sustained_GBps"] * 1e9 / peak
    return {"read_fraction_of_peak": read, "copy_fraction_of_peak": copy, "data": m}


def _anchor_factor(tab: Dict[str, Any], rf: float, data_dir: Optional[str]) -> Tuple[float, str]:
    """Measured/simulated ratio at read fraction rf: 1.0 = STREAM read, 0.5 = copy; between them the
    measured value follows the simulated read-fraction trend (shape from Ramulator, ends measured)."""
    meas = h200_measured(data_dir)
    m1, m05 = meas["read_fraction_of_peak"], meas["copy_fraction_of_peak"]
    if rf < 0.5:
        raise KeyError(f"read_fraction {rf} is below the measured copy point (0.5); no anchor")
    axis = _rf_axis(tab)
    s1 = _interp(axis, 1.0, "read_fraction")[0]["bandwidth_fraction"]
    s05 = _interp(axis, 0.5, "read_fraction")[0]["bandwidth_fraction"]
    s_rf = _interp(axis, rf, "read_fraction")[0]["bandwidth_fraction"]
    m_rf = m1 + (m05 - m1) * (s_rf - s1) / (s05 - s1) if s05 != s1 else m1
    note = (f"anchored to measured H200 HBM3E: read {m1:.3f}, copy {m05:.3f} of peak (3 GPUs, Ayna artifact); "
            f"Ramulator gives the ratio to its own streaming run at this read fraction")
    return m_rf / s_rf, note


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------

def access_profile(technology: str, pattern: str, row_bytes: Optional[float] = None, read_fraction: float = 1.0,
                   channels: Optional[int] = None, *, run: bool = False, requests: int = 200_000,
                   data_dir: Optional[str] = None) -> Dict[str, Any]:
    """Bandwidth fraction and incremental energy per bit of one access pattern on one technology.

    ``row_bytes`` is the bytes of one gathered row *inside one channel* (``channel_chunk_bytes``
    turns a row and a channel interleave into that). Returns a dict with

    - ``bandwidth_fraction``: bytes moved / (time x peak); HBM3/HBM3E anchored to H200 (module doc).
      ``simulated_fraction`` is Ramulator's own number.
    - ``pj_per_bit``: INCREMENTAL energy per bit moved (idle excluded); ``pj_per_bit_with_idle``:
      including idle power at the achieved rate; ``idle_w_per_channel``: standby + refresh.
    - ``io_included``: whether DRAM-side I/O energy is inside the energy (HBM/Ayna yes; DDR5/LPDDR5X no).
    - ``interpolation``: None for a simulated point, else the axis, bracketing points and a
      leave-one-out error estimate.
    - ``source``.
    """
    tech = _technology(technology)
    _validate_args(pattern, row_bytes, read_fraction)
    if run:
        tab = _run_table(tech["table"], pattern, row_bytes, read_fraction, channels or 1, requests, data_dir)
    else:
        tab = load_table(tech["table"], data_dir)
        if channels is not None and channels != tab["sweep_args"]["channels"]:
            raise ValueError(f"cached {tech['table']} table simulates {tab['sweep_args']['channels']} channel(s); "
                             f"pass run=True to simulate {channels}")
    look = _lookup(tab, pattern, row_bytes, read_fraction)
    vals, ref = look["values"], look["ref"]
    sim_fraction = vals["bandwidth_fraction"]
    fraction, anchor_note = sim_fraction, None
    if tech["anchor"] == "h200":
        factor, anchor_note = _anchor_factor(tab, 1.0 if pattern == "gather" else read_fraction, data_dir)
        fraction = sim_fraction * factor
    d = tab["definition"]
    prov = tab["provenance"]
    cc = prov["controller_config"]
    src = (f"Ramulator 2.1 @{prov['ramulator_commit'][:10]} ({d['dram']} org={d['org']} timing={d['timing']}"
           f"{' retimed to ' + str(d['retime_mtps']) + ' MT/s' if d.get('retime_mtps') else ''}; FR-FCFS/open row/"
           f"{cc['addr_mapper']}; refresh {cc['refresh_override'] or d['refresh']}; {cc['read_buffer_size']}-entry "
           f"read/write buffers; {ref['channels_simulated']} channel(s), {ref['requests']} requests); timing: "
           f"{d['timing_status']}; energy: {d['energy_status']} [{ref['energy_scope']}]"
           f"{'; ' + anchor_note if anchor_note else ''}; noblewoods/backends/ramulator_data/{tech['table']}.json")
    return {
        "technology": technology,
        "pattern": {"kind": pattern, "row_bytes": row_bytes, "read_fraction": read_fraction},
        "bandwidth_fraction": fraction,
        "simulated_fraction": sim_fraction,
        "access_granularity_bytes": ref["tx_bytes"],
        "pj_per_bit": vals["pj_per_bit_incremental"],
        "pj_per_bit_with_idle": vals["pj_per_bit_with_idle"],
        "idle_w_per_channel": tab["idle"]["idle_w_per_channel"],
        "io_included": ref["io_included"],
        "energy_scope": ref["energy_scope"],
        "interpolation": look["interpolation"],
        "peak_bytes_per_s_per_channel": tab["peak_bytes_per_s_per_channel"],
        "timing_status": d["timing_status"],
        "energy_status": d["energy_status"],
        "source": src,
    }


def _run_table(table: str, pattern: str, row_bytes: Optional[float], read_fraction: float, channels: int,
               requests: int, data_dir: Optional[str]) -> Dict[str, Any]:
    """Simulate one point with the installed tools (no cache). Anchoring still reads the cached
    streaming points of the same table and configuration."""
    if not SWEEP.is_file():
        raise FileNotFoundError(SWEEP)
    args = [sys.executable, str(SWEEP), "--standards", table, "--patterns", pattern, "--channels", str(channels),
            "--requests", str(requests), "--json-stdout"]
    if row_bytes is not None:
        args += ["--row-bytes", str(int(row_bytes))]
    if pattern in ("stream_rw", "mixed"):
        args += ["--read-fraction", repr(float(read_fraction))]
    r = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ))
    if r.returncode != 0:
        raise RuntimeError(f"Ramulator sweep failed:\n{r.stderr[-4000:]}")
    tab = json.loads(r.stdout.strip().splitlines()[-1])[table]
    cached = load_table(table, data_dir)
    have = [x["pattern"] for x in tab["results"]]
    tab["results"] = tab["results"] + [x for x in cached["results"]
                                       if x["pattern"]["kind"] in ("stream_read", "stream_rw") and x["pattern"] not in have]
    return tab


def _get(level: Any, key: str) -> Any:
    return level.get(key) if isinstance(level, dict) else getattr(level, key)


def access_efficiency(level: Any, pattern: Dict[str, Any]) -> Tuple[float, float]:
    """Backend-protocol slot: (bandwidth fraction of peak, INCREMENTAL pJ/bit) for a level and a pattern.

    The technology comes from ``level.technology``. ``pattern``: {"kind": stream_read | stream_rw |
    gather | mixed, "read_fraction": ..., "row_bytes": ..., "channel_interleave_bytes": ...}; gathers
    need ``channel_interleave_bytes`` (the controller's channel interleave granularity), because a
    row split over channels is looked up at its per-channel chunk.
    """
    tech = _get(level, "technology")
    if tech is None:
        raise ValueError(f"memory level {_get(level, 'name')!r} has no technology; set MemoryLevel.technology")
    p = dict(pattern)
    kind = p.pop("kind")
    row = p.pop("row_bytes", None)
    rf = p.pop("read_fraction", 1.0)
    interleave = p.pop("channel_interleave_bytes", None)
    if p:
        raise ValueError(f"unknown pattern keys {sorted(p)}")
    if kind in ("gather", "mixed"):
        if interleave is None:
            raise ValueError("gather/mixed patterns need channel_interleave_bytes")
        if kind == "gather":
            row = channel_chunk_bytes(row, interleave)
        elif min(row, interleave) < row:
            raise ValueError("mixed rows split over channels are not simulated; pass run=True via access_profile")
    prof = access_profile(tech, kind, row_bytes=row, read_fraction=rf)
    if prof["pj_per_bit"] is None:
        raise ValueError(f"{tech}: no energy model ({prof['energy_status']})")
    return prof["bandwidth_fraction"], prof["pj_per_bit"]


def channel_chunk_bytes(row_bytes: float, channel_interleave_bytes: float, min_simulated: float = 64.0) -> float:
    """Bytes of one row that land in one channel: min(row, interleave granule), floored at the
    smallest simulated row (64 B). With Ramulator's own cache-line channel interleave (one burst),
    a 256 B HBM3 row over many channels is one 32 B burst per channel -> looked up at 64 B, which
    is then an upper bound (both cost one activate per burst with MOP4CLXOR)."""
    return max(min(float(row_bytes), float(channel_interleave_bytes)), min_simulated)


def dram_core_latency_ns(technology: str, data_dir: Optional[str] = None) -> Dict[str, Any]:
    """DRAM-core-only read latency of a closed row, (tRCD + CL + burst) x tCK from the timing preset.
    Excludes controller queueing, PHY, and on-chip network: not a load-to-use latency."""
    tab = load_table(_technology(technology)["table"], data_dir)
    t = tab["resolved_timing"]
    beats = round(t["rate"] * t["tCK_ps"] * 1e-6)
    tck_ns = beats / t["rate"] * 1e3
    rcd = t.get("nRCDRD", t.get("nRCD"))
    burst = t.get("nBL", t.get("nBL_min"))
    return {"value_ns": (rcd + t["nCL"] + burst) * tck_ns, "label": "DRAM core only (tRCD + CL + burst)",
            "timing_status": tab["definition"]["timing_status"]}


# --------------------------------------------------------------------------------------
# MemoryLevel fragments
# --------------------------------------------------------------------------------------

_SENS = {"tooldefault": "32-entry/all-bank", "allbank": "128-entry/all-bank", "buf32": "32-entry/per-bank",
         "robaracoch": "RoBaRaCoCh mapper"}


def _sens_range(table: str, kind: str, row_bytes: Optional[float], rf: float, data_dir: Optional[str]) -> str:
    """Simulated fraction of the nearest pattern in each controller-sensitivity run."""
    out = []
    for suf, label in _SENS.items():
        try:
            t = _read_json(data_dir, f"sensitivity/{table}_{suf}.json")
        except FileNotFoundError:
            continue
        cands = [r for r in t["results"] if r["pattern"]["kind"] == kind]
        if kind == "gather":
            cands.sort(key=lambda r: abs(math.log2(r["pattern"]["row_bytes"]) - math.log2(row_bytes)))
        elif kind == "stream_rw":
            cands.sort(key=lambda r: abs(r["pattern"]["read_fraction"] - rf))
        if cands:
            p = cands[0]["pattern"]
            tag = f" @{p['row_bytes']} B" if kind == "gather" else (f" @rf {p['read_fraction']}" if kind == "stream_rw" else "")
            out.append(f"{label}{tag} {cands[0]['bandwidth_fraction']:.3f}")
    return "; ".join(out) if out else "no sensitivity runs for this pattern"


def _assumptions(technology: str, tab: Dict[str, Any], kind_stream: str, rf: float, chunk: float,
                 chunk_clamped: bool, pin_note: Optional[str], data_dir: Optional[str]) -> Dict[str, str]:
    d = tab["definition"]
    t = tab["resolved_timing"]
    cc = tab["provenance"]["controller_config"]
    main = (f"{cc['read_buffer_size']}-entry/{'all-bank' if (cc['refresh_override'] or d['refresh']) == 'AllBank' else 'per-bank'}"
            f" {cc['addr_mapper']}")
    ctrl = (f"Simulated controller: FR-FCFS, open row, {main} (the chip's real controller is not public). "
            f"Other controller settings (sensitivity runs): ")
    s_rng = _sens_range(tab["standard"], kind_stream, None, rf, data_dir)
    g_rng = _sens_range(tab["standard"], "gather", chunk, 1.0, data_dir)
    a: Dict[str, str] = {}
    mop = ("MOP4CLXOR XORs the column into the bank bits, so consecutive bursts of a row land in different banks: "
           "rows <= 128 B pay one activate per burst and 512 B-8 KB rows about one per 4 bursts (0.25 per read).")
    if TECHNOLOGIES[technology]["anchor"] == "h200":
        a["stream_efficiency"] = ("Measured H200 HBM3E STREAM read (0.942) / copy (0.829) fraction of peak, moved to this "
                                  "read fraction along Ramulator's trend; another chip's controller (address hash, queue "
                                  "depth, refresh mode) reaches a different fraction. " + ctrl + s_rng +
                                  " (simulated, before anchoring). Replace with this chip's measured STREAM bandwidth.")
        a["random_access_efficiency"] = ("Measured H200 read fraction x Ramulator's gather/stream ratio. " + ctrl + g_rng +
                                         ". " + mop + " Replace with a measured gather benchmark on the target chip.")
    else:
        a["stream_efficiency"] = ctrl + s_rng + ". Replace with the target chip's measured STREAM bandwidth."
        a["random_access_efficiency"] = ctrl + g_rng + ". " + mop + " Replace with a measured gather benchmark."
    if chunk_clamped:
        a["random_access_efficiency"] += (" The row's per-channel chunk is below the smallest simulated row (64 B); "
                                          "the 64 B value is used as an upper bound.")
    if "Guesstimate" in d["timing_status"] or d.get("retime_mtps"):
        for f in ("stream_efficiency", "random_access_efficiency"):
            a[f] += f" Timing basis: {d['timing_status']}; replace with vendor speed-bin timings and re-run the sweep."
    if technology in ("hbm3", "hbm3e"):
        a["leakage_w"] = ("Idle (precharged standby + all-bank-equivalent refresh) power from Ayna's H200-validation "
                          "currents; predicts 31.6 W for H200 (96 channels) vs 38.4 W measured (-18%, Ayna artifact "
                          "data); nvidia-smi's scope (GPU-side PHY or not) is undocumented. Replace with a measured idle "
                          "power.")
        a["energy_pj_per_bit"] = ("Ayna's H200-validation currents (validated by Ayna's authors on total read power at "
                                  "4 reads per activate); our streaming runs activate less often, see "
                                  "validation/memory/validation.json h200. Replace with a measured incremental energy.")
        if pin_note:
            a["energy_pj_per_bit"] += " " + pin_note
            a["leakage_w"] += " " + pin_note
    if technology in ("hbm2", "hbm2e"):
        msg = (f"Ayna's HBM2 currents were measured at 1200 MT/s and are moved to {t['rate']} MT/s with Ayna's "
               "data-rate lines (I/O and standby current proportional to rate, activate/refresh increments on fitted "
               "slopes, src/ramulator/power/hbm/rate_scaling.h); no measurement at this rate. Replace with currents "
               "measured at the target rate.")
        a["energy_pj_per_bit"] = msg
        a["leakage_w"] = msg
    if technology == "ddr5":
        a["energy_pj_per_bit"] = (
            "DRAMPower bank-wise factor rho = 0: background grows linearly from IDD2N ('All banks closed') to IDD3N "
            "('All banks open'), the Micron DDR5 core data sheet definitions; with IDD0 53 mA < IDD3N 92 mA any "
            "rho > 0.063 makes the activate energy negative, so rho is confined to [0, 0.063]. The activate energy rests "
            "on IDD0 - IDD2N = 4 mA (VDD) of the datasheet maxima, a difference of maxima and therefore not a bound. "
            "Sensitivity across rho in [0, 0.063]: validation/memory/validation.json ddr5_rho. Replace with "
            "currents measured on the part at nominal voltage and temperature.")
        a["leakage_w"] = ("Datasheet maximum IDD2N/IPP2N and refresh currents (worst-case PVT) through DRAMPower; not "
                          "compared with a measurement. Replace with measured idle power of the DIMM.")
    if technology == "lpddr5x":
        a["energy_pj_per_bit"] = ("Incremental energy is a difference of datasheet maxima (Micron Y52Q), so it is neither "
                                  "an upper nor a lower bound; not compared with a measurement. Replace with measured "
                                  "currents of the part.")
        a["leakage_w"] = ("Datasheet maximum standby and refresh currents through DRAMPower; not compared with a "
                          "measurement. Replace with measured idle power.")
    return a


def emit_memory_level(technology: str, stacks: Optional[int] = None, *, channels: Optional[int] = None,
                      name: str, link: Union[str, Sequence[str]], staged_through: Sequence[str], location: str,
                      stream_read_fraction: float, random_row_bytes: float, channel_interleave_bytes: float,
                      pin_rate_gbps: Optional[float] = None, data_dir: Optional[str] = None) -> Dict[str, Any]:
    """MemoryLevel fields (a YAML fragment as a dict) for ``stacks`` HBM stacks, or ``channels`` DDR5
    32-bit sub-channels (one rank of four x8 devices each) / LPDDR5(X) x16 channels.

    - capacity_bytes: JEDEC organization of the Ramulator preset (hbm3e: the H200-class 24 GB 8-high
      stack) x units.
    - bandwidth_bytes_per_s: peak = interface width x data rate x units (hbm3e: ``pin_rate_gbps``,
      required; the simulation itself runs at the tool's 6.4 Gb/s bin).
    - stream_efficiency, random_access_efficiency: fractions OF PEAK (not of each other). The gather
      row is looked up at its per-channel chunk, min(row, ``channel_interleave_bytes``).
    - energy_pj_per_bit: INCREMENTAL energy of the streaming pattern; leakage_w: idle power of all channels.
    - io_included: True for HBM (Ayna includes the DRAM-side I/O: the link must exclude the DRAM-side
      driver), False for DDR5/LPDDR5X (DRAM core only: the link must carry the DRAM I/O).
    - latency_ns: None (not stated); dram_core_latency_ns() gives the DRAM-core-only figure.
    - technology, location (caller's input), staged_through, source, assumptions.
    """
    tech = _technology(technology)
    tab = load_table(tech["table"], data_dir)
    if not link:
        raise ValueError("a DRAM level needs the link(s) it is reached through (io_included is defined against it)")
    if location not in LOCATIONS:
        raise ValueError(f"location must be one of {LOCATIONS}")
    if tech["hbm"]:
        if stacks is None or channels is not None:
            raise ValueError(f"{technology}: give stacks= (HBM), not channels=")
        units = stacks
    else:
        if channels is None or stacks is not None:
            raise ValueError(f"{technology}: give channels= (DDR5 32-bit sub-channels, LPDDR5(X) x16 channels)")
        units = channels
    t = tab["resolved_timing"]
    pin_note = None
    if technology == "hbm3e":
        if pin_rate_gbps is None:
            raise ValueError("hbm3e: pin_rate_gbps is required (H200: 4.8 TB/s over 6 x 1024-bit stacks = 6.25 Gb/s)")
        n_channels = units * tab["definition"]["stack_channels"]
        peak = n_channels * tab["channel_width_bits"] / 8 * pin_rate_gbps * 1e9
        capacity = units * HBM3E_H200_STACK["capacity_bytes"]
        if not math.isclose(pin_rate_gbps * 1000, t["rate"]):
            pin_note = (f"Energy and idle power are simulated at {t['rate']} MT/s (the tool's only HBM3 bin) and used at "
                        f"{pin_rate_gbps} Gb/s; Ayna's data-rate lines scale standby and I/O current with rate. "
                        f"Replace with a run at the target rate.")
        cap_src = (f"{HBM3E_H200_STACK['source']}; interface {tab['definition']['stack_channels']} channels x "
                   f"{tab['channel_width_bits']} b per stack, the JEDEC JESD238 organization of the hbm3 table")
    else:
        if pin_rate_gbps is not None:
            raise ValueError(f"{technology}: the data rate is the simulated bin's ({t['rate']} MT/s); pin_rate_gbps "
                             "applies to hbm3e only")
        n_channels = units * tab["definition"]["stack_channels"] if tech["hbm"] else units
        peak = tab["peak_bytes_per_s_per_channel"] * n_channels
        capacity = _capacity_bytes(tab, units)
        cap_src = f"JEDEC organization of the Ramulator preset {tab['definition']['org']}"
    if stream_read_fraction == 1.0:
        stream = access_profile(technology, "stream_read", data_dir=data_dir)
        kind_stream = "stream_read"
    else:
        stream = access_profile(technology, "stream_rw", read_fraction=stream_read_fraction, data_dir=data_dir)
        kind_stream = "stream_rw"
    chunk = channel_chunk_bytes(random_row_bytes, channel_interleave_bytes)
    clamped = min(float(random_row_bytes), float(channel_interleave_bytes)) < chunk
    gath = access_profile(technology, "gather", row_bytes=chunk, data_dir=data_dir)
    if stream["pj_per_bit"] is None:
        raise ValueError(f"{technology}: no energy model ({stream['energy_status']}); use a technology with one")
    src = (f"{technology} x{units} ({n_channels} channels): capacity: {cap_src}; bandwidth = peak (interface width x "
           f"data rate x units); stream_efficiency = {stream['bandwidth_fraction']:.3f} ({kind_stream}, read fraction "
           f"{stream_read_fraction}); random_access_efficiency = {gath['bandwidth_fraction']:.3f} = gather of a "
           f"{chunk:g} B per-channel chunk (row {random_row_bytes:g} B, channel interleave {channel_interleave_bytes:g} B); "
           f"energy = incremental pJ/bit of the streaming pattern ({stream['energy_scope']}); leakage = idle power "
           f"(precharged standby + refresh) x channels. {stream['source']}")
    return {
        "name": name,
        "technology": technology,
        "capacity_bytes": capacity,
        "bandwidth_bytes_per_s": peak,
        "energy_pj_per_bit": stream["pj_per_bit"],
        "io_included": bool(stream["io_included"]),
        "link": link if isinstance(link, str) else tuple(link),
        "staged_through": tuple(staged_through),
        "latency_ns": None,
        "scope": "per_chip",
        "access_granularity_bytes": float(stream["access_granularity_bytes"]),
        "random_access_efficiency": gath["bandwidth_fraction"],
        "stream_efficiency": stream["bandwidth_fraction"],
        "location": location,
        "leakage_w": tab["idle"]["idle_w_per_channel"] * n_channels,
        "source": src,
        "assumptions": {**_assumptions(technology, tab, kind_stream, stream_read_fraction, chunk, clamped, pin_note,
                                       data_dir),
                        **({"capacity_bytes": HBM3E_H200_STACK["assumptions"]["capacity"]}
                           if technology == "hbm3e" else {})},
    }


def _capacity_bytes(tab: Dict[str, Any], units: int) -> float:
    """Capacity of ``units`` stacks/channels from the preset's JEDEC organization."""
    org = tab["resolved_org"]
    d = tab["definition"]["dram"]
    if d in ("HBM2", "HBM3"):
        return org["channel_density"] * 2**20 / 8 * tab["definition"]["stack_channels"] * units
    if d == "DDR5":
        return org["density"] * 2**20 / 8 * (org["channel_width"] // org["dq"]) * org["rank"] * units
    if d == "LPDDR5":
        return org["die_density"] * 2**20 / 8 * org["rank"] * units
    raise ValueError(d)


def emit_memory_level_yaml(*args, **kwargs) -> str:
    """emit_memory_level() as a YAML mapping (capacity/bandwidth written in spec.py's units)."""
    import yaml

    d = dict(emit_memory_level(*args, **kwargs))
    d["capacity"] = f"{d.pop('capacity_bytes'):.6g}B"
    d["bandwidth"] = f"{d.pop('bandwidth_bytes_per_s'):.6g}B/s"
    for k in ("link", "staged_through"):
        if isinstance(d.get(k), tuple):
            d[k] = list(d[k])
    return yaml.safe_dump(d, sort_keys=False)


# --------------------------------------------------------------------------------------
# 3D-stacked (hybrid-bonded) DRAM: published SeDRAM data points, no Ramulator standard
# --------------------------------------------------------------------------------------

GBIT = 2**30  # DRAM densities are binary: 1 Gb = 2^30 bits

def _sedram_paper(p: Dict[str, Any]) -> Dict[str, Any]:
    d = {k: _text(v) for k, v in p.items() if k != "source"}
    if d.get("gbytes_per_s_per_gbit") is None:   # the paper gives a total bandwidth and capacity instead
        d["gbytes_per_s_per_gbit"] = d.pop("gbytes_per_s") / d["demonstrated_gbit"]
    return d


# Published SeDRAM data points (citation, quote and source in the published-figures file).
SEDRAM_PAPERS: Dict[str, Dict[str, Any]] = {k: _sedram_paper(p) for k, p in published()["sedram_papers"].items()}

# Reference values for the optional comparison helper.
OLD_3D_TIER = {"bandwidth_bytes_per_s": parse_bandwidth(published()["old_3d_tier"]["bandwidth"]),
               "capacity_bytes": parse_bytes(published()["old_3d_tier"]["capacity"]),
               "pj_per_bit": float(published()["old_3d_tier"]["pj_per_bit"])}


def sedram_level(paper: str, capacity_bytes: float, *, name: str, link: Union[str, Sequence[str]],
                 staged_through: Sequence[str], location: str, random_row_bytes: float, stream_read_fraction: float,
                 channel_interleave_bytes: float, data_dir: Optional[str] = None) -> Dict[str, Any]:
    """MemoryLevel fields for a hybrid-bonded 3D DRAM scaled from one published SeDRAM data point.

    There is no Ramulator standard for it; every field not taken from the paper is listed in
    ``assumptions``. Bandwidth = the paper's density (GB/s per binary Gbit) x capacity. The papers'
    pJ/bit is interface energy and belongs to the 3D link (``SEDRAM_PAPERS`` keeps it as a cross-check
    for the silicon link model), so ``io_included`` is False; the array-side energy, idle power and
    efficiencies come from our LPDDR runs (SeDRAM uses LPDDR4/4X-class arrays).
    """
    if paper not in SEDRAM_PAPERS:
        raise KeyError(f"unknown SeDRAM paper {paper!r}; have {sorted(SEDRAM_PAPERS)}")
    if location != "stacked_3d":
        raise ValueError("a hybrid-bonded DRAM over logic is location='stacked_3d'")
    if not link:
        raise ValueError("a 3D DRAM level needs its hybrid-bond link (the interface energy lives there)")
    p = SEDRAM_PAPERS[paper]
    gbit = capacity_bytes * 8 / GBIT
    bw = p["gbytes_per_s_per_gbit"] * 1e9 * gbit
    if stream_read_fraction == 1.0:
        lp_stream = access_profile("lpddr5", "stream_read", data_dir=data_dir)
        e_stream = access_profile("lpddr5x", "stream_read", data_dir=data_dir)
    else:
        lp_stream = access_profile("lpddr5", "stream_rw", read_fraction=stream_read_fraction, data_dir=data_dir)
        e_stream = access_profile("lpddr5x", "stream_rw", read_fraction=stream_read_fraction, data_dir=data_dir)
    chunk = channel_chunk_bytes(random_row_bytes, channel_interleave_bytes)
    lp_gather = access_profile("lpddr5", "gather", row_bytes=chunk, data_dir=data_dir)
    lp5x = load_table("lpddr5x", data_dir)
    lp5x_gbit_per_channel = lp5x["resolved_org"]["die_density"] * 2**20 / GBIT
    idle_per_gbit = lp5x["idle"]["idle_w_per_channel"] / lp5x_gbit_per_channel
    demo = p["demonstrated_gbit"]
    return {
        "name": name,
        "technology": "sedram",
        "capacity_bytes": capacity_bytes,
        "bandwidth_bytes_per_s": bw,
        "energy_pj_per_bit": e_stream["pj_per_bit"],
        "io_included": False,
        "link": link if isinstance(link, str) else tuple(link),
        "staged_through": tuple(staged_through),
        "latency_ns": None,
        "location": location,
        "scope": "per_chip",
        "access_granularity_bytes": float(lp_gather["access_granularity_bytes"]),
        "random_access_efficiency": lp_gather["bandwidth_fraction"],
        "stream_efficiency": lp_stream["bandwidth_fraction"],
        "leakage_w": idle_per_gbit * gbit,
        "source": (f"3D hybrid-bonded DRAM scaled from {p['citation']}. Quote: {p['quote']}. Capacity is the caller's "
                   f"design input ({gbit:.1f} Gbit, binary)."),
        "assumptions": {
            "bandwidth_bytes_per_s": (f"{p['gbytes_per_s_per_gbit']:.2f} GB/s per Gbit (published density) x {gbit:.1f} "
                                      f"Gbit, valid only if the published density holds at this capacity"
                                      f"{'' if demo is None else f' (demonstrated at {demo} Gbit)'}; replace with the "
                                      f"design's bond count x per-bond rate from the silicon 3D link model."),
            "stream_efficiency": ("LPDDR5-6400 simulated fraction. SeDRAM is an LPDDR4/4X-class array behind a slower, "
                                  "wider interface; we argue (not shown) that this can only raise the fraction for the "
                                  "same banks. Replace with a Ramulator run of the device's real organization once "
                                  "published (banks per channel, burst length, I/O per channel)."),
            "random_access_efficiency": (f"LPDDR5-6400 gather({chunk:g} B) fraction; same argument (not shown) and "
                                         f"replacement plan as stream_efficiency."),
            "access_granularity_bytes": ("LPDDR5 x16 BL16 burst (32 B); SeDRAM's channel width and burst length are not "
                                         "in the published abstracts; replace with the device's real burst size."),
            "energy_pj_per_bit": ("LPDDR5X core incremental pJ/bit (Micron Y52Q max currents via DRAMPower) for the array "
                                  "side: SeDRAM's array access energy is not published separately; a difference of "
                                  "datasheet maxima of a faster part, not a bound. Replace with a published SeDRAM "
                                  "array energy."),
            "leakage_w": (f"LPDDR5X idle power per Gbit ({idle_per_gbit * 1e3:.2f} mW/Gbit: Micron Y52Q maximum standby "
                          f"and refresh currents via DRAMPower) x {gbit:.1f} Gbit; SeDRAM standby power is not "
                          f"published. Replace with a measured SeDRAM idle power."),
        },
    }


def compare_old_3d_tier() -> Dict[str, Any]:
    """Bandwidth per GB implied by each SeDRAM data point (binary Gbit) vs the old 12 TB/s per 8 GB tier."""
    old_per_gb = OLD_3D_TIER["bandwidth_bytes_per_s"] / (OLD_3D_TIER["capacity_bytes"] / 1e9)
    gbit_per_gb = 8e9 / GBIT
    rows = {}
    for k, p in SEDRAM_PAPERS.items():
        per_gb = p["gbytes_per_s_per_gbit"] * 1e9 * gbit_per_gb
        rows[k] = {
            "bytes_per_s_per_GB": per_gb,
            "bytes_per_s_for_8GB": per_gb * 8,
            "old_tier_over_paper": old_per_gb / per_gb,
            "citation": p["citation"],
        }
    return {"old_bytes_per_s_per_GB": old_per_gb, "gbit_per_GB": gbit_per_gb, "papers": rows}


# --------------------------------------------------------------------------------------
# Evaluator memory backend: efficiency and energy follow the access pattern
# --------------------------------------------------------------------------------------

DRAM_TECHNOLOGIES = tuple(TECHNOLOGIES) + ("sedram",)


class RamulatorMemory:
    """Memory-slot backend ``ramulator``: (bandwidth fraction, incremental pJ/bit) of a DRAM level for
    the access pattern the evaluator sees, instead of one scalar per level.

    ``access_efficiency(level, "stream", read_fraction=rf)``: rf = reads / bytes of the level's
    streamed traffic in the kernel. ``access_efficiency(level, "random", row_bytes=r)``: gathered rows
    of r bytes, split over channels at the level's channel interleave (backend option
    ``channel_interleave_bytes={level name: bytes}`` or a ``channel_interleave_bytes`` attribute on the
    level), so the per-channel chunk min(r, interleave) sets the penalty.

    Fractions: noblewoods.derivations.dram_efficiency (``variant``: ``measured`` = cross-GPU measured
    HBM stream fraction x Ramulator gather/stream ratio, ``anchored`` = H200 anchor, ``raw`` =
    Ramulator; non-HBM DRAM always raw; ``sedram`` closed form). Energy: the level's own
    ``energy_pj_per_bit`` (its streaming-read energy) x the Ramulator table's energy at this pattern /
    at a streaming read (read fractions below 0.5, not simulated, take the 0.5 ratio); for ``sedram``
    plus the activation energy of the rows a gather opens. Levels that are not DRAM (``technology``
    sram/None) are priced from their own fields, as the ``fields`` backend does."""
    name = "ramulator"
    model = ("DRAM fraction of peak vs read fraction and gathered row size (measured HBM stream x Ramulator "
             "gather/stream ratio; Ramulator for DDR5/LPDDR5X; closed-form one-bank channel for SeDRAM); "
             "energy = level pJ/bit x Ramulator energy ratio of the pattern")

    def __init__(self, variant: str = "measured", channel_interleave_bytes: Optional[Dict[str, float]] = None,
                 **_: Any) -> None:
        from noblewoods.mappers.base import CALIBRATED, EvaluationError
        if variant not in ("measured", "anchored", "raw"):
            raise EvaluationError(f"ramulator memory backend: unknown variant {variant!r}")
        self.variant = variant
        self.validation = CALIBRATED
        self.interleave = dict(channel_interleave_bytes or {})

    def _interleave(self, level: Any) -> float:
        from noblewoods.mappers.base import EvaluationError
        v = self.interleave.get(_get(level, "name"), getattr(level, "channel_interleave_bytes", None)
                                if not isinstance(level, dict) else level.get("channel_interleave_bytes"))
        if v is None:
            raise EvaluationError(f"memory level {_get(level, 'name')!r}: random access needs its channel interleave "
                                  f"(backend option channel_interleave_bytes={{level: bytes}})")
        return float(v)

    def access_efficiency(self, level: Any, pattern: str, *, read_fraction: Optional[float] = None,
                          row_bytes: Optional[float] = None) -> Tuple[float, Optional[float]]:
        from noblewoods.mappers.base import EvaluationError
        tech = _get(level, "technology")
        if tech not in DRAM_TECHNOLOGIES:
            from noblewoods.backends.builtin import Fields
            return Fields().access_efficiency(level, pattern)
        pj = _get(level, "energy_pj_per_bit")
        try:
            if pattern == "stream":
                if read_fraction is None:
                    raise EvaluationError(f"memory level {_get(level, 'name')!r}: the ramulator backend needs the "
                                          f"read fraction of the level's streamed traffic")
                frac, ratio = _pattern_cached(tech, self.variant, "stream", round(float(read_fraction), 4))
                return frac, (pj if pj is None or ratio is None else pj * ratio)
            if pattern == "random":
                if row_bytes is None:
                    raise EvaluationError(f"memory level {_get(level, 'name')!r}: the ramulator backend needs the "
                                          f"gathered row size (LevelTraffic.row_bytes)")
                chunk = min(float(row_bytes), self._interleave(level))
                frac, extra = _pattern_cached(tech, self.variant, "random", chunk)
                if pj is None or extra is None:
                    return frac, pj
                return frac, (pj + extra if tech == "sedram" else pj * extra)
        except KeyError as e:
            raise EvaluationError(f"memory level {_get(level, 'name')!r}: {e}") from e
        raise EvaluationError(f"unknown access pattern {pattern!r}")


@lru_cache(maxsize=None)
def _pattern_cached(tech: str, variant: str, kind: str, x: float) -> Tuple[float, Optional[float]]:
    """(fraction, energy term): stream -> energy ratio to a streaming read; random -> ratio (DRAM
    tables) or additive activation pJ/bit (sedram). None = no pattern dependence known (the level's
    own pJ/bit is used: SeDRAM streams, a table without an energy model)."""
    from noblewoods.derivations import dram_efficiency as de
    if kind == "stream":
        frac = de.stream_efficiency(tech, x, variant)
        if tech == "sedram":
            return frac, None
        rf = max(x, 0.5)
        e = access_profile(tech, "stream_read" if rf == 1.0 else "stream_rw", read_fraction=rf)["pj_per_bit"]
        e1 = access_profile(tech, "stream_read")["pj_per_bit"]
        return frac, (e / e1 if e is not None and e1 else None)
    frac = de.random_access_efficiency(tech, x, x, variant)
    if tech == "sedram":
        return frac, de.sedram_energy()["activate_extra_pj_per_bit"](x)
    e = access_profile(tech, "gather", row_bytes=channel_chunk_bytes(x, x))["pj_per_bit"]
    e1 = access_profile(tech, "stream_read")["pj_per_bit"]
    return frac, (e / e1 if e is not None and e1 else None)

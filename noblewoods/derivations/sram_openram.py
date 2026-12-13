"""Characterize FreePDK45 SRAM cells, macro energy, leakage, and bank conflicts.

Use the spice subcommand to measure macro leakage and publish to build a technology table
from the recorded characterization.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
TABLE_PATH = REPO / "data" / "openram" / "freepdk45.json"
SPICE_PATH = REPO / "data" / "derivations" / "sram_openram_spice.json"
JSON_PATH = REPO / "data" / "derivations" / "sram_openram.json"

VDD = 1.0                                   # FreePDK45 nom_supply_voltage (OpenRAM tech.py), the table's corner
KIB = 1024

# The preset levels' organisation (the presets' `source:` text; acc banking is not stated there, see ACC_NOTE).
LEVELS = {
    "sram": {"capacity_bytes": 16 * KIB * KIB, "banks": 512, "bank_bytes": 32 * KIB, "word_bits": 64,
             "ports_words_per_cycle": 512},
    "acc": {"capacity_bytes": 4 * KIB * KIB, "banks": 512, "bank_bytes": 8 * KIB, "word_bits": 32,
            "ports_words_per_cycle": 512},
}
ACC_NOTE = ("acc banking is not stated in the presets (256 columns x 4 B, read + write per cycle): taken as "
            "512 x 8 KiB macros of 2048 x 32 b (256 x 256 cells, OpenRAM's deepest 32-bit bank), two per "
            "column (one read, one written). Leakage is dominated by the cell count, so the banking choice moves "
            "it by the periphery share only.")


# ------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------

def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def load_table() -> Dict[str, Any]:
    return json.loads(TABLE_PATH.read_text())


def load_spice() -> Dict[str, Any]:
    return json.loads(SPICE_PATH.read_text())


def _interp_log(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Piecewise log-linear interpolation (leakage is ~exponential in temperature); no extrapolation."""
    if not xs[0] <= x <= xs[-1]:
        raise ValueError(f"{x} outside the simulated range [{xs[0]}, {xs[-1]}]")
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            f = 0.0 if xs[i + 1] == xs[i] else (x - xs[i]) / (xs[i + 1] - xs[i])
            return math.exp((1 - f) * math.log(ys[i]) + f * math.log(ys[i + 1]))
    return ys[-1]


# ------------------------------------------------------------------------------------------------
# 1. Leakage: structure
# ------------------------------------------------------------------------------------------------

def openram_cells(rows: int, cols: int) -> Dict[str, int]:
    """Bitcells OpenRAM 1.2.48 instantiates for a 1rw bank of ``rows`` x ``cols`` (capped replica array:
    one replica column of rows+1 cells, dummy rows of cols, cols+1, cols+1 and two dummy columns of rows+3;
    checked against the netlists' instance counts in the SPICE stage)."""
    return {"array": rows * cols, "replica": rows + 1, "dummy": cols + 2 * (cols + 1) + 2 * (rows + 3),
            "total": rows * cols + (rows + 1) + cols + 2 * (cols + 1) + 2 * (rows + 3)}


def bank_shape(words: int, word_bits: int) -> Dict[str, int]:
    """OpenRAM's rows/cols for a single 1rw bank (sram_config: words_per_row chosen to make the array squarish).
    Taken from the characterized table where the shape exists; otherwise OpenRAM's rule
    ``words_per_row = 2^round(log2(sqrt(words*word_bits)/word_bits))`` limited to <= 512 rows."""
    for m in load_table()["macros"]:
        if m["ports"] == "1rw" and m["words"] == words and m["word_bits"] == word_bits and m["banks"] == 1:
            return {"rows": int(m["rows"]), "cols": int(m["cols"]), "words_per_row": int(m["words_per_row"])}
    bits = words * word_bits
    wpr = max(1, 2 ** round(math.log2(math.sqrt(bits) / word_bits)))
    while words // wpr > 512:
        wpr *= 2
    return {"rows": words // wpr, "cols": word_bits * wpr, "words_per_row": wpr}


def cell_leakage_w(temp_c: float, bitlines: str = "vdd", spice: Optional[Mapping[str, Any]] = None) -> float:
    """Leakage power of one FreePDK45 OpenRAM 6T cell at ``temp_c`` (ngspice DC, VDD 1.0 V, TT).

    ``"vdd"``: bitlines held at VDD (idle with the precharge on; vdd + bitline supplies); ``"floating"``: the cell
    in a column of 256 whose bitlines float to their DC equilibrium (~0.065 V) with nothing else on them (includes
    the column's precharge-PMOS leakage / 256): the lower bound of an idle bank with isolated sense amplifiers."""
    s = spice or load_spice()
    t = s["cell"]
    key = {"floating": "column_floating_w_per_cell", "vdd": "bitlines_vdd_w"}[bitlines]
    return _interp_log(t["temps_c"], t[key], temp_c)


def macro_leakage_w(rows: int, cols: int, word_bits: int, temp_c: float, *, bitlines: str = "vdd",
                    spice: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """Structural leakage of one OpenRAM FreePDK45 1rw bank of ``rows`` x ``cols`` at ``temp_c`` (see model_terms)."""
    s = dict(spice or load_spice())
    if "periphery_fit" not in s:
        fit_set = [m for m in s["macros"] if any(v is not None for v in m["total_w"])] + [s["temperature_probe"]]
    s["periphery_fit"] = fit_periphery(fit_set, s)
    s["periphery_tscale"] = periphery_tscale(s)
    return model_terms(rows, cols, word_bits, temp_c, s, bitlines=bitlines)


def level_sub_banks(level: str) -> Tuple[int, Dict[str, int]]:
    """(number of OpenRAM single banks, their shape) for a LEVELS entry: each bank of ``bank_bytes`` is split into
    the fewest power-of-two single banks within OpenRAM's deepest characterized bank of that width."""
    L = LEVELS[level]
    words = L["bank_bytes"] * 8 // L["word_bits"]
    deepest = max(m["words"] for m in load_table()["macros"]
                  if m["ports"] == "1rw" and m["word_bits"] == L["word_bits"] and m["banks"] == 1)
    sub = 1
    while words // sub > deepest:
        sub *= 2
    shape = bank_shape(words // sub, L["word_bits"])
    return (L["capacity_bytes"] // L["bank_bytes"]) * sub, {"words": words // sub, "word_bits": L["word_bits"], **shape}


def self_consistent_temperature(p_other_w: float, level_leak_fn, *, ambient_c: float, r_th_k_per_w: float,
                                iters: int = 50) -> Dict[str, float]:
    """Fixed point T = ambient + R_th x (P_other + P_leak(T)): the leakage-temperature loop HotSpot leaves open."""
    t = ambient_c
    for _ in range(iters):
        p = level_leak_fn(t)
        t_new = ambient_c + r_th_k_per_w * (p_other_w + p)
        if abs(t_new - t) < 1e-3:
            t = t_new
            break
        t = t_new
    return {"temp_c": t, "leakage_w": level_leak_fn(t)}


# ------------------------------------------------------------------------------------------------
# 3. Bank conflicts
# ------------------------------------------------------------------------------------------------

def strecker_fraction(banks: int, requests: int) -> float:
    """Fraction of ``requests`` independent uniform requests served in one cycle by ``banks`` single-ported
    banks (conflicting requests are dropped and replaced by fresh independent ones; Strecker 1970):
    E[distinct banks] / requests = B (1 - (1 - 1/B)^k) / k."""
    if banks < 1 or requests < 1:
        raise ValueError("banks and requests must be >= 1")
    return banks * (1.0 - (1.0 - 1.0 / banks) ** requests) / requests


def retry_fraction(banks: int, outstanding_words: int, *, row_words: int = 1, aligned: bool = True,
                   cycles: int = 4000, warmup: int = 200, seed: int = 0) -> float:
    """Throughput fraction of ``banks`` word-interleaved single-ported banks with ``outstanding_words`` words
    in flight, blocked requests waiting (retried) at their bank (Bhandarkar 1975's closed model; each served
    row is replaced by a new random one). A row of ``row_words`` words occupies consecutive banks starting at
    a uniformly random bank (``aligned``: at a multiple of ``row_words``, rows stored at row-size-aligned
    addresses). Monte Carlo; standard error ~ 1/sqrt(banks x cycles)."""
    import numpy as np

    if row_words < 1 or outstanding_words < row_words:
        raise ValueError("need 1 <= row_words <= outstanding_words")
    rng = np.random.default_rng(seed)
    q = np.zeros(banks, dtype=np.int64)
    span = np.arange(row_words)

    def add(n_rows: int) -> None:
        if n_rows <= 0:
            return
        if aligned:
            starts = rng.integers(0, max(1, banks // row_words), size=n_rows) * row_words
        else:
            starts = rng.integers(0, banks, size=n_rows)
        idx = ((starts[:, None] + span[None, :]) % banks).ravel()
        np.add.at(q, idx, 1)

    n_rows = outstanding_words // row_words
    add(n_rows)
    served, done = 0, 0
    for c in range(cycles + warmup):
        busy = q > 0
        n = int(busy.sum())
        q[busy] -= 1
        if c >= warmup:
            served += n
        done += n
        new = done // row_words
        done -= new * row_words
        add(new)
    return served / (banks * cycles)


def bank_conflict(level: str = "sram", row_bytes: Sequence[int] = (8, 64, 256, 1024, 2048, 4096),
                  windows: Sequence[int] = (1, 2, 4, 8)) -> Dict[str, Any]:
    """random_access_efficiency of a LEVELS entry: words interleaved over B banks, the ports serving
    B words per cycle, so a gather keeps B words (``window`` = 1) or ``window`` x B words in flight."""
    L = LEVELS[level]
    B, word = L["banks"], L["word_bits"] // 8
    k = L["ports_words_per_cycle"]
    rows = []
    for rb in row_bytes:
        g = max(1, math.ceil(rb / word))
        g_eff = min(g, B)
        groups = B // g_eff if B % g_eff == 0 else None
        r = {"row_bytes": rb, "row_words": g,
             "strecker_aligned": (strecker_fraction(groups, max(1, k // g_eff)) if groups else None)}
        for w in windows:
            out = max(g_eff, w * k)
            r[f"retry_window{w}_aligned"] = retry_fraction(B, out, row_words=g_eff, aligned=True)
            r[f"retry_window{w}_unaligned"] = retry_fraction(B, out, row_words=g_eff, aligned=False)
        rows.append(r)
    return {"level": level, "banks": B, "word_bytes": word, "words_per_cycle": k, "rows": rows,
            "model": ("closed system with blocked requests waiting at their bank (Bhandarkar 1975) by Monte "
                      "Carlo, and Strecker's one-cycle closed form (conflicting requests discarded, an optimistic "
                      "bound); window = words in flight / words the ports serve per cycle")}


# ------------------------------------------------------------------------------------------------
# 2. Energy and area checks against the table (pure python)
# ------------------------------------------------------------------------------------------------

def energy_check(spice: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Re-derive the two SPICE energy points with the DC leakage instead of OpenRAM's settling power, and give
    the per-bit energy of the preset banks (OpenRAM backend) next to the Horowitz numbers the presets use."""
    from noblewoods.backends import openram as orb

    s = spice or load_spice()
    t = load_table()
    out: Dict[str, Any] = {"points": []}
    dc = {m["macro"]: m for m in s.get("macros", [])}
    for m in t["macros"]:
        sp = m.get("spice") or {}
        if not sp.get("read_energy_pj"):
            continue
        T = sp["at_speed_period_ns"] or sp["min_period_ns"]
        key = f"w{m['word_bits']}_d{m['words']}"
        d = dc.get(key)
        p_dc = d["total_w"][d["temps_c"].index(25)] if d and 25 in d["temps_c"] else None
        basis = "ngspice idle (precharged)"
        if p_dc is None and "periphery_fit" in s:
            p_dc, basis = model_terms(m["rows"], m["cols"], m["word_bits"], 25, s)["total"], "structural model"
        row = {"macro": m["name"], "period_ns": T, "openram_leakage_w": sp["leakage_w"], "dc_leakage_w": p_dc,
               "dc_leakage_basis": basis,
               "analytical_read_pj": m["analytical"]["read_energy_pj"],
               "analytical_write_pj": m["analytical"]["write_energy_pj"]}
        for kind in ("read", "write"):
            tot = sp[f"{kind}_energy_total_pj"]
            row[f"{kind}_total_pj"] = tot
            row[f"{kind}_dyn_table_pj"] = sp[f"{kind}_energy_pj"]
            if p_dc is not None:
                row[f"{kind}_dyn_dc_pj"] = tot - p_dc * 1e12 * T * 1e-9
                row[f"{kind}_ratio_table"] = sp[f"{kind}_energy_pj"] / m["analytical"][f"{kind}_energy_pj"]
                row[f"{kind}_ratio_dc"] = row[f"{kind}_dyn_dc_pj"] / m["analytical"][f"{kind}_energy_pj"]
        out["points"].append(row)
    for kind in ("read", "write"):
        rs = [p.get(f"{kind}_ratio_dc") for p in out["points"]]
        if rs and all(r is not None for r in rs):
            g = math.exp(sum(math.log(r) for r in rs) / len(rs))
            out[f"{kind}_ratio_dc"] = {"ratio": g, "n": len(rs), "rel_err": max(abs(r / g - 1) for r in rs),
                                       "points": rs}
    # per-bit energy of the preset banks from the backend (current calibration), at every characterized bank depth
    banks = []
    for lvl, L in LEVELS.items():
        words = L["bank_bytes"] * 8 // L["word_bits"]
        for sub in (1, 2, 4, 8, 16):
            try:
                mm = orb.macro("freepdk45", words, L["word_bits"], sub, "1rw")
            except (LookupError, ValueError):
                continue
            banks.append({"level": lvl, "bank_words": words // sub, "sub_banks": sub,
                          "read_pj_per_bit": mm["read_pj_per_bit"], "write_pj_per_bit": mm["write_pj_per_bit"],
                          "basis": mm["basis"]["read_energy_pj"], "model_rel_err": mm["error"]["read_energy_pj"],
                          "max_freq_ghz": mm["max_freq_ghz"], "area_mm2_per_bank": mm["area_mm2"]})
    out["preset_banks"] = banks
    out["horowitz_pj_per_bit"] = {"sram": 20.0 / 64, "acc": 10.0 / 64}
    return out


def cell_area_um2(openram_site: Optional[Path] = None, spice: Optional[Mapping[str, Any]] = None) -> float:
    """Area of OpenRAM's FreePDK45 cell_1rw from its GDS boundary layer (recorded by the SPICE stage)."""
    if openram_site is None:
        return float((spice or load_spice())["cell"]["boundary_area_um2"])
    import struct

    d = (Path(openram_site) / "technology" / "freepdk45" / "gds_lib" / "cell_1rw.gds").read_bytes()
    i, unit, layer, pts = 0, None, None, []
    while i < len(d):
        n, rt, _ = struct.unpack(">HBB", d[i:i + 4])
        if n == 0:
            break
        body = d[i + 4:i + n]
        if rt == 0x03:
            b = body[8:16]
            unit = (-1 if b[0] & 0x80 else 1) * int.from_bytes(b[1:], "big") / 2 ** 56 * 16 ** ((b[0] & 0x7F) - 64)
        elif rt in (0x08, 0x09, 0x0A):
            layer = None
        elif rt == 0x0D:
            layer = struct.unpack(">h", body[:2])[0]
        elif rt == 0x10 and layer == 239:          # FreePDK45 tech.py: layer["boundary"] = (239, 0)
            v = struct.unpack(">%di" % (len(body) // 4), body)
            pts += list(zip(v[0::2], v[1::2]))
        i += n
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    um = unit * 1e6
    return (max(xs) - min(xs)) * um * (max(ys) - min(ys)) * um


def area_check(spice: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """OpenRAM layout area of the preset banks vs the presets' 0.53-efficiency estimate."""
    from noblewoods.backends import openram as orb

    a_cell = cell_area_um2(spice=spice)
    t = load_table()
    eff = []
    for m in t["macros"]:
        if m["ports"] != "1rw" or m["banks"] != 1:
            continue
        area = m["best"]["area_mm2"]["value"] * 1e6
        eff.append({"macro": m["name"], "rows": m["rows"], "cols": m["cols"], "cells": m["rows"] * m["cols"],
                    "area_um2": area, "um2_per_bit": area / (m["rows"] * m["cols"]),
                    "array_efficiency": m["rows"] * m["cols"] * a_cell / area})
    out = {"cell_area_um2": a_cell, "macros": eff, "levels": {}}
    for lvl, L in LEVELS.items():
        words = L["bank_bytes"] * 8 // L["word_bits"]
        rows = []
        for sub in (1, 2, 4, 8, 16):
            try:
                mm = orb.macro("freepdk45", words, L["word_bits"], sub, "1rw")
            except (LookupError, ValueError):
                continue
            n = L["capacity_bytes"] // L["bank_bytes"]
            bits = L["capacity_bytes"] * 8
            rows.append({"sub_banks": sub, "bank_words": words // sub, "area_mm2": n * mm["area_mm2"],
                         "array_efficiency": bits * a_cell * 1e-6 / (n * mm["area_mm2"]),
                         "intel_cell_same_efficiency_mm2": bits * 0.346e-6 / (bits * a_cell * 1e-6 / (n * mm["area_mm2"]))})
        out["levels"][lvl] = rows
    out["preset_sram_area_mm2"] = 87.6
    out["preset_formula"] = "16 MiB x 8 x 0.346 um2 (Intel 45 nm, Mistry IEDM 2007) / 0.53"
    return out


# ------------------------------------------------------------------------------------------------
# SPICE stage (needs ngspice and an OpenRAM 1.2.48 install: third_party/openram/install.sh)
# ------------------------------------------------------------------------------------------------

# Macro shapes simulated: the four SPICE points of the calibration table, plus OpenRAM's deepest 64-bit bank
# (256 x 256 cells), the sub-bank the preset's 32 KB banks are built from.
SPICE_MACROS = (("w32_d256", 32, 256, None, (25,)), ("w32_d512", 32, 512, None, (25,)),
                ("w64_d256", 64, 256, 15, (25,)), ("w32_d1024", 32, 1024, None, (25,)),
                ("w64_d1024", 64, 1024, None, (25,)))   # (name, word bits, words, delay-chain stages, temps C)
# a 16 x 8 macro swept over temperature: the periphery's temperature dependence (same library cells)
TEMPERATURE_PROBE = ("w8_d16", 8, 16, None, (25, 65, 105))
TEMPS_C = (25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125)
CONTROL_NETS = ("wl_en0", "p_en_bar0", "s_en0", "w_en0")   # control outputs in the top subckt (idle: 0, 1, 0, 0)
BLOCKS = {  # block -> (instance in top subckt or in <top>_bank, which)
    "control": ("Xcontrol0", "top"), "row_addr_dff": ("Xrow_address0", "top"),
    "col_addr_dff": ("Xcol_address0", "top"), "data_dff": ("Xdata_dff0", "top"),
    "array": ("Xbitcell_array", "bank"), "port_data": ("Xport_data0", "bank"),
    "port_address": ("Xport_address0", "bank"), "col_decoder": ("Xcol_address_decoder0", "bank"),
}


def _models(site: Path) -> Path:
    return Path(site) / "technology" / "freepdk45" / "models" / "tran_models" / "models_nom"


def _ngspice(deck: Path, timeout_s: float) -> Tuple[str, float]:
    (deck.parent / ".spiceinit").write_text("set ngbehavior=hsa\nset ng_nomodcheck\n")   # as OpenRAM runs ngspice
    t0 = time.time()
    r = subprocess.run(["ngspice", "-b", deck.name], cwd=deck.parent, capture_output=True, text=True,
                       timeout=timeout_s)
    return r.stdout + r.stderr, time.time() - t0


def spice_cell(site: Path, work: Path, temps: Sequence[float] = TEMPS_C, column_rows: int = 256) -> Dict[str, Any]:
    """DC leakage of OpenRAM's FreePDK45 cell_1rw: (a) one cell, Q = 0, wordline 0, bitlines at VDD; (b) a column
    of ``column_rows`` cells (alternating data) with the precharge transistors of OpenRAM's precharge cell off
    (en_bar = VDD) and the bitlines floating to their DC equilibrium. Cell state is set by ``.nodeset``: without it
    the DC solution of the symmetric cell is its metastable point (both nodes ~0.43 V, ~25 uW of crowbar current)."""
    work.mkdir(parents=True, exist_ok=True)
    m, lib = _models(site), Path(site) / "technology" / "freepdk45" / "sp_lib" / "cell_1rw.sp"
    head = f'.include "{m}/PMOS_VTG.inc"\n.include "{m}/NMOS_VTG.inc"\n.include "{lib}"\n'
    sweep = f"dc temp {temps[0]} {temps[-1]} {temps[1] - temps[0]}"
    one = (f"* one cell, bitlines at VDD\n{head}Vvdd vdd 0 {VDD}\nVbl bl 0 {VDD}\nVbr br 0 {VDD}\nVwl wl 0 0\n"
           "X1 bl br wl vdd 0 cell_1rw\n.nodeset v(x1.q)=0 v(x1.q_bar)=1\n.control\n"
           f"{sweep}\nlet p = -v(vdd)*i(vvdd) - v(bl)*i(vbl) - v(br)*i(vbr)\nlet pvdd = -v(vdd)*i(vvdd)\n"
           f"wrdata one.dat p pvdd\n.endc\n.end\n")
    col = [f"* column of {column_rows} cells, precharge off, bitlines floating", head.rstrip(),
           ".subckt c0 bl br wl vdd gnd", "X0 bl br wl vdd gnd cell_1rw", ".nodeset v(x0.q)=0 v(x0.q_bar)=1", ".ends",
           ".subckt c1 bl br wl vdd gnd", "X0 bl br wl vdd gnd cell_1rw", ".nodeset v(x0.q)=1 v(x0.q_bar)=0", ".ends",
           f"Vvdd vdd 0 {VDD}", "Vwl wl 0 0", f"Ven en_bar 0 {VDD}",
           # OpenRAM freepdk45 precharge cell (w32_d256_precharge_0 in the generated netlists)
           "Mupper1 bl en_bar vdd vdd pmos_vtg m=1 w=0.27u l=0.05u pd=0.64u ps=0.64u as=0.03p ad=0.03p",
           "Mupper2 br en_bar vdd vdd pmos_vtg m=1 w=0.27u l=0.05u pd=0.64u ps=0.64u as=0.03p ad=0.03p",
           "Mlower bl en_bar br vdd pmos_vtg m=1 w=0.27u l=0.05u pd=0.64u ps=0.64u as=0.03p ad=0.03p"]
    col += [f"X{i} bl br wl vdd 0 c{i % 2}" for i in range(column_rows)]
    col += [".control", sweep, f"let p = -v(vdd)*i(vvdd)/{column_rows}", "wrdata col.dat p v(bl)", ".endc", ".end"]
    (work / "one.sp").write_text(one)
    (work / "col.sp").write_text("\n".join(col) + "\n")
    res: Dict[str, Any] = {"temps_c": list(temps), "column_rows": column_rows}
    for deck in ("one", "col"):
        log, sec = _ngspice(work / f"{deck}.sp", 3600)
        rows = [list(map(float, l.split())) for l in (work / f"{deck}.dat").read_text().splitlines() if l.strip()]
        if deck == "one":
            res["bitlines_vdd_w"] = [r[1] for r in rows]
            res["vdd_supply_only_w"] = [r[3] for r in rows]
        else:
            res["column_floating_w_per_cell"] = [r[1] for r in rows]
            res["column_bitline_v"] = [r[3] for r in rows]
        res[f"{deck}_seconds"] = round(sec, 1)
    res["boundary_area_um2"] = cell_area_um2(site)
    res["netlist_sha256"] = _sha256(lib)
    return res


def generate_netlist(python: str, work: Path, word_bits: int, words: int, delay_chain_stages: Optional[int]) -> Path:
    """OpenRAM netlist only (no layout, no characterization), same options as physical/openram/run_macro.py."""
    name = f"w{word_bits}_d{words}"
    d = work / name
    sp = d / "out" / f"{name}.sp"
    if sp.exists():
        return sp
    d.mkdir(parents=True, exist_ok=True)
    cfg = (f"word_size = {word_bits}\nnum_words = {words}\nnum_banks = 1\ntech_name = \"freepdk45\"\n"
           "num_rw_ports = 1\nnum_r_ports = 0\nnum_w_ports = 0\nnominal_corner_only = True\n"
           "process_corners = [\"TT\"]\nsupply_voltages = [1.0]\ntemperatures = [25.0]\nnetlist_only = True\n"
           "check_lvsdrc = False\nuse_conda = False\nspice_name = \"ngspice\"\nanalytical_delay = True\n"
           f"trim_netlist = False\noutput_path = \"{d}/out/\"\noutput_name = \"{name}\"\n"
           + (f"delay_chain_stages = {delay_chain_stages}\n" if delay_chain_stages else ""))
    (d / f"{name}_config.py").write_text(cfg)
    site = subprocess.run([python, "-c", "import openram,os;print(os.path.dirname(openram.__file__))"],
                          capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run([python, str(Path(site) / "sram_compiler.py"), "-v", f"{name}_config.py"], cwd=d, check=True,
                   env=dict(os.environ, OPENRAM_TMP=str(d / "tmp") + "/"), capture_output=True)
    return sp


def _split_supplies(text: str, sub: str, insts: Sequence[str]) -> str:
    m = re.search(r"^\.SUBCKT %s\s*\n(.*?)^\.ENDS" % re.escape(sub), text, re.M | re.S)
    stmts: List[List[str]] = []
    buf: List[str] = []
    for line in m.group(1).split("\n"):
        if line.startswith("+") and buf:
            buf.append(line)
            continue
        if buf:
            stmts.append(buf)
        buf = [line]
    if buf:
        stmts.append(buf)
    out, srcs = [], []
    for st in stmts:
        name = st[0].split()[0] if st[0].strip() else ""
        if name in insts:
            toks = " ".join([st[0]] + [s[1:] for s in st[1:]]).split()
            out.append(" ".join(f"vdd_{name}" if t == "vdd" else t for t in toks))
            srcs.append(f"Vm_{name} vdd vdd_{name} 0")
        else:
            out.extend(st)
    return text[:m.start(1)] + "\n".join(out + srcs) + "\n" + text[m.end(1):]


def count_instances(text: str, top: str) -> Dict[str, int]:
    """Flattened count of leaf library cells and transistors in an OpenRAM netlist."""
    subs: Dict[str, Dict[str, int]] = {}
    for m in re.finditer(r"^\.SUBCKT (\S+)(.*?)^\.ENDS", text, re.M | re.S):
        cnt: Dict[str, int] = {}
        toks: List[str] = []

        def flush():
            if toks:
                k = toks[-1] if toks[0][0] in "Xx" else "mos"
                cnt[k] = cnt.get(k, 0) + 1
        for line in m.group(2).split("\n"):
            if line[:1] in ("X", "M", "x", "m"):
                flush()
                toks = line.split()
            elif line.startswith("+") and toks:
                toks += line[1:].split()
        flush()
        subs[m.group(1)] = cnt
    leaf = ("cell_1rw", "dummy_cell_1rw", "replica_cell_1rw", "sense_amp", "write_driver", "dff")
    acc: Dict[str, int] = {}

    def walk(name: str, mult: int) -> None:
        for k, v in subs.get(name, {}).items():
            if k in leaf or k == "mos":
                acc[k if k != "mos" else ("mos_in_" + name if name in leaf else "mos")] = \
                    acc.get(k if k != "mos" else ("mos_in_" + name if name in leaf else "mos"), 0) + mult * v
            if k in subs and k not in leaf:
                walk(k, mult * v)
    walk(top, 1)
    return {k: v for k, v in acc.items() if not k.startswith("mos_in_")}


TILT_OHM = 10e6   # state-setting resistors in every bitcell (see set_states)
LEAK_TEMPS_C = (25, 65, 85, 105)
SETTLE_NS = (8.0, 10.0, 12.0)   # transient stop and the two averaging windows [8, 10] and [10, 12] ns


def set_states(text: str) -> str:
    """Give every bitcell a definite stored state (Q = 0).

    A DC operating point of these netlists is not usable: ngspice's gmin stepping puts every symmetric 6T cell
    at its metastable point (Q = Q_bar = 0.43 V, ~25 uW of crowbar current per cell, measured), with or without
    ``.nodeset``, and source stepping does not converge. The leakage is therefore taken from a transient (UIC)
    that settles. ngspice starts it from the ``.nodeset`` values (Q = 0, Q_bar = VDD; other nodes 0 V), and each
    cell (array, replica and dummies) also gets two 10 MOhm resistors, Q -> gnd and Q_bar -> vdd, that keep the
    state; they carry V(Q)/R + (VDD - V(Q_bar))/R < 2 pA in it (< 0.05 % of the cell's leakage)."""
    for cell in ("cell_1rw", "dummy_cell_1rw"):
        text, n = re.subn(r"(\.SUBCKT %s bl br wl vdd gnd\n(?:.*\n)*?)(\.ENDS)" % cell,
                          r"\1Rtilt_q Q gnd %g\nRtilt_qb Q_bar vdd %g\n.nodeset v(Q)=0 v(Q_bar)=1\n\2"
                          % (TILT_OHM, TILT_OHM), text, count=1,
                          flags=re.I)
        if not n:
            raise ValueError(f"no {cell} subcircuit in the netlist")
    return text


def precharge_idle(text: str, top: str) -> str:
    """Hold the bank's precharge on (p_en_bar = 0) while deselected.

    OpenRAM 1.2.48's control logic turns precharge OFF in a deselected bank (p_en_bar = buf(nand(clk_buf & cs,
    rbl_delay)) = 1 when cs = 0), so idle bitlines float; their DC equilibrium (pulled down by the cells, up by the
    sense amplifiers' PMOS latch through the enabled isolation PMOS) leaves the sense amplifiers' output inverters
    at mid-rail, a crowbar current that grows over tens of ns (measured: :func:`spice_floating_idle`). That is a
    property of OpenRAM's idle protocol, not leakage; a designed SRAM keeps its bitlines precharged (or the sense
    amplifiers isolated) while idle, which is the state simulated here."""
    m = re.search(r"^\.SUBCKT %s\s*\n.*?^\.ENDS" % re.escape(top), text, re.M | re.S)
    body = m.group(0)
    st = re.search(r"^Xbank0\n((?:\+.*\n)+)", body, re.M)
    new = re.sub(r"(?<=\s)p_en_bar0(?=\s)", "gnd", st.group(0))
    if new == st.group(0):
        raise ValueError("bank instance has no p_en_bar0 pin")
    return text.replace(body, body.replace(st.group(0), new))


def _top_nets(text: str, top: str) -> List[str]:
    m = re.search(r"^\.SUBCKT %s\s*\n((?:\+.*\n)+)" % re.escape(top), text, re.M)
    return [re.sub(r"\[(\d+)\]", r"_\1", p) for p in " ".join(l[1:] for l in m.group(1).splitlines()).split()]


def _idle_sources(nets: Sequence[str]) -> List[str]:
    """OpenRAM's idle stimulus (delay.py write_power_stimulus): csb = web = VDD, clk = 0, din = addr = 0."""
    return [f"V{n} {n} 0 DC {VDD if n.lower().startswith(('csb', 'web')) else 0}" for n in nets
            if n not in ("vdd", "gnd") and not n.startswith("dout")]


def _idle_ok(log: str) -> bool:
    """The run finished and the macro is in the idle state (a ramped VDD can latch the control flops selected:
    wordline enable high, which is an access, not idle)."""
    def v(k: str) -> Optional[float]:
        mm = re.search(rf"^{k}\s*=\s*([-0-9.eE+]+)", log, re.M)
        return float(mm.group(1)) if mm else None
    if v("total") is None:
        return False
    return all((v(f"v_{n}") or 0.0) < 0.5 for n in ("wl_en0", "s_en0", "w_en0")) and (v("v_bl0") or 0.0) > 0.9


def spice_macro_leakage(site: Path, netlist: Path, temps: Sequence[float] = LEAK_TEMPS_C,
                        timeout_s: float = 3 * 3600, run: bool = True) -> Dict[str, Any]:
    """Full-macro leakage of an OpenRAM netlist, idle (deselected, precharge held on), one supply per block.

    Transient from 0 V (UIC) to 12 ns with every bitcell tilted into Q = 0 (:func:`set_states`), average supply
    power over [10, 12] ns; [8, 10] ns is recorded as the settling check. One ngspice run per temperature."""
    top = netlist.stem
    work = netlist.parent.parent
    raw = netlist.read_text()
    counts = count_instances(raw, top)
    text = precharge_idle(set_states(raw), top)
    blocks = {k: v for k, v in BLOCKS.items() if re.search(r"^%s\b" % v[0], raw, re.M)}
    text = _split_supplies(text, top, [i for i, w in blocks.values() if w == "top"] + ["Xbank0"])
    text = _split_supplies(text, f"{top}_bank", [i for i, w in blocks.values() if w == "bank"])
    (work / "leak.net.sp").write_text(text)
    nets = _top_nets(text, top)
    src = {k: (f"v.x{top}.vm_{i.lower()}" if w == "top" else f"v.x{top}.xbank0.vm_{i.lower()}")
           for k, (i, w) in blocks.items()}
    t0, t1, t2 = SETTLE_NS
    mdir = _models(site)
    res: Dict[str, Any] = {"temps_c": list(temps), "counts": counts, "netlist_sha256": _sha256(netlist),
                           "state": "deselected (csb = web = VDD, clk = 0), precharge held on, bitcells Q = 0",
                           "window_ns": [t1, t2], "settle_window_ns": [t0, t1], "seconds": []}
    for k in ["total", "total_settle"] + list(blocks):
        res[f"{k}_w"] = []
    res["probe"] = []
    for T in temps:
        # ngspice quirk, measured on w8_d16: the transient runs ~30x faster with exactly one B-source probe
        # (.meas ... par('-I(vvdd)')) in the netlist than with none or with one per block (3.6 s vs 80-115 s vs
        # 34 s), so the blocks are measured after the run from the saved branch currents (same values to 1e-4)
        meas_net = f".meas tran total_b avg par('-I(vvdd)') from={t1}n to={t2}n"
        ctl = [f"meas tran total avg i(vvdd) from={t1}n to={t2}n",
               f"meas tran total_settle avg i(vvdd) from={t0}n to={t1}n"]
        ctl += [f"meas tran {k} avg {v}#branch from={t1}n to={t2}n" for k, v in src.items()]
        ctl += [f"meas tran v_{n} find v(x{top}.{n}) at={t2 - 0.1}n" for n in CONTROL_NETS]
        ctl += [f"meas tran v_bl0 find v(x{top}.xbank0.bl_0_0) at={t2 - 0.1}n"]
        log, sec, start = None, None, None
        # VDD as a step (OpenRAM's stimulus) or a 1 ns ramp (same settled state: the windows start 7 ns after the
        # ramp ends); ngspice crawls through hot step starts and aborts some cool ramp starts, so the other is the
        # fallback
        starts = [("step", f"Vvdd vdd 0 {VDD}"), ("ramp_1ns", f"Vvdd vdd 0 PWL(0 0 1n {VDD})")]
        for start, vsrc in (starts if T < 80 else starts[::-1]):     # hot: ramp first (step starts crawl there)
            deck = (f"* idle leakage at {T} C: precharged, tilted cells, per-block supplies, VDD {start}\n"
                    f'.include "{mdir}/PMOS_VTG.inc"\n.include "{mdir}/NMOS_VTG.inc"\n'
                    f'.include "{work / "leak.net.sp"}"\n'
                    f"{vsrc}\nX{top} {' '.join(nets)} {top}\n" + "\n".join(_idle_sources(nets)) + "\n"
                    f".TEMP {T}\n.option klu\n.OPTIONS RELTOL=0.001 method=gear\n{meas_net}\n.control\n"
                    f"tran 0.5n {t2}n 0 uic\n" + "\n".join(ctl) + "\n.endc\n.end\n")
            name = f"idle_{int(T)}C_{start}"
            (work / f"{name}.sp").write_text(deck)
            logf = work / f"{name}.log"
            if logf.exists() and _idle_ok(logf.read_text()):
                log = logf.read_text()
                break
            if not run:          # collect finished runs only
                continue
            try:   # a step start that has not settled in 40 min is stuck in tiny steps: fall back to the ramp
                log, sec = _ngspice(work / f"{name}.sp", min(timeout_s, 2400.0) if start == "step" else timeout_s)
            except subprocess.TimeoutExpired:
                log = "timeout"
            logf.write_text(log)
            if _idle_ok(log):
                break
            log = None

        def val(k: str) -> Optional[float]:
            mm = re.search(rf"^{re.escape(k)}\s*=\s*([-0-9.eE+]+)", log or "", re.M)
            return float(mm.group(1)) if mm else None
        if log is None:
            for k in ["total", "total_settle"] + list(blocks):
                res[f"{k}_w"].append(None)
            res["seconds"].append(None)
            res["probe"].append({"failed": "ngspice did not finish with a step or a ramped VDD"})
            continue
        res["seconds"].append(None if sec is None else round(sec, 1))
        res["total_w"].append(-VDD * val("total"))
        res["total_settle_w"].append(-VDD * val("total_settle"))
        for k in blocks:      # each block's supply current flows vdd -> vdd_<inst> through Vm (positive = into block)
            res[f"{k}_w"].append(VDD * val(k))
        res["probe"].append({**{n: val(f"v_{n}") for n in CONTROL_NETS}, "bl_0_0": val("v_bl0"), "start": start})
    return res


def spice_floating_idle(site: Path, netlist: Path, period_ns: float, tstop_ns: float = 100.0,
                        timeout_s: float = 6 * 3600) -> Dict[str, Any]:
    """OpenRAM's own idle state, as generated (precharge off, bitlines floating), at 25 C.

    (a) OpenRAM 1.2.48's leakage measurement reproduced (characterizer/delay.py write_power_stimulus +
    stimuli.gen_meas_power): untouched netlist, UIC from 0 V, ``.TRAN 10p 2T 0n 10p``, average VDD power over
    [T, 2T]. (b) the same idle state with the cells tilted into Q = 0 (as a real array holds data) run to
    ``tstop_ns``, average power over later windows: the floating-bitline crowbar in the sense amplifiers."""
    top = netlist.stem
    work = netlist.parent.parent
    raw = netlist.read_text()
    nets = _top_nets(raw, top)
    mdir = _models(site)
    head = f'.include "{mdir}/PMOS_VTG.inc"\n.include "{mdir}/NMOS_VTG.inc"\n'
    inst = f"Vvdd vdd 0 {VDD}\nX{top} {' '.join(nets)} {top}\n" + "\n".join(_idle_sources(nets)) + "\n"
    out: Dict[str, Any] = {"period_ns": period_ns}
    # (a) OpenRAM's measurement
    deck_a = (f"* OpenRAM 1.2.48 power stimulus (leakage), period {period_ns} ns\n{head}.include \"{netlist}\"\n{inst}"
              f".TEMP 25\n.option klu\n.TRAN 10p {2 * period_ns}n 0n 10p UIC\n"
              ".OPTIONS POST=1 RELTOL=0.001 PROBE method=gear ACCT\n"
              f".meas tran leakage_power avg par('(-1*v(vdd)*I(vvdd))') from={period_ns}n to={2 * period_ns}n\n.end\n")
    (work / "openram_window.sp").write_text(deck_a)
    log_a = work / "openram_window.log"
    if not (log_a.exists() and "leakage_power" in log_a.read_text()):
        la, sa = _ngspice(work / "openram_window.sp", timeout_s)
        log_a.write_text(la)
    mm = re.search(r"^leakage_power\s*=\s*([-0-9.eE+]+)", log_a.read_text(), re.M)
    out["openram_window_w"] = float(mm.group(1)) if mm else None
    # (b) long run, cells tilted, precharge as OpenRAM leaves it (off)
    (work / "floating.net.sp").write_text(set_states(raw))
    wins = [(t - 2.0, t) for t in (5.0, 10.0, 20.0, 50.0, 100.0, 200.0) if t <= tstop_ns]
    meas = "\n".join(f".meas tran w{i} avg par('-I(vvdd)') from={a}n to={b}n" for i, (a, b) in enumerate(wins))
    meas += "".join(f"\n.meas tran v_{n} find v(x{top}.{n}) at={tstop_ns}n" for n in CONTROL_NETS)
    meas += f"\n.meas tran v_bl0 find v(x{top}.xbank0.bl_0_0) at={tstop_ns}n"
    deck_b = (f"* OpenRAM idle as generated (precharge off), cells tilted to Q = 0\n{head}"
              f".include \"{work / 'floating.net.sp'}\"\n{inst}.TEMP 25\n.option klu\n"
              f".TRAN 0.5n {tstop_ns}n 0 UIC\n.OPTIONS RELTOL=0.001 method=gear\n{meas}\n.end\n")
    (work / "floating.sp").write_text(deck_b)
    log_b = work / "floating.log"
    if not (log_b.exists() and "w0 " in log_b.read_text()):
        lb, sb = _ngspice(work / "floating.sp", timeout_s)
        log_b.write_text(lb)
    lb = log_b.read_text()

    def val(k: str) -> Optional[float]:
        mm = re.search(rf"^{re.escape(k)}\s*=\s*([-0-9.eE+]+)", lb, re.M)
        return float(mm.group(1)) if mm else None
    out["floating_windows"] = [{"from_ns": a, "to_ns": b,
                                "avg_power_w": (VDD * val(f"w{i}")) if val(f"w{i}") is not None else None}
                               for i, (a, b) in enumerate(wins)]
    out["floating_probe_end"] = {**{n: val(f"v_{n}") for n in CONTROL_NETS}, "bl_0_0": val("v_bl0")}
    return out


def run_spice(openram_python: str, work: Path, macros: Sequence[Tuple[str, int, int, Optional[int], Sequence[int]]] = SPICE_MACROS,
              floating: Sequence[str] = ("w32_d256",), run: bool = True) -> Dict[str, Any]:
    site = Path(subprocess.run([openram_python, "-c", "import openram,os;print(os.path.dirname(openram.__file__))"],
                               capture_output=True, text=True, check=True).stdout.strip())
    ver = (site / "VERSION").read_text().strip()
    ng = subprocess.run(["ngspice", "--version"], capture_output=True, text=True).stdout
    out: Dict[str, Any] = {
        "what": ("ngspice leakage of OpenRAM 1.2.48's FreePDK45 cell and full macro netlists in the idle state "
                 "(transient-settled, precharge held on), and OpenRAM's own idle state and leakage measurement"),
        "conditions": {"process": "TT (models_nom)", "vdd": VDD, "devices": "FreePDK45 NMOS_VTG/PMOS_VTG BSIM4"},
        "tools": {"openram": ver, "ngspice": (re.search(r"ngspice-(\S+)", ng) or [None, None])[1],
                  "models_sha256": {p.name: _sha256(p) for p in sorted(_models(site).glob("*MOS_VTG.inc"))}},
        "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
    }
    out["cell"] = spice_cell(site, work / "cell")
    out["macros"] = []
    tab = {(m["words"], m["word_bits"]): m for m in load_table()["macros"] if m["ports"] == "1rw" and m["banks"] == 1}
    for name, wb, words, dc, temps in macros:
        sp = generate_netlist(openram_python, work, wb, words, dc)
        r = spice_macro_leakage(site, sp, temps=temps, run=run)
        shape = bank_shape(words, wb)
        t = tab.get((words, wb), {})
        r.update({"macro": name, "word_bits": wb, "words": words, "delay_chain_stages": dc, **shape,
                  "openram_reported_leakage_w": ((t.get("spice") or {}).get("leakage_w")),
                  "openram_analytical_leakage_w": ((t.get("analytical") or {}).get("leakage_w"))})
        out["macros"].append(r)
    name, wb, words, dc, temps = TEMPERATURE_PROBE
    sp = generate_netlist(openram_python, work, wb, words, dc)
    probe = spice_macro_leakage(site, sp, temps=temps, run=run)
    rows_p = probe["counts"]["replica_cell_1rw"] - 1          # the replica column has rows + 1 cells
    out["temperature_probe"] = {"macro": name, "word_bits": wb, "words": words, "rows": rows_p,
                                "cols": probe["counts"]["cell_1rw"] // rows_p, **probe}
    out["floating_idle"] = []
    for name in floating:
        wb, words = (int(x) for x in re.match(r"w(\d+)_d(\d+)", name).groups())
        per = (tab[(words, wb)].get("spice") or {}).get("min_period_ns")
        sp = work / name / "out" / f"{name}.sp"
        out["floating_idle"].append({"macro": name, **spice_floating_idle(site, sp, per)})
    return out


# ------------------------------------------------------------------------------------------------
# Publish (pure python on the SPICE record and the OpenRAM table)
# ------------------------------------------------------------------------------------------------

def _lstsq(X: Sequence[Sequence[float]], y: Sequence[float]) -> List[float]:
    import numpy as np

    return [float(v) for v in np.linalg.lstsq(np.asarray(X, float), np.asarray(y, float), rcond=None)[0]]


def bitline_cells(rows: int, cols: int) -> int:
    """Cells whose access transistors hang on a precharged bitline: the array and the replica column (dummy cells'
    bitlines are not connected in OpenRAM's capped array)."""
    c = openram_cells(rows, cols)
    return c["array"] + c["replica"]


def cell_parts_w(temp_c: float, spice: Mapping[str, Any]) -> Dict[str, float]:
    """One cell at ``temp_c``, bitlines at VDD: the part its VDD supplies (inverter subthreshold + gate) and the
    part the bitlines supply (access-transistor leakage into the 0 node + gate), ngspice single-cell DC."""
    c = spice["cell"]
    tot = _interp_log(c["temps_c"], c["bitlines_vdd_w"], temp_c)
    vdd = _interp_log(c["temps_c"], c["vdd_supply_only_w"], temp_c)
    return {"vdd": vdd, "bitline": tot - vdd, "total": tot}


def fit_periphery(macros: Sequence[Mapping[str, Any]], spice: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Periphery terms per temperature from the block supply currents of the simulated macros, after removing the
    cells' own share (from the single-cell simulation, no fit):
    port_data - bitline cells x p_bitline = cols x p_col + word_bits x p_bit (precharge + column mux per column;
    sense amp + write driver per bit), port_address = rows x p_row (decoder + wordline drivers),
    data flops = word_bits x p_dff, fixed = control + address flops + column decoder (mean over macros).
    Least squares over the macros that finished at that temperature."""
    s = spice or {"cell": load_spice()["cell"]}
    temps = sorted({t for m in macros for t, v in zip(m["temps_c"], m["total_w"]) if v is not None})
    out: Dict[str, Any] = {"temps_c": temps, "per_col_w": [], "per_bit_w": [], "per_row_w": [], "per_dff_bit_w": [],
                           "fixed_w": [], "n_macros": []}
    for t in temps:
        ms = [(m, m["temps_c"].index(t)) for m in macros if t in m["temps_c"] and m["total_w"][m["temps_c"].index(t)] is not None]
        pb = cell_parts_w(t, s)["bitline"]
        # one parameter per block (least squares through the origin), so that a single finished macro suffices;
        # the sense amplifier + write driver per bit are folded into the per-column term (over-counts by the column
        # mux ratio, i.e. conservative for words_per_row > 1)
        (a,) = _lstsq([[m["cols"]] for m, _ in ms],
                      [m["port_data_w"][i] - bitline_cells(m["rows"], m["cols"]) * pb for m, i in ms])
        b = 0.0
        (r,) = _lstsq([[m["rows"]] for m, _ in ms], [m["port_address_w"][i] for m, i in ms])
        (d,) = _lstsq([[m["word_bits"]] for m, _ in ms], [m["data_dff_w"][i] for m, i in ms])
        fx = sum(sum((m.get(f"{k}_w") or [0.0] * len(m["temps_c"]))[i] or 0.0
                     for k in ("control", "row_addr_dff", "col_addr_dff", "col_decoder")) for m, i in ms) / len(ms)
        for k, v in (("per_col_w", a), ("per_bit_w", b), ("per_row_w", r), ("per_dff_bit_w", d), ("fixed_w", fx),
                     ("n_macros", len(ms))):
            out[k].append(v)
    return out


def periphery_tscale(spice: Mapping[str, Any]) -> Dict[str, Any]:
    """Temperature factor of the periphery, from the temperature-probe macro: its total minus the cells' share
    (single-cell model), relative to 25 C. Applied to every periphery term fitted at 25 C."""
    m = spice["temperature_probe"]
    ok = [(t, w) for t, w in zip(m["temps_c"], m["total_w"]) if w is not None]
    c = openram_cells(m["rows"], m["cols"])
    nb = c["array"] + c["replica"]
    per = []
    for t, w in ok:
        cp = cell_parts_w(t, spice)
        per.append((t, w - c["total"] * cp["vdd"] - nb * cp["bitline"]))
    p25 = dict(per)[25]
    return {"temps_c": [t for t, _ in per], "factor": [v / p25 for _, v in per],
            "periphery_w": [v for _, v in per], "macro": m["macro"]}


def _interp_t(temps: Sequence[float], vals: Sequence[float], t: float) -> float:
    """Log-linear in temperature, extrapolated beyond the simulated end points (flagged by the caller)."""
    if len(temps) == 1:
        return vals[0]
    if temps[0] <= t <= temps[-1]:
        return _interp_log(temps, [max(v, 1e-30) for v in vals], t)
    i, j = (0, 1) if t < temps[0] else (-2, -1)
    k = (math.log(max(vals[j], 1e-30)) - math.log(max(vals[i], 1e-30))) / (temps[j] - temps[i])
    return math.exp(math.log(max(vals[i], 1e-30)) + k * (t - temps[i]))


def model_terms(rows: int, cols: int, word_bits: int, temp_c: float, spice: Mapping[str, Any],
                bitlines: str = "vdd", fit: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """The structural model's terms for one OpenRAM bank (W). ``bitlines="vdd"``: idle with the precharge on (the
    simulated, validated state); ``"floating"``: the lower bound of an idle bank whose bitlines float with the sense
    amplifiers isolated (cells from the 256-cell floating-column simulation; periphery as precharged)."""
    f = fit or spice["periphery_fit"]
    T = f["temps_c"]
    if len(T) == 1:          # fitted at one temperature: scale with the temperature probe's periphery
        ts = spice.get("periphery_tscale") or periphery_tscale(spice)
        k_t = _interp_t(ts["temps_c"], ts["factor"], temp_c) / _interp_t(ts["temps_c"], ts["factor"], T[0])
        g = lambda k: f[k][0] * k_t
    else:
        g = lambda k: _interp_t(T, f[k], temp_c)
    cp = cell_parts_w(temp_c, spice)
    n_all, n_bl = openram_cells(rows, cols)["total"], bitline_cells(rows, cols)
    if bitlines == "vdd":
        cells = n_all * cp["vdd"] + n_bl * cp["bitline"]
    elif bitlines == "floating":
        cells = n_all * cell_leakage_w(temp_c, "floating", spice)
    else:
        raise ValueError(bitlines)
    out = {"cells": cells,
           "column_periphery": cols * g("per_col_w") + word_bits * g("per_bit_w"),
           "row_periphery": rows * g("per_row_w"),
           "data_dff": word_bits * g("per_dff_bit_w"),
           "fixed": g("fixed_w")}
    out["total"] = sum(out.values())
    return out


def validate_leakage(spice: Mapping[str, Any]) -> Dict[str, Any]:
    """Model vs full-macro ngspice leakage: (a) the array block's supply current against cells x the single-cell
    VDD leakage (no fitted parameter); (b) the total, with the periphery fitted on all macros (in-sample) and with
    that macro left out (leave-one-out)."""
    ms = [m for m in spice["macros"] if any(v is not None for v in m["total_w"])] + [spice["temperature_probe"]]
    rows = []
    for k, m in enumerate(ms):
        others = [x for j, x in enumerate(ms) if j != k]
        loo = fit_periphery(others, spice) if len(others) >= 1 else None
        for i, t in enumerate(m["temps_c"]):
            if m["total_w"][i] is None:
                continue
            mod = model_terms(m["rows"], m["cols"], m["word_bits"], t, spice)
            cp = cell_parts_w(t, spice)
            arr_pred = openram_cells(m["rows"], m["cols"])["total"] * cp["vdd"]
            row = {"macro": m["macro"], "temp_c": t, "spice_w": m["total_w"][i], "model_w": mod["total"],
                   "rel_err": mod["total"] / m["total_w"][i] - 1,
                   "array_block_spice_w": m["array_w"][i], "array_block_cell_model_w": arr_pred,
                   "array_block_rel_err": arr_pred / m["array_w"][i] - 1,
                   "cells_share_model": mod["cells"] / mod["total"],
                   "settling_rel": m["total_w"][i] / m["total_settle_w"][i] - 1}
            if loo and (t in loo["temps_c"] or len(loo["temps_c"]) == 1):
                ml = model_terms(m["rows"], m["cols"], m["word_bits"], t, spice, fit=loo)
                row["loo_model_w"] = ml["total"]
                row["loo_rel_err"] = ml["total"] / m["total_w"][i] - 1
            if t == 25:
                row["openram_reported_w"] = m.get("openram_reported_leakage_w")
                row["calibrated_analytical_w"] = (m["openram_analytical_leakage_w"] * load_table()["calibration"]
                                                  ["leakage_w"]["ratio"] if m.get("openram_analytical_leakage_w")
                                                  else None)
            rows.append(row)
    errs = [abs(r["rel_err"]) for r in rows]
    loo = [abs(r["loo_rel_err"]) for r in rows if "loo_rel_err" in r]
    arr = [abs(r["array_block_rel_err"]) for r in rows]
    return {"rows": rows, "max_abs_rel_err": max(errs), "max_abs_loo_rel_err": max(loo) if loo else None,
            "max_abs_array_block_rel_err": max(arr), "macros": [m.get("macro") for m in ms]}


PRESET_TEMPS_C = (25, 45, 50, 65, 85, 105)
PRESET_TEMP_C = 50        # recommended preset temperature: the self-consistent SRAM junction temperature in decode
SRAM_INTRA_BANK_WIRE_PJ_PER_BIT = 0.0297   # docs/backends/OPENRAM.md table: 32 KiB, 4 x 1024 banks, silicon M6 wire


def preset_leakage(spice: Mapping[str, Any]) -> Dict[str, Any]:
    """Leakage of the preset levels from the structural model at several junction temperatures, precharged idle
    (the validated state; the preset value) and the floating-bitline lower bound, next to the current openram
    backend (table calibration) and the presets' 0."""
    from noblewoods.backends import openram as orb

    sim_t = spice["periphery_fit"]["temps_c"]
    out: Dict[str, Any] = {}
    for lvl, L in LEVELS.items():
        n, sb = level_sub_banks(lvl)
        rows = {}
        for t in PRESET_TEMPS_C:
            for bl, tag in (("vdd", "precharged"), ("floating", "floating_lower_bound")):
                terms = model_terms(sb["rows"], sb["cols"], L["word_bits"], t, spice, bitlines=bl)
                rows[f"{t}C_{tag}"] = {"leakage_w": n * terms["total"],
                                       "parts_w": {k: n * v for k, v in terms.items() if k != "total"},
                                       "periphery_extrapolated": not sim_t[0] <= t <= sim_t[-1]}
        words = L["bank_bytes"] * 8 // L["word_bits"]
        mm = orb.macro("freepdk45", words, L["word_bits"], words // sb["words"], "1rw")
        out[lvl] = {"sub_banks": n, "sub_bank": sb, "model": rows,
                    "openram_backend_w": (L["capacity_bytes"] // L["bank_bytes"]) * mm["leakage_w"],
                    "openram_backend_basis": mm["basis"]["leakage_w"], "preset_w": 0.0}
    out["acc_note"] = ACC_NOTE
    return out


def prepared_spice(spice: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The SPICE record with the periphery fit (finished macros + the temperature probe) and its T-scale."""
    s = dict(spice or load_spice())
    fit_set = [m for m in s["macros"] if any(v is not None for v in m["total_w"])] + [s["temperature_probe"]]
    s["periphery_fit"] = fit_periphery(fit_set, s)
    s["periphery_tscale"] = periphery_tscale(s)
    return s


def build(spice: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    s = prepared_spice(spice)
    val = validate_leakage(s)
    cal = load_table()["calibration"]
    pl = preset_leakage(s)
    en = energy_check(s)
    ar = area_check(s)
    bc = {"sram": bank_conflict("sram"), "acc": bank_conflict("acc", row_bytes=(4, 1024), windows=(1,))}
    word_row = [r for r in bc["sram"]["rows"] if r["row_bytes"] == 8][0]
    sram_bank = [b for b in en["preset_banks"] if b["level"] == "sram" and b["sub_banks"] == 4][0]
    acc_bank = [b for b in en["preset_banks"] if b["level"] == "acc" and b["sub_banks"] == 8][0]
    preset_values = {
        "temp_c": PRESET_TEMP_C,
        "sram": {"leakage_w": pl["sram"]["model"][f"{PRESET_TEMP_C}C_precharged"]["leakage_w"],
                 "energy_pj_per_bit": sram_bank["read_pj_per_bit"] + SRAM_INTRA_BANK_WIRE_PJ_PER_BIT,
                 "area_mm2": [r for r in ar["levels"]["sram"] if r["sub_banks"] == 4][0]["area_mm2"],
                 "random_access_efficiency": word_row["retry_window1_aligned"]},
        "acc": {"leakage_w": pl["acc"]["model"][f"{PRESET_TEMP_C}C_precharged"]["leakage_w"],
                "energy_pj_per_bit": acc_bank["read_pj_per_bit"],
                "random_access_efficiency": None},
        "notes": {
            "leakage_w": (f"structural model at {PRESET_TEMP_C} C in the documented SRAM fixture; multi-temperature values "
                          "are available in preset_leakage. Model Tj for the specific package separately"),
            "sram.energy_pj_per_bit": ("openram backend 32 KB bank = 4 x 1024x64 single banks (analytical x 0.170 "
                                       "read ratio from 2 SPICE points) + intra-bank wiring 0.0297 pJ/b "
                                       "(docs/backends/OPENRAM.md, 32 KiB 4 x 1024 row); the bank-to-port wire stays "
                                       "on the sram_bus link"),
            "acc.energy_pj_per_bit": "openram backend 256x32 bank (1 KiB, SPICE energy), 8 per 8 KiB macro",
            "acc.random_access_efficiency": "acc holds psum/output only (meta.residency): no gathers; leave 1.0",
            "sram.area_mm2": "512 x OpenRAM 32 KB (4 x 64x1024 FreePDK45 layout, placement bbox)",
        },
    }
    return {
        "preset_values": preset_values,
        "what": ("FreePDK45/OpenRAM-derived values for the tile presets' sram and acc levels: leakage from a "
                 "structural model (cells x ngspice cell leakage + per-column/per-row/fixed periphery from block-split "
                 "full-macro DC operating points), the energy calibration re-derived with DC leakage, OpenRAM area, and "
                 "a bank-conflict model for random_access_efficiency"),
        "code": "noblewoods/derivations/sram_openram.py",
        "cell": s["cell"],
        "periphery_fit": s["periphery_fit"],
        "periphery_tscale": s["periphery_tscale"],
        "leakage_validation": val,
        "openram_leakage_is_not_dc": {
            "finding": ("OpenRAM 1.2.48 measures 'leakage' as the average VDD power over [T, 2T] of a UIC transient "
                        "started with every node at 0 V (characterizer/delay.py write_power_stimulus, stimuli.py "
                        "gen_meas_power; T = the last period its min-period search tried, 1.3-2.0 ns), with the bank "
                        "deselected so the precharge is off and the bitlines float: power-up settling plus the "
                        "sense-amplifier crowbar of floating bitlines, not leakage. Its own logs show the trimmed "
                        "netlist (fewer devices) 'leaking' more than the full one (w32_d256: 0.393 vs 0.251 mW), and "
                        "the four values are not monotonic in size (8k cells 251 uW, 16k cells 159 uW)."),
            "reproduction": s.get("floating_idle"),
            "table_points": {p["macro"]: p["spice_over_analytical"] for p in cal["leakage_w"]["points"]},
        },
        "preset_leakage": pl,
        "energy": en,
        "area": ar,
        "bank_conflict": bc,
        "provenance": {
            "openram_table": {"path": _rel(TABLE_PATH), "sha256": _sha256(TABLE_PATH)},
            "spice_record": {"path": _rel(SPICE_PATH), "sha256": _sha256(SPICE_PATH)} if SPICE_PATH.exists() else None,
            "spice_tools": s.get("tools"), "spice_date_utc": s.get("date_utc"),
            "references": ["W. Strecker, PhD thesis, Carnegie Mellon 1970 (memory interference, closed form)",
                           "D. P. Bhandarkar, 'Analysis of memory interference in multiprocessors', IEEE Trans. "
                           "Computers C-24(9), 1975 (blocked requests resubmitted)",
                           "OpenRAM 1.2.48 (VLSIDA), FreePDK45 v1.4 BSIM4 models (NCSU, Apache-2.0)"],
        },
    }


# ------------------------------------------------------------------------------------------------
def load_published() -> Dict[str, Any]:
    return json.loads(JSON_PATH.read_text())


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("spice", "publish"))
    ap.add_argument("--openram-python", default=str(Path.home() / ".noblewoods" / "openram" / "venv" / "bin" / "python"),
                    help="python of the OpenRAM 1.2.48 venv (third_party/openram/install.sh)")
    ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "nw_sram_openram"),
                    help="scratch dir for netlists and decks (existing results there are reused)")
    ap.add_argument("--collect-only", action="store_true", help="record finished runs, start no new macro run")
    a = ap.parse_args(argv)
    if a.stage == "spice":
        SPICE_PATH.write_text(json.dumps(run_spice(a.openram_python, Path(a.work), run=not a.collect_only), indent=1))
        return
    JSON_PATH.write_text(json.dumps(build(), indent=1))


if __name__ == "__main__":
    main()

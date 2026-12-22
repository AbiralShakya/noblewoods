"""OpenRAM-characterized SRAM macros, and on-chip SRAM levels built from them.

This backend turns "an on-chip SRAM of C bytes, banked as M macros" into the
numbers a ``MemoryLevel`` needs (capacity, bandwidth, energy per bit, area,
leakage, latency), from macros that OpenRAM actually compiled and characterized.
Nothing here is a literature constant: every macro number comes from the table
``data/openram/<tech>.json`` written by ``physical/openram/build_table.py`` from
OpenRAM runs (layout + analytical model for the whole sweep, ngspice for a
subset), and every derived number is arithmetic on those entries.

Two functions read and apply the characterization:

``macro(tech, words, word_bits, banks, ports)``
    One SRAM macro. Exact table entries are returned as characterized; other
    sizes inside the table are interpolated (power law between neighbouring
    grid points) and carry the table's leave-one-out interpolation error. More
    words than one OpenRAM bank holds needs ``banks > 1``: the macro is then
    *composed* of ``banks`` single-bank macros (one active per access), and the
    inter-bank wiring is NOT included (OpenRAM 1.2.48 does not build it either;
    its multi-bank output is a Verilog wrapper). Outside the table: ``LookupError``.

``sram_level(tech, capacity_bytes, macro_kb, word_bits, port_bits_per_cycle, freq_ghz, *,
             distribution_pj_per_bit, distribution_latency_ns, distribution_area_mm2, charge)``
    A whole on-chip level: ``M = capacity / macro`` macros, ``port_bits_per_cycle / word_bits``
    of them accessed per cycle. The wiring between the macros and the level's
    port is an explicit, required term supplied by the silicon layer (a 2D wire
    link: ``LinkModel.energy_pj_per_bit`` for the H-tree/bus length; see the docs).
    Returns only ``MemoryLevel`` fields; ``sram_level_breakdown`` returns the parts.

Errors are reported, never hidden: each macro value says whether it is
``table`` or ``interpolated``, and which energy basis it rests on (``spice_full``:
ngspice on OpenRAM's untrimmed netlist; ``analytical_calibrated``: OpenRAM's
analytical model scaled by the SPICE/analytical ratio measured on the SPICE
subset, with that ratio's spread as its error). See the table's ``validation``.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vlsr._resources import RESOURCE_ROOT, resource_path

BACKEND = "openram"
SLOT = "memory_level"

_REPO = RESOURCE_ROOT
DATA_DIR = resource_path("data", "openram")

# Quantities the table carries per macro, and how they combine when a macro is composed of banks
# ("one": one bank is active per access; "sum": every bank contributes).
FIELDS = {
    "read_energy_pj": "one",
    "write_energy_pj": "one",
    "leakage_w": "sum",
    "area_mm2": "sum",
    "clk_to_dout_ns": "one",
    "min_period_ns": "one",
}

CHARGES = ("read", "write", "max")


class TableMissing(FileNotFoundError):
    """The characterized table for this technology has not been generated."""


def table_path(tech: str) -> Path:
    return DATA_DIR / f"{tech}.json"


@lru_cache(maxsize=None)
def load_table(tech: str) -> Dict[str, Any]:
    p = table_path(tech)
    if not p.exists():
        raise TableMissing(f"no OpenRAM table for tech {tech!r} at {p}; supply "
                           f"the corresponding OpenRAM characterization table")
    table = json.loads(p.read_text())
    identity = table.get("tech") if isinstance(table, dict) else None
    if not isinstance(table, dict) or table.get("schema") != "vlsr.sram.openram/1" or identity != tech:
        raise ValueError(f"OpenRAM table {p.name}: expected an OpenRAM table for {tech!r}, "
                         f"got {identity!r}")
    return table


def available(tech: str) -> bool:
    return table_path(tech).exists()


# ------------------------------------------------------------------------------------------
# Table lookup and interpolation
# ------------------------------------------------------------------------------------------

def _grid(tech: str, ports: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """(words, word_bits) -> best-estimate entry, single-bank macros of this port type."""
    t = load_table(tech)
    g = {}
    for m in t["macros"]:
        best = m.get("best") or {}
        complete = all((best.get(f) or {}).get("value") for f in FIELDS)
        if m["ports"] == ports and m["banks"] == 1 and complete:
            g[(m["words"], m["word_bits"])] = m
    return g


def _value(entry, field) -> Tuple[Optional[float], Dict[str, Any]]:
    b = entry["best"].get(field)
    if b is None or b.get("value") is None:
        return None, {}
    return float(b["value"]), b


def _bracket(xs: List[int], x: float) -> Optional[Tuple[int, int]]:
    xs = sorted(set(xs))
    if x in xs:
        return (int(x), int(x))
    lo = [v for v in xs if v < x]
    hi = [v for v in xs if v > x]
    if not lo or not hi:
        return None
    return (lo[-1], hi[0])


def _interp_1bank(tech: str, words: int, word_bits: int, ports: str) -> Dict[str, Any]:
    g = _grid(tech, ports)
    if not g:
        raise LookupError(f"OpenRAM table {tech!r} has no single-bank {ports} macros")
    bb = _bracket([b for (w, b) in g], word_bits)
    # depths characterized at both bracketing widths (the grid may be ragged where runs did not finish)
    common = None if bb is None else sorted({w for (w, b) in g if b == bb[0]} & {w for (w, b) in g if b == bb[1]})
    bw = _bracket(common, words) if common else None
    if bw is None or bb is None:
        have_w = sorted({w for (w, b) in g})
        have_b = sorted({b for (w, b) in g})
        raise LookupError(f"{words} words x {word_bits} bits ({ports}) is outside the characterized table "
                          f"(words {have_w}, word_bits {have_b}); not extrapolating")
    exact = bw[0] == bw[1] and bb[0] == bb[1]
    corners = {(w, b) for w in bw for b in bb}
    missing = [c for c in corners if c not in g]
    if missing:
        raise LookupError(f"cannot interpolate {words}x{word_bits} ({ports}): table lacks {sorted(missing)} "
                          f"(those OpenRAM runs did not finish; see the table's 'runs')")
    t = load_table(tech)
    out: Dict[str, Any] = {"basis": {}, "error": {}, "corners": sorted(corners)}

    def frac(lo, hi, x):
        return 0.0 if lo == hi else (math.log2(x) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))

    fw, fb = frac(bw[0], bw[1], words), frac(bb[0], bb[1], word_bits)
    for field in FIELDS:
        vals, metas = {}, []
        for c in corners:
            v, meta = _value(g[c], field)
            if v is None or v <= 0:
                vals = None
                break
            vals[c] = v
            metas.append(meta)
        if vals is None:
            out[field] = None
            continue
        # bilinear in (log2 words, log2 bits) of log(value): a power law between grid points
        lv = lambda w, b: math.log(vals[(w, b)])
        v0 = (1 - fw) * lv(bw[0], bb[0]) + fw * lv(bw[1], bb[0])
        v1 = (1 - fw) * lv(bw[0], bb[1]) + fw * lv(bw[1], bb[1])
        out[field] = math.exp((1 - fb) * v0 + fb * v1)
        bases = sorted({m.get("basis", "?") for m in metas})
        errs = [m.get("rel_err") for m in metas]
        # None = not known (e.g. a calibration from a single SPICE point); never reported as zero
        model_err = None if any(e is None for e in errs) else max(errs)
        err = {"model_rel": model_err}
        scopes = sorted({m.get("calibration_scope") for m in metas if m.get("calibration_scope")})
        if scopes:
            err["calibration_scope"] = scopes[0]
        if not exact:
            ie = t.get("interpolation_error", {}).get(ports, {}).get(field)
            err["interpolation_rel"] = ie["max_abs_rel"] if ie else None
        out["basis"][field] = ("table" if exact else "interpolated") + ":" + "+".join(bases)
        out["error"][field] = err
    first = g[sorted(corners)[0]]
    out["provenance_runs"] = [g[c].get("name") for c in sorted(corners)]
    out["exact"] = exact
    if exact:
        out["organisation"] = {k: first.get(k) for k in ("rows", "cols", "words_per_row")}
    return out


def max_words_per_bank(tech: str, word_bits: int, ports: str) -> int:
    """Deepest single-bank macro of this width that the table holds (OpenRAM's own limit is 4096 words
    for most widths; a run that did not finish lowers it here, it is never guessed)."""
    g = _grid(tech, ports)
    have = sorted({b for (w, b) in g})
    bb = _bracket(have, word_bits)
    if bb is None:
        raise LookupError(f"no {word_bits}-bit {ports} macros in the {tech} table (have widths {have})")
    return min(max(w for (w, b) in g if b == bb[0]), max(w for (w, b) in g if b == bb[1]))


def macro(tech: str, words: int, word_bits: int, banks: int, ports: str, *,
          leakage: str = "table", temp_c: Optional[float] = None, node_scaled: bool = True) -> Dict[str, Any]:
    """Characterized SRAM macro of ``words`` x ``word_bits`` split into ``banks`` equal banks.

    Energies are per access of one ``word_bits`` word (one bank active); leakage and area
    sum over the banks. Raises ``LookupError`` outside the characterized table and
    ``TableMissing`` if the table was never generated.

    Leakage is the table's structural idle leakage (physical/openram/leakage.py: deselected, wordlines off,
    precharge held on) at the table's temperature (25 C). ``temp_c`` moves it to another junction temperature by
    the ratio measured on the full netlists that were simulated at both temperatures (``leakage_temperature_ratio``);
    outside the measured temperatures it raises. ``leakage`` must be "table" (the only source).

    Under ``vlsr.node_scaling.use(node)`` (a predictive 7, 5 or 3 nm evaluation) the 45 nm macro's access
    energies, area and leakage are scaled by that node's SRAM factors and the source says so; ``node_scaled=False``
    returns the characterized table entry regardless.
    """
    if banks < 1 or banks & (banks - 1):
        raise ValueError(f"banks must be a power of two >= 1, got {banks}")
    if words % banks:
        raise ValueError(f"{words} words do not split into {banks} equal banks")
    bank_words = words // banks
    limit = max_words_per_bank(tech, word_bits, ports)
    if bank_words > limit:
        need = 1
        while words // need > limit:
            need *= 2
        raise LookupError(f"the {tech} table's deepest {word_bits}-bit {ports} bank has {limit} words; "
                          f"{words} words need banks >= {need}")
    b = _interp_1bank(tech, bank_words, word_bits, ports)
    t = load_table(tech)
    r: Dict[str, Any] = {
        "tech": tech, "words": words, "word_bits": word_bits, "banks": banks, "ports": ports,
        "bank_words": bank_words, "capacity_bytes": words * word_bits / 8,
    }
    for field, how in FIELDS.items():
        v = b.get(field)
        r[field] = None if v is None else (v * banks if how == "sum" else v)
    if leakage != "table":
        raise ValueError(f"leakage must be 'table' (the table's structural idle leakage), got {leakage!r}")
    if temp_c is not None and r["leakage_w"] is not None:
        tr = leakage_temperature_ratio(tech, temp_c)
        r["leakage_w"] *= tr["ratio"]
        b["basis"]["leakage_w"] = f"{b['basis']['leakage_w']}@{temp_c:g}C"
        b["error"]["leakage_w"] = dict(b["error"].get("leakage_w") or {}, temperature_ratio=tr)
    r["read_pj_per_bit"] = r["read_energy_pj"] / word_bits if r["read_energy_pj"] else None
    r["write_pj_per_bit"] = r["write_energy_pj"] / word_bits if r["write_energy_pj"] else None
    r["max_freq_ghz"] = 1.0 / r["min_period_ns"] if r["min_period_ns"] else None
    r["basis"] = b["basis"]
    r["error"] = b["error"]
    r["organisation"] = b.get("organisation")
    notes = []
    if banks > 1:
        notes.append(f"composed of {banks} x {bank_words}-word single-bank OpenRAM macros (one active per access); "
                     "bank-select logic and inter-bank wiring are NOT included -- supply them as distribution")
    r["notes"] = notes
    prov = t["provenance"]
    from vlsr import node_scaling
    scaling = node_scaling.active() if node_scaled else None
    ebasis = b["basis"].get("read_energy_pj", "")
    caveat = ("ngspice energies are on OpenRAM's schematic netlist without wire or junction-area parasitics "
              "(a lower bound for a fabricated macro)" if "spice" in ebasis or "calibrated" in ebasis else "")
    ierr = (b["error"].get("read_energy_pj") or {}).get("interpolation_rel")
    r["source"] = (f"OpenRAM {prov['versions'].get('openram')} {tech} "
                   f"{t['conditions']['process']}/{t['conditions']['vdd']}V/{t['conditions']['temp_c']}C; "
                   f"{'exact' if b['exact'] else 'interpolated from ' + ', '.join(b['provenance_runs'])}"
                   + (f" (leave-one-out interpolation error up to {100 * ierr:.0f}%)" if ierr else "")
                   + f"; energy basis {ebasis}"
                   + (f"; {caveat}" if caveat else "")
                   + (f"; {banks} banks composed, inter-bank wiring not included" if banks > 1 else "")
                   + f"; table {_rel(table_path(tech))}")
    if scaling is not None:
        node_scaling.scale_sram_macro(r, scaling)
        for k in ("read_pj_per_bit", "write_pj_per_bit"):
            if r[k] is not None:
                r[k] *= scaling.f("sram_energy")
    return r


def leakage_temperature_ratio(tech: str, temp_c: float) -> Dict[str, Any]:
    """Idle leakage at ``temp_c`` over the table's temperature, from the SPICE runs that measured the structural
    idle leakage at several temperatures (record ``results.leakage_structural_by_temp``): per macro, log-linear
    interpolation between its measured temperatures; the geometric mean over macros, with their spread. Raises
    outside the measured range (no extrapolation)."""
    import gzip

    t = load_table(tech)
    t0 = float(t["conditions"]["temp_c"])
    if math.isclose(temp_c, t0):                       # the table's own temperature: no move
        return {"ratio": t0 / t0, "macros": [], "n": int(), "spread": None, "temp_c": temp_c, "table_temp_c": t0}
    temperature_data = DATA_DIR / "temperature_leakage.json"
    measurements = json.loads(temperature_data.read_text())["runs"] if temperature_data.is_file() else {}
    ratios, used = [], []
    for e in t["macros"]:
        for run in (e.get("runs") or {}).values():
            name = (run or {}).get("name") if isinstance(run, dict) else None
            rec_p = DATA_DIR / "runs" / str(name) / "record.json.gz" if name else None
            if not name:
                continue
            if rec_p.is_file():
                by_t = ((json.loads(gzip.decompress(rec_p.read_bytes())).get("results") or {})
                        .get("leakage_structural_by_temp") or {})
            else:
                by_t = measurements.get(name, {}).get("leakage_w_by_temp_c", {})
            pts = sorted((float(k), float(v)) for k, v in by_t.items() if v)
            if len(pts) < 2 or not pts[0][0] <= temp_c <= pts[-1][0] or not any(math.isclose(x, t0) for x, _ in pts):
                continue
            ref = next(v for x, v in pts if math.isclose(x, t0))
            for (x0, v0), (x1, v1) in zip(pts, pts[1:]):
                if x0 <= temp_c <= x1:
                    w = (temp_c - x0) / (x1 - x0)
                    ratios.append(math.exp((1 - w) * math.log(v0) + w * math.log(v1)) / ref)
                    used.append(name)
                    break
    if not ratios:
        raise LookupError(f"no {tech} macro has structural leakage measured at temperatures bracketing {temp_c} C; "
                          f"run physical/openram/leakage.py --temp-c {temp_c:g} on a SPICE macro")
    g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    return {"ratio": g, "macros": sorted(set(used)), "n": len(ratios),
            "spread": (max(ratios) - min(ratios)) / g if len(ratios) > 1 else None, "temp_c": temp_c,
            "table_temp_c": t0}


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(_REPO))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------
# A whole SRAM level built from macros
# ------------------------------------------------------------------------------------------

def _require(name, v):
    if v is None:
        raise ValueError(f"{name} must be given (no default: it is a physical input)")
    if not isinstance(v, (int, float)) or v < 0 or math.isnan(v):
        raise ValueError(f"{name} must be a non-negative number, got {v!r}")
    return float(v)


def sram_level_breakdown(tech: str, capacity_bytes: float, macro_kb: float, word_bits: int,
                         port_bits_per_cycle: int, freq_ghz: float, *,
                         distribution_pj_per_bit: float, distribution_latency_ns: float,
                         distribution_area_mm2: float, charge: str, ports: str = "1rw",
                         name: str = "sram", leakage: str = "table",
                         temp_c: Optional[float] = None, characterized_macro=None) -> Dict[str, Any]:
    """Everything ``sram_level`` derives, with the parts kept apart (``leakage``/``temp_c``: see ``macro``)."""
    dist_e = _require("distribution_pj_per_bit", distribution_pj_per_bit)
    dist_t = _require("distribution_latency_ns", distribution_latency_ns)
    dist_a = _require("distribution_area_mm2", distribution_area_mm2)
    if charge not in CHARGES:
        raise ValueError(f"charge must be one of {CHARGES} (which access energy MemoryLevel.energy_pj_per_bit "
                         f"stands for), got {charge!r}")
    if freq_ghz is None or freq_ghz <= 0:
        raise ValueError("freq_ghz must be given and > 0")
    macro_bytes = macro_kb * 1024
    n_macros = capacity_bytes / macro_bytes
    if abs(n_macros - round(n_macros)) > 1e-9 or round(n_macros) < 1:
        raise ValueError(f"capacity {capacity_bytes} B is not a whole number of {macro_kb} KB macros")
    n_macros = int(round(n_macros))
    words = macro_bytes * 8 / word_bits
    if abs(words - round(words)) > 1e-9:
        raise ValueError(f"{macro_kb} KB is not a whole number of {word_bits}-bit words")
    words = int(round(words))
    banks = 1
    if characterized_macro is None:
        limit = max_words_per_bank(tech, word_bits, ports)
        while words // banks > limit:
            banks *= 2
        m = macro(tech, words, word_bits, banks, ports, leakage=leakage, temp_c=temp_c)
    else:
        m = characterized_macro
    if port_bits_per_cycle % word_bits:
        raise ValueError(f"port_bits_per_cycle {port_bits_per_cycle} is not a multiple of word_bits {word_bits}")
    active = port_bits_per_cycle // word_bits
    ports_per_macro = {"1rw": 1, "1rw1r": 2}[ports]
    if active > n_macros * ports_per_macro:
        raise ValueError(f"{active} macro accesses per cycle requested but only {n_macros} macros x "
                         f"{ports_per_macro} port(s) exist")
    if m["max_freq_ghz"] is None:
        raise ValueError("macro has no characterized minimum period")
    if freq_ghz > m["max_freq_ghz"] * (1 + 1e-9):
        raise ValueError(f"{freq_ghz} GHz exceeds the macro's characterized maximum {m['max_freq_ghz']:.3f} GHz "
                         f"(min period {m['min_period_ns']:.3f} ns); use smaller macros or a lower clock")
    assumptions = {}
    t = load_table(tech)
    energy_fields = {"read": ["read_energy_pj"], "write": ["write_energy_pj"],
                     "max": ["read_energy_pj", "write_energy_pj"]}[charge]
    for level_field, macro_fields in (("energy_pj_per_bit", energy_fields), ("leakage_w", ["leakage_w"]),
                                      ("latency_ns", ["clk_to_dout_ns"])):
        cal_parts = []
        for f in macro_fields:
            if "analytical_calibrated" in m["basis"].get(f, ""):
                scope = (m["error"].get(f) or {}).get("calibration_scope", "all")
                c = (t.get("calibration_by_ports", {}).get(scope, {}).get(f) if scope != "all" else None) \
                    or t["calibration"][f]
                pts = ", ".join(p_["macro"] for p_ in c["points"])
                kind = c.get("rel_err_kind", "spread")
                err = ("unknown (one SPICE point)" if c["rel_err"] is None
                       else f"+/-{100 * c['rel_err']:.0f}% ({kind})")
                model = {"constant": "a constant (geometric mean)",
                         "power_law_bits": "a power law in bank bits"}.get(c.get("model"), "a constant")
                caps = []
                for p_ in c["points"]:
                    mm = re.search(r"_w(\d+)_d(\d+)_", p_["macro"])
                    if mm:
                        caps.append(int(mm.group(1)) * int(mm.group(2)))
                bits = (words // banks) * word_bits
                where = ("inside the bit-count range of the calibration macros" if caps and min(caps) <= bits <= max(caps)
                         else "outside the bit-count range of the calibration macros, so the ratio is extrapolated")
                cal_parts.append(f"{f} = OpenRAM analytical model x the ngspice/analytical ratio fitted as {model} "
                                 f"to {c['n']} SPICE-characterized macros ({pts}); error {err}; this "
                                 f"{words // banks}x{word_bits} bank was not SPICE-simulated and is {where}")
        if cal_parts:
            assumptions[level_field] = ("; ".join(cal_parts) + ". Replacement: run physical/openram/sweep.py "
                                        f"--plan spice for {words // banks}x{word_bits} {ports} and rebuild the table.")
    per_bit = {"read": m["read_pj_per_bit"], "write": m["write_pj_per_bit"]}
    per_bit["max"] = max(per_bit["read"], per_bit["write"])
    macro_pj_per_bit = per_bit[charge]
    bandwidth = port_bits_per_cycle * freq_ghz * 1e9 / 8.0
    fields = {
        "name": name,
        "capacity_bytes": float(capacity_bytes),
        "bandwidth_bytes_per_s": bandwidth,
        "energy_pj_per_bit": macro_pj_per_bit + dist_e,
        "latency_ns": m["clk_to_dout_ns"] + dist_t,
        "access_granularity_bytes": word_bits / 8.0,
        "location": "on_die",
        "area_mm2": n_macros * m["area_mm2"] + dist_a,
        "leakage_w": n_macros * m["leakage_w"],
        "assumptions": assumptions,
        "source": (f"openram backend: {n_macros} x {macro_kb:g} KB macros ({words} x {word_bits} b, {banks} bank(s), "
                   f"{ports}); {active} accessed per cycle at {freq_ghz:g} GHz; energy = macro {charge} "
                   f"{macro_pj_per_bit:.4g} pJ/b [{m['basis'][charge + '_energy_pj' if charge != 'max' else 'read_energy_pj']}] "
                   f"+ distribution {dist_e:.4g} pJ/b (caller-supplied); area/latency include caller-supplied "
                   f"distribution {dist_a:g} mm2 / {dist_t:g} ns; {m['source']}"),
    }
    return {
        "fields": fields,
        "macro": m,
        "n_macros": n_macros,
        "active_macros_per_cycle": active,
        "macro_pj_per_bit": per_bit,
        "distribution": {"pj_per_bit": dist_e, "latency_ns": dist_t, "area_mm2": dist_a},
        "energy_share_distribution": dist_e / (macro_pj_per_bit + dist_e) if (macro_pj_per_bit + dist_e) else 0.0,
        "power_at_full_bandwidth_w": (macro_pj_per_bit + dist_e) * 1e-12 * bandwidth * 8.0,
    }


def sram_level(tech: str, capacity_bytes: float, macro_kb: float, word_bits: int,
               port_bits_per_cycle: int, freq_ghz: float, *,
               distribution_pj_per_bit: float, distribution_latency_ns: float,
               distribution_area_mm2: float, charge: str, ports: str = "1rw",
               name: str = "sram", leakage: str = "table", temp_c: Optional[float] = None) -> Dict[str, Any]:
    """``MemoryLevel`` fields for an on-chip SRAM of ``capacity_bytes`` built from ``macro_kb`` macros.

    ``port_bits_per_cycle`` is the level's total width per cycle (e.g. 256 bits/bank x active banks);
    ``charge`` says which access energy ``energy_pj_per_bit`` stands for ("read", "write" or "max").
    The distribution terms (macro <-> level port wiring) are required; pass the silicon layer's
    2D wire numbers, or 0 explicitly and attach the wire as the level's ``link`` instead (never both).
    """
    return sram_level_breakdown(tech, capacity_bytes, macro_kb, word_bits, port_bits_per_cycle, freq_ghz,
                                distribution_pj_per_bit=distribution_pj_per_bit,
                                distribution_latency_ns=distribution_latency_ns,
                                distribution_area_mm2=distribution_area_mm2, charge=charge, ports=ports,
                                name=name, leakage=leakage, temp_c=temp_c)["fields"]


def htree_distribution(area_mm2: float, word_bits: int, capacity_bytes: float, *, silicon_tech: str,
                       clock_ghz: float, activity: float, vdd: float, layer: Optional[str] = None,
                       port: str = "center") -> Dict[str, Any]:
    """Distribution wiring of an SRAM level from the silicon layer's 2D wire model.

    Route length: an H-tree from the centre of a square of area ``area_mm2`` has a root-to-leaf
    length of ~``sqrt(area)`` (S/2 + S/4 + S/4 + ...); a port on the edge adds ``S/2``.
    Energy: ``silicon.links.characterize_link(kind="wire_2d")`` at that length (repeaters sized to
    meet ``clock_ghz``), at the data's toggle probability ``activity`` (0.5 for random bits), times
    ``(1 + addr_bits / word_bits)`` for the address that travels with each word. Every input is
    required; the silicon layer is imported lazily (this backend does not need it otherwise).
    Returns the three ``distribution_*`` arguments of ``sram_level`` plus the link for provenance.
    """
    from vlsr.package_wires import characterize_design_link
    from silicon.tech import load_tech

    if area_mm2 <= 0 or word_bits <= 0 or capacity_bytes <= 0:
        raise ValueError("area_mm2, word_bits and capacity_bytes must be positive")
    side = math.sqrt(area_mm2)
    length = {"center": side, "edge": 1.5 * side}[port]
    lay = layer or load_tech(silicon_tech).roles["semi_global"]
    link = characterize_design_link("sram_htree", tech=silicon_tech, kind="wire_2d", layer=lay, length_mm=length,
                                    clock_ghz=clock_ghz, activity=activity, vdd=vdd)
    addr_bits = math.ceil(math.log2(capacity_bytes * 8 / word_bits))
    factor = 1.0 + addr_bits / word_bits
    # Under a predictive node the wire_2d link arrives already scaled (package_wires._node_scaled).
    return {"distribution_pj_per_bit": link.energy_pj_per_bit * factor,
            "distribution_latency_ns": link.latency_ns,
            "distribution_area_mm2": 0.0,
            "length_mm": length, "layer": lay, "address_overhead": factor, "addr_bits": addr_bits,
            "link_energy_pj_per_bit": link.energy_pj_per_bit, "link_source": link.source,
            "link_derived_from": link.derived_from,
            "note": ("distribution_area_mm2 = 0: the H-tree runs over the macros on upper metal; give it "
                     "explicitly if the floorplan reserves routing channels")}


def validation(tech: str) -> Dict[str, Any]:
    """The table's validation block (analytical vs SPICE, vs CACTI 7, vs Horowitz 2014)."""
    return load_table(tech).get("validation", {})

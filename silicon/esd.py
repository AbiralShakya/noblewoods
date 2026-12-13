"""ESD protection at an off-die pad: a dual diode sized for a stated HBM or CDM target.

A link that leaves the die (``microbump_3d``, ``interposer_25d``, ``serdes``, ``hybrid_bond_3d``) may carry
``esd: {...}`` in its ``derive`` block. Without it nothing here runs and the link is unchanged. With it each
pad of the link (the driving die's and the receiving die's) gets a primary dual diode: a P+/N-well diode from
the pad to VDD and an N+/P-well diode from the pad to VSS. The chain is (derivation: docs/ESD.md):

1. Peak current of the target.
   HBM: I = V / 1500 ohm, the ANSI/ESDA/JEDEC JS-001 network (100 pF through 1500 ohm; waveform spec
   0.667 A/kV into a short). CDM: I = V x k, k from the JEDEC JEP196 (Industry Council White Paper 2 Part II,
   rev. 1.1, Nov 2023) Table 1 conversion of V_CDM to I_peak (ANSI/ESDA/JEDEC JS-002 test set-up):
   76 mA at 5 V for the 7.2 pF ("small", ~62 mm2) verification target, 120 mA at 5 V for 55 pF ("large").
2. Diode size. Each diode carries the whole peak current in its own polarity, so its junction perimeter is
   P = I / j_it2, j_it2 = failure current per um of anode perimeter (a default assumption, below).
   Layout: stripes of minimum contacted active (FreePDK45 ACTIVE.1 90 nm >= CONTACT.1 65 nm + 2 x CONTACT.4 5 nm)
   between well-tap stripes of the same width at ACTIVE.2 80 nm spacing, so area = w P / 2 and the footprint per
   diode = (w_anode + s + w_tap + s) P / 2 (well rings not counted: a lower bound).
3. Capacitance. Junction charge from the technology's own device card (BSIM4 drain junction:
   cjd, mjd, pbd for the bottom, cjswd, mjswd, pbswd for the STI sidewall). Over a full swing 0 -> Vdd the pad
   moves each diode's reverse bias over [0, Vdd], so the charge the driver supplies per transition is
   dQ = sum_j C0_j pb_j / (1 - m_j) [(1 + Vdd / pb_j)^(1 - m_j) - 1] and C_eff = dQ / Vdd per diode (the
   charge-equivalent capacitance: the supply energy of a transition is exactly Vdd x dQ). The pad's ESD
   capacitance is C_eff(N+/P-well) + C_eff(P+/N-well).

Every derived quantity may instead be asserted (Rule 12): ``ipeak_ma`` or ``c_esd_ff`` as
``{value, source, scope}`` (scope ``link`` or ``design``), reported as ``asserted (user)`` beside the value it
replaces. ``it2_ma_per_um`` and the CDM die class are user settings with stated defaults.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

ASSERTED = "asserted (user)"

# JS-001 HBM network: 100 pF discharged through 1500 ohm (waveform spec: 0.667 A/kV into a short).
HBM_R_OHM = 1500.0
HBM_SOURCE = ("ANSI/ESDA/JEDEC JS-001 HBM network (100 pF, 1500 ohm; peak current 0.667 A/kV into a short, decay "
              "130-170 ns)")

# JEP196 Table 1: V_CDM -> I_peak in a JS-002 set-up (rows 125, 30, 5, 3 V give 15.2-15.3 mA/V for 7.2 pF and
# 24.0 mA/V for 55 pF; the 5 V row is used).
CDM_MA_PER_V = {"small": 76.0 / 5.0, "large": 120.0 / 5.0}
# Cite the section numbering of the named Industry Council edition. JEDEC numbers the same section 7.4.
CDM_SOURCE = ("JEDEC JEP196 (Industry Council on ESD Target Levels, White Paper 2 Part II rev. 1.1, Nov 2023) "
              "Sec. 4.4 Table 1: 5 V CDM -> 76 mA (7.2 pF, ~62 mm2 die) / 120 mA (55 pF, ~500 mm2 die), JS-002 set-up, "
              "worst case for a very low impedance discharge")

# Failure current per um of anode perimeter: Chatty et al., IEEE IRPS 2005 (DOI 10.1109/RELPHY.2005.1493070),
# abstract: a 90 nm P+/N-well ESD diode with a 300 um anode perimeter has a 100 ns TLP failure current
# "greater than 5 A", i.e. > 16.7 mA/um. A lower bound on robustness, so the diode it sizes is an upper bound.
IT2_MA_PER_UM = 5000.0 / 300.0
IT2_SOURCE = ("default assumption: 16.7 mA per um of anode perimeter, the lower bound from Chatty et al., IEEE IRPS 2005 "
              "(90 nm P+/N-well diode, 100 ns TLP failure current > 5 A at 300 um anode perimeter); the same value is "
              "used for CDM (~1 ns), which is conservative: in the adiabatic Wunsch-Bell regime the failure power "
              "scales as t^-1/2, so a 1 ns pulse would allow up to ~10x the 100 ns current")

# FreePDK45 layout rules (NCSU FreePDK45 design rule deck): ACTIVE.1 minimum active width 90 nm, ACTIVE.2
# minimum active spacing 80 nm, CONTACT.1 contact width 65 nm, CONTACT.4 active enclosure of contact 5 nm.
ACTIVE_W_UM = 0.090
ACTIVE_S_UM = 0.080
CONTACT_W_UM = 0.065
CONTACT_ENC_UM = 0.005
LAYOUT_SOURCE = ("FreePDK45 design rules ACTIVE.1 90 nm, ACTIVE.2 80 nm, CONTACT.1 65 nm, CONTACT.4 5 nm: anode and "
                 "well-tap stripes of minimum contacted active at minimum spacing; well rings not counted")

MODELS = ("hbm", "cdm", "none")
CDM_DIES = tuple(CDM_MA_PER_V)
_KEYS = {"model", "target_v", "cdm_die", "it2_ma_per_um", "ipeak_ma", "c_esd_ff"}
_SCOPES = ("link", "design")


# --------------------------------------------------------------------------------------
# Junction parameters from the device card
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Junction:
    """BSIM4 junction capacitance parameters (SI units as in the card: F/m2, F/m, V)."""
    cj: float
    mj: float
    pb: float
    cjsw: float
    mjsw: float
    pbsw: float
    source: str

    def charge_fc(self, area_um2: float, perim_um: float, v_rev: float) -> float:
        """Depletion charge (fC) stored at reverse bias v_rev relative to zero bias."""
        def q(c0_ff: float, m: float, pb: float) -> float:
            if v_rev == 0.0 or c0_ff == 0.0:
                return 0.0
            if abs(1.0 - m) < 1e-12:
                return c0_ff * pb * math.log1p(v_rev / pb)
            return c0_ff * pb / (1.0 - m) * ((1.0 + v_rev / pb) ** (1.0 - m) - 1.0)
        # cj [F/m2] x A [um2] = cj A 1e-12 F = cj A 1e3 fF; cjsw [F/m] x P [um] = cjsw P 1e-6 F = cjsw P 1e9 fF
        return q(self.cj * area_um2 * 1e3, self.mj, self.pb) + q(self.cjsw * perim_um * 1e9, self.mjsw, self.pbsw)

    def c_eff_ff(self, area_um2: float, perim_um: float, vdd: float) -> float:
        """Charge-equivalent capacitance (fF) over a reverse-bias swing 0 -> vdd."""
        return self.charge_fc(area_um2, perim_um, vdd) / vdd

    def c0_ff(self, area_um2: float, perim_um: float) -> float:
        """Zero-bias capacitance (fF)."""
        return self.cj * area_um2 * 1e3 + self.cjsw * perim_um * 1e9


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _model_params(paths, model: str) -> Dict[str, float]:
    """`key = value` pairs of `.model <model>` in the card files (case-insensitive)."""
    for f in paths:
        text = Path(f).read_text(errors="replace")
        lines = []
        for line in text.splitlines():
            line = line.split("$")[0]
            if line.lstrip().startswith("*"):
                continue
            lines.append(line)
        text = "\n".join(lines)
        m = re.search(rf"^\s*\.model\s+{re.escape(model)}\s+\w+", text, flags=re.IGNORECASE | re.MULTILINE)
        if not m:
            continue
        end = re.search(r"^\s*\.model\s", text[m.end():], flags=re.IGNORECASE | re.MULTILINE)
        body = text[m.end(): m.end() + end.start()] if end else text[m.end():]
        return {k.lower(): float(v) for k, v in re.findall(rf"(\w+)\s*=\s*({_NUM})", body)}
    raise ValueError(f"model {model!r} not found in the device card")


def card_junction(tech: Any, polarity: str) -> Junction:
    """Drain-junction capacitance parameters of the card's NMOS (polarity 'n': the N+/P-well diode) or PMOS
    ('p': the P+/N-well diode). BSIM4 drain parameters fall back to the source ones when absent."""
    card = tech.card
    paths = (card.path, *card.extra_paths)
    model = card.nmos if polarity == "n" else card.pmos
    p = _model_params(paths, model)

    def get(d: str, s: str) -> float:
        if d in p:
            return p[d]
        if s in p:
            return p[s]
        raise ValueError(f"device card {card.label}: {model} gives no {d}/{s}; the ESD capacitance cannot be derived "
                         "from it (assert esd.c_esd_ff instead)")
    return Junction(cj=get("cjd", "cjs"), mj=get("mjd", "mjs"), pb=get("pbd", "pbs"),
                    cjsw=get("cjswd", "cjsws"), mjsw=get("mjswd", "mjsws"), pbsw=get("pbswd", "pbsws"),
                    source=f"{card.label} {model} drain junction (BSIM4 cj/mj/pb, cjsw/mjsw/pbsw)")


# --------------------------------------------------------------------------------------
# Input validation (field paths, no traceback)
# --------------------------------------------------------------------------------------

def _num(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{path}: expected a positive number")
    return float(value)


def _assertion(value: Any, path: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"value", "source", "scope"}:
        raise ValueError(f"{path}: assert a derived quantity as {{value, source, scope}}")
    v = value["value"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f"{path}.value: expected a nonnegative number")
    for k in ("source", "scope"):
        if not isinstance(value[k], str) or not value[k].strip():
            raise ValueError(f"{path}.{k}: expected text")
    if value["scope"] not in _SCOPES:
        raise ValueError(f"{path}.scope: choose one of {', '.join(_SCOPES)}")
    return dict(value)


def validate_esd(value: Any, path: str) -> Dict[str, Any]:
    """Check an `esd` block; return it unchanged in meaning (a plain dict)."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: expected a mapping such as {{model: cdm, target_v: 5}}")
    unknown = set(value) - _KEYS
    if unknown:
        raise ValueError(f"{path}: unknown field(s) {sorted(unknown)}; allowed {sorted(_KEYS)}")
    row = dict(value)
    model = row.get("model")
    if model not in MODELS:
        raise ValueError(f"{path}.model: choose one of {', '.join(MODELS)}")
    if model == "none":
        extra = set(row) - {"model", "c_esd_ff"}
        if extra:
            raise ValueError(f"{path}: model none takes no {sorted(extra)}")
    elif "target_v" not in row and "ipeak_ma" not in row:
        raise ValueError(f"{path}.target_v: give the {model.upper()} target voltage (or assert ipeak_ma)")
    if "target_v" in row:
        _num(row["target_v"], f"{path}.target_v")
    if "cdm_die" in row:
        if model != "cdm":
            raise ValueError(f"{path}.cdm_die: applies to model cdm only")
        if row["cdm_die"] not in CDM_DIES:
            raise ValueError(f"{path}.cdm_die: choose one of {', '.join(CDM_DIES)}")
    if "it2_ma_per_um" in row:
        _num(row["it2_ma_per_um"], f"{path}.it2_ma_per_um")
    for k in ("ipeak_ma", "c_esd_ff"):
        if k in row:
            row[k] = _assertion(row[k], f"{path}.{k}")
    return row


# --------------------------------------------------------------------------------------
# The ESD cell at one pad
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EsdCell:
    """Primary dual diode at one pad."""
    model: str
    target_v: Optional[float]
    ipeak_ma: float
    perimeter_um: float             # anode perimeter of each diode
    area_um2: float                 # junction area of each diode
    footprint_um2: float            # both diodes (lower bound: no well rings)
    c_eff_ff: float                 # both diodes, charge-equivalent over 0 -> Vdd (what the link uses)
    c_zero_bias_ff: float           # both diodes at zero bias
    c_n_ff: float
    c_p_ff: float
    classification: str             # "derived" or "asserted (user)"
    asserted: Dict[str, Any] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    def describe(self) -> str:
        tgt = (f"{self.model.upper()} {self.target_v:g} V" if self.target_v is not None else self.model.upper())
        return (f"{tgt}: I_peak {self.ipeak_ma:.4g} mA, 2 diodes x {self.perimeter_um:.3g} um anode perimeter, "
                f"C_ESD {self.c_eff_ff:.4g} fF per pad ({self.classification}), footprint {self.footprint_um2:.3g} um2 per pad")


def stripe_geometry(perimeter_um: float) -> Tuple[float, float]:
    """(junction area um2, footprint um2) of one stripe diode of the given anode perimeter."""
    w = max(ACTIVE_W_UM, CONTACT_W_UM + 2.0 * CONTACT_ENC_UM)
    return w * perimeter_um / 2.0, (w + ACTIVE_S_UM + w + ACTIVE_S_UM) * perimeter_um / 2.0


def min_perimeter_um() -> float:
    w = max(ACTIVE_W_UM, CONTACT_W_UM + 2.0 * CONTACT_ENC_UM)
    return 4.0 * w                  # one contacted square of active


def peak_current_ma(spec: Mapping[str, Any]) -> float:
    model, v = spec["model"], float(spec["target_v"])
    if model == "hbm":
        return 1000.0 * v / HBM_R_OHM
    return v * CDM_MA_PER_V[spec.get("cdm_die", "small")]


def esd_cell(tech: Any, spec: Mapping[str, Any], vdd: float, scale: float = 1.0) -> Optional[EsdCell]:
    """The pad's ESD cell for a validated `esd` spec (None for model none without an asserted C).
    `scale` multiplies the capacitance (sensitivity runs only)."""
    asserted: Dict[str, Any] = {}
    notes = []
    model = spec["model"]
    if model == "none" and "c_esd_ff" not in spec:
        return None
    jn, jp = card_junction(tech, "n"), card_junction(tech, "p")
    ipk = per = area = foot = cn = cp = c0 = 0.0
    if model != "none":
        ipk = peak_current_ma(spec) if "target_v" in spec else 0.0
        if "ipeak_ma" in spec:
            a = spec["ipeak_ma"]
            asserted["ipeak_ma"] = {"classification": ASSERTED, "value": float(a["value"]), "source": a["source"],
                                    "scope": a["scope"], **({"derived_value": ipk} if "target_v" in spec else {})}
            ipk = float(a["value"])
        it2 = float(spec.get("it2_ma_per_um", IT2_MA_PER_UM))
        per = max(ipk / it2, min_perimeter_um())
        area, foot1 = stripe_geometry(per)
        foot = 2.0 * foot1
        cn, cp = jn.c_eff_ff(area, per, vdd), jp.c_eff_ff(area, per, vdd)
        c0 = jn.c0_ff(area, per) + jp.c0_ff(area, per)
    c = cn + cp
    cls = "derived"
    if "c_esd_ff" in spec:
        a = spec["c_esd_ff"]
        asserted["c_esd_ff"] = {"classification": ASSERTED, "value": float(a["value"]), "source": a["source"],
                                "scope": a["scope"], **({"derived_value": c} if model != "none" else {})}
        c = float(a["value"])
        cls = ASSERTED
        if model == "none":
            notes.append("asserted C_ESD with no target: no ESD footprint is counted")
    elif asserted:
        cls = "derived from " + ASSERTED + " ipeak_ma"
    return EsdCell(model=model, target_v=spec.get("target_v"), ipeak_ma=ipk, perimeter_um=per, area_um2=area,
                   footprint_um2=foot, c_eff_ff=c * scale, c_zero_bias_ff=c0, c_n_ff=cn, c_p_ff=cp,
                   classification=cls, asserted=asserted, notes=tuple(notes))


def protection_label(spec: Mapping[str, Any] | None) -> str:
    """Display the modeled target and any direct ESD assertions."""
    if not spec:
        return "none"
    labels = []
    if "target_v" in spec:
        labels.append(f"{spec['model'].upper()} {spec['target_v']:g} V")
    if "ipeak_ma" in spec:
        labels.append("asserted peak current")
    if "c_esd_ff" in spec:
        labels.append("asserted capacitance")
    return ", ".join(labels) if labels else "none"


def basis(spec: Mapping[str, Any]) -> str:
    """Source line for the numbers an `esd` spec uses."""
    parts = []
    if spec["model"] == "hbm":
        parts.append(HBM_SOURCE)
    elif spec["model"] == "cdm":
        parts.append(CDM_SOURCE + f" (die class {spec.get('cdm_die', 'small')})")
    if spec["model"] != "none":
        parts.append(IT2_SOURCE if "it2_ma_per_um" not in spec
                     else f"user setting it2_ma_per_um = {spec['it2_ma_per_um']:g} mA/um")
        parts.append(LAYOUT_SOURCE)
        parts.append("junction C: the technology's device card (BSIM4 drain junction), charge-equivalent over 0 -> Vdd")
    return "; ".join(parts)

"""Off-chip link energy from sourced data only.

Replaces an earlier three-layer model whose constants had no source. What was dropped and why:
  * Its "IEEE 802.3 COM" was not COM. IEEE 802.3 Annex 93A computes COM from measured channel
    S-parameters (pulse response, statistical ISI/crosstalk/jitter distributions); that model scaled a
    main cursor by hand-picked factors (0.28, 0.65, 0.22, 3.72, ...). No margin model is kept.
  * Its channel loss model (skin/dielectric coefficients per named channel), node scaling tables,
    ADC figure-of-merit table, optics power budgets and the 16-row ISSCC_SILICON_DATASET had no
    source. All deleted.
What remains:
  * data/serdes/sourced_links.json: published measurements, each with title, authors, venue, year,
    DOI and the exact abstract sentence its numbers come from.
  * A two-constant energy-vs-channel-loss line fitted on half of the electrical transceiver rows
    (repro/serdes_fit.py -> data/serdes/loss_energy_fit.json), with error reported on the other half.
  * The boundary table (repro/serdes_boundary_table.py -> data/serdes/boundary_table.json), whose
    rows are our own ngspice results (named file and key) or a cited row of the sourced set.
The model takes channel loss at the operating point as an input; it does not turn a length or
material into dB.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vlsr._resources import resource_path

ROOT = resource_path()          # the source checkout, or vlsr/_data in an installed wheel
DATA_DIR = ROOT / "data" / "serdes"
SOURCED_LINKS = DATA_DIR / "sourced_links.json"
FIT_JSON = DATA_DIR / "loss_energy_fit.json"
BOUNDARY_JSON = DATA_DIR / "boundary_table.json"

CITATION_FIELDS = ("title", "authors", "venue", "year", "doi", "url", "where", "quotes")
VALUE_FIELDS = ("rate_gbps", "modulation", "node", "energy", "loss", "link_class")


def load_rows(path: Path = SOURCED_LINKS) -> List[Dict[str, object]]:
    return list(json.loads(path.read_text())["rows"])


def load_rejected(path: Path = SOURCED_LINKS) -> List[Dict[str, str]]:
    return list(json.loads(path.read_text())["rejected"])


def energy_pj_per_bit(row: Dict[str, object]) -> float:
    """Energy per bit as the paper gives it, or computed from the quoted power or pJ/b/dB figure."""
    e = row["energy"]
    basis = e["basis"]
    if basis == "stated":
        return float(e["value_pj_per_bit"])
    if basis == "derived_from_power":
        return float(e["power_mw"]) / float(row["rate_gbps"])
    if basis == "derived_from_fom":
        return float(e["fom_pj_per_bit_per_db"]) * float(row["loss"]["value_db"])
    raise ValueError(f"{row['id']}: unknown energy basis {basis!r}")


def citation_problems(row: Dict[str, object]) -> List[str]:
    """Missing or empty citation fields of one row (empty list when complete)."""
    out = []
    for f in CITATION_FIELDS + VALUE_FIELDS + ("id",):
        if f not in row:
            out.append(f"missing {f}")
    for f in ("title", "venue", "doi", "url", "where"):
        if not str(row.get(f) or "").strip():
            out.append(f"empty {f}")
    if not row.get("authors"):
        out.append("no authors")
    if not row.get("quotes"):
        out.append("no quotes")
    doi = str(row.get("doi") or "")
    if not doi.startswith("10."):
        out.append("doi does not start with 10.")
    if doi and doi.lower() not in str(row.get("url") or "").lower():
        out.append("url does not carry the doi")
    return out


def fit_rows(rows: Optional[List[Dict[str, object]]] = None) -> List[Dict[str, object]]:
    """Electrical transceivers whose abstract gives a whole-transceiver energy and a channel loss."""
    rows = load_rows() if rows is None else rows
    keep = []
    for r in rows:
        if not str(r["link_class"]).startswith("electrical"):
            continue
        if r["loss"]["value_db"] is None:
            continue
        if "analog only" in str(r["energy"]["scope"]):
            continue
        keep.append(r)
    return sorted(keep, key=lambda r: str(r["id"]))


def split(rows: List[Dict[str, object]]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Fixed split: rows sorted by id, even positions train, odd positions test."""
    rows = sorted(rows, key=lambda r: str(r["id"]))
    return rows[0::2], rows[1::2]


def fit_linear(rows: List[Dict[str, object]]) -> Dict[str, float]:
    """E = a + b*L minimizing sum(((a + b*L - E)/E)^2): weighted least squares, weights 1/E^2."""
    s_ww = s_wl = s_wll = s_we = s_wle = 0.0
    for r in rows:
        e = energy_pj_per_bit(r)
        loss = float(r["loss"]["value_db"])
        w = 1.0 / (e * e)
        s_ww += w
        s_wl += w * loss
        s_wll += w * loss * loss
        s_we += w * e
        s_wle += w * loss * e
    det = s_ww * s_wll - s_wl * s_wl
    a = (s_we * s_wll - s_wl * s_wle) / det
    b = (s_ww * s_wle - s_wl * s_we) / det
    return {"a_pj_per_bit": a, "b_pj_per_bit_per_db": b}


def predict(loss_db: float, params: Optional[Dict[str, float]] = None) -> float:
    """Link energy (pJ/bit) of the two-constant fit at a channel loss in dB (0 or more: a passive channel has no gain)."""
    if not (math.isfinite(loss_db) and loss_db >= 0):
        raise ValueError(f"loss_db: a finite channel loss, 0 dB or more (got {loss_db!r})")
    p = load_fit()["params"] if params is None else params
    return float(p["a_pj_per_bit"]) + float(p["b_pj_per_bit_per_db"]) * float(loss_db)


def relative_errors(rows: List[Dict[str, object]], params: Dict[str, float]) -> List[Dict[str, object]]:
    out = []
    for r in rows:
        e = energy_pj_per_bit(r)
        pred = predict(float(r["loss"]["value_db"]), params)
        out.append({"id": r["id"], "loss_db": r["loss"]["value_db"], "measured_pj_per_bit": e,
                    "model_pj_per_bit": pred, "rel_err": (pred - e) / e})
    return out


def load_fit() -> Dict[str, object]:
    return json.loads(FIT_JSON.read_text())


def boundary_table() -> List[Dict[str, object]]:
    return list(json.loads(BOUNDARY_JSON.read_text())["rows"])

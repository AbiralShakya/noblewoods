"""Layer 3: transceiver energy per bit from rate, modulation, channel loss and node, built from sourced parts.

Status: a labelled DECOMPOSITION, not the primary SerDes energy model. Its held-out check failed (median error 52.6%
against 28.8% for the two-constant fit; docs/predictions/serdes_layered_energy.md); the primary model is the fit in
vlsr.serdes_links (data/serdes/loss_energy_fit.json).

Nothing here is fitted to the published transceivers in data/serdes/sourced_links.json; they are only the test set
(repro/serdes_predict.py). Each constant below carries its source and the sentence or file key it comes from; the
ones without a source are labelled ASSUMPTION with a range.

Energy per symbol, divided by bits per symbol:
  E_tx     transmit driver: CML current A_v / (R_d / 2) from the supply, A_v and R_d from the P802.3dj COM config.
           ADC-DSP transmitters add a transmit FFE of N_tx taps in logic.
  E_q      receive quantizer: (2^ENOB) x Walden FOM per conversion, FOM the median of the Murmann survey's >= 10 GS/s
           ADCs in the row's node class. ENOB from the SNDR the quantizer needs: for ADC-DSP receivers, the SNDR an
           MMSE FFE needs to reach the target BER on the IEEE channels (layer 1) at the row's loss, plus the ADC's
           share of the noise budget; for mixed-signal receivers, log2(M) bits (M-1 slicers).
  E_dsp    receive FFE taps x energy per 8-bit MAC (routed ASAP7 Gemmini INT8 mesh, data/process_nodes/asap7.json).
  E_afe    analog front end (CTLE/VGA): the 45 nm ngspice CTLE energy per bit (data/serdes/spice_opt_result.json),
           OUTSIDE its validated range (8 Gb/s NRZ, 45 nm) for every row; labelled placeholder.
  E_clk    clock generation: one 7 nm wireline LC PLL per lane (Pfaff et al., JSSC 2019: 40 mW).
CDR, serializer/deserializer, bias and test logic have no source here and are not counted (listed as missing).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from vlsr import serdes_channels as sc
from vlsr._resources import resource_path

ROOT = resource_path()          # the source checkout, or vlsr/_data in an installed wheel
DATA = ROOT / "data" / "serdes"

SOURCES: Dict[str, Dict[str, object]] = {
    "tx_swing": {
        "value": {"A_v_v": 0.385, "R_d_ohm": 46.25},
        "source": "IEEE 802-COM config_com_4p13p0_802p3dj_d2p3_200G_KRCR_PKGA_26_01_27.xlsx (opensource.ieee.org/802-com/com_code, "
                  "commit 5ff6072), COM_Settings rows A_v = 0.385 and R_d = [46.25 46.25] (PKG_LowR_CLASSA block)",
    },
    "supply_v": {
        "value": 0.9,
        "source": "D. Patel, A. Sharif-Bakhtiar, A. Chan Carusone, 'A 112-Gb/s -8.2-dBm Sensitivity 4-PAM Linear TIA in 16-nm "
                  "CMOS With Co-Packaged Photodiodes', IEEE JSSC 2022, doi 10.1109/JSSC.2022.3218558, abstract: "
                  "'operating at 0.9-V supply and consuming 47-mW power'. Used as the analog supply at every node: "
                  "ASSUMPTION outside 16 nm, range 0.75-1.0 V.",
    },
    "pll": {
        "value": {"power_w": 0.040, "node_nm": 7, "rate_gbps": 56.0},
        "source": "D. Pfaff, R. Abbott, X. Wang, S. Moazzeni, R. D. Mason, R. Smith et al., 'A 14-GHz Bang-Bang Digital PLL With "
                  "Sub-150-fs Integrated Jitter for Wireline Applications in 7-nm FinFET CMOS', IEEE JSSC 2019, doi "
                  "10.1109/JSSC.2019.2946134, abstract: 'to clock a 56-Gb/s PAM-4 transceiver' and 'This 7-nm FinFET PLL "
                  "occupies a competitive 0.06 mm2 and consumes 40 mW.' One PLL per lane is an ASSUMPTION (sharing over "
                  "4 lanes would divide it by 4).",
    },
    "mac": {
        "value": {"pj_per_mac": None},
        "source": "data/process_nodes/asap7.json, gemmini_int8_4x4 (4x4 Gemmini INT8 mesh, routed ASAP7 RVT 0.70 V), first "
                  "'real' activity entry: active_dynamic_pj_per_cycle / useful_macs_per_cycle (clock and idle included). "
                  "7 nm value used at every node: ASSUMPTION for nodes above 7 nm (under-counts them).",
    },
    "rx_ffe": {
        "value": {"n_pre": 6, "n_post": 16},
        "source": "P802.3dj D2.3 COM config: ffe_pre_tap_len 6, ffe_post_tap_len 8, plus N_bg 2 x N_bf 4 floating taps = "
                  "23 taps; modelled as 6 pre + main + 16 contiguous post taps.",
    },
    "rx_dfe": {
        "value": {"n_taps": 1},
        "source": "P802.3dj D2.3 COM config: N_b = 1 (one DFE tap, b_max(1) = 0.85). The receiver before the quantizer is "
                  "the COM CTLE (vlsr.serdes_channels.com_ctle), its g_DC chosen per channel (repro/serdes_channels.py).",
    },
    "tx_ffe": {
        "value": {"n_taps": 5},
        "source": "P802.3dj D2.3 COM config transmitter FFE c(-4)..c(1) around c(0) (rows c(-1)..c(-4), c(1)): 5 taps used.",
    },
    "afe": {
        "value": {"pj_per_bit": None},
        "source": "data/serdes/spice_opt_result.json best.energy_breakdown_pj_per_bit.ctle (ngspice-47, FreePDK45 ss corner, "
                  "8 Gb/s NRZ). Validated range: 8 Gb/s NRZ at 45 nm only; used here per bit at every row as a labelled "
                  "PLACEHOLDER (range 0.05-0.5 pJ/b).",
    },
    "adc_noise_share_db": {
        "value": 3.0,
        "source": "ASSUMPTION: the quantizer gets half the receiver's noise budget (+3 dB over the SNDR the FFE needs); range 1-6 dB.",
    },
    "default_ber": {
        "value": 1e-6,
        "source": "ASSUMPTION for rows whose quoted text gives no BER; range 1e-4 to 1e-12.",
    },
}


def mac_pj() -> float:
    d = json.loads((ROOT / "data" / "process_nodes" / "asap7.json").read_text())
    node = _find_key(d, "gemmini_int8_4x4")
    act = next(a for a in node["activity"] if a["operand_source"] == "real")
    return float(act["active_dynamic_pj_per_cycle"]) / float(act["useful_macs_per_cycle"])


def _find_key(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def afe_pj_per_bit() -> float:
    d = json.loads((DATA / "spice_opt_result.json").read_text())
    return float(d["best"]["energy_breakdown_pj_per_bit"]["ctle"])


# --- ADC survey ---------------------------------------------------------------------------------------------------

NODE_CLASSES = ((0.0, 7.5), (7.5, 16.5), (16.5, 30.0), (30.0, 1e9))


def node_class(node_nm: float) -> tuple:
    return next(c for c in NODE_CLASSES if c[0] < node_nm <= c[1])


@lru_cache(maxsize=None)
def survey_rows() -> tuple:
    return tuple(json.loads((DATA / "adc_survey_highspeed.json").read_text())["rows"])


def walden_fom_fj(node_nm: float) -> Dict[str, object]:
    """Median FOMW_hf (fJ/conversion-step) of the survey's >= 10 GS/s ADCs in the node class of node_nm."""
    lo, hi = node_class(node_nm)
    vals = [r["fomw_hf_fj"] for r in survey_rows() if r["node_nm"] is not None and lo < r["node_nm"] <= hi]
    return {"median_fj": statistics.median(vals), "n": len(vals), "class_nm": [lo, hi]}


# --- required quantizer SNDR from the IEEE channels ------------------------------------------------------------

@lru_cache(maxsize=None)
def channel_points(m: int, ber: float) -> tuple:
    """(IL at Nyquist, required ADC SNDR) for every IEEE channel and both baud rates (COM CTLE, MMSE FFE, 1-tap DFE)."""
    d = json.loads((DATA / "ieee_channels.json").read_text())
    n_pre = SOURCES["rx_ffe"]["value"]["n_pre"]
    n_post = SOURCES["rx_ffe"]["value"]["n_post"]
    pts = []
    for row in d["rows"]:
        for rate in row["rates"].values():
            c = rate["ctle"]
            s = sc.required_adc_sndr_db(np.asarray(c["cursors_v"]), c["i_main"], m, ber, n_pre, n_post,
                                        SOURCES["rx_dfe"]["value"]["n_taps"])
            pts.append((rate["il_nyquist_db"], s))
    return tuple(pts)


def required_sndr_db(loss_db: float, m: int, ber: float) -> Dict[str, object]:
    """Least-squares line SNDR = c0 + c1 * IL through the finite IEEE-channel points, evaluated at loss_db."""
    pts = [(x, y) for x, y in channel_points(m, ber) if math.isfinite(y)]
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    c1, c0 = np.polyfit(x, y, 1)
    return {"sndr_db": float(c0 + c1 * loss_db), "c0": float(c0), "c1": float(c1), "n": len(pts),
            "il_range_db": [float(x.min()), float(x.max())], "extrapolated": bool(loss_db > x.max() or loss_db < x.min())}


# --- rows ---------------------------------------------------------------------------------------------------------

def levels(modulation: Optional[str]) -> int:
    m = str(modulation or "").upper()
    if "PAM-4" in m or "PAM4" in m or "MULTICARRIER" in m:
        return 4
    if "PAM-3" in m:
        return 3
    return 2  # NRZ, ground-referenced single-ended, CNRZ-5 (binary per wire)


def architecture(row: Dict[str, object]) -> str:
    text = " ".join([str(row.get("title", ""))] + list(row.get("quotes", [])))
    return "adc_dsp" if re.search(r"DSP|ADC/DAC|DAC/ADC", text) else "mixed_signal"


def quoted_ber(row: Dict[str, object]) -> Optional[float]:
    """Bit-error ratio the row's quoted text states (first of 'BER ... 1e-12', '10^-10', '10-9'), else None."""
    text = " ".join(row.get("quotes", []))
    k = text.find("BER")
    if k < 0:
        k = text.lower().find("bit error rate")
    if k < 0:
        return None
    tail = text[k:k + 60]
    m = re.search(r"1\s*[eE]\s*-\s*(\d+)", tail) or re.search(r"10\s*\^?\s*-\s*(\d+)", tail)
    return 10.0 ** (-int(m.group(1))) if m else None


def predict(row: Dict[str, object]) -> Dict[str, object]:
    rate = float(row["rate_gbps"]) * 1e9
    m = levels(row.get("modulation"))
    bps = math.log2(m)
    baud = rate / bps
    loss = float(row["loss"]["value_db"])
    node = float(row["node_nm"])
    arch = architecture(row)
    ber = quoted_ber(row) or SOURCES["default_ber"]["value"]
    vdd = SOURCES["supply_v"]["value"]
    sw = SOURCES["tx_swing"]["value"]
    e_mac = mac_pj()
    fom = walden_fom_fj(node)

    i_tx = sw["A_v_v"] / (sw["R_d_ohm"] / 2.0)
    e_tx_sym = vdd * i_tx / baud * 1e12  # pJ per symbol
    parts = {"tx_driver": e_tx_sym / bps}
    if arch == "adc_dsp":
        req = required_sndr_db(loss, m, ber)
        sndr = req["sndr_db"] + SOURCES["adc_noise_share_db"]["value"]
        enob = (sndr - 1.76) / 6.02
        taps = SOURCES["rx_ffe"]["value"]["n_pre"] + 1 + SOURCES["rx_ffe"]["value"]["n_post"]
        parts["tx_ffe"] = SOURCES["tx_ffe"]["value"]["n_taps"] * e_mac / bps
        parts["rx_dsp_ffe"] = taps * e_mac / bps
    else:
        req = None
        enob = bps if m != 3 else math.log2(3)
    parts["quantizer"] = fom["median_fj"] * 1e-3 * 2.0 ** enob / bps
    parts["afe_placeholder"] = afe_pj_per_bit()
    parts["pll"] = SOURCES["pll"]["value"]["power_w"] / rate * 1e12
    total = sum(parts.values())
    return {"id": row["id"], "architecture": arch, "levels": m, "baud_gbd": baud / 1e9, "loss_db": loss, "node_nm": node,
            "ber_target": ber, "ber_from_quote": quoted_ber(row) is not None, "enob": enob, "sndr_req": req,
            "walden_fom": fom, "parts_pj_per_bit": parts, "predicted_pj_per_bit": total}

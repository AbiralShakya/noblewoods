"""Builds vlsr/stack/steps/_copper.json: nine IEEE 802.3 channels through the reference transmitter, packages and receiver.

    python -m vlsr.stack.steps._copper_build CHANNELS COM_RUNS

CHANNELS holds one folder per channel with its through, far-end and near-end crosstalk Touchstone files (the archives in
data/serdes/ieee_channels.json). COM_RUNS holds the CSV files the official code wrote (data/serdes/com_results.json).

This is our own program, not the official one. It follows IEEE 802.3 Annex 93A and draft Annex 178A: the die and package
model, a fourth-order Butterworth receiver filter, CTLE, FFE, DFE, and the noise terms. Two choices are copied from the
official run: the transmit taps and the CTLE gains, which that code finds by a search of about two hours per channel. The
receiver FFE and DFE taps, the sampling phase, the noise and the margin are computed here. Sequence detection (MLSE), which
the official 802.3dj figure includes, is not modelled, so the figure to compare with is COM_orig.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from vlsr.serdes_channels import differential_order, pam_sigma_a2, q_inv, read_touchstone

OUT = Path(__file__).with_name("_copper.json")
M, LEVELS = 32, 4
SX2 = pam_sigma_a2(LEVELS)
RLM = 0.95
# The two official configuration sheets: config_com_ieee8023_93a=3ck_d3p1_KR_11_30_21.xlsx and
# config_com_4p13p0_802p3dj_d2p3_200G_KRCR_PKGA_26_01_27.xlsx (data/serdes/com_results.json names where they come from).
CFG = {
    "ck": dict(baud=53.125e9, r0=50.0, rd=50.0, cd=[120e-15], ls=[120e-12], cb=30e-15, cp=87e-15, zc=[87.5, 92.5], gamma=[0, 9.909e-4, 2.772e-4],
               tau=6.141e-3, av=0.413, afe=0.413, ane=0.608, fr=0.75, tr=7.5e-3, fz=21.25e9, fp2=53.125e9, fhp=0.6640625e9, eta=8.2e-9, snr_tx=33.0,
               srj=0.01, add=0.02, der=1e-4, ndfe=12, bmax=[.85, .3] + [.2] * 5 + [.1] * 5, bmin=[.3, .05] + [-.03] * 10, bfloat=.05, qbits=0),
    "dj": dict(baud=106.25e9, r0=46.25, rd=46.25, cd=[40e-15, 90e-15, 110e-15], ls=[130e-12, 150e-12, 140e-12], cb=30e-15, cp=40e-15, zc=[87.5, 95.0],
               gamma=[5e-4, 8.9e-4, 2e-4], tau=6.141e-3, av=0.385, afe=0.385, ane=0.481, fr=0.55, tr=4.0e-3, fz=42.5e9, fp2=106.25e9, fhp=1.328125e9,
               eta=7.5e-9, snr_tx=33.5, srj=0.01, add=0.02, der=2e-4, ndfe=1, bmax=[.85], bmin=[0.0], bfloat=.05, qbits=6),
}


def cascade(a, b):
    s11, s12, s21, s22 = a
    t11, t12, t21, t22 = b
    d = 1 - s22 * t11
    return s11 + s12 * s21 * t11 / d, s12 * t12 / d, s21 * t21 / d, t22 + t12 * t21 * s22 / d


def shunt(f, c, z0):
    y = 2j * np.pi * f * c * z0
    return -y / (2 + y), 2 / (2 + y), 2 / (2 + y), -y / (2 + y)


def series(f, l, z0):
    y = 2j * np.pi * f * l / z0
    return y / (2 + y), 2 / (2 + y), 2 / (2 + y), y / (2 + y)


def line(f, zc, z0, g, tau, mm):
    """Annex 93A equations 93A-9 to 93A-14."""
    x = f / 1e9
    gamma = g[0] + g[1] * (1 + 1j) * np.sqrt(x) + (g[2] * (1 - 2j / np.pi * np.log(x)) + 2j * np.pi * tau) * x
    e, r = np.exp(-mm * gamma), (zc - 2 * z0) / (zc + 2 * z0)
    s11, s21 = r * (1 - e * e) / (1 - r * r * e * e), (1 - r * r) * e / (1 - r * r * e * e)
    return s11, s21, s21, s11


def package(f, c, mm):
    n = shunt(f, c["cd"][0], c["r0"])
    for i, l in enumerate(c["ls"]):
        n = cascade(n, series(f, l, c["r0"]))
        n = cascade(n, shunt(f, c["cd"][i + 1] if i + 1 < len(c["cd"]) else c["cb"], c["r0"]))
    for zc, length in zip(c["zc"], mm):
        if length:
            n = cascade(n, line(f, zc, c["r0"], c["gamma"], c["tau"], length))
    return cascade(n, shunt(f, c["cp"], c["r0"]))


def mixed(path, r0, crosstalk_order=None):
    f, s, ref = read_touchstone(path)
    if crosstalk_order is None:
        p, q, r, t = differential_order(s, f)
    else:
        p, q, r, t = crosstalk_order
    dd = lambda a, b, x, y: .5 * (s[:, a, x] - s[:, a, y] - s[:, b, x] + s[:, b, y])
    s11, s12, s21, s22 = dd(p, q, p, q), dd(p, q, r, t), dd(r, t, p, q), dd(r, t, r, t)
    if ref != r0:                                                        # the same network on another reference impedance
        k = (r0 - ref) / (r0 + ref)
        d = (1 - k * s11) * (1 - k * s22) - k * k * s12 * s21
        s11, s12, s21, s22 = ((s11 - k) * (1 - k * s22) + k * s12 * s21) / d, (1 - k * k) * s12 / d, (1 - k * k) * s21 / d, ((s22 - k) * (1 - k * s11) + k * s12 * s21) / d
    return f, (s11, s12, s21, s22), (p, q, r, t)


def ctle(f, c, gdc, ghp):
    return (10 ** (gdc / 20) + 1j * f / c["fz"]) / ((1 + 1j * f / c["fz"]) * (1 + 1j * f / c["fp2"])) * (10 ** (ghp / 20) + 1j * f / c["fhp"]) / (1 + 1j * f / c["fhp"])


def rx_filter(f, c):
    x = 1j * f / (c["fr"] * c["baud"])
    return 1 / (1 + 2.613126 * x + 3.414214 * x ** 2 + 2.613126 * x ** 3 + x ** 4)


def respond(f, h, c, amp):
    """Pulse response at M samples per symbol of a transfer function given on the file's frequencies."""
    n = 1024 * M
    fs = c["baud"] * M
    g = np.arange(n // 2 + 1) * fs / n
    mag, ph = np.interp(g, f, np.abs(h)), np.interp(g, f, np.unwrap(np.angle(h)))
    ph[g < f[0]] = np.unwrap(np.angle(h))[0] * g[g < f[0]] / f[0]
    x = mag * np.exp(1j * ph)
    x[g > f[-1]] = 0
    pulse = np.sinc(g / c["baud"]) * np.exp(-1j * np.pi * g / c["baud"])
    return amp * np.fft.irfft(x * pulse, n) * M


def pdf_of(values, dy, half):
    """Distribution of a sum of independent PAM4 symbols times `values`, on a grid of step dy."""
    p = np.zeros(2 * half + 1)
    p[half] = 1.0
    for v in sorted(np.abs(values), reverse=True):
        if v < dy / 2:
            break
        q = np.zeros_like(p)
        for l in (-1, -1 / 3, 1 / 3, 1):
            s = l * v / dy
            k = math.floor(s)
            for shift, w in ((k, 1 - (s - k)), (k + 1, s - k)):          # split between two bins: keeps the mean
                q += .25 * w * np.roll(p, shift)
        p = q
    return p


def equaliser(hm, i0, r, main, lims):
    """FFE taps with the main tap at 1 that maximise signal over error, each held within its limit. The error power of taps w is
    w r w, so at the optimum r w = g h0 with g = w r w / (h0 w); taps beyond their limit are fixed there and the rest solved again."""
    h0, n = hm[:, i0], len(lims)
    w, held = np.zeros(n), np.zeros(n, bool)
    w[main] = 1.0
    for _ in range(12):
        free = ~held
        free[main] = False
        for _ in range(40):
            g = float(w @ r @ w) / float(h0 @ w) if h0 @ w else 1.0
            w[free] = np.linalg.solve(r[np.ix_(free, free)], g * h0[free] - r[np.ix_(free, ~free)] @ w[~free])
        over = free & (np.abs(w) > lims)
        if not over.any():
            return w
        w[over], held = np.sign(w[over]) * lims[over], held | over
    return w


def clip_level(cursors, sigma, p=1e-7):
    """The amplitude a signal of these cursors plus Gaussian noise exceeds with probability p."""
    dy = float(np.abs(cursors).sum()) / 1500
    d = pdf_of(cursors, dy, 1800)
    x = np.arange(-1800, 1801) * dy
    g = np.exp(-x * x / 2 / sigma ** 2)
    return -x[np.searchsorted(np.cumsum(np.convolve(d, g / g.sum(), "same")), p)]


def margin(a_s, isi, xt, hj, sigma_g, c):
    dy, half = a_s / 400, 1600
    p = pdf_of(np.concatenate([isi, c["add"] * hj, *xt]), dy, half)
    x = np.arange(-half, half + 1) * dy
    g = np.exp(-x * x / 2 / sigma_g ** 2)
    p = np.convolve(p, g / g.sum(), "same")
    y = -x[np.searchsorted(np.cumsum(p), c["der"])]
    return 20 * math.log10(a_s / y), y


def study(folder: Path, com: dict, kind: str, tx_mm, rx_mm):
    c = CFG[kind]
    pick = lambda *ends: sorted(p for p in folder.glob("*.s4p") if any(k in p.stem[-7:].lower() for k in ends))
    thru = pick("thru", "_t")[0]
    fext, nxt = [p for p in pick("fext", "_f") if p != thru], [p for p in pick("next", "_n") if p != thru]
    f, s, order = mixed(thru, c["r0"])
    keep = f > 0
    f = f[keep]

    def volts(sp):
        n = cascade(package(f, c, tx_mm), tuple(v[keep] for v in sp))
        rx = package(f, c, rx_mm)
        s11, s12, s21, s22 = cascade(n, (rx[3], rx[2], rx[1], rx[0]))
        k = (c["rd"] - c["r0"]) / (c["rd"] + c["r0"])
        edge = np.exp(-2 * (np.pi * f / 1e9 * c["tr"] / 1.6832) ** 2) * np.exp(-2j * np.pi * f / 1e9 * c["tr"] * 3)
        return s21 * (1 - k) * (1 + k) / (1 - s11 * k - s22 * k - s21 * s12 * k * k + s11 * s22 * k * k) * edge * rx_filter(f, c)

    h = volts(s)
    txt = lambda key: [float(v) for v in str(com[key]).strip("[]").replace(";", " ").split()]
    fir, eq = np.array(txt("TXLE_taps")), ctle(f, c, float(com["CTLE_DC_gain_dB"]), float(com["g_DC_HP"]))
    main = int(np.argmax(np.abs(fir)))
    shape = sum(v * np.exp(-2j * np.pi * f / c["baud"] * (i - main)) for i, v in enumerate(fir))
    raw, p = respond(f, h, c, c["av"]), respond(f, h * eq * shape, c, c["av"])
    unshaped = respond(f, h * eq, c, c["av"])
    peak = int(np.argmax(p))
    cross = [respond(f, volts(mixed(x, c["r0"], order)[1]) * eq * shape, c, a)
             for group, a in ((fext, c["afe"]), (nxt, c["ane"])) for x in group]
    noise_h = np.abs(rx_filter(f, c) * eq) ** 2
    df = f[1] - f[0]
    n_ui = len(p) // M
    pre, post = (6, 8) if kind == "dj" else (0, 0)
    q = q_inv(c["der"])
    best = None
    floats = sorted(int(v) for v in txt("floating_tap_locations"))
    for off in range(-M // 2, M // 2 + 1):
        at = peak + off
        ph, i0 = at % M, at // M
        cur = p[ph::M]
        slope = (np.roll(p, -1) - np.roll(p, 1))[ph::M] / 2 * M
        tn = unshaped[ph::M] * 10 ** (-c["snr_tx"] / 20)
        xs = []
        for x in cross:                                                  # the worst phase of each crosstalk pulse
            grid = x[:n_ui * M].reshape(n_ui, M)
            xs.append(grid[:, int(np.argmax((grid ** 2).sum(0)))])
        if kind == "dj":
            lag = np.arange(0, 100)
            rn = np.array([c["eta"] * float(np.sum(noise_h * np.cos(2 * np.pi * f * k / c["baud"]))) * df / 1e9 for k in lag])
            auto = lambda v: np.array([float(np.dot(v[:len(v) - k], v[k:])) for k in lag])
            rn = rn + SX2 * sum((auto(x) for x in xs), np.zeros(len(lag))) + auto(tn) + SX2 * (c["srj"] ** 2 + c["add"] ** 2) * auto(slope)
            lsb = 2 * clip_level(cur[max(0, i0 - 20):i0 + 80], math.sqrt(rn[0])) / (2 ** c["qbits"] - 1)
            sq = lsb ** 2 / 12
            rn[0] += sq
            taps = list(range(-pre, post + 1)) + [k - pre - 1 for k in floats]
            col = lambda k: np.concatenate([np.zeros(max(0, k)), cur, np.zeros(200)])[max(0, -k):][:n_ui + 80]
            hm = np.array([col(k) for k in taps])
            keepu = np.ones(hm.shape[1], bool)
            keepu[i0 + 1] = False                                        # the one symbol the decision feedback removes
            lims = np.array([.7 if k <= post else c["bfloat"] for k in taps])
            r = hm[:, keepu] @ hm[:, keepu].T + rn[np.abs(np.subtract.outer(taps, taps))] / SX2
            w = equaliser(hm, i0, r, pre, lims)
            out = w @ hm
            conv = lambda v: w @ np.array([np.concatenate([np.zeros(max(0, k)), v, np.zeros(200)])[max(0, -k):][:n_ui + 80] for k in taps])
            slope_o, xs_o, tn_o = conv(slope), [conv(x) for x in xs], conv(tn)
            s_n = math.sqrt(max(0.0, float(w @ (np.array([c["eta"] * float(np.sum(noise_h * np.cos(2 * np.pi * f * k / c["baud"]))) * df / 1e9 for k in range(0, 100)])[np.abs(np.subtract.outer(taps, taps))]) @ w)))
            s_q = math.sqrt(sq * float(w @ w))
            s_t = float(np.linalg.norm(tn_o))
        else:
            taps, w, out, slope_o, xs_o = [0], np.array([1.0]), cur, slope, xs
            s_n, s_q = math.sqrt(c["eta"] * float(noise_h.sum()) * df / 1e9), 0.0
            s_t = cur[i0] * 10 ** (-c["snr_tx"] / 20)
        h0 = float(out[i0])
        dfe = np.zeros(len(out))
        for k in range(1, c["ndfe"] + 1):
            dfe[i0 + k] = min(max(out[i0 + k], c["bmin"][k - 1] * h0), c["bmax"][k - 1] * h0)
        if kind == "ck":
            for k in floats:
                dfe[i0 + k] = min(max(out[i0 + k], -c["bfloat"] * h0), c["bfloat"] * h0)
        isi = out - dfe
        isi[i0] = 0
        a_s = RLM * h0 / (LEVELS - 1)
        s_i, s_j = math.sqrt(SX2) * float(np.linalg.norm(isi)), math.sqrt(SX2 * (c["srj"] ** 2 + c["add"] ** 2)) * float(np.linalg.norm(slope_o))
        s_x = math.sqrt(SX2 * sum(float(x @ x) for x in xs_o))
        fom = 20 * math.log10(a_s / math.sqrt(s_i ** 2 + s_j ** 2 + s_x ** 2 + s_n ** 2 + s_t ** 2 + s_q ** 2)) if h0 > 0 else -99
        if best is None or fom > best["fom"]:
            best = dict(fom=fom, at=at, i0=i0, taps=taps, w=w, out=out, dfe=dfe, isi=isi, a_s=a_s, slope=slope_o, xs=xs_o, h0=h0, s_i=s_i, s_x=s_x, s_n=s_n, s_t=s_t, s_q=s_q,
                        s_rj=math.sqrt(SX2) * c["srj"] * float(np.linalg.norm(slope_o)), s_j=s_j)
    b = best
    sg = math.sqrt(b["s_n"] ** 2 + b["s_t"] ** 2 + b["s_rj"] ** 2 + b["s_q"] ** 2)
    m_db, worst = margin(b["a_s"], b["isi"], b["xs"], b["slope"], sg, c)
    # The official 802.3dj margin step leaves out the quantiser noise that passes the main tap (com_ieee8023_4p18p0.m,
    # adjust_Rx_noise_for_quantization: "if irxffe ~= cursor_tap"). Ours keeps it; this second figure copies theirs.
    sq2 = b["s_q"] * math.sqrt(max(0.0, 1 - 1 / float(b["w"] @ b["w"])))
    same_db, _ = margin(b["a_s"], b["isi"], b["xs"], b["slope"], math.sqrt(sg ** 2 - b["s_q"] ** 2 + sq2 ** 2), c)
    m0_db, _ = margin(b["a_s"], b["isi"], [], b["slope"], sg, c)
    lo, hi, step = -8, 30, M // 16                                       # what the page draws: 16 samples per symbol
    cut = lambda v, at: [round(float(x) * 1e3, 4) for x in np.concatenate([np.zeros(64 * M), v])[64 * M + at + lo * M: 64 * M + at + hi * M + 1: step]]
    bent = np.zeros(len(p) + 200 * M)
    for k, v in zip(b["taps"], b["w"]):
        src = np.concatenate([np.zeros(16 * M), p, np.zeros(184 * M)])
        bent += v * np.roll(src, k * M)

    def alone(v, i):
        """Signal over residual interference with nothing further in the receiver: a level's half spacing over the rms of every other sample."""
        x = v[i % M::M].copy()
        lead, x[i // M] = x[i // M], 0
        return 20 * math.log10(RLM * lead / (LEVELS - 1) / math.sqrt(SX2 * float(x @ x)))

    return {
        "tx_mm": tx_mm, "rx_mm": rx_mm, "levels_mv": round(b["a_s"] * 1e3, 4), "main_mv": round(b["h0"] * 1e3, 4),
        "tx_taps": [float(v) for v in fir], "tx_main": main, "ctle_db": [float(com["CTLE_DC_gain_dB"]), float(com["g_DC_HP"])],
        "ffe": {"at": [int(k) for k in b["taps"]], "w": [round(float(v), 5) for v in b["w"]]},
        "dfe": [[int(k), round(float(b["dfe"][b["i0"] + k] / b["h0"]), 5)] for k in range(1, 60) if b["dfe"][b["i0"] + k]],
        "waves_mv": {"channel": cut(raw, int(np.argmax(raw))), "ctle": cut(p, b["at"]), "ffe": cut(bent, b["at"] + 16 * M)},
        "stage_sir_db": {k: round(alone(v, i), 2) for k, v, i in (("channel", raw, int(np.argmax(raw))), ("ctle", p, b["at"]), ("ffe", bent, b["at"] + 16 * M))},
        "sigma_mv": {k: round(v * 1e3, 5) for k, v in dict(isi=b["s_i"], crosstalk=b["s_x"], receiver=b["s_n"], transmitter=b["s_t"], random_jitter=b["s_rj"], jitter=b["s_j"], quantiser=b["s_q"]).items()},
        "sir_db": round(20 * math.log10(b["a_s"] / b["s_i"]), 3), "fom_db": round(b["fom"], 3), "margin_db": round(m_db, 3), "margin_like_official_db": round(same_db, 3), "margin_no_crosstalk_db": round(m0_db, 3),
        "interference_mv": round(worst * 1e3, 4), "peak_mv": round(float(raw.max()) * 1e3, 3),
        "official": {"com_db": float(com["COM_dB"]), "com_before_mlse_db": float(com["COM_orig"]) if com.get("COM_orig") else float(com["COM_dB"]),
                     "fom_db": float(com["FOM"]), "levels_mv": float(com["available_signal_after_eq_mV"]), "peak_mv": float(com["peak_uneq_pulse_mV"]),
                     "sir_db": 20 * math.log10(float(com["available_signal_after_eq_mV"]) / 1e3 / float(com["sgm_isi"])), "receiver_mv": 1e3 * float(com["sgm_N"]),
                     "transmitter_mv": 1e3 * float(com["sgm_TX"]), "crosstalk_mv": 1e3 * float(com["sgm_xt"]), "interference_mv": float(com["Peak_ISI_XTK_and_Noise_interference_at_BER_mV"])},
    }


def main(channels: Path, runs: Path) -> None:
    out = {}
    for run in sorted(runs.glob("*_*/")):
        kind, name = run.name.split("_", 1)
        cases = []
        for path in sorted((run / "results").glob("KR_*case*_results.csv")):
            rows = list(csv.reader(path.open()))
            com = dict(zip(rows[0], rows[1]))
            mm = lambda key: [float(v) for v in com[key].strip("[]").split()][:2]
            cases.append(study(channels / name, com, kind, mm("Pkg_len_TX"), mm("Pkg_len_RX")))
            x = cases[-1]
            print(f"{kind} {name[:40]:40s} margin {x['margin_db']:6.2f} like {x['margin_like_official_db']:6.2f} official {x['official']['com_before_mlse_db']:6.2f}  fom {x['fom_db']:6.2f}/{x['official']['fom_db']:6.2f}"
                  f"  sir {x['sir_db']:6.2f}/{x['official']['sir_db']:6.2f}  peak {x['peak_mv']:7.2f}/{x['official']['peak_mv']:7.2f}  As {x['levels_mv']:6.2f}/{x['official']['levels_mv']:6.2f}"
                  f"  N {x['sigma_mv']['receiver']:.3f}/{x['official']['receiver_mv']:.3f} T {x['sigma_mv']['transmitter']:.3f}/{x['official']['transmitter_mv']:.3f} X {x['sigma_mv']['crosstalk']:.3f}/{x['official']['crosstalk_mv']:.3f}", flush=True)
        out[name] = {"kind": kind, "cases": cases}
    OUT.write_text(json.dumps({"samples_per_symbol": 16, "first_symbol": -8, "last_symbol": 30, "channels": out}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

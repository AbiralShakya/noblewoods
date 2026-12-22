"""IEEE 802.3 task-force channel files: insertion loss and pulse response from the S-parameters.

Layer 1 of the die-to-rack link model. Inputs are Touchstone .s4p channel files that the IEEE P802.3ck
and P802.3dj task forces published on ieee802.org (listed with URL, contribution and description in
data/serdes/ieee_channels.json). Nothing here models a channel: every number comes from a file.

Conventions
  * Differential through transfer: SDD21 = (S[r,p] - S[r,q] - S[s,p] + S[s,q]) / 2 where (p, q) are the
    two input ports of the pair and (r, s) their single-ended through partners (r is p's partner).
    Port pairing is read from the data (the port that carries the most low-frequency transmission from
    port p is p's partner), not assumed from a file's header.
  * Insertion loss IL(f) = -20 log10 |SDD21(f)|, interpolated linearly in dB between file points.
  * Pulse response: the response of the channel alone (no Tx/Rx filters, no package) to a rectangular
    1 V pulse one UI wide, p(t) = IFFT[SDD21(f) * T sinc(f T)], with SDD21 taken as 0 above the file's
    last frequency. This is the raw channel's pulse; COM (layer 2) adds packages, filters and equalizers.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


def read_touchstone(path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    """Touchstone v1 reader. Returns (freq_hz [F], S [F, N, N] complex, reference ohms).

    Comments ('!' to end of line) are dropped, all numbers after the option line are read as one
    stream and cut into records of 1 + 2*N*N numbers. Touchstone v1 stores 2-port data column-major
    (S11 S21 S12 S22); N > 2 data row-major (S11 S12 ... S1N, S21 ...).
    """
    path = Path(path)
    n = int("".join(ch for ch in path.suffix if ch.isdigit()))
    opt = None
    tokens: List[str] = []
    with path.open("r", errors="replace") as fh:
        for line in fh:
            line = line.split("!", 1)[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                if opt is None:
                    opt = line[1:].split()
                continue
            tokens.extend(line.split())
    if opt is None:
        raise ValueError(f"{path}: no option line")
    opt_u = [o.upper() for o in opt]
    unit = next((_UNITS[o] for o in opt_u if o in _UNITS), 1e9)  # Touchstone default GHz
    fmt = next((o for o in opt_u if o in ("MA", "DB", "RI")), "MA")
    r_ref = 50.0
    if "R" in opt_u:
        r_ref = float(opt[opt_u.index("R") + 1])
    vals = np.asarray(tokens, dtype=float)
    rec = 1 + 2 * n * n
    if vals.size % rec:
        raise ValueError(f"{path}: {vals.size} numbers is not a multiple of {rec}")
    vals = vals.reshape(-1, rec)
    f = vals[:, 0] * unit
    a = vals[:, 1::2]
    b = vals[:, 2::2]
    if fmt == "RI":
        s = a + 1j * b
    elif fmt == "MA":
        s = a * np.exp(1j * np.deg2rad(b))
    else:  # DB
        s = 10.0 ** (a / 20.0) * np.exp(1j * np.deg2rad(b))
    s = s.reshape(-1, n, n)
    if n == 2:
        s = np.transpose(s, (0, 2, 1))
    return f, s, r_ref


def through_pairs(s: np.ndarray, f: np.ndarray, f_max_hz: float = 1e9) -> Dict[int, int]:
    """Each port's through partner: the port with the largest mean |S| over f <= f_max_hz (0-based)."""
    sel = f <= max(f_max_hz, f[min(5, len(f) - 1)])
    mag = np.abs(s[sel]).mean(axis=0)
    n = s.shape[1]
    out = {}
    for p in range(n):
        m = mag[:, p].copy()
        m[p] = -1.0
        out[p] = int(np.argmax(m))
    for p, r in out.items():
        if out[r] != p:
            raise ValueError(f"through pairing not mutual: {out}")
    return out


def differential_order(s: np.ndarray, f: np.ndarray) -> Tuple[int, int, int, int]:
    """(p, q, r, s): inputs p=port 0 and q, outputs r=partner(p) and s=partner(q), 0-based."""
    pairs = through_pairs(s, f)
    p = 0
    r = pairs[p]
    q = next(k for k in range(s.shape[1]) if k not in (p, r))
    return p, q, r, pairs[q]


def sdd21(s: np.ndarray, order: Tuple[int, int, int, int]) -> np.ndarray:
    p, q, r, t = order
    return 0.5 * (s[:, r, p] - s[:, r, q] - s[:, t, p] + s[:, t, q])


def insertion_loss_db(f: np.ndarray, h: np.ndarray, f_at: float) -> float:
    """IL at f_at, linear interpolation in dB between the two neighbouring file points."""
    il = -20.0 * np.log10(np.maximum(np.abs(h), 1e-30))
    if f_at > f[-1] or f_at < f[0]:
        raise ValueError(f"{f_at / 1e9:.3f} GHz outside file range {f[0] / 1e9:.3f}-{f[-1] / 1e9:.3f} GHz")
    return float(np.interp(f_at, f, il))


def uniform_response(f: np.ndarray, h: np.ndarray, df: float, f_stop: float) -> Tuple[np.ndarray, np.ndarray]:
    """SDD21 on the grid 0, df, ..., f_stop: magnitude (dB) and unwrapped phase interpolated linearly;
    DC takes the first point's magnitude with zero phase; zero above the file's last frequency."""
    grid = np.arange(0.0, f_stop + df / 2, df)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-30))
    ph = np.unwrap(np.angle(h))
    if f[0] > 0:
        f_e = np.concatenate([[0.0], f])
        mag_db = np.concatenate([[mag_db[0]], mag_db])
        ph = np.concatenate([[0.0], ph])
    else:
        f_e = f
        ph = ph - ph[0]
    out = 10.0 ** (np.interp(grid, f_e, mag_db) / 20.0) * np.exp(1j * np.interp(grid, f_e, ph))
    out[grid > f[-1]] = 0.0
    return grid, out


def pulse_response(f: np.ndarray, h: np.ndarray, baud: float, samples_per_ui: int = 32,
                   n_ui: int = 4096, rx_filter=None) -> Dict[str, object]:
    """Pulse response of the bare channel to a 1 V, 1 UI rectangular pulse at `baud` symbols/s.

    Time grid dt = T/samples_per_ui over n_ui UIs (frequency resolution df = 1/(n_ui T)).
    Returns the waveform and its cursors sampled at the peak phase.
    """
    t_ui = 1.0 / baud
    n = samples_per_ui * n_ui
    dt = t_ui / samples_per_ui
    df = 1.0 / (n * dt)
    f_stop = (n // 2) * df
    grid, hu = uniform_response(f, h, df, f_stop)
    pulse_spec = t_ui * np.sinc(grid * t_ui) * np.exp(-1j * math.pi * grid * t_ui)
    spec = hu * pulse_spec
    if rx_filter is not None:
        spec = spec * rx_filter(grid)
    p = np.fft.irfft(spec, n) / dt  # irfft of X(f)/dt gives samples of x(t)
    k_peak = int(np.argmax(p))
    phase = k_peak % samples_per_ui
    cursors = p[phase::samples_per_ui]
    i_main = int(np.argmax(cursors))
    main = float(cursors[i_main])
    isi = np.delete(cursors, i_main)
    return {"t": np.arange(n) * dt, "p": p, "dt": dt, "main_cursor_v": main,
            "pre_cursor_v": float(cursors[i_main - 1]) if i_main > 0 else 0.0,
            "post_cursor_v": float(cursors[i_main + 1]),
            "sum_abs_isi_v": float(np.abs(isi).sum()),
            "energy_v2s": float(np.sum(p * p) * dt), "grid_hz": grid, "spec": spec}


def write_touchstone_s4p(path: Path, f: np.ndarray, s: np.ndarray, perm: Sequence[int], r_ref: float,
                         header: Sequence[str] = ()) -> None:
    """Write a 4-port file in standard layout (freq + 4 pairs, then 3 lines of 4 pairs), MA format,
    with ports permuted so that new port k is old port perm[k]."""
    perm = list(perm)
    sp = s[:, perm][:, :, perm]
    with Path(path).open("w") as fh:
        for line in header:
            fh.write(f"! {line}\n")
        fh.write(f"# Hz S MA R {r_ref:g}\n")
        for i, fi in enumerate(f):
            m = np.abs(sp[i])
            a = np.rad2deg(np.angle(sp[i]))
            for row in range(4):
                parts = " ".join(f"{m[row, c]:.9e} {a[row, c]:.6f}" for c in range(4))
                fh.write((f"{fi:.6f} " if row == 0 else "") + parts + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- receiver noise budget from the cursors ---------------------------------------------------------------------

def pam_sigma_a2(m: int) -> float:
    """Mean square of M equiprobable PAM levels spaced uniformly on [-1, 1]: (M+1) / (3 (M-1))."""
    return (m + 1.0) / (3.0 * (m - 1.0))


def q_inv(p: float) -> float:
    """Inverse Gaussian tail Q^-1(p) by bisection on Q(x) = erfc(x / sqrt 2) / 2."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid / math.sqrt(2.0)) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def required_error_sigma(m: int, ber: float) -> float:
    """Largest rms error (noise + residual ISI, main cursor normalized to 1, levels on [-1, 1]) for the target BER.
    Gray-coded M-PAM: SER = BER log2 M = 2 (1 - 1/M) Q(d / sigma), d = 1/(M-1) the half spacing."""
    ser = ber * math.log2(m)
    return (1.0 / (m - 1.0)) / q_inv(ser / (2.0 * (1.0 - 1.0 / m)))


def mmse_ffe_error(cursors: np.ndarray, i_main: int, n_pre: int, n_post: int, m: int,
                   sigma_n2: float, n_dfe: int = 0) -> float:
    """Normalized output error variance of an MMSE FFE (n_pre + 1 + n_post taps, decision delay at the main
    cursor) followed by an n_dfe-tap DFE with correct decisions, white input noise sigma_n2, PAM-M symbols.
    The DFE removes the n_dfe symbols after the main one, so they drop out of both the FFE's covariance and the
    error. Error = residual ISI + filtered noise, divided by the squared main gain."""
    sa2 = pam_sigma_a2(m)
    h = np.asarray(cursors, dtype=float)
    n = n_pre + 1 + n_post
    # rows: equalizer taps (input sample y_{k+n_pre-t}); columns: symbol offsets
    span = len(h) + n - 1
    hm = np.zeros((n, span))
    for t in range(n):
        hm[t, t:t + len(h)] = h
    d = n_pre + i_main  # column of the symbol aligned with the main cursor at the centre tap
    keep = np.ones(span, dtype=bool)
    keep[d + 1:d + 1 + n_dfe] = False
    hk = hm[:, keep]
    r = sa2 * hk @ hk.T + sigma_n2 * np.eye(n)
    w = np.linalg.solve(r, sa2 * hm[:, d])
    comb = hm.T @ w
    g = comb[d]
    isi = sa2 * (float(comb[keep] @ comb[keep]) - g * g)
    noise = sigma_n2 * float(w @ w)
    return (isi + noise) / (g * g)


def required_adc_sndr_db(cursors: np.ndarray, i_main: int, m: int, ber: float, n_pre: int = 6,
                         n_post: int = 16, n_dfe: int = 0) -> float:
    """Smallest full-scale-sine SNDR (dB) of the quantizer in front of an MMSE FFE that reaches `ber`.

    Full scale is the received worst-case peak, sum |h_k| (levels +/-1); a full-scale sine has power
    (sum |h|)^2 / 2, so sigma_n^2 = (sum |h|)^2 / 2 / 10^(SNDR/10). Returns inf when the residual ISI of the
    FFE alone exceeds the error budget."""
    target = required_error_sigma(m, ber) ** 2
    fs2 = float(np.abs(cursors).sum()) ** 2 / 2.0

    def err(sndr):
        return mmse_ffe_error(cursors, i_main, n_pre, n_post, m, fs2 / 10.0 ** (sndr / 10.0), n_dfe)

    if err(120.0) > target:
        return float("inf")
    lo, hi = -20.0, 120.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if err(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def cursors_window(pr: Dict[str, object], samples_per_ui: int, n_pre: int = 8, n_post: int = 72
                   ) -> Tuple[np.ndarray, int]:
    """Cursors around the main cursor (peak phase) of a pulse_response() result: n_pre before, n_post after."""
    p = pr["p"]
    k_peak = int(np.argmax(p))
    idx = k_peak + samples_per_ui * np.arange(-n_pre, n_post + 1)
    idx = idx[(idx >= 0) & (idx < len(p))]
    i_main = int(np.where(idx == k_peak)[0][0])
    return np.asarray(p[idx], dtype=float), i_main


def com_ctle(baud: float, g_dc_db: float, g_dc_hp_db: float):
    """Receiver CTLE of the IEEE 802-COM code (src/FD_CTLE.m: (10^(g/20) + j f/f_z) / ((1 + j f/f_p1)(1 + j f/f_p2)),
    applied twice as in com_ieee8023_4p18p0.m: once with (f_z, f_p1, f_p2, g_DC) and once as the low-frequency
    pole-zero (f_HP, f_HP, inf, g_DC_HP)). Corner frequencies are the P802.3dj D2.3 KR config's values at 106.25 GBd
    (f_z = f_p1 = 42.5 GHz, f_p2 = 106.25 GHz, f_HP_PZ = 1.328125 GHz) scaled in proportion to the baud rate."""
    k = baud / 106.25e9
    f_z, f_p1, f_p2, f_hp = 42.5e9 * k, 42.5e9 * k, 106.25e9 * k, 1.328125e9 * k

    def h(f):
        main = (10.0 ** (g_dc_db / 20.0) + 1j * f / f_z) / ((1 + 1j * f / f_p1) * (1 + 1j * f / f_p2))
        low = (10.0 ** (g_dc_hp_db / 20.0) + 1j * f / f_hp) / (1 + 1j * f / f_hp)
        return main * low
    return h

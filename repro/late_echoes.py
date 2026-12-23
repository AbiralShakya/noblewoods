"""Interference that arrives more than 30 symbols late on the two measured IEEE 802.3ck backplanes: real, or an artefact of extending the file to zero frequency?

usage: python repro/late_echoes.py CHANNELS      seconds. CHANNELS holds the unpacked archive kareti_3ck_01_1118_backplane.zip (address and checksum: data/serdes/ieee_channels.json)

Rebuilds the equalised pulse of vlsr/stack/steps/_copper_build.py with four ways to fill the 0 to 10 MHz the file does not cover, and writes data/serdes/late_echoes.json."""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlsr.stack.steps import _copper_build as b  # noqa: E402

STORED = json.loads((ROOT / "vlsr/stack/steps/_copper.json").read_text())["channels"]
OUT = ROOT / "data/serdes/late_echoes.json"
C, M, AFTER = b.CFG["ck"], b.M, 30
FILLS = {"hold": "amplitude held at the first point, as the stored result has it", "line": "a straight line through the first two points",
         "sqrt": "conductor loss, exp(-c sqrt(f)), through the first two points", "dense": "held, on a frequency grid four times finer"}


def transfer(folder, name, x):
    f, s, _ = b.mixed(next(folder.rglob(f"{name}_t.s4p")), C["r0"])
    keep = f > 0
    f, s = f[keep], tuple(v[keep] for v in s)
    rx = b.package(f, C, x["rx_mm"])
    s11, s12, s21, s22 = b.cascade(b.cascade(b.package(f, C, x["tx_mm"]), s), (rx[3], rx[2], rx[1], rx[0]))
    k = (C["rd"] - C["r0"]) / (C["rd"] + C["r0"])
    edge = np.exp(-2 * (np.pi * f / 1e9 * C["tr"] / 1.6832) ** 2) * np.exp(-2j * np.pi * f / 1e9 * C["tr"] * 3)
    h = s21 * (1 - k) * (1 + k) / (1 - s11 * k - s22 * k - s21 * s12 * k * k + s11 * s22 * k * k) * edge * b.rx_filter(f, C) * b.ctle(f, C, *x["ctle_db"])
    return f, h * sum(v * np.exp(-2j * np.pi * f / C["baud"] * (i - x["tx_main"])) for i, v in enumerate(x["tx_taps"]))


def pulse(f, h, fill):
    if fill == "hold":
        return b.respond(f, h, C, C["av"])
    n = 1024 * M * (4 if fill == "dense" else 1)
    g = np.arange(n // 2 + 1) * C["baud"] * M / n
    size, turn, low = np.abs(h), np.unwrap(np.angle(h)), g < f[0]
    y, p = np.interp(g, f, size), np.interp(g, f, turn)
    p[low] = turn[0] * g[low] / f[0]
    if fill == "line":
        y[low] = size[0] + (size[1] - size[0]) / (f[1] - f[0]) * (g[low] - f[0])
    elif fill == "sqrt":
        y[low] = size[0] * (size[1] / size[0]) ** ((np.sqrt(g[low]) - math.sqrt(f[0])) / (math.sqrt(f[1]) - math.sqrt(f[0])))
    z = y * np.exp(1j * p)
    z[g > f[-1]] = 0
    return C["av"] * np.fft.irfft(z * np.sinc(g / C["baud"]) * np.exp(-1j * np.pi * g / C["baud"]), n) * M


def residual(p, x, phase):
    """Every symbol-spaced sample after the main one, in mV, less what the stored feedback taps remove; and those before it."""
    at = int(np.argmax(p)) + phase
    v, i0 = 1e3 * p[at % M::M], at // M
    main, v = v[i0], v.copy()
    for k, w in x["dfe"]:
        v[i0 + k] -= w * main
    return main, v[i0 + 1:], v[:i0]


def reflections(folder, name, count=6):
    """Round-trip delays (ns) of the board's own strongest reflections beyond its launch, seen from its input and from its output."""
    f, s, _ = b.mixed(next(folder.rglob(f"{name}_t.s4p")), C["r0"])
    keep = f > 0
    f, out = f[keep], {}
    for end, k in (("input", 0), ("output", 3)):
        h = s[k][keep]
        t = np.abs(np.fft.irfft(np.concatenate([[abs(h[0])], h * np.hanning(2 * len(h))[len(h):]]), 2 * len(h)))
        ns = np.arange(len(t)) / (2 * len(h) * (f[1] - f[0])) * 1e9
        t[(ns < 0.2) | (ns > 1.8)] = 0                                                  # after the launch, before the far end
        found = []
        for _ in range(count):
            i = int(np.argmax(t))
            found.append(round(float(ns[i]), 3))
            t[np.abs(ns - ns[i]) < 0.03] = 0
        out[end] = sorted(found)
    return out


def study(folder):
    rows = []
    for name in ("Bch1_3p5", "Bch2_7"):
        for x in STORED[name]["cases"]:
            f, h = transfer(folder, name, x)
            held = pulse(f, h, "hold")
            # the stored sampling phase: the main cursor and the residual together
            def miss(o):
                main, after, before = residual(held, x, o)
                return abs(main - x["main_mv"]) + abs(math.sqrt(b.SX2 * float(after @ after + before @ before)) - x["sigma_mv"]["isi"])
            phase = min(range(-M // 2, M // 2 + 1), key=miss)
            row = {"channel": name, "package_mm": x["tx_mm"][0], "stored_isi_mv": x["sigma_mv"]["isi"], "first_point_mhz": f[0] / 1e6, "isi_mv": {}}
            for fill in FILLS:
                main, after, before = residual(pulse(f, h, fill), x, phase)
                total = float(after @ after + before @ before)
                row["isi_mv"][fill] = round(math.sqrt(b.SX2 * total), 4)
                if fill == "hold":
                    late = after[AFTER:]
                    slow = np.convolve(late, np.ones(33) / 33, "same")                   # what changes over more than 33 symbols, 0.6 ns
                    order = np.argsort(-np.abs(late))
                    row.update(late_share=float(late @ late) / total, slow_share_of_late=float(slow @ slow) / float(late @ late),
                               eight_largest_share_of_late=float((late[order[:8]] ** 2).sum()) / float(late @ late),
                               largest=[[int(k) + AFTER + 1, round((int(k) + AFTER + 1) / C["baud"] * 1e9, 3), round(float(late[k]), 3)] for k in sorted(order[:8])],
                               window_mv={f"{lo + 1} to {hi}": round(math.sqrt(b.SX2 * float(after[lo:hi] @ after[lo:hi])), 3) for lo, hi in ((30, 60), (60, 120), (120, 300), (300, 800))})
            rows.append(row)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = study(Path(sys.argv[1]))
    OUT.write_text(json.dumps({"made": "2026-12-22, python repro/late_echoes.py CHANNELS", "fills": FILLS, "reflections_ns": {n: reflections(Path(sys.argv[1]), n) for n in ("Bch1_3p5", "Bch2_7")}, "rows": out}, indent=1) + "\n")
    for r in out:
        print(f"{r['channel']}, {r['package_mm']:g} mm: stored {r['stored_isi_mv']:.3f} mV;", ", ".join(f"{k} {v:.3f}" for k, v in r["isi_mv"].items()),
              f"| after {AFTER} symbols {r['late_share']:.0%}, of that slow {r['slow_share_of_late']:.1%}, eight largest {r['eight_largest_share_of_late']:.0%} at {[k for k, _, _ in r['largest']]}", r["window_mv"])

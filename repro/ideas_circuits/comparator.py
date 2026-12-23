"""The receiver of a low-swing lane, in ngspice: a StrongARM latch in 45 nm low-threshold transistors. Offset, yield of many, energy, delay.

    python repro/ideas_circuits/comparator.py [OUT.json]       about 40 seconds

Offset: the thresholds' effect on the outputs' difference 35 ps after the clock, before the latch has regenerated, over the effect of the input. Checked by drawing thresholds at random and counting wrong
decisions, and by importance sampling at an input where a wrong decision is rare.
"""
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from vlsr.ideas.characterize import Corner, failure, simulate, spread
from vlsr.ideas.circuits import tail

DECK = """* StrongARM latch
.include {{cards}}/NMOS_VTL_{{process}}.inc
.include {{cards}}/PMOS_VTL_{{process}}.inc
.temp {{celsius}}
Vdd vdd 0 {{volts}}
Vck ck 0 pulse(0 {{volts}} 1n 20p 20p 0.9n 2n)
Vp inp 0 {{cm}}
Vn inn 0 '{{cm}}-({{input}})'
.subckt SA inp inn ck op on vdd
Mt t ck 0 0 NMOS_VTL W={tail}u L=0.05u
M1 a inp t 0 NMOS_VTL W={pair}u L=0.05u
M2 b inn t 0 NMOS_VTL W={pair}u L=0.05u
M3 on op a 0 NMOS_VTL W={cross}u L=0.05u
M4 op on b 0 NMOS_VTL W={cross}u L=0.05u
M5 on op vdd vdd PMOS_VTL W={cross}u L=0.05u
M6 op on vdd vdd PMOS_VTL W={cross}u L=0.05u
M7 on ck vdd vdd PMOS_VTL W={reset}u L=0.05u
M8 op ck vdd vdd PMOS_VTL W={reset}u L=0.05u
M9 a ck vdd vdd PMOS_VTL W={reset}u L=0.05u
M10 b ck vdd vdd PMOS_VTL W={reset}u L=0.05u
.ends
X1 inp inn ck op on vdd SA
Co op 0 2f
Cn on 0 2f
Bd dif 0 V=v(op)-v(on)
Ba mag 0 V=abs(v(op)-v(on))
.tran 1p 3n
.meas tran early find v(dif) at={{look}}
.meas tran final find v(dif) at=1.85n
.meas tran done when v(mag)='{{volts}}/2' rise=1 td=0.99n
.meas tran q integ i(Vdd) from=0.9n to=2.9n
.end
"""


def deck(pair, timed=True):
    """``timed=False`` leaves the decision time out: a latch held at its balance point never decides, and the measure would fail."""
    text = DECK if timed else "\n".join(l for l in DECK.splitlines() if not l.startswith(".meas tran done")) + "\n"
    return text.format(pair=pair, tail=pair, cross=round(pair / 2, 3), reset=round(max(pair / 4, 0.2), 3))


TYPICAL, SLOW = Corner(1.1, 25), Corner(0.99, 125, "ss")


def sizes(pair):
    names = dict(cm=0.9, look="1.035n")
    text = deck(pair)
    gain = (simulate(text, {**names, **TYPICAL.names(), "input": 0.005})["early"] - simulate(text, {**names, **TYPICAL.names(), "input": -0.005})["early"]) / 0.01
    s = spread(text, lambda m: m["early"], TYPICAL, input=0.0, **names)
    on = simulate(text, {**names, **TYPICAL.names(), "input": 0.05})
    slow = simulate(text, {**names, **SLOW.names(), "input": 0.05})
    return {"pair_um": pair, "offset_mv": s.sigma / gain * 1e3, "pj": -on["q"] * TYPICAL.volts * 1e12, "ps": (on["done"] - 1.01e-9) * 1e12, "ps_slow": (slow["done"] - 1.01e-9) * 1e12,
            "um2_gates": (2 * pair + pair + 2 * pair + 4 * max(pair / 4, 0.2)) * 0.05, "largest": s.by_transistor[:3]}


if __name__ == "__main__":
    rows = [sizes(p) for p in (0.5, 1.0, 2.0, 4.0)]
    for r in rows:
        print(f"pair {r['pair_um']:.1f} um: offset {r['offset_mv']:.1f} mV, {r['pj'] * 1e3:.1f} fJ a decision, {r['ps']:.0f} ps typical, {r['ps_slow']:.0f} slow; most from " + ", ".join(f"{n} {v:.0%}" for n, v in r["largest"]))
    one = next(r for r in rows if r["pair_um"] == 1.0)
    sigma = one["offset_mv"]
    # 1. Random draws at an input of one sigma: a normal offset is wrong 15.9% of the time.
    from vlsr.ideas.characterize import Mismatch
    import numpy as np
    m = Mismatch(deck(1.0, timed=False), lambda v: v["final"], TYPICAL, input=sigma / 1e3, cm=0.9, look="1.035n")
    wrong = np.array(m.many(np.random.default_rng(5).standard_normal((240, len(m.names))))) < 0
    print(f"one sigma of input: wrong {wrong.mean():.1%} of 240 draws, 15.9% if normal")
    # 2. Importance sampling at four sigma: 3.2e-5 if normal.
    rare = failure(deck(1.0, timed=False), lambda v: v["early"], TYPICAL, input=4 * sigma / 1e3, cm=0.9, look="1.035n", samples=240)
    print(f"four sigma of input: wrong {rare.probability:.2e} +- {rare.error:.0%}, nearest failure at {rare.sigmas:.2f} sigma, {rare.simulations} simulations; 3.17e-05 if normal")
    print(f"27,168 receivers at 99% yield: {tail(27168):.2f} sigma, {tail(27168) * sigma:.0f} mV")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"sizes": rows, "one_sigma_wrong": float(wrong.mean()), "four_sigma": asdict(rare)}, indent=1) + "\n")

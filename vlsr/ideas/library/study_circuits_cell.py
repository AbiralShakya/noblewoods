"""How far apart two transistors of a pair are, and what that does to 18 MiB of 6T cells.

    python -m vlsr.ideas.library.study_circuits_cell MODELS             # two minutes on four cores
    python -m vlsr.ideas.library.study_circuits_cell MODELS extraction  # seconds: what a measurement of threshold mismatch sees
    python -m vlsr.ideas.library.study_circuits_cell MODELS leakage     # seconds: what the cell leaks and pulls with the kit's three kinds of transistor

MODELS: tran_models of the wheel openram 1.2.48 (openram/technology/freepdk45/models/tran_models), with models_nom, models_ff and models_ss.

The question: the SRAM of this repository was checked with sigma = 3.5 mV um / sqrt(W L) for each transistor, with no source. What do primary sources say, and does a threshold that is off
by dopants (the model's delvto, which also costs mobility) or by something in front of the gate decide how many cells fail?
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from vlsr.ideas.characterize import Corner, failure, simulate

ROOT2 = math.sqrt(2)
# Difference of a matched pair at 45 nm, mV um. One transistor is this over the square root of two.
PAIRS = {
    "metal gate": (3.1, "Gustin et al., 2007, abstract: 3.1 mV um, n-type planar bulk with a fully silicided gate, imec"),
    "SiON, W/L 1/0.037": (20 * math.sqrt(1 * 0.037), "Magnone et al., TED 58(8), 2011, section IV A: hot carriers add 3 mV, 'about 15% of the fresh variability', so 20 mV between the two of a pair; "
                          "threshold at 200 nA W/L and 50 mV of drain, 'very close to' the maximum-transconductance one"),
    "SiON, early": (4.9, "Saxena et al., TED 55(1), 2008, Fig. 16, read off: slope of sigma(delta Vt) against 1/sqrt(W L), drawn sizes, NMOS; 4.0 at 65 nm"),
}
DOPANTS = 0.6 ** 2                                        # Kuhn, IEDM 2007: simulated dopant fluctuation is about 60% of the measured sigma at 45 nm, so 36% of the variance; 65% at 65 nm
BITS = 18 * 2 ** 20 * 8

SWEEP = """* drain current of a pass gate, 0.135 x 0.05 um
.include {models}/models_nom/NMOS_VTG.inc
.temp 25
Vd d 0 {vd}
Vg g 0 {vg}
Vs g gi {front}
M1 d gi 0 0 NMOS_VTG W=0.135u L=0.05u delvto={model}
.tran 1p 10p
.meas tran i find i(Vd) at=9p
.end
"""
CELL = """* 6T cell, read for 6 ns with both bit lines held at the supply
.include {models}/models_{n}/NMOS_VTG.inc
.include {models}/models_{p}/PMOS_VTG.inc
.temp {celsius}
Vdd vdd 0 {volts}
Vbl bl 0 {volts}
Vbr br 0 {volts}
Vwl wl 0 pulse(0 {volts} 0.2n 30p 30p 6n 20n)
Mpd1 q qb 0 0 NMOS_VTG W={pd}u L=0.05u
Mpu1 q qb vdd vdd PMOS_VTG W=0.09u L=0.05u
Mpg1 bl wl q 0 NMOS_VTG W=0.135u L=0.05u
Mpd2 qb q 0 0 NMOS_VTG W={pd}u L=0.05u
Mpu2 qb q vdd vdd PMOS_VTG W=0.09u L=0.05u
Mpg2 br wl qb 0 NMOS_VTG W=0.135u L=0.05u
Cq q 0 0.1f
Cqb qb 0 0.1f
.ic v(q)=0 v(qb)={volts}
.tran 10p 6.2n uic
.meas tran low find v(q) at=6.1n
.meas tran high find v(qb) at=6.1n
.end
"""


HOLD = """* 6T cell as built, held (word line low) or read, both bit lines at the supply
.include {models}/models_nom/NMOS_{kind}.inc
.include {models}/models_nom/PMOS_{kind}.inc
.temp {celsius}
Vdd vdd 0 1
Vbl bl 0 1
Vbr br 0 1
Vwl wl 0 {word}
Mpd1 q qb 0 0 NMOS_{kind} W=0.205u L=0.05u
Mpu1 q qb vdd vdd PMOS_{kind} W=0.09u L=0.05u
Mpg1 bl wl q 0 NMOS_{kind} W=0.135u L=0.05u
Mpd2 qb q 0 0 NMOS_{kind} W=0.205u L=0.05u
Mpu2 qb q vdd vdd PMOS_{kind} W=0.09u L=0.05u
Mpg2 br wl qb 0 NMOS_{kind} W=0.135u L=0.05u
.ic v(q)=0 v(qb)=1
.tran 10p 20n
.meas tran low find i(Vbl) at=19n
.meas tran supply find i(Vdd) at=19n
.meas tran other find i(Vbr) at=19n
.end
"""


def held(models: Path, kind: str = "VTG", celsius: float = 25) -> Dict[str, float]:
    """nW one cell leaks at 1.0 V and typical transistors, and the uA it pulls from a bit line. ``kind``: VTG as built, VTH the high threshold, VTL the low one."""
    off, on = ({k: -v for k, v in simulate(HOLD, {"models": models, "kind": kind, "celsius": celsius, "word": w}).items()} for w in (0, 1))
    return {"leaks_nw": 1e9 * (off["low"] + off["supply"] + off["other"]), "pulls_ua": 1e6 * on["low"]}


def current(models: Path, vg: float, vd: float, *, model: float = 0.0, front: float = 0.0) -> float:
    return -simulate(SWEEP, {"models": models, "vg": vg, "vd": vd, "model": model, "front": front})["i"]


def extraction(models: Path, shift: float = 0.05) -> Dict[str, Dict[str, float]]:
    """What 50 mV in the model and 50 mV in front of the gate look like to the two usual measurements of a threshold, and at full drive."""
    grid = np.arange(0.2, 1.001, 0.025)
    out = {}
    for name, how in (("in the model", {"model": shift}), ("in front of the gate", {"front": shift})):
        curves = [np.array([current(models, v, 0.05, **h) for v in grid]) for h in ({}, how)]
        level = 200e-9 * 0.135 / 0.05
        constant = [np.interp(math.log(level), np.log(c), grid) for c in curves]
        tangent = []
        for c in curves:
            gm = np.gradient(c, grid)
            k = int(gm.argmax())
            tangent.append(grid[k] - c[k] / gm[k])
        out[name] = {"constant current, mV": 1e3 * (constant[1] - constant[0]), "largest slope, mV": 1e3 * (tangent[1] - tangent[0]),
                     "current lost at 1 V and 50 mV of drain": 1 - curves[1][-1] / curves[0][-1],
                     "at 1 V and 1 V": 1 - current(models, 1.0, 1.0, **how) / current(models, 1.0, 1.0)}
    return out


def fails(models: Path, pull_down_um: float, sigma_mv_um: float, dopants: float, samples: int = 250, kind: str = "VTG") -> Dict[str, Any]:
    """Bits of 18 MiB that lose their value while they are read: fast n, slow p, 85 C, 1.0 V, one word-line pulse of 6 ns. ``kind`` as in ``held``."""
    corner = Corner(1.0, 85, more={"n": "ff", "p": "ss"})
    f = failure(CELL.replace("VTG", kind), lambda m: m["high"] - m["low"], corner, samples=samples, shift=dopants, sigma_mv_um=sigma_mv_um, models=models, pd=pull_down_um)
    return {"pull_down_nm": 1e3 * pull_down_um, "sigma": sigma_mv_um, "dopants": dopants, "sigmas": f.sigmas, "bits": f.expected(BITS), "error": f.error}


def table(models: Path, cells=(0.205, 0.3)) -> List[Dict[str, Any]]:
    rows = []
    for pd in cells:
        for sigma, share in ((3.5, 1.0), (3.5, 0.0), *((a / ROOT2, DOPANTS) for a, _ in PAIRS.values())):
            rows.append(fails(models, pd, sigma, share))
            r = rows[-1]
            print(f"pull-down {r['pull_down_nm']:.0f} nm, {r['sigma']:.2f} mV um a transistor, {r['dopants']:.0%} of the variance from dopants: {r['sigmas']:.2f} sigma, "
                  f"{r['bits']:.2g} bits of 18 MiB (+- {r['error']:.0%})", flush=True)
    return rows


def main(folder: str, what: str = "all") -> None:
    models = Path(folder).resolve()
    for name, seen in extraction(models).items():
        print(f"50 mV {name}: " + "; ".join(f"{k} {v:.1%}" if "at 1 V" in k else f"{k} {v:.1f}" for k, v in seen.items()), flush=True)
    for name, (a, source) in PAIRS.items():
        print(f"{name:20s} pair {a:.2f} mV um, one transistor {a / ROOT2:.2f}   {source}")
    if what in ("all", "leakage"):
        for kind in ("VTG", "VTH", "VTL"):
            print(kind, "; ".join(f"{t} C: {h['leaks_nw']:.4g} nW held, {h['pulls_ua']:.2f} uA read" for t in (25, 50, 85) for h in [held(models, kind, t)]), flush=True)
    if what == "all":
        table(models)
        for sigma, share in ((3.5, 1.0), (PAIRS["SiON, W/L 1/0.037"][0] / ROOT2, DOPANTS)):
            r = fails(models, 0.205, sigma, share, kind="VTH")
            print(f"high threshold, as built, {sigma:.2f} mV um, {share:.0%} dopants: {r['sigmas']:.2f} sigma, {r['bits']:.2g} bits (+- {r['error']:.0%})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])

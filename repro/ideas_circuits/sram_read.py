"""How often does a 6T cell lose its bit while it is read? OpenRAM's 45 nm cell, whole cell in ngspice, thresholds drawn by importance sampling.

    python repro/ideas_circuits/sram_read.py CARDS OUT.json       about a minute. CARDS: FreePDK45 general-purpose cards, {N,P}MOS_VTG_{nom,ss,ff}.inc (repro/circuit_corner/README.md)

Each threshold shift is written in two ways: into the transistor model (delvto), and as volts in front of the gate, which is what sram_assist.py did. The word line is high for 6 ns with both bit lines held at the supply, the worst a slow clock can do, and the cell must
still know its bit. sram_assist.py asked the static question instead, does the butterfly curve have an eye, with margins taken as linear: 4.8 sigma, 190 bits in 18 MiB (docs/results/one_corner.md, section 2).
"""
import json
import sys
from pathlib import Path

from vlsr.ideas.characterize import Corner, failure

CELL = """* 6T cell, read
.include {folder}/NMOS_VTG_{n}.inc
.include {folder}/PMOS_VTG_{p}.inc
.temp {celsius}
Vdd vdd 0 {volts}
Vbl bl 0 {volts}
Vbr br 0 {volts}
Vwl wl 0 pulse(0 {wl} 0.2n 30p 30p 6n 20n)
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
BITS = 18 * 2 ** 20 * 8

if __name__ == "__main__":
    folder, rows = Path(sys.argv[1]).resolve(), []
    corner = Corner(1.0, 85, more={"n": "ff", "p": "ss"})                          # fast n, slow p, hot: the worst for reading
    for name, pd, wl in (("as built", 0.205, 1.0), ("pull-downs 300 nm", 0.3, 1.0)):
        for shift in ("gate", "threshold"):
            # A cell can hold either bit and each has its own weak side: this start finds one of the two, which are mirror images, and the other bit's reads do not add to it.
            f = failure(CELL, lambda m: m["high"] - m["low"], corner, samples=300, shift=shift, folder=folder, pd=pd, wl=wl)
            rows.append({"cell": name, "shift": shift, "sigmas": f.sigmas, "probability": f.probability, "error": f.error, "bits_in_18_MiB": f.probability * BITS, "simulations": f.simulations,
                         "nearest": f.nearest})
            print(f"{name:20s}{shift:10s} nearest failure {f.sigmas:.2f} sigma; {f.probability:.2e} +- {f.error:.0%} a bit; {f.probability * BITS:.2g} bits in 18 MiB; {f.simulations} simulations", flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(rows, indent=1) + "\n")

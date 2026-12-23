"""Hold leakage of the 6T cell, as built and with 300 nm pull-downs, at 1.0 and 1.1 V.   python cell_leakage.py CARD_DIR OUT.json"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
C = Path(sys.argv[1]).resolve(); out = []
for corner, t in (("nom", 25), ("nom", 85), ("ff", 125)):
    for pd in (205, 300):
        for v in (1.0, 1.1):
            deck = f"""* hold, bit lines at the supply
.include {C}/NMOS_VTG_{corner}.inc
.include {C}/PMOS_VTG_{corner}.inc
.temp {t}
Vdd vdd 0 {v}
M0 qb q 0 0 NMOS_VTG W={pd}n L=50n
M4 qb q vdd vdd PMOS_VTG W=90n L=50n
M1 q qb 0 0 NMOS_VTG W={pd}n L=50n
M5 q qb vdd vdd PMOS_VTG W=90n L=50n
M3 vdd 0 q 0 NMOS_VTG W=135n L=50n
M2 vdd 0 qb 0 NMOS_VTG W=135n L=50n
.ic v(q)={v} v(qb)=0
.tran 10p 2n uic
.meas tran i avg i(Vdd) from=1n to=2n
.end
"""
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "c.cir"; p.write_text(deck); r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True).stdout
            w = -float(re.search(r"^i\s*=\s*(\S+)", r, re.M)[1]) * v; out.append([corner, t, pd, v, w]); print(corner, t, pd, v, f"{w * 1e9:.2f} nW a cell, {w * 18 * 2**23:.2f} W for 18 MiB")
Path(sys.argv[2]).write_text(json.dumps(out))

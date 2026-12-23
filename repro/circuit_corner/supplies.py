"""1.0 V SRAM driving 1.1 V logic, and the first droop when arrays start.   python supplies.py CARD_DIR cells.cdl OUT.json

CARD_DIR: FreePDK45 1.4 cards. cells.cdl: NanGate45 netlist from the OpenROAD-flow-scripts image."""
import json, math, re, subprocess, sys, tempfile
from pathlib import Path

CARDS, CDL = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).read_text(); out = {}
INV = re.search(r"^\.SUBCKT INV_X1 .*?^\.ENDS", CDL, re.S | re.M)[0]


def spice(body, corner, temp, names, vt="VTG"):
    deck = f"* x\n.include {CARDS}/NMOS_{vt}_{corner}.inc\n.include {CARDS}/PMOS_{vt}_{corner}.inc\n{INV.replace('_VTL', '_' + vt)}\n.temp {temp}\n{body}\n.end\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.cir"; p.write_text(deck); r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True, timeout=60).stdout
    return [float(m[1]) if (m := re.search(rf"^{n}\s*=\s*(\S+)", r, re.M)) else None for n in names]


print("Inverter at 1.1 V, input high at 1.0 or 1.1 V: static current")
for vt in ("VTL", "VTG"):
    for corner, t in (("nom", 25), ("nom", 85), ("ff", 125)):
        i = [-spice(f"Vdd vdd 0 1.1\nVin a 0 {v}\nX1 a z vdd 0 INV_X1\n.tran 10p 1n\n.meas tran il avg i(Vdd) from=0.5n to=1n", corner, t, ["il"], vt)[0] for v in (1.0, 1.1)]
        out[f"{vt} {corner} {t}"] = i; print(f"  {vt} {corner} {t:3d} C  {i[0] * 1e9:8.1f} nA against {i[1] * 1e9:7.1f}: x{i[0] / i[1]:.1f}")
# a cross-coupled shifter: two 415 nm n devices pull, two 90 nm p devices latch, one inverter out
LS = """Vdd vdd 0 1.1
Vl vl 0 {lo}
Vin a 0 pulse(0 {lo} 0.3n 30p 30p 2.97n 6n)
Xi a ab vl 0 INV_X1
M1 x a 0 0 NMOS_VTG W=415n L=50n
M2 y ab 0 0 NMOS_VTG W=415n L=50n
M3 x y vdd vdd PMOS_VTG W=135n L=50n
M4 y x vdd vdd PMOS_VTG W=135n L=50n
Xo x z vdd 0 INV_X1
Cl z 0 2f
.tran 2p 12.2n
.meas tran d1 trig v(a) val={half} rise=1 targ v(z) val=0.55 rise=1
.meas tran d2 trig v(a) val={half} fall=1 targ v(z) val=0.55 fall=1
.meas tran q1 integ i(Vdd) from=6.2n to=12.2n
.meas tran q2 integ i(Vl) from=6.2n to=12.2n"""
print("Cross-coupled level shifter")
for corner, t, lo in (("nom", 25, 1.0), ("ss", 125, .9)):
    d1, d2, q1, q2 = spice(LS.format(lo=lo, half=lo / 2), corner, t, ["d1", "d2", "q1", "q2"])
    e = -(q1 * 1.1 + q2 * lo) * 1e15 / 2; out[f"shifter {corner}"] = [d1, d2, e]; print(f"  {corner} {t} C from {lo} V: {d1 * 1e12:.0f} / {d2 * 1e12:.0f} ps, {e:.1f} fJ a transition")

print("First droop, lossless L-C, v = dI sqrt(L/C) times |sin(pi f T) / (pi f T)| for a ramp of T")
T = 3.138 * 1.92; CELL = 2e-15                       # F per um2 of powered cells, the value the engine's power gate uses (vlsr/chipspec/data/power_modes.json study)
area = {"int8": 4096 * 78711.3 / 64, "bf16": 2048 * 650820 / 64}; C1 = {k: v * CELL for k, v in area.items()}; C = 8 * sum(C1.values())
amp = lambda pj: pj * 1e-12 / (T * 1e-9) / 1.1
cases = {"wake all 8 arrays, 310 ns ramp": (8 * sum(C1.values()) * 1.1 / 310e-9, 310),
         "ungate the clocks of 8 int8 arrays in one clock": (8 * amp(4096 * .84), 0), "ungate the clocks of 8 bf16 arrays in one clock": (8 * amp(2048 * 3.61), 0),
         "start 8 int8 arrays, the wave fills them in 126 clocks": (8 * amp(4096 * 1.73), 126 * T), "start 8 int8 arrays of dot-product tiles, 16 clocks": (8 * amp(4096 * 2.0), 16 * T),
         "start every int8 multiplier at once": (8 * amp(4096 * 1.73), 0), "start every bf16 multiplier at once": (8 * amp(2048 * 9.9), 0)}
print(f"  capacitance of the powered arrays {C * 1e9:.0f} nF; clock {T:.2f} ns")
for name, (i, ramp) in cases.items():
    row = []
    for l in (1e-12, 3e-12, 10e-12):
        f = 1 / (2 * math.pi * math.sqrt(l * C)); x = math.pi * f * ramp * 1e-9; row.append(1e3 * i * math.sqrt(l / C) * (min(1, 1 / x) if x > 1 else 1))
    out[name] = [i, ramp, row]; print(f"  {name:58s} {i:5.1f} A   " + "  ".join(f"{v:5.1f} mV" for v in row) + "   at 1, 3, 10 pH")
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))

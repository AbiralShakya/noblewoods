"""Flip-flops that share their clock inverters, against NanGate's DFF_X1, in the same transistors and the same bench. ngspice, FreePDK45 low-threshold cards.

    python repro/ideas_circuits/flip_flop.py [OUT.json] [TYPICAL.lib SLOW.lib]       about 15 seconds

DFF_X1 makes both clock phases for itself with two inverters. In a cell of 4 or 8 bits one pair, wider, serves all of them: that is what a multi-bit flip-flop saves inside the cell.
With the two NanGate libraries the script also prints DFF_X1 as the library has it: the yardstick that carries the new cell from the cards into the library.
"""
import json
import re
import sys
from pathlib import Path

from vlsr.ideas.characterize import CARDS, Corner, from_liberty, from_spice

CORNERS = {"typical": Corner(1.1, 25), "slow": Corner(0.95, 125, "ss")}            # the conditions of NanGate's typical and slow libraries
TESTS = """
.include {cards}/NMOS_VTL_{process}.inc
.include {cards}/PMOS_VTL_{process}.inc
.temp {celsius}
Vdd vdd 0 {volts}
Vb b 0 {volts}
Vck c 0 pulse(0 {volts} 1n 20p 20p 0.98n 2n)
"""


def bench(bits, clock_width):
    """Two copies: one with still data, whose supply and clock charge is the idle energy, one whose data toggles every clock."""
    body = re.search(r"\.SUBCKT DFF_X1 .*?\.ENDS", (CARDS / "nangate45_cells.sp").read_text(), re.S)[0].splitlines()[1:-1]
    devices = [l for l in body if l.startswith("M")]
    inverters = [l for l in devices if re.match(r"M_M[NP][12] ", l)]                 # cni = not CK, ci = not cni
    storage = [l for l in devices if l not in inverters]
    ports = " ".join(f"D{k} Q{k}" for k in range(bits))
    cell = [f".subckt FF CK {ports} VDD VSS"]
    for l in inverters:
        cell.append(re.sub(r"W=([\d.]+)U", lambda m: f"W={float(m[1]) * clock_width:.4f}U", l))
    for k in range(bits):
        for l in storage:
            name, d, g, s, b, *rest = l.split()
            local = lambda n: n if n in ("ci", "cni", "VDD", "VSS") else {"D": f"D{k}", "Q": f"Q{k}"}.get(n, f"{n}_{k}")
            cell.append(" ".join([f"{name}_{k}", local(d), local(g), local(s), local(b), *rest]))
    cell.append(".ends")
    still = " ".join("0 " + f"qs{k}" for k in range(bits))
    moving = " ".join(f"d qm{k}" for k in range(bits))
    loads = "\n".join(f"Cs{k} qs{k} 0 4f\nCm{k} qm{k} 0 4f" for k in range(bits))
    return "* flip-flops\n" + TESTS + "\n".join(cell) + f"""
Vs vs 0 {{volts}}
Vm vm 0 {{volts}}
Vcs cs c 0
Vcm cm c 0
Vd d 0 pulse(0 {{volts}} 0.5n 20p 20p 1.98n 4n)
X1 cs {still} vs 0 FF
X2 cm {moving} vm 0 FF
{loads}
.tran 1p 9.2n
.meas tran r trig v(c) val='{{volts}}/2' td=4.9n rise=1 targ v(qm0) val='{{volts}}/2' td=4.9n rise=1
.meas tran f trig v(c) val='{{volts}}/2' td=2.9n rise=1 targ v(qm0) val='{{volts}}/2' td=2.9n fall=1
.meas tran qs integ i(Vs) from=4.8n to=8.8n
.meas tran qm integ i(Vm) from=4.8n to=8.8n
.meas tran pin max v(c) from=0 to=1n
.meas tran qc integ i(Vcs) from=4.8n to=5.5n
.meas tran il avg i(Vs) from=0.6n to=0.9n
.end
"""


def cell(bits, clock_width):
    v = CORNERS["typical"].volts
    idle = lambda m: (-m["qs"] / 2 + abs(m["qc"])) * v * 1e12 / bits                          # two clocks in the window; the clock pin's charge once a clock
    area = 4.522 - (0.0 if bits == 1 else (1 - clock_width / bits) * 4.522 * 4 / 28)          # 4 of 28 transistors shared: an estimate, no layout
    return from_spice(f"{bits}-bit flip-flop, one clock pair x{clock_width:g}" if bits > 1 else "DFF_X1", bench(bits, clock_width), corners=CORNERS, node=45, library="freepdk45_vtl",
                      source="repro/ideas_circuits/flip_flop.py", area_um2=area,
                      reads={"period_ns": lambda m: max(m["r"], m["f"]) * 1e9, "idle_pj": idle, "energy_pj": lambda m: 0.5 * (-(m["qm"] - m["qs"]) / 2 * v * 1e12 / bits),
                             "leakage_w": lambda m: -m["il"] * v / bits})


if __name__ == "__main__":
    out = {}
    for bits, width in ((1, 1), (4, 1), (4, 2), (8, 3)):
        p = cell(bits, width)
        out[p.name] = {k: v for k, v in p.values.items()}
        print(f"{p.name:44s} clock to output {p['period_ns']['typical'] * 1e3:.1f} ps, slow {p['period_ns']['slow'] * 1e3:.1f}; idle {p['idle_pj'] * 1e3:.2f} fJ a clock; data {p['energy_pj'] * 1e3:.2f} fJ at half activity; "
              f"leakage {p['leakage_w'] * 1e9:.0f} nW; {p['area_um2']:.2f} um2")
    if len(sys.argv) > 3:
        y = from_liberty("DFF_X1", {"typical": sys.argv[2], "slow": sys.argv[3]}, load_ff=4, slew_ns=0.02, node=45, library="nangate45")
        out["DFF_X1 in the library"] = dict(y.values)
        print("DFF_X1 in the library", y.values)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")

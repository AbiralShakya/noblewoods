"""vlsr.ideas.links against ngspice with real transistors on the same wire: repeated full swing, neighbours quiet and opposed; half supply; a low-swing pair.

    python repro/ideas_circuits/links_spice.py [OUT.json]      about 30 seconds
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vlsr.ideas.characterize import simulate
from vlsr.ideas.links import Receiver, _segment_delay, devices, inverter, repeated, wire_on_die

HEAD = """* wire
.include {cards}/NMOS_VTL_{process}.inc
.include {cards}/PMOS_VTL_{process}.inc
.include {cards}/nangate45_cells.sp
.temp {celsius}
Vdd vdd 0 {volts}
"""


def ladder(name, a, b, line, n=20, neighbour=None):
    r, c = line.ohm_per_mm * line.mm / n, line.ff_per_mm * line.mm / n
    out = []
    node = lambda w, k: (a if w == name else neighbour[1]) if k == 0 else (b if w == name else neighbour[2]) if k == n else f"{w}{k}"
    for k in range(n):
        out.append(f"R{name}{k} {node(name, k)} {node(name, k + 1)} {r}")
    for k in range(n + 1):
        share = c * (0.5 if k in (0, n) else 1)
        out.append(f"C{name}{k} {node(name, k)} 0 {share * (1 - line.coupling)}f")
    return out


def repeated_deck(line, size, opposed, volts, segments=3):
    """Three repeater stages; the middle one is measured. Both neighbours are full lines with their own repeaters, folded into one of twice the size where they do the same thing."""
    n = 16
    r, c = line.ohm_per_mm * line.mm / n, line.ff_per_mm * line.mm / n
    out = [HEAD, "Vin in0 0 pulse(0 {volts} 0.2n 30p 30p 4n 8n)", "Vinb nb0 0 " + ("pulse({volts} 0 0.2n 30p 30p 4n 8n)" if opposed else "0"), "Vs vs 0 {volts}"]
    for s in range(segments):
        for wire, rail, m, scale in (("in", "vs" if s == 1 else "vdd", size, 1), ("nb", "vdd", 2 * size, 2)):
            out.append(f"X{wire}{s} {wire}{s} {wire}d{s} {rail} 0 INV_X1 m={m}")
            last = f"{wire}{s + 1}"
            nodes = [f"{wire}d{s}"] + [f"{wire}w{s}_{k}" for k in range(1, n)] + [last]
            for k in range(n):
                out.append(f"R{wire}{s}_{k} {nodes[k]} {nodes[k + 1]} {r / scale}")
            for k in range(n + 1):
                share = c * scale * (0.5 if k in (0, n) else 1)
                out.append(f"C{wire}{s}_{k} {nodes[k]} 0 {share * (1 - line.coupling * (1 if wire == 'in' else 0.5))}f")
        for k in range(n + 1):
            i = f"ind{s}" if k == 0 else f"in{s + 1}" if k == n else f"inw{s}_{k}"
            j = f"nbd{s}" if k == 0 else f"nb{s + 1}" if k == n else f"nbw{s}_{k}"
            out.append(f"Cx{s}_{k} {i} {j} {c * (0.5 if k in (0, n) else 1) * line.coupling}f")
    out += [f"Xl in{segments} ne vdd 0 INV_X1 m={size}", f"Xl2 nb{segments} ne2 vdd 0 INV_X1 m={2 * size}", ".tran 1p 8n",
            ".meas tran up trig v(in1) val='{volts}/2' cross=1 targ v(in2) val='{volts}/2' cross=1", ".meas tran dn trig v(in1) val='{volts}/2' cross=2 targ v(in2) val='{volts}/2' cross=2",
            ".meas tran q integ i(Vs) from=0.1n to=7.9n", ".end"]
    return "\n".join(out)


def main():
    rows, jobs = [], []
    for label, volts, celsius, process, slow in (("typical", 1.1, 25, "nom", 1.0), ("half supply", 0.65, 25, "nom", 1.0)):
        d = devices(volts=volts, slow=slow)
        for mm, size in ((1.0, 16), (2.0, 32), (2.0, 64)):
            line = wire_on_die("M8", mm)
            for opposed in (False, True):
                jobs.append((label, volts, celsius, process, d, line, size, opposed))

    def one(job):
        label, volts, celsius, process, d, line, size, opposed = job
        got = simulate(repeated_deck(line, size, opposed, volts), dict(volts=volts, celsius=celsius, process=process))
        ours = _segment_delay(line, inverter(d, size), Receiver(d.in_ff * size), "worst" if opposed else "quiet")
        pj = repeated(line, d, size, line.mm, neighbours="quiet")["toggle_pj"] - 0.5 * size * d.in_ff / 3 * 1e-3 * volts ** 2          # without the taper, which the deck has not
        return {"case": f"{label}, {line.mm:g} mm, x{size}, neighbours {'opposed' if opposed else 'quiet'}", "ps_spice": (got["up"] + got["dn"]) / 2 * 1e12, "ps_ours": ours,
                "pj_spice": None if opposed else -got["q"] * volts * 1e12 / 2, "pj_ours": None if opposed else pj}
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    for r in rows:
        print(f"{r['case']:52s} delay {r['ps_spice']:7.1f} ps, ours {r['ps_ours']:7.1f} ({r['ps_ours'] / r['ps_spice'] - 1:+.1%})" +
              (f"   {r['pj_spice']:.4f} pJ a transition, ours {r['pj_ours']:.4f} ({r['pj_ours'] / r['pj_spice'] - 1:+.1%})" if r["pj_spice"] else ""))
    return rows


if __name__ == "__main__":
    rows = main()
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")

"""An OpenRAM macro read and written at speed in ngspice, any corner.   python sram_corner.py FOLDER_WITH_trimmed.sp CARD_DIR OUT.json CORNER VDD TEMP PERIOD_NS [PD_NM] ...

The macro is OpenRAM 1.2.48's own critical path netlist (trimmed.sp): 512 words of 16 bits, 4 words a row, 128 rows, so the bit lines are those of the 4 KiB, 64-bit
macro VLSR uses; the word line is a quarter as long. Schematic netlist: no wire or junction parasitics, as in the engine's table.
Cycles: write 0 at the far address, write 1 at a near one, read the 0 back. Pass: it is right at the next clock edge. (A first run, typical at 1.5 ns, also read a 1.)
Several runs may be given, each as five or six values separated by commas."""
import json, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NET = Path(sys.argv[1], "trimmed.sp").read_text(); CARDS = Path(sys.argv[2]).resolve()
HEAD = re.search(r"^\.SUBCKT m\s(.*?)(?=^[^+])", NET, re.S | re.M | re.I)[1].replace("+", " ").split()
OPS = [None, ("w", 0, 511), ("w", 1, 3), ("r", 0, 511), None]


def run(a):
    corner, v, temp, T, pd = a[0], float(a[1]), float(a[2]), float(a[3]), float(a[4]) if len(a) > 4 else 205
    net = re.sub(r"W=0?\.?205(\.00)?n", f"W={pd}n", NET) if pd != 205 else NET
    def pwl(bits):
        p = [f"0 {v * bits[0]}"]
        for k in range(1, len(bits)):
            if bits[k] != bits[k - 1]: t = (k - .5) * T; p += [f"{t:.4f}n {v * bits[k - 1]}", f"{t + .02:.4f}n {v * bits[k]}"]
        return "pwl(" + " ".join(p) + ")"
    col = lambda f, idle: [idle if o is None else f(o) for o in OPS]
    src = {"csb0": col(lambda o: 0, 1), "web0": col(lambda o: int(o[0] == "r"), 1), **{f"addr0[{i}]": col(lambda o: o[2] >> i & 1, 0) for i in range(9)}, **{f"din0[{i}]": col(lambda o: o[1], 0) for i in range(16)}}
    node = lambda p: {"vdd": "vdd", "gnd": "0"}.get(p, re.sub(r"\W", "_", p))
    d = [f"* sram", f".include {CARDS}/NMOS_VTG_{corner}.inc", f".include {CARDS}/PMOS_VTG_{corner}.inc", net, f".temp {temp}", f"Vdd vdd 0 {v}",
         f"Vclk clk0 0 pulse(0 {v} {T}n 20p 20p {T / 2 - .02}n {T}n)"] + [f"V{node(k)} {node(k)} 0 {pwl(b)}" for k, b in src.items()]
    d += ["Xm " + " ".join(node(p) for p in HEAD) + " m", "Cq dout0_15_ 0 2f", ".options method=gear reltol=5e-3 abstol=1e-10 vntol=1e-4 chgtol=1e-16", ".save v(dout0_15_) v(clk0) i(Vdd)", f".tran 10p {len(OPS) * T}n 0 40p"]
    for k, o in enumerate(OPS):
        if o and o[0] == "r":
            d += [f".meas tran q{k} find v(dout0_15_) at={(k + 1) * T - .02}n", f".meas tran d{k} trig v(clk0) val={v / 2} fall=1 td={k * T}n targ v(dout0_15_) val={v / 2} {'rise' if o[1] else 'fall'}=1 td={(k + .5) * T}n",
                  f".meas tran e{k} integ i(Vdd) from={k * T}n to={(k + 1) * T}n"]
    t0 = time.time()
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "c.cir"; p.write_text("\n".join(d) + "\n.end\n"); r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True); out = r.stdout
    g = lambda n: float(m[1]) if (m := re.search(rf"^{n}\s*=\s*([-+0-9.e]+)", out, re.M)) else None
    row = {"corner": corner, "vdd": v, "temp_c": temp, "period_ns": T, "pull_down_nm": pd, "read0_v": g("q3"), "read_after_fall_ps": None if g("d3") is None else g("d3") * 1e12,
           "read_pj": None if g("e3") is None else -g("e3") * v * 1e12, "seconds": round(time.time() - t0)}
    row["pass"] = row["read0_v"] is not None and row["read0_v"] < .2 * v
    if row["read0_v"] is None: row["error"] = (out + r.stderr)[-400:]
    print(row, flush=True); return row


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as ex: rows = list(ex.map(lambda s: run(s.split(",")), sys.argv[4:]))
    old = json.loads(Path(sys.argv[3]).read_text()) if Path(sys.argv[3]).exists() else []
    Path(sys.argv[3]).write_text(json.dumps(old + rows, indent=1))

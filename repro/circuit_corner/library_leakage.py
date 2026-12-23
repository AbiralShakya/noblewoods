"""Leakage of NanGate cells: the library's number against FreePDK45's three thresholds, mean over input states.   python library_leakage.py LPE.spi CARD_DIR typ.lib OUT.json"""
import itertools, json, re, subprocess, sys, tempfile
from pathlib import Path
LPE, CARDS, LIB = Path(sys.argv[1]).read_text(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).read_text()
IN = {"INV_X1": ["A"], "NAND2_X1": ["A1", "A2"], "NOR2_X1": ["A1", "A2"], "FA_X1": ["A", "B", "CI"], "MUX2_X1": ["A", "B", "S"], "XOR2_X1": ["A", "B"], "BUF_X2": ["A"]}
out = {}
for cell, pins in IN.items():
    lib = float(re.search(rf"cell \({cell}\).*?cell_leakage_power\s*:\s*([\d.]+)", LIB, re.S)[1]); row = {"library_nw": lib}
    for vt in ("VTL", "VTG", "VTH"):
        sub = re.search(rf"^\.SUBCKT {cell} .*?^\.ENDS", LPE, re.S | re.M)[0].replace("_VTL", "_" + vt); ports = sub.splitlines()[0].split()[2:]; w = []
        for bits in itertools.product((0, 1), repeat=len(pins)):
            n = {"VDD": "vdd", "VSS": "0", **{p: ("hi" if b else "0") for p, b in zip(pins, bits)}}
            deck = f"* l\n.include {CARDS}/NMOS_{vt}_nom.inc\n.include {CARDS}/PMOS_{vt}_nom.inc\n{sub}\n.temp 25\nVdd vdd 0 1.1\nVh hi 0 1.1\nX1 {' '.join(n.get(p, 'n_' + p) for p in ports)} {cell}\n.control\nop\nprint i(Vdd)\nquit\n.endc\n.end\n"
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "c.cir"; p.write_text(deck); r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True).stdout
            w.append(-float(re.search(r"i\(vdd\)\s*=\s*(\S+)", r)[1]) * 1.1e9)
        row[vt] = sum(w) / len(w)
    out[cell] = row; print(f"{cell:9s} library {lib:6.1f} nW  " + "  ".join(f"{k} {row[k]:6.1f} (x{row[k] / lib:.2f})" for k in ("VTL", "VTG", "VTH")), flush=True)
Path(sys.argv[4]).write_text(json.dumps(out, indent=1))

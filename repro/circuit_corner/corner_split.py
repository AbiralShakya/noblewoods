"""How much of a slow corner is process, voltage and temperature. Extracted NanGate cells, FreePDK45 1.4 cards.   python corner_split.py LPE.spi CARD_DIR typ.lib slow.lib fast.lib OUT.json"""
import json, runpy, sys
from pathlib import Path
src = Path(__file__).with_name("library_models.py").read_text().split("\nrows = []")[0]; exec(src)
P = [("typical", "nom", 1.1, 25), ("process", "ss", 1.1, 25), ("supply 0.99 V", "nom", .99, 25), ("supply 0.95 V", "nom", .95, 25), ("85 C", "nom", 1.1, 85), ("125 C", "nom", 1.1, 125),
     ("slow, 0.99 V, 85 C", "ss", .99, 85), ("slow, 0.99 V, 125 C", "ss", .99, 125), ("slow, 0.95 V, 125 C", "ss", .95, 125), ("slow, 0.95 V, 0 C", "ss", .95, 0)]
out = {}
for f in ("VTL", "VTG", "VTH"):
    for name, c, v, t in P:
        out.setdefault(f, {})[name] = sum(sum(spice(cell, f, c, v, t, .02)) / 2 / k for cell, k in (("INV_X1", 1), ("NAND2_X1", 1), ("FA_X1", 3)))
    b = out[f]["typical"]; out[f] = {k: round(x / b, 3) for k, x in out[f].items()}
    print(f, "  ".join(f"{k} x{x:.2f}" for k, x in out[f].items()), flush=True)
Path(sys.argv[6]).write_text(json.dumps(out, indent=1))

"""The circuit-library numbers: every measured option in noblewoods/circuit_library.json with its key figures and
status, as the levers report and circuit options read them. usage: python circuits.py OUT.json"""
import json, sys
from pathlib import Path
import noblewoods
lib = json.loads((Path(noblewoods.__file__).parent / "circuit_library.json").read_text())
rows = []
for o in lib["options"]:
    keep = {k: o.get(k) for k in ("id", "family", "name", "status", "verdict") if k in o}
    for k, v in (o.get("cost") or {}).items():
        if isinstance(v, (int, float)):
            keep[k] = v
        elif isinstance(v, dict):
            keep.update({f"{k}.{kk}": vv for kk, vv in v.items() if isinstance(vv, (int, float))})
    rows.append(keep)
Path(sys.argv[1]).write_text(json.dumps({"die_clock_ps": lib.get("die_clock_ps"), "options": rows}, indent=1))
for r in rows:
    print(" | ".join(f"{k}={v}" for k, v in list(r.items())[:8]))

"""What each chip in the app's table is, in one line, read from its own preset: writes vlsr/presets/chip_facts.json.

    python scripts/chip_facts.py            # writes it
    python scripts/chip_facts.py --check    # fails if a preset has changed since
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "vlsr" / "presets" / "chip_facts.json"
MEMORY = {"hbm": "HBM", "hbm2": "HBM2", "hbm2e": "HBM2E", "hbm3": "HBM3", "hbm3e": "HBM3E", "gddr6": "GDDR6", "sram": "SRAM"}


def number(x, digits=3):
    x = float(f"{x:.{digits}g}")
    return f"{x:,.0f}" if x >= 100 else f"{x:g}"


def process_of(raw):
    """The preset's own ``process`` field, where its maker says it."""
    found = [v for k, v in raw.items() if k == "process"] + [v["process"] for v in raw.values() if isinstance(v, dict) and "process" in v]
    text = next((str(v) for v in found if v), "")
    return re.sub(r"\s+", " ", re.sub(r"(\d)\s*nm", r"\1 nm", re.sub(r"\s*\([^)]*\)|\s*FinFET|\sN7$", "", text))).strip()


def facts(path):
    import yaml
    from vlsr.presets import load_preset
    from vlsr.roofline import _matrix, _unit_peak

    name = path.stem
    raw, hw = yaml.safe_load(path.read_text()), load_preset(name)
    parts = [process_of(raw)]
    # The memory the weights live in: DRAM on the package where there is one, else the SRAM of the whole chip. A server's memory beside it is not the chip's.
    own = [m for m in hw.memory if m.capacity_bytes and str(m.technology) in MEMORY]
    main = max(own, key=lambda m: (m.technology != "sram", m.capacity_bytes))
    copies = max(u.count for u in hw.compute) if getattr(main, "scope", "") == "per_unit" else 1        # a wafer's SRAM is stated for one core
    if main.technology == "sram":           # stated in decimal units, as its makers do
        held = main.capacity_bytes * copies
        size, unit = (held / 1e9, "GB") if held >= 1e9 else (held / 2**20, "MB")
    else:
        size, unit = main.capacity_bytes / 2**20, "GB"
        size = size / 1000 if size % 1000 == 0 else size / 1024
    rate = main.bandwidth_bytes_per_s
    parts.append(f"{number(size)} {unit} of {MEMORY[main.technology]}" + (f", {number(rate / 1e12)} TB/s" if rate and main.technology != "sram" else ""))
    for fmt, rate_unit in (("bf16", "TFLOP/s in BF16"), ("fp16", "TFLOP/s in FP16"), ("int8", "TOP/s in INT8")):
        if peak := sum((_unit_peak(u, fmt) or 0) for u in hw.compute if _matrix(u)):
            parts.append(f"{number(peak / 1e12, 4)} {rate_unit}")
            break
    return " · ".join(p for p in parts if p)


def table():
    from vlsr.presets import HW_DIR
    return {p.stem: facts(p) for p in sorted(HW_DIR.rglob("*.yaml"), key=lambda p: p.stem) if not p.stem.startswith("fabric_")}


if __name__ == "__main__":
    new = json.dumps(table(), indent=1, ensure_ascii=False) + "\n"
    if "--check" in sys.argv:
        raise SystemExit(0 if OUT.read_text() == new else "chip_facts.json is not what the presets say: python scripts/chip_facts.py")
    OUT.write_text(new)
    print(new)

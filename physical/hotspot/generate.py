"""Write (and optionally run) HotSpot inputs for a stack description.

    python physical/hotspot/generate.py STACK.yaml --cooler air_hotspot_ref \
        --power logic=80 --power sram=20 --out /tmp/hs_tile [--run]

Writes one .flp per layer, stack.lcf, stack.config, power.ptrace and
description.json (the resolved stack with every source and assumption) into
--out. With --run it also runs HotSpot there and prints the per-layer summary.
The generator itself lives in noblewoods/backends/hotspot.py so the evaluator
imports the same code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from noblewoods.backends import hotspot as hs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stack", type=Path)
    ap.add_argument("--cooler", required=True, help="name in physical/hotspot/cooling.yaml")
    ap.add_argument("--power", action="append", default=[], metavar="KEY=W", help="power per key (repeat)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    power = {}
    for item in args.power:
        k, v = item.split("=", 1)
        power[k] = float(v)
    st = hs.load_stack(args.stack, hs.with_cooler(args.cooler))
    missing = [k for k in st.power_keys() if k not in power]
    if missing:
        ap.error(f"no --power for {missing} (stack power keys: {st.power_keys()})")
    files = hs.render_inputs(st, power)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text)
    (args.out / "description.json").write_text(json.dumps(
        {"stack": hs.describe_stack(st), "sources": st.sources, "assumptions": st.assumptions,
         "power_w": power}, indent=2, default=str) + "\n")
    print(f"wrote {len(files) + 1} files to {args.out}")
    if args.run:
        res = hs.steady_state(st, power, workdir=args.out)
        for layer in st.layers:
            h = res["hotspot_by_layer"][layer.name]
            print(f"{layer.name:16} max {res['tmax_c_by_layer'][layer.name]:7.2f} C  mean "
                  f"{res['tmean_c_by_layer'][layer.name]:7.2f} C  hottest at ({h['x_mm']:.2f}, {h['y_mm']:.2f}) mm"
                  f"{'  [junction]' if layer.junction else ''}")
        print(f"spreader max {res['tmax_c_spreader']:.2f} C, sink max {res['tmax_c_sink']:.2f} C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

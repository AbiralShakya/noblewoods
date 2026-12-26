"""The "ports" design in RTL: the 64x64 array of repro/architecture_review with two accesses to a column of sums a clock in place of one.

usage: python repro/fixed_area/ports_rtl.py        a minute with the build; needs verilator 5 and g++. Every sum is compared with the exact product."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "repro/architecture_review"), str(ROOT)]
import array_rtl as rtl                                                     # noqa: E402

rtl.SHAPES["64x64, 2 accesses"] = (64, 64, 8, 2, 8)


def main():
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(rtl.build, rtl.SHAPES))
        rows = list(pool.map(lambda j: rtl.run(*j), [(s, o, f) for s in rtl.SHAPES for o in rtl.OPS for f in ("together", "none")]))
    clean = all(x["wrong"] == 0 and x["checked"] == x["expected"] and not x["bus_clash"] and not x["port_clash"] for x in rows)
    print(f"{sum(x['checked'] for x in rows):,} sums checked, {sum(x['wrong'] for x in rows)} wrong; clashes at a port: {sum(x['port_clash'] for x in rows)}; clean: {clean}")
    table = {}
    for s in rtl.SHAPES:
        for f in ("together", "none"):
            of = {x["op"]: x["clocks"] for x in rows if x["shape"] == s and x["refresh"] == f}
            table[f"{s}|{f}"] = {"dense": of["L0.in_proj_qkv"], "experts": sum(v for k, v in of.items() if "experts" in k)}
            print(f"{s:20} refresh {f:9} dense {table[f'{s}|{f}']['dense']:7,}  experts {table[f'{s}|{f}']['experts']:7,}")
    (Path(__file__).parent / "ports_rtl.json").write_text(json.dumps({"clean": clean, "clocks": table, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()

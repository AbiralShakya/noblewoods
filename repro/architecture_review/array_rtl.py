"""One expert layer and one dense product through the array in RTL, beside the engine's times.

usage: python repro/architecture_review/array_rtl.py        about 2 minutes the first time (builds), then 20 seconds; needs verilator 5 and g++

Every sum is compared with the exact product. The chip is nw45_vlsr_realistic with 64x64 or 128x64 arrays, 16 users."""
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from points import HERE, REAL, load

CLOCK_S = 3.13800e-9 * 1.92                              # array clock at the slow corner
BUS = 1.127e12                                           # bytes/s, the realistic chip's controller bus
CACHE = Path(os.environ.get("VLSR_RTL_BUILD", Path(tempfile.gettempdir()) / "vlsr_array_rtl"))
# rows, columns, rows loaded a clock, sum accesses a column a clock, arrays on the chip
SHAPES = {"64x64": (64, 64, 8, 1, 8), "128x64": (128, 64, 16, 2, 4)}
REFRESH = {"none": 0, "together": 1, "apart": 2}
# operation: tokens a tile, K, output blocks on one of eight arrays (four arrays hold twice as many)
OPS = {"L0.experts.gate_up": (2, 2048, 52), "L0.experts.gate_up.rest": (1, 2048, 152), "L0.experts.down": (2, 512, 104),
       "L0.experts.down.rest": (1, 512, 304), "L0.in_proj_qkv": (16, 2048, 16)}


def build(shape, ring=64):
    r, c, lr, ports, _ = SHAPES[shape]
    out = CACHE / f"{shape}_{ring}"
    source = max((HERE / "rtl" / f).stat().st_mtime for f in ("array_top.sv", "harness.cpp"))
    if not (out / "sim").exists() or (out / "sim").stat().st_mtime < source:
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["sh", str(HERE / "rtl/build.sh"), *map(str, (r, c, lr, ports, ring, 1024)), str(out)], check=True)
    return out / "sim"


def run(shape, op, refresh="together", ring=64, broken=False):
    r, c, lr, ports, arrays = SHAPES[shape]
    m, k, blocks = OPS[op]
    blocks = blocks * 8 // arrays
    spacing = max(m * (2 // ports), r // lr)
    interleave = 2 if broken else max(-(-(r + 2) // spacing), 16)      # blocks that take turns: enough that a sum is written before it is read back
    out = subprocess.run([str(CACHE / f"{shape}_{ring}" / "sim"), *map(str, (m, k, blocks, 1, spacing, 2 // ports, interleave, BUS * CLOCK_S / arrays, 17, REFRESH[refresh], ports, 1, *(["drop"] if broken else [])))],
                         check=True, capture_output=True, text=True).stdout
    return {"shape": shape, "op": op, "refresh": refresh, "ring": ring, "ring_bytes": ring * lr * c, **json.loads(out)}


def main():
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda a: build(*a), [(s, ring) for s in SHAPES for ring in (64, 128)]))
        jobs = [(s, o, f, 64) for s in SHAPES for o in OPS for f in REFRESH] + [(s, o, "together", 128) for s in SHAPES for o in OPS]
        rows = list(pool.map(lambda a: run(*a), jobs))
        broken = run("64x64", "L0.experts.gate_up", broken=True)
    assert all(x["wrong"] == 0 and x["checked"] == x["expected"] and not x["bus_clash"] and not x["port_clash"] for x in rows)
    assert broken["wrong"] == broken["checked"], "the check must fail when a sum is read back before it is written"
    print(f"{sum(x['checked'] for x in rows):,} sums checked, 0 wrong; with the read-back distance removed on purpose all {broken['checked']:,} are wrong")
    clocks = {(x["shape"], x["op"], x["refresh"], x["ring"]): x["clocks"] for x in rows}
    engine = {}
    for s, name in (("64x64", REAL), ("128x64", REAL + "+128")):
        ops = {o["name"]: o for o in load(f"{name}:qwen4:16")["ops"]}
        engine.update({(s, o): ops[o]["time_s"] / CLOCK_S for o in OPS})
    print(f"\n{'clocks':28s}{'engine':>9}{'RTL':>9}{'error':>8}{'no refresh':>12}{'apart':>9}{'2x buffer':>11}")
    out = {"rows": rows, "engine_clocks": {f"{a}|{b}": v for (a, b), v in engine.items()}}
    for s in SHAPES:
        for o in (*OPS, "experts"):
            names = [n for n in OPS if "experts" in n] if o == "experts" else [o]
            e, *t = (sum(engine[s, n] for n in names), *(sum(clocks[s, n, f, ring] for n in names) for f, ring in (("together", 64), ("none", 64), ("apart", 64), ("together", 128))))
            print(f"{s + ' ' + o.replace('L0.', ''):28s}{e:9,.0f}{t[0]:9,}{e / t[0] - 1:+8.1%}{e / t[1] - 1:+12.1%}{e / t[2] - 1:+9.1%}{e / t[3] - 1:+11.1%}")
            out[f"{s} {o}"] = {"engine": e, "rtl": t[0], "no_refresh": t[1], "apart": t[2], "double_buffer": t[3]}
    print("\n128x64 over 64x64")
    for o in ("experts", "L0.in_proj_qkv"):
        a, b = out[f"64x64 {o}"], out[f"128x64 {o}"]
        print(f"  {o:16s} engine {a['engine'] / b['engine']:.2f} times faster, RTL {a['rtl'] / b['rtl']:.2f}")
    # What the difference does to a step: every product on the arrays slowed by the ratio measured for its kind.
    for s, name in (("64x64", REAL), ("128x64", REAL + "+128")):
        d = load(f"{name}:qwen4:16")
        more = 0.0
        for o in d["ops"]:
            if o.get("bound_by", "").startswith(("compute:mxu", "memory:local")) and o["kind"] == "matmul":
                kind = "experts" if ".experts." in o["name"] else "L0.in_proj_qkv"
                more += o["time_s"] * (out[f"{s} {kind}"]["rtl"] / out[f"{s} {kind}"]["engine"] - 1)
        out[f"{s} tokens_per_s"] = [d["tokens_per_s"], 16 / (d["step_time_s"] + more)]
        print(f"  {s} whole step, 16 users: {d['tokens_per_s']:.1f} tok/s, {16 / (d['step_time_s'] + more):.1f} with the RTL's extra clocks on the products it stands for")
    (HERE / "array_rtl.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

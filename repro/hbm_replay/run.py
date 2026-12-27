"""Replays the weights of one dense product and of one layer's experts through Ramulator, with the tiles waiting for them (docs/results/hbm_replay.md).

usage: sh physical/ramulator/install.sh                         once; two minutes. Needs cmake, g++ and Python's headers
       python repro/hbm_replay/run.py inputs                    reads the tiles, bytes, clock and bus off the engine -> inputs.json (half a minute)
       python repro/hbm_replay/run.py                           all runs -> results.json, then the tables (about ten minutes on 4 cores)
       python repro/hbm_replay/run.py table                     the tables from results.json
       python repro/hbm_replay/run.py stream base experts 100   the first 100 stripes of 256 bytes with their place in HBM, as CSV

Simulation. replay.cpp says what a run is."""
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
KIB, STRIPE, CHANNELS, TICK_NS = 1024, 256, 64, 0.25
TRANSIT_NS = 60.0            # assumption: controller and wires, both ways, beside Ramulator's own latency. The engine charges 88 to 100 ns for a first byte in all
BUFFERS = (64, 128, 256, 384, 512, 640, 768, 1024, 1536, 2048)
DENSE, EXPERTS = "L0.in_proj_qkv", ("gate_up", "gate_up.rest", "down", "down.rest")


def designs():
    import study
    return {"base": study.design(), "D": study.design(load=16, ports=512, shared=2, vector=20)}


def inputs():
    import yaml
    from vlsr import array_corrections, compare, roofline
    from vlsr.ideas.circuits import _without_ranges
    out, inner = {}, roofline._evaluate_one
    for name, spec in designs().items():
        seen = []

        def watch(*a, **k):
            seen.append(inner(*a, **k))
            return seen[-1]
        with tempfile.TemporaryDirectory() as tmp, _without_ranges():
            path = Path(tmp) / "chip.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            roofline._evaluate_one = watch
            try:
                found = compare.price((str(ROOT / "data/models/qwen4_35b_a3b/config.json"), str(path), "decode", 16, 4096))
            finally:
                roofline._evaluate_one = inner
        report = seen[-1][1]["report"]
        ops = {o["name"]: o for o in report["ops"]}
        text = json.dumps(seen[-1][1]["hardware"], default=str)
        clock = float(text.split('"compute.mxu.freq_ghz": ')[1].split('"value": ')[1].split("}")[0])
        bus = "link:logic_controller_to_bank"
        row = {"clock_ghz": clock, "load": spec["compute"]["arrays"]["weight_load"]["rows_per_cycle"], "step_s": found["step_s"], "ops": {}}
        for o in [DENSE] + [f"L0.experts.{e}" for e in EXPERTS]:
            q = ops[o]
            row["ops"][o] = {"time_s": q["time_s"], "terms_s": q["terms_s"], "hbm_read_bytes": q["bytes_by_link"]["hbm_attachment"]["read_bytes"], "macs": q["flops"] / 2, "note": q["notes"][0]}
        rest = row["ops"]["L0.experts.gate_up.rest"]
        row["bus_bytes_per_clock"] = rest["hbm_read_bytes"] / rest["terms_s"][bus] / (clock * 1e9)
        row["experts_s_all_layers"] = sum(o["time_s"] for n, o in ops.items() if ".experts." in n and "act" not in n)
        row["refresh_s_all_layers"] = sum(o["terms_s"].get("hbm_refresh", 0) for n, o in ops.items() if ".experts." in n and "act" not in n)
        row["products_s_all"] = sum(o["time_s"] for o in ops.values() if o["mapper"] and o["bytes_by_link"].get("hbm_attachment", {}).get("read_bytes", 0) > 1e6 and ".experts." not in o["name"] and o["name"].split(".")[-1] != "attention")
        out[name] = row
    out["stream_buffer"] = array_corrections.stream_buffer(2)
    (HERE / "inputs.json").write_text(json.dumps(out, indent=1) + "\n")


def device(tools):
    """Ramulator's configuration of one channel: the device and controller of vlsr/backends/ramulator_data/hbm4.json, stack-ID gap 3, 128 reads queued."""
    code = """
import json, sys, os
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.environ["RAMULATOR_PYTHON"])
import ramulator as r, hbm4_sweep as h
d = h.device("ramulator", 3)
c = r.controller.HBM34(dram=d, scheduler=r.scheduler.FRFCFSRowHit(), refresh_manager=r.refresh_manager.AllBank(), row_policy=r.row_policy.Open(),
                       addr_mapper=r.addr_mapper.PassThroughAddrMapper(), read_buffer_size=128, write_buffer_size=128)
m = r.memory_system.GenericDRAM(clock_ratio=1, controllers=[c], channel_mapper=r.channel_mapper.PassThroughChannelMapper())
print(json.dumps({"frontend": r.frontend.External(clock_ratio=1).to_config(), "memory_system": m.to_config()}))
print(json.dumps(d.resolve()[1]), file=sys.stderr)
"""
    done = subprocess.run([tools[0], "-c", code, str(ROOT / "physical/ramulator")], capture_output=True, text=True, check=True, env={**os.environ, "RAMULATOR_PYTHON": str(tools[1])})
    return done.stdout.strip().replace("\n", " "), json.loads(done.stderr.strip().splitlines()[-1])


def build(home):
    out = Path(os.environ.get("HBM_REPLAY_BUILD") or Path.home() / ".cache/vlsr/hbm_replay") / "replay"
    if not out.exists() or out.stat().st_mtime < (HERE / "replay.cpp").stat().st_mtime:
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["g++", "-O3", "-std=c++20", f"-I{home}/src", f"-I{home}/ext/fmt/include", f"-I{home}/ext/yaml-cpp/include", str(HERE / "replay.cpp"), "-o", str(out), f"-L{home}", "-lramulator",
                        f"-Wl,-rpath,{home}"], check=True)
    return str(out)


def case(chip, product, buffer_kib, *, bus=True, phases=1, skew=1, hashed=1, experts=8, transit_ns=TRANSIT_NS, channels=CHANNELS, data=None):
    """One line for replay.cpp."""
    d = (data or json.loads((HERE / "inputs.json").read_text()))[chip]
    groups = 64 // d["load"]
    tile = (32 if chip == "base" else 16) if product == "dense" else groups
    rate = d["bus_bytes_per_clock"] if bus else 0
    name = f"{chip}|{product}|{buffer_kib}|{'bus' if bus else 'loader'}|{'together' if phases == 1 else 'apart'}|{'spread' if skew else 'in_step'}|{'xor' if hashed else 'page'}|{experts if product == 'experts' else 'half'}{'' if transit_ns == TRANSIT_NS else f',wires {transit_ns:g} ns'}".replace(' ', '_')
    head = [name, channels, 1 / d["clock_ghz"] / TICK_NS, round(transit_ns / TICK_NS), buffer_kib * KIB, rate, 8, 64 * d["load"], groups, tile]
    if product == "dense":
        tail = [2048, 0, 0, phases, hashed, "dense", 0]                # half of 4,096 tiles: 2,048 inputs in 32 folds, 8,192 outputs in 128 blocks
    else:
        picks = random.Random(16).sample(range(256), experts)         # 102 different experts for 16 users: the engine's own count. Which ones is not in the engine
        tail = [768, 16, 66, phases, hashed, "experts", skew, experts, *(e * 3 * KIB * KIB // STRIPE for e in picks)]      # an expert is one 3 MiB record: 512 tiles, then 256
    return " ".join(map(str, head + tail))


def run(lines):
    from vlsr import hbm4_live
    tools = hbm4_live.installed()
    assert tools, hbm4_live.INSTALL
    config, clocks = device(tools)
    program = build(tools[1].parent)

    def one(line):
        done = subprocess.run([program], input=f"{config}\n{line}\n", capture_output=True, text=True, check=True)
        print(done.stdout.strip(), file=sys.stderr, flush=True)
        return json.loads(done.stdout)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(one, lines)), clocks


def grid():
    out = []
    for chip, sizes in (("base", (128, 256, 384, 512, 768)), ("D", (256, 384, 512, 640, 768, 1024, 2048))):
        out += [case(chip, "experts", b) for b in sizes]                                                             # skewed starts, hashed banks: the good case
        out += [case(chip, "experts", b, hashed=0) for b in sizes if b != 384]                                       # the engine's own map
        out += [case(chip, "experts", b, hashed=0, skew=0) for b in (256, 512, 1024)]                                # and all arrays in step
        out += [case(chip, "experts", b, phases=CHANNELS) for b in (256, 512, 1024)]                                 # each channel refreshes at its own time
        out += [case(chip, "dense", b) for b in (64, 128, 256)]
    return out + [case("D", "experts", b, bus=False) for b in (256, 512, 768, 1024, 1536)]


def layer():
    return [case(chip, "experts", b, experts=102) for chip, b in (("base", 256), ("D", 256), ("base", 512), ("D", 1024))]


def ideal(chip, product, bus):
    """Clocks a round of eight tiles takes when every weight is there: the tile's own clocks, the bus, or the wait for a sum to come back (66 clocks for 16 blocks)."""
    d = json.loads((HERE / "inputs.json").read_text())[chip]
    if product == "dense":
        return 32 if chip == "base" else 16
    return max(64 / d["load"], 66 / 16, 8 * 4096 / d["bus_bytes_per_clock"] if bus else 0)


def table():
    given, runs = json.loads((HERE / "inputs.json").read_text()), {}
    for r in json.loads((HERE / "results.json").read_text())["runs"]:
        chip, product, kib, bus, refresh, starts, banks, size = r["name"].split("|")
        least = r["rounds"] * ideal(chip, product, False)
        if bus == "bus":                                              # the last round of 102 experts has two arrays idle, so the bus is counted by bytes
            least = max(least, r["bytes"] / given[chip]["bus_bytes_per_clock"])
        runs[chip, product, bus, refresh, starts, banks, size, int(kib)] = r["clocks"] / least - 1
    sizes = sorted({k[-1] for k in runs})
    print("| Extra clocks, % | " + " | ".join(f"{s} KiB" for s in sizes) + " |\n|---|" + "---:|" * len(sizes))
    for row in dict.fromkeys(k[:-1] for k in runs):
        print(f"| {', '.join(row)} | " + " | ".join(f"{100 * runs[(*row, s)]:.1f}" if (*row, s) in runs else "" for s in sizes) + " |")
    print("\n| Tokens/s, 16 users | experts, ms a step | step, ms | tokens/s |\n|---|---:|---:|---:|")
    for chip in ("base", "D"):
        d = given[chip]
        full = d["experts_s_all_layers"] - d["refresh_s_all_layers"]
        print(f"| {chip}, engine | {1e3 * d['experts_s_all_layers']:.2f} | {1e3 * d['step_s']:.2f} | {16 / d['step_s']:.1f} |")
        for row in dict.fromkeys(k for k in runs if k[0] == chip and k[1] == "experts" and k[2] == "bus"):
            t = full * (1 + runs[row])
            step = d["step_s"] - d["experts_s_all_layers"] + t
            print(f"| {', '.join(map(str, row))} KiB | {1e3 * t:.2f} | {1e3 * step:.2f} | {16 / step:.1f} |")


def stream(chip, product, count, skew=1, hashed=1):
    """The first ``count`` stripes in the order the tiles use them, as replay.cpp makes them: (clock due, array, tile, group, byte address, channel, pseudochannel, stack ID, bank group, bank, row, column)."""
    line = case(chip, product, 256, skew=skew, hashed=hashed).split()
    arrays, size, groups, clocks, tiles = int(line[6]), int(line[7]), int(line[8]), int(line[9]), int(line[10])
    bases = [int(x) for x in line[18:]] if product == "experts" else None
    out = []
    for chunk in range(count):
        for a in range(arrays):
            round_, g = divmod(chunk, groups)
            if bases is None:
                tile, first = round_ * arrays + a, (chunk * arrays + a) * size
            else:
                tile = (round_ + a * skew) % tiles
                first = bases[round_ // tiles * arrays + a] * STRIPE + (tile * groups + g) * size
            for at in range(first, first + size, STRIPE):
                stripe = at // STRIPE
                page, column = divmod(stripe // (2 * CHANNELS) * 8, 32)
                rest = page // 2
                bank, row = rest // 3 % 8, rest // 24
                out.append((chunk * clocks // groups, a, tile, g, at, stripe % (2 * CHANNELS) // 2, stripe % 2, rest % 3, page % 2, bank ^ row % 8 if hashed else bank, row, column))
                if len(out) == count:
                    return out


def wires():
    return [case(chip, "experts", b, transit_ns=t) for t in (0, 120) for chip, b in (("base", 256), ("base", 512), ("D", 256), ("D", 640))]


if __name__ == "__main__":
    if sys.argv[1:2] == ["inputs"]:
        inputs()
    elif sys.argv[1:2] == ["table"]:
        table()
    elif sys.argv[1:2] == ["stream"]:
        print("clock,array,tile,group,address,channel,pseudochannel,stack_id,bank_group,bank,row,column")
        for r in stream(sys.argv[2], sys.argv[3], int(sys.argv[4])):
            print(*r, sep=",")
    elif sys.argv[1:2] in (["grid"], ["layer"], ["wires"], []):
        held = HERE / "results.json"
        for lines in (grid, layer, wires) if len(sys.argv) == 1 else (globals()[sys.argv[1]],):
            rows, clocks = run(lines())
            old = json.loads(held.read_text())["runs"] if held.exists() else []
            new = {r["name"] for r in rows}
            held.write_text(json.dumps({"label": "simulation: Ramulator 2.1 HBM4, tiles that wait", "device_clocks": clocks, "runs": [r for r in old if r["name"] not in new] + rows}, indent=1) + "\n")
        table()

"""The best split's experts behind a wider bus, replayed through Ramulator with a finite buffer (docs/results/the_chip.md). Uses repro/hbm_replay unchanged.

    sh physical/ramulator/install.sh                       once
    python repro/the_chip/bus_replay.py run [CORES]        -> bus_replay.json, about five minutes on 4 cores
    python repro/the_chip/bus_replay.py                    the table

Simulation. "Times" is the bus over today's 5,431 bytes a clock that carry weights. Extra clocks are counted over the clocks with every weight there."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELD, REPLAY = HERE / "bus_replay.json", HERE.parent / "hbm_replay"
TIMES = (1.0, 1.25, 1.5)


def replay():
    spec = importlib.util.spec_from_file_location("hbm_replay_run", REPLAY / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases():
    """(times, KiB, hashed banks, channels refresh apart)"""
    out = [(t, b, h, False) for t, sizes in ((1.25, (640, 768, 1024)), (1.5, (256, 640, 768, 1024, 1280))) for b in sizes for h in (1, 0)]
    return out + [(1.0, 640, 1, True), (1.0, 768, 1, True), (1.0, 768, 0, True), (1.5, 1024, 1, True), (1.5, 1024, 0, True), (1.5, 1280, 0, True)]


def ideal(times, given):
    return max(64 / given["load"], 66 / 16, 8 * 4096 / (given["bus_bytes_per_clock"] * times))


def run(cores):
    r = replay()
    given = json.loads((REPLAY / "inputs.json").read_text())
    r.os.cpu_count = lambda: cores
    lines = []
    for t, kib, hashed, apart in cases():
        data = copy.deepcopy(given)
        data["D"]["bus_bytes_per_clock"] *= t
        line = r.case("D", "experts", kib, hashed=hashed, phases=r.CHANNELS if apart else 1, data=data).split()
        lines.append(" ".join([f"{t}|{kib}|{hashed}|{'apart' if apart else 'together'}", *line[1:]]))
    rows, _ = r.run(lines)
    out = []
    for row in rows:
        t, kib, hashed, refresh = row["name"].split("|")
        out.append({"times": float(t), "buffer_kib": int(kib), "banks": "xor" if hashed == "1" else "page", "refresh": refresh, "clocks": row["clocks"], "rounds": row["rounds"],
                    "clocks_a_tile": row["clocks"] / row["rounds"], "extra": row["clocks"] / row["rounds"] / ideal(float(t), given["D"]) - 1})
    HELD.write_text(json.dumps({"label": "simulation: Ramulator 2.1 HBM4, tiles that wait", "runs": out}, indent=1) + "\n")


def table():
    rows = json.loads(HELD.read_text())["runs"]
    sizes = sorted({r["buffer_kib"] for r in rows})
    lines = ["| Bus, times today's | Banks | Refresh | " + " | ".join(f"{s:,} KiB" for s in sizes) + " |", "|---|---|---|" + "---:|" * len(sizes)]
    for key in dict.fromkeys((r["times"], r["banks"], r["refresh"]) for r in rows):
        found = {r["buffer_kib"]: r for r in rows if (r["times"], r["banks"], r["refresh"]) == key}
        lines.append("| " + " | ".join(map(str, key)) + " | " + " | ".join(f"{100 * found[s]['extra']:.1f}" if s in found else "" for s in sizes) + " |")
    return lines


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    print("\n".join(table()))

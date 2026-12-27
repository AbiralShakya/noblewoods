"""The tables of docs/results/the_chip.md, from points.json, requests.json, bus_replay.json and layout_energy.json. ``python repro/the_chip/complete_chip.py`` prints them, ``--write`` here puts them in the page."""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bus_replay  # noqa: E402
import complete_chip as c  # noqa: E402
import layout_energy  # noqa: E402

TABLES = Path(__file__).resolve().parent / "tables.json"            # what the page prints, for docs/number_sources.json
PAGE = c.ROOT / "docs/results/the_chip.md"
WORK = {("decode", 1): "1 user", ("decode", 16): "16 users", ("decode", 64): "64 users", ("prefill", 1): "prompt"}


def speed(p):
    return p["tokens"] / p["step_s"]


def both(cell, one):
    """A figure with AccelForge / with the analytic mapper."""
    return " / ".join(one(cell, m) for m in c.MAPPERS)


def point(d, n, cell, m):
    r = d["points"].get(c.name_of(n, cell, m))
    return None if r is None or "refused" in r else r


def ratio(d, pair, what, digits=2):
    def one(cell, m):
        found = d["pairs"].get(f"{pair}|" + "|".join(map(str, (*cell, m))))
        return f"{found[what][0]:.{digits}f}{c.mark(found[what])}" if found else "-"
    return one


def main_table(d):
    lines = ["| AccelForge / analytic mapper | A, tokens/s | D, tokens/s | D over A | Energy a token, busy | the same, same traffic |", "|---|---:|---:|---:|---:|---:|"]
    for cell in c.CELLS:
        def rate(n):
            return lambda cell, m: f"{speed(r):,.1f}" if (r := point(d, n, cell, m)) else "-"
        lines.append(f"| {c.SHORT[cell[0]]}, {WORK[cell[1:]]} | {both(cell, rate('A'))} | {both(cell, rate('D'))} | **{both(cell, ratio(d, 'D over A', 'speed'))}** | "
                     f"{both(cell, ratio(d, 'D over A', 'energy'))} | {both(cell, ratio(d, 'D over A', 'energy_same_traffic'))} |")
    return lines


def verdict_table(d):
    lines = ["| Of 100 assumed scenarios, how many keep the order | B / A | x1.04 a side | x1.10 | x1.22 |", "|---|---:|---:|---:|---:|"]
    for pair, cells in (("D over A", [x for x in c.CELLS if x[0] == c.QWEN4] + [(c.QWEN3, "decode", 16), (c.MUSE, "decode", 16)]), ("D + bus over D", [x for x in c.CELLS if x[0] == c.QWEN4 and x[1] == "decode"])):
        for what, word in (("speed", "tokens/s"), ("energy_same_traffic", "joules, same traffic")):
            for cell in cells:
                r, s = d["pairs"][f"{pair}|" + "|".join(map(str, (*cell, "accelforge")))][what]
                lines.append(f"| {pair}: {word}, {c.SHORT[cell[0]]}, {WORK[cell[1:]]} | {r:.3f} | " + ("no verdict: the same number | | |" if s[0] is None else " | ".join(str(math.floor(100 * x + 1e-9)) for x in s) + " |"))
    return lines


def bus_table(d):
    lines = ["| D with the bus at 1.5 times, AccelForge / analytic | tokens/s | over D | over A | Energy a token over D, busy | the same, same traffic |", "|---|---:|---:|---:|---:|---:|"]
    for cell in c.CELLS:
        rate = both(cell, lambda cell, m: f"{speed(r):,.1f}" if (r := point(d, "D + bus", cell, m)) else "-")
        lines.append(f"| {c.SHORT[cell[0]]}, {WORK[cell[1:]]} | {rate} | **{both(cell, ratio(d, 'D + bus over D', 'speed'))}** | {both(cell, ratio(d, 'D + bus over A', 'speed'))} | "
                     f"{both(cell, ratio(d, 'D + bus over D', 'energy'))} | {both(cell, ratio(d, 'D + bus over D', 'energy_same_traffic'))} |")
    return lines


def sweep_table(d):
    heads = [f"{c.SHORT[m]}, {WORK[p, b]}" for m, p, b in c.SWEEP_CELLS]
    lines = ["| Lanes | Bytes a clock for weights | Times today's | Silicon, mm2 | Share of M8 and M10 at the die's side | " + " | ".join(heads) + " | Step bound by the bus, hybrid, 16 users |", "|---:|---:|---:|---:|---:|" + "---:|" * (len(heads) + 1)]
    now = d["areas"]["D"]["bus"]["lanes"]
    for n in c.SWEEP:
        b = d["areas"][n]["bus"]
        lines.append(f"| {b['lanes']:,} | {0.8 * b['raw_bytes_per_clock']:,.0f} | {b['lanes'] / now:.2f} | {b['silicon_mm2']:.2f} | {50 * b['lanes'] / now:.0f}% | "
                     + " | ".join(both(cell, lambda cell, m: f"{speed(r):.1f}" if (r := point(d, n, cell, m)) else "-") for cell in c.SWEEP_CELLS)
                     + f" | {both((c.QWEN4, 'decode', 16), lambda cell, m: f'{100 * r['bus_bound_s'] / r['step_s']:.0f}%' if (r := point(d, n, cell, m)) else '-')} |")
    return lines


def request_table(d):
    small = json.loads(c.REQUESTS.read_text())
    lines = ["| tokens/s, AccelForge / analytic | D, 32 bytes a request | D, 256 | with 1.5 times the bus, 32 | the same, 256 | the bus's gain, 32 | **what is left, 256** |", "|---|---:|---:|---:|---:|---:|---:|"]
    for cell in c.REQUEST_CELLS:
        cells = [both(cell, lambda cell, m: f"{speed(point(s, n, cell, m)):,.1f}") for n in ("D", "D + bus") for s in (d, small)]
        gains = [both(cell, ratio(s, "D + bus over D", "speed")) for s in (d, small)]
        lines.append(f"| {c.SHORT[cell[0]]}, {WORK[cell[1:]]} | " + " | ".join(cells) + f" | {gains[0]} | **{gains[1]}** |")
    return lines


def area_table(d):
    lines = ["| mm2, analytical estimate | Arrays, loader, skew, buffer | of which buffer | Lanes | Local SRAM | Shared SRAM | HBM controllers and bus | Used of 840 |", "|---|" + "---:|" * 7]
    for n in ("A", "D, the file as it is", "D, 640 KiB", "D", "D + bus", "D + bus, 1 MiB shared"):
        a = d["areas"][n]
        lines.append(f"| {n}, {a['buffer_kib']:,} KiB | {a['mxu']:.0f} | {18.825 * a['buffer_kib'] / 256:.0f} | {a['vpu']:.0f} | {a['local']:.0f} | {a['sram']:.0f} | {a['controller']:.0f} | {a['used']:.0f} |")
    return lines


def buffer_table(d):
    """Extra clocks of D's experts: what the engine's formula charges and what the replay found."""
    from vlsr.hbm_accuracy import refresh_wait_s
    given = json.loads((bus_replay.REPLAY / "inputs.json").read_text())
    r = bus_replay.replay()
    runs = {}
    for x in json.loads((bus_replay.REPLAY / "results.json").read_text())["runs"]:
        runs[x["name"]] = x["clocks"] / x["rounds"]
    lines = ["| Extra clocks of the experts, % | 256 KiB | 512 | 640 | 768 |", "|---|---:|---:|---:|---:|"]
    for chip in ("base", "D"):
        rate = 8 * 4096 / r.ideal(chip, "experts", True) * given[chip]["clock_ghz"] * 1e9
        gap = {"tRFC_ns": 490.0, "tREFI_ns": 3900.0, "refill_ns": 130.0}
        label = "A" if chip == "base" else "D"
        lines.append(f"| {label}, engine | " + " | ".join(f"{100 * refresh_wait_s({**gap, 'buffer_bytes': k * 1024}, rate, 1.0, 0.5):.1f}" for k in (256, 512, 640, 768)) + " |")
        for bank, word in (("xor", "hashed banks"), ("page", "the engine's map")):
            cells = [f"{100 * (runs[key] / r.ideal(chip, 'experts', True) - 1):.1f}" if (key := f"{chip}|experts|{k}|bus|together|spread|{bank}|8") in runs else "" for k in (256, 512, 640, 768)]
            lines.append(f"| {label}, replay, {word} | " + " | ".join(cells) + " |")
    return lines


def replay_extra(times, kib, banks, refresh):
    return next(x["extra"] for x in json.loads(bus_replay.HELD.read_text())["runs"] if (x["times"], x["buffer_kib"], x["banks"], x["refresh"]) == (times, kib, banks, refresh))


# Extra clocks of the experts in the replay, by case. A at 512 KiB and D at 768 with refresh together: docs/results/hbm_replay.md. The rest: bus_replay.json.
def cases():
    return {"engine": (0, 0, 0), "refresh together, hashed banks": (.004, .005, replay_extra(1.5, 1024, "xor", "together")), "refresh together, the engine's map": (.004, .008, replay_extra(1.5, 1024, "page", "together")),
            "each channel on its own, hashed banks": (.017, replay_extra(1.0, 768, "xor", "apart"), replay_extra(1.5, 1024, "xor", "apart"))}


def stalls_table(d):
    lines = ["| Qwen4-35B-A3B, 16 users, tokens/s, AccelForge / analytic | A, 512 KiB | D, 768 KiB | D over A | D with 1.5 times the bus, 1 MiB | over D |", "|---|---:|---:|---:|---:|---:|"]
    cell = (c.QWEN4, "decode", 16)
    for name, extra in cases().items():
        found = {}
        for m in c.MAPPERS:
            for n, e in zip(("A", "D", "D + bus"), extra):
                p = point(d, n, cell, m)
                found[n, m] = p["tokens"] / (p["step_s"] + p["experts_s"] * e)
        show = lambda f, digits: " / ".join(f"{f(m):.{digits}f}" for m in c.MAPPERS)
        lines.append(f"| {name} | {show(lambda m: found['A', m], 1)} | {show(lambda m: found['D', m], 1)} | **{show(lambda m: found['D', m] / found['A', m], 2)}** | "
                     f"{show(lambda m: found['D + bus', m], 1)} | {show(lambda m: found['D + bus', m] / found['D', m], 2)} |")
    return lines


def variants_table(d):
    cell = (c.QWEN4, "decode", 16)
    lines = ["| Qwen4-35B-A3B, 16 users | Used, mm2 | tokens/s, AccelForge / analytic | Waiting for refresh, ms a step |", "|---|---:|---:|---:|"]
    for n in c.CHIPS:
        p = {m: point(d, n, cell, m) for m in c.MAPPERS}
        lines.append(f"| {n} | {d['areas'][n]['used']:.0f} | " + " / ".join(f"{speed(p[m]):.1f}" for m in c.MAPPERS) + " | " + " / ".join(f"{1e3 * p[m]['refresh_s']:.2f}" for m in c.MAPPERS) + " |")
    return lines


def blocks():
    d = c.held()
    return {"main": main_table(d), "areas": area_table(d), "variants": variants_table(d), "buffer": buffer_table(d), "stalls": stalls_table(d), "sweep": sweep_table(d), "bus": bus_table(d), "bus_replay": bus_replay.table(), "layout_energy": layout_energy.table(),
            "requests": request_table(d), "verdicts": verdict_table(d), "slices": layout_energy.slice_table(), "energy_answer": layout_energy.answer()}


def main():
    for name, lines in blocks().items():
        print(f"\n## {name}\n" + "\n".join(lines))


def write():
    text, made = PAGE.read_text(), blocks()
    TABLES.write_text(json.dumps(made, indent=1) + "\n")
    for name, lines in made.items():
        text, n = re.subn(rf"(<!-- table:{name} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + "\n".join(lines) + "\n\n" + m[2], text, flags=re.S)
        if n != 1:
            print("no marker for", name)
    PAGE.write_text(text)


if __name__ == "__main__":
    write() if "--write" in sys.argv else main()

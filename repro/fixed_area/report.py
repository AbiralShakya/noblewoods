"""Every table of docs/results/fixed_area.md, from the priced points (run.py) and the RTL's clocks (ports_rtl.json).

    python repro/fixed_area/report.py            prints them;  --write puts them between the markers of the page"""
import json
import math
import re
import sys
from pathlib import Path

import predict
import study

PAGE = study.ROOT / "docs/results/fixed_area.md"
MAPPERS = (None, "analytic")
SHORT = {"qwen3_8b": "Qwen3-8B", "qwen4_35b_a3b": "Qwen4-35B-A3B", "muse_glimmer_30b": "Muse Glimmer"}
# What each kind of operation is, for the ledgers. The first that matches.
KINDS = (("experts", r"^experts\.(gate_up|down)"), ("attention", r"^attention|indexer_scores"), ("mixing of residual streams", r"_hc\.(mix_down|mix_up|inject_w)"),
         ("recurrent state, on lanes", r"^state_fused|conv1d"), ("dense products", r"proj|lm_head|mlp\.|router|shared|down|gate_up"), ("the rest, on lanes", r""))


def kind(name):
    return next(k for k, pattern in KINDS if re.search(pattern, name))


def spec(name, mapper=None):
    every = {k: v for s in predict.SETS.values() for k, v in s.items()}
    return study.design(**every[name], mapper=mapper)


def get(name, model, phase, batch, mapper=None):
    """A priced point, or None where run.py has not priced it."""
    s = spec(name, mapper)
    if not (study.CACHE / f"{study.key(s, model, phase, batch)}.pkl").exists():
        return None
    r = study.point((s, model, phase, batch))
    return None if "refused" in r else r


def speed(r):
    return r["tokens"] / r["step_s"]


def judged(a, b):
    from vlsr.compare import judge
    return judge({**a, "name": "A"}, {**b, "name": "B"})


def mark(x):
    """How large an error of its own each side may have before fewer than 95 of 100 assumed scenarios keep the order: nothing for x1.22, b for x1.10, a for x1.04, = for less, `same` for equal numbers."""
    if x["verdict"] == "same":
        return " same"
    return "=ab"[held] if (held := sum(r["verdict"] == "clear" for r in x["sizes"])) < 3 else ""


def out_of_100(x):
    """The scenarios of 100 that keep the order at x1.04, x1.10 and x1.22, rounded down so that 95 always means 95."""
    return "no verdict: the same number | | " if x["verdict"] == "same" else " | ".join(str(math.floor(100 * r["share_of_draws"] + 1e-9)) for r in x["sizes"])


def ledger(r):
    out = {}
    for name, o in r["kinds_of_op"].items():
        out[kind(name)] = out.get(kind(name), 0.0) + 1e3 * o["time_s"]
    return out


def ledger_table(names, model, batch, mapper=None, phase="decode"):
    rows = [(n, get(n, model, phase, batch, mapper)) for n in names]
    keys = [k for k, _ in KINDS]
    lines = ["| ms of a step | " + " | ".join(keys) + " | step | tokens/s |", "|---|" + "---:|" * (len(keys) + 2)]
    for n, r in rows:
        if r:
            found = ledger(r)
            lines.append(f"| {n} | " + " | ".join(f"{found.get(k, 0):.2f}" for k in keys) + f" | {1e3 * r['step_s']:.2f} | {speed(r):.1f} |")
    return lines


def speed_table(names, points, against="base", want=True):
    """Tokens/s of ``against``, then times as fast with the verdict of the paired comparison: AccelForge / analytic."""
    lines = ["| Split | " + " | ".join(f"{SHORT[m]}, {b if p == 'decode' else p}" for m, p, b in points) + " |", "|---|" + "---:|" * len(points)]
    for n in (against, *(x for x in names if x != against)):
        cells = []
        for m, p, b in points:
            two = []
            for mp in MAPPERS:
                a, r = get(against, m, p, b, mp), get(n, m, p, b, mp)
                if not a or not r:
                    two.append("-")
                elif n == against:
                    two.append(f"{speed(r):.1f}")
                else:
                    two.append(f"{speed(r) / speed(a):.2f}{mark(judged(a, r)['speed']) if want else ''}")
            cells.append(" / ".join(two))
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return lines


def energy_table(names, points, against="base", mapper=None):
    lines = ["| mJ a token: busy, same traffic | " + " | ".join(f"{SHORT[m]}, {b if p == 'decode' else p}" for m, p, b in points) + " |", "|---|" + "---:|" * len(points)]
    for n in (against, *(x for x in names if x != against)):
        cells = []
        for m, p, b in points:
            a, r = get(against, m, p, b, mapper), get(n, m, p, b, mapper)
            if not a or not r:
                cells.append("-")
                continue
            if n == against:
                cells.append(f"{1e3 * r['energy_j'] / r['tokens']:.1f}")
                continue
            j = judged(a, r)
            e, s = j["energy"], j["energy_same_traffic"]
            cells.append(f"{e['b_over_a']:.3f}{mark(e)}, {s['b_over_a']:.3f}{mark(s)}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return lines


def missed_table(names, points, mapper=None):
    lines = ["| Predicted, found | " + " | ".join(f"{SHORT[m]}, {b if p == 'decode' else p}" for m, p, b in points) + " |", "|---|" + "---:|" * len(points)]
    every = {k: v for s in predict.SETS.values() for k, v in s.items()}
    errors = []
    for n in names:
        cells = []
        for m, p, b in points:
            a, r = get("base", m, p, b, mapper), get(n, m, p, b, mapper)
            if not a or not r:
                cells.append("-")
                continue
            said, was = a["step_s"] / predict.step(a, every[n], p, b)[0], a["step_s"] / r["step_s"]
            errors.append(abs(said / was - 1))
            bold = "**" if abs(said / was - 1) > 0.05 else ""
            cells.append(f"{said:.2f}, {bold}{was:.2f}{bold}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    if errors:
        lines.append(f"\nWithin 5% in {sum(e <= 0.05 for e in errors)} of {len(errors)}; median {100 * sorted(errors)[len(errors) // 2]:.1f}% off, worst {100 * max(errors):.0f}%.")
    return lines


def area_table(names):
    """Where the 840 mm2 go. The loader and its delay registers are inside the arrays' figure and are shown apart."""
    lines = ["| mm2 | Arrays | of which loader | Lanes | Local SRAM | Shared SRAM | HBM controllers | Used of 840 | Local ports, bytes a clock |", "|---|" + "---:|" * 8]
    every = {k: v for s in predict.SETS.values() for k, v in s.items()}
    none = study.area(study.design(load=4))["mxu"] / 8                         # for scale only: the narrowest loader priced here
    for n in names:
        d = every[n]
        a = study.area(study.design(**d))
        if a.get("error"):
            lines.append(f"| {n} | does not fit: {a['used']} | | | | | | | |")
            continue
        from vlsr.array_design import loader_area_mm2
        from vlsr.weight_arrival import registers
        shape, load = (d.get("rows", 64), d.get("columns", 64)), d.get("load", 8)
        each = loader_area_mm2(shape, load) + sum(registers(f, shape[1] // (2 if f == "bf16" else 1), load, 3 if f == "bf16" else 1)["area_mm2"] for f in ("int8", "bf16"))
        lines.append(f"| {n} | {a['mxu']:.0f} | {each * d.get('arrays', 8):.0f} | {a['vpu']:.0f} | {a['local']:.0f} | {a['sram']:.0f} | {a['controller']:.0f} | {a['used']:.0f} | {a['local_bytes_per_clock']:,.0f} |")
    return lines


def steps_table(names, model, batch, mapper=None):
    """What each single change took off the step, by kind of operation: ms, positive is faster."""
    keys = [k for k, _ in KINDS]
    lines = ["| ms saved by | " + " | ".join(keys) + " | in all | tokens/s after |", "|---|" + "---:|" * (len(keys) + 2)]
    before = get("base", model, "decode", batch, mapper)
    for n in names:
        r = get(n, model, "decode", batch, mapper)
        if not r:
            continue
        a, b = ledger(before), ledger(r)
        lines.append(f"| {n} | " + " | ".join(f"{a.get(k, 0) - b.get(k, 0):.2f}" for k in keys) + f" | {1e3 * (before['step_s'] - r['step_s']):.2f} | {speed(r):.1f} |")
        before = r
    return lines


def stress(a, b, factors=(1, 1.05, 1.10, 1.15, 1.20), only=("arrays", "sram", "vector", "bus")):
    """Share of the assumed scenarios in which b stays faster, with its on-die times made longer (the audit's check.py): a row for each factor, a number for each size of the sides' own error."""
    import numpy as np
    from vlsr import compare as c
    draws = [c._draws(a, b, c.DRAWS, c.SEED, (s["a"], s["b"]))[0] for s in c._sides(a, b)]
    sa, out = c._seconds(a, draws[0][0][0]), []
    for f in factors:
        scale = np.array([f if b["kinds"][k][0] in only else 1.0 for k in b["columns"]])
        sb = c._seconds(b, draws[0][1][0] * scale[:, None])
        out.append([float(np.mean(sa * x[2] > sb * y[2])) for x, y in draws])
    return out


def stress_table(pairs, model="qwen4_35b_a3b", batch=16, mapper=None):
    lines = ["| Of 100 scenarios, how many keep the order in speed, at x1.04 / x1.10 / x1.22 | 0% longer | 5% | 10% | 15% | 20% |", "|---|" + "---:|" * 5]
    for a, b in pairs:
        x, y = get(a, model, "decode", batch, mapper), get(b, model, "decode", batch, mapper)
        if x and y:
            lines.append(f"| {b} over {a}, {mapper or 'accelforge'} | " + " | ".join(" / ".join(str(math.floor(100 * s + 1e-9)) for s in v) for v in stress(x, y)) + " |")
    return lines


def verdict_table(pairs, points, mapper=None):
    """The scenarios of 100 that keep the order, for the pairs the page's answer rests on."""
    lines = ["| Of 100 assumed scenarios, how many keep the order | B / A | x1.04 a side | x1.10 | x1.22 |", "|---|---:|---:|---:|---:|"]
    for a, b, label in pairs:
        for m, p, n in points:
            x, y = get(a, m, p, n, mapper), get(b, m, p, n, mapper)
            if x and y:
                j = judged(x, y)
                for k, what in (("speed", "tokens/s"), ("energy", "joules, never idle"), ("energy_same_traffic", "joules, same traffic")):
                    lines.append(f"| {label}: {what}{'' if len(points) == 1 else f', {SHORT[m]}, {n}'} | {j[k]['b_over_a']:.3f} | {out_of_100(j[k])} |")
    return lines


def breakeven(against="tall", model="qwen4_35b_a3b", batch=16):
    """The share of the added 256 ports at which the ports design is only as fast as the tall one, straight between priced points."""
    names = ("base", "ports, a quarter", "ports, half", "ports, three quarters", "ports")
    found = [(i / 4, get(n, model, "decode", batch)) for i, n in enumerate(names)]
    goal = get(against, model, "decode", batch)
    if goal is None or any(r is None for _, r in found):
        return None
    goal = speed(goal)
    for (x0, a), (x1, b) in zip(found, found[1:]):
        if speed(a) < goal <= speed(b):
            return x0 + (x1 - x0) * (goal - speed(a)) / (speed(b) - speed(a))
    return None


def limits_table():
    lines = ["| Local ports, bytes a clock | " + " | ".join(f"{SHORT[m]}, 16" for m in ("qwen4_35b_a3b", "qwen3_8b")) + " |", "|---|---:|---:|"]
    for n, p in (("base", 2048), ("ports, a quarter", 2560), ("ports, half", 3072), ("ports, three quarters", 3584), ("ports", 4096), ("tall", 2048)):
        lines.append(f"| {p:,}{' (128x64)' if n == 'tall' else ''} | " + " | ".join(f"{speed(r):.1f}" if (r := get(n, m, 'decode', 16)) else "-" for m in ("qwen4_35b_a3b", "qwen3_8b")) + " |")
    return lines


def sums_table():
    lines = ["| Sums a block | " + " | ".join(f"{SHORT[m]}: {n}" for m in ("qwen4_35b_a3b", "qwen3_8b") for n in ("base", "ports", "tall")) + " |", "|---|" + "---:|" * 6]
    for label, tail in (("1", ", 1 sum"), ("2", ", 2 sums"), ("as many as pay, up to 8", "")):
        lines.append(f"| {label} | " + " | ".join(f"{speed(r):.1f}" if (r := get(n + tail, m, "decode", 16)) else "-" for m in ("qwen4_35b_a3b", "qwen3_8b") for n in ("base", "ports", "tall")) + " |")
    return lines


def rtl_table():
    found = json.loads((Path(__file__).parent / "ports_rtl.json").read_text())["clocks"]
    lines = ["| RTL, clocks for one array's share | Dense, 2,048 x 8,192, 16 tokens | Expert products |", "|---|---:|---:|"]
    for key, label in (("64x64", "64x64, one access a column of sums (base)"), ("64x64_a2", "64x64, two accesses (ports)"), ("128x64", "128x64, two accesses, half as many arrays (tall)")):
        c = found[f"{key}|together"]
        lines.append(f"| {label} | {c['dense']:,} | {c['experts']:,} |")
    return lines


def wires():
    """By hand: metal-6 tracks for the ports the engine adds for nothing. It takes the wires to run over the macros (vlsr/backends/openram.py: distribution_area_mm2 = 0)."""
    from vlsr.presets import tile_derivations as td
    pitch = 0.28                                                     # um, metal6 of data/techpacks/freepdk45.yaml
    lines = ["| Local SRAM | Ports added | Wires added | Length, mm | Tracks, mm2 | Tracks of one metal layer over the SRAM, all ports |", "|---|---:|---:|---:|---:|---:|"]
    for mib, ports in ((2, 512), (4, 1024)):
        tree = td.sram(True, capacity_bytes=mib << 20, port_bits_per_cycle=ports * 64, distribution_regions=8)
        area, h = tree["fields"]["area_mm2"], tree["htree"]
        each = 64 + h["addr_bits"]
        track = lambda n: n * each * pitch * 1e-3 * h["length_mm"]
        lines.append(f"| {mib} MiB, {ports} ports | {ports - 256} | {(ports - 256) * each:,} | {h['length_mm']:.2f} | {track(ports - 256):.0f} | {100 * track(ports) / area:.0f}% |")
    return lines


HYBRID, DENSE, MUSE = "qwen4_35b_a3b", "qwen3_8b", "muse_glimmer_30b"
DECODE = [(m, "decode", b) for m in (HYBRID, DENSE, MUSE) for b in (1, 16, 64)]
AT16 = [(m, "decode", 16) for m in (HYBRID, DENSE, MUSE)]
FORWARD = [(m, "prefill", 1) for m in (HYBRID, DENSE, MUSE)]
CONTROLS = [n for n in predict.DESIGNS if n != "base"]
ODD = (("16 MiB", "base"), ("15", "old loader, 15 MiB shared"), ("15, 16 rows", "loader"), ("14, 16 rows", "16 rows, 14 MiB shared"), ("8, 16 rows", "16 rows, 8 MiB shared"), ("2", "less shared"))
KEY = ["ports", "loader", "tall, old loader", "tall", "tall + ports", "five tall + ports + 1.5 lanes"]


def blocks():
    path, others = list(predict.PATH), list(predict.OTHERS)
    best = path[3]
    return {
        "verdicts": lambda: verdict_table([("base", best, "The best split over the base"), ("base", "ports", "Ports over the base"), ("base", "tall", "128x64 over the base"), ("tall", "ports", "Ports over 128x64"),
                                           ("tall", best, "The best split over 128x64")], AT16[:1]),
        "areas": lambda: area_table(["base", "ports", "tall", "loader", *path[1:6], *others, "five tall + ports + 1.5 lanes"]),
        "controls": lambda: speed_table(CONTROLS + list(predict.REGIONS), AT16),
        "users": lambda: speed_table(KEY + path[:6] + others, DECODE),
        "path": lambda: speed_table(path + others, AT16),
        "steps": lambda: steps_table(path[:6], HYBRID, 16),
        "steps_dense": lambda: steps_table(path[:6], DENSE, 16),
        "ledger": lambda: ledger_table(["base", "ports", "tall", "tall, old loader", *path[2:6], *others], HYBRID, 16),
        "energy": lambda: energy_table(["ports", "loader", "tall, old loader", "tall", "less shared", "more arrays + ports, a region each", *path[1:6], *others], AT16),
        "forward": lambda: speed_table(["ports", "loader", "tall, old loader", "tall", "tall + ports", "more lanes", "less shared", "five tall + ports + 1.5 lanes", *path[1:6], *others], FORWARD),
        "odd": lambda: [f"| Shared SRAM | {' | '.join(x for x, _ in ODD)} |", "|---|" + "---:|" * len(ODD),
                        "| tokens/s | " + " | ".join(f"{speed(r):.0f}" if (r := get(n, HYBRID, "prefill", 1)) else "-" for _, n in ODD) + " |"],
        "against_tall": lambda: speed_table(["ports", "tall + ports", "3 loader, 16 rows", "4 lanes x2.5"], DECODE, against="tall"),
        "against_best": lambda: speed_table(["3 loader, 16 rows", "6 its ports too", *others, "five tall + ports + 1.5 lanes", "more arrays + ports, a region each"], DECODE, against="4 lanes x2.5"),
        "breakeven": lambda: [f"The ports design is as fast as the 128x64 chip with **{100 * breakeven():.0f}% of the added ports on Qwen4-35B-A3B and {100 * breakeven(model=DENSE):.0f}% on Qwen3-8B**, straight between the rows."],
        "wires": wires,
        "limits": limits_table, "sums": sums_table, "rtl": rtl_table,
        "stress": lambda: stress_table([("base", "tall"), ("base", "ports"), ("tall", "ports"), ("base", path[3]), ("tall", path[3])]),
        "corner": lambda: speed_table(list(predict.CORNER)[1:], AT16[:1], against="library corner: base"),
        "misses16": lambda: missed_table(CONTROLS + path + others + list(predict.REGIONS), AT16),
        "misses1_64": lambda: missed_table(KEY + path[:6] + others, [p for p in DECODE if p[2] != 16]),
        "misses_forward": lambda: missed_table(["ports", "loader", "tall, old loader", "tall", "tall + ports", "more lanes", "five tall + ports + 1.5 lanes"], FORWARD, "analytic"),
    }


def main():
    made = {k: "\n".join(f()) for k, f in blocks().items() if len(sys.argv) < 2 or sys.argv[1].startswith("--") or k in sys.argv[1:]}
    if "--write" in sys.argv:
        text = PAGE.read_text()
        for k, v in made.items():
            text, n = re.subn(rf"(<!-- table:{k} -->\n).*?(\n<!-- end -->)", lambda m: m[1] + "\n" + v.strip() + "\n" + m[2], text, flags=re.S)
            if n != 1:
                print(f"no marker for {k}")
        PAGE.write_text(text)
        return
    for k, v in made.items():
        print(f"\n## {k}\n{v}")


if __name__ == "__main__":
    main()

"""The tables of docs/results/array_area.md from screen.json, priced.json and the slices' own records. Called by array_area_split.py."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import array_area_split as s  # noqa: E402

TABLES = s.HERE / "tables.json"
MAPPERS = ("accelforge", "analytic")
LETTER = ("=", "a", "b", "")                                 # the largest error a side at which 95 of 100 scenarios keep the order: none, x1.04, x1.10, x1.22 (repro/fixed_area/report.py)


def head(h):
    return f"{s.SHORT[h[0]]}, {h[1]} user{'s' * (h[1] > 1)}{', BF16' * (h[2] == 'bf16')}"


def area_table():
    """One array of 64 x 64 INT8 and 64 x 32 BF16 multipliers with what feeds it."""
    lines = ["| mm2 an array, 64 rows, by the slices at 60% | INT8 mesh | BF16 mesh | Both | The engine | Eight arrays: freed |", "|---|---:|---:|---:|---:|---:|"]
    for load, name in ((8, "A, 8 rows loaded"), (16, "D, 16 rows loaded")):
        c, own = {k: v / s.UTIL / 1e6 for k, v in s.slice_cells(64, 64, load).items()}, s.engine_arrays()[f"64x64|{load}"]
        lines.append(f"| {name} | {c['int8']:.1f} | {c['bf16']:.1f} | **{sum(c.values()):.1f}** | {own:.1f} | {8 * (own - sum(c.values())):.0f} |")
    return lines


def rate(p):
    return p["tokens_per_s"]


def split_table(level):
    d, name = json.loads(s.PRICED.read_text()), {v: k for k, v in s.LEVELS.items()}[level]
    at = list(s.LEVELS.values()).index(level)
    lines = [f"| Arrays at {name} area; tokens/s for D, then times D, AccelForge / analytic | Used, mm2 | " + " | ".join(head(h) for h in s.HEADS) + " |", "|---|---:|" + "---:|" * len(s.HEADS)]
    names = ["D"] + sorted((n for n, (_, levels) in s.FINAL.items() if level in levels and n != "D"), key=lambda n: -min(d["over_D"].get(s.label((n, level, s.HEADS[0], m)), {"speed": [0]})["speed"][0] for m in MAPPERS))
    for n in names:
        cells = []
        for h in s.HEADS:
            two = []
            for m in MAPPERS:
                k = s.label((n, level, h, m))
                if n == "D":
                    two.append(f"{rate(d['points'][k]):.0f}" if "refused" not in d["points"][k] else "-")
                else:
                    v = d["over_D"].get(k)
                    two.append(f"{v['speed'][0]:.2f}{' same' if v['speed'][1][0] is None else LETTER[sum(x >= .95 for x in v['speed'][1])]}" if v else "-")
            cells.append(" / ".join(two))
        lines.append(f"| {n} | {d['used'][n][at]:.0f} | " + " | ".join(cells) + " |")
    return lines


def energy_table():
    d = json.loads(s.PRICED.read_text())
    lines = ["| At the slices' area, INT8 weights, over D: energy never idle, same traffic (AccelForge) | " + " | ".join(head(h) for h in s.HEADS[:4]) + " | Watts at 16 users, hybrid |", "|---|" + "---:|" * 5]
    for n, (_, levels) in s.FINAL.items():
        if 1 in levels and n not in ("D", "A"):
            v = [d["over_D"].get(s.label((n, 1, h, "accelforge"))) for h in s.HEADS[:4]]
            lines.append(f"| {n} | " + " | ".join(f"{x['energy'][0]:.2f}, {x['energy_same_traffic'][0]:.2f}" if x else "-" for x in v) + f" | {d['points'][s.label((n, 1, s.HEADS[0], 'accelforge'))].get('watts', 0):.0f} |")
    lines.append("| D | " + " | ".join(f"{d['points'][s.label(('D', 1, h, 'accelforge'))]['mj']:.0f} mJ" for h in s.HEADS[:4]) + f" | {d['points'][s.label(('D', 1, s.HEADS[0], 'accelforge'))]['watts']:.0f} |")
    return lines


def screen_table():
    d = json.loads(s.SCREEN.read_text())["heads"]
    lines = ["| Best of the screen, over D | " + " | ".join(s.LEVELS) + " |", "|---|---|---|---|"]
    for h, r in d.items():
        cells = []
        for level in s.LEVELS:
            b = r["best"][level][0]
            x = b["design"]
            cells.append(f"{b['tokens_per_s'] / r['D']:.2f}: {x['arrays']} of {x['rows']}x{x['columns']}, {x['load']} rows, lanes x{x['vector'] / 8:g}")
        model, users, fmt = h.split("|")
        lines.append(f"| {head((model, int(users), fmt))} | " + " | ".join(cells) + " |")
    return lines


def blocks():
    return {"areas": area_table(), "screen": screen_table(), "at_slices": split_table(1), "at_half": split_table(0.5), "at_today": split_table(0), "energy": energy_table()}


def main(write=False):
    made = blocks()
    if not write:
        print("\n".join(f"\n## {k}\n" + "\n".join(v) for k, v in made.items()))
        return
    TABLES.write_text(json.dumps(made, indent=1) + "\n")
    text = s.PAGE.read_text()
    for name, lines in made.items():
        text, n = re.subn(rf"(<!-- table:{name} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + "\n".join(lines) + "\n\n" + m[2], text, flags=re.S)
        assert n == 1, name
    s.PAGE.write_text(text)

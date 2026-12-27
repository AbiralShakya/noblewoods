"""The tables of docs/results/split_by_format.md from screen.json and priced.json. Called by format_split.py."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format_split as s  # noqa: E402

TABLES = s.HERE / "tables.json"
SHORT = {s.QWEN4: "Qwen4-35B-A3B", s.QWEN3: "Qwen3-8B"}
SHOWN = [f for f in s.FORMATS if f != "BF16, both meshes"]
LETTER = ("=", "a", "b", "")                                 # as in docs/results/array_area.md
# what is known of the model's answers in each format (vlsr/number_formats.py, docs/NUMBER_FORMATS.md)
QUALITY = {"INT8": "measured: perplexity 14.30 for 14.23", "INT4 weights": "not verified", "NVFP4": "not verified", "MXFP4": "not verified", "FP8": "not verified", "BF16": "the reference"}


def head(h):
    return f"{SHORT[h[0]]}, {h[1]} user{'s' * (h[1] > 1)}"


def held():
    return json.loads(s.PRICED.read_text())


def bits_of(fmt):
    return s.BITS.get(fmt, ("exact",))


def span(values, digits):
    """One figure, or the two of the whole bits below and above a block format's own."""
    if values is None:
        return "-"
    v = [f"{x:.{digits}f}" for x in values]
    return v[0] if len(set(v)) == 1 else f"{v[1]} to {v[0]}"


def rates(d, name, fmt, h, level, mapper):
    out = [d["points"].get(s.label((name, fmt, *h, mapper, b, level)), {}).get("tokens_per_s") for b in bits_of(fmt)]
    return None if None in out else out


def over(d, name, first, fmt, h, level, mapper, what="speed", digits=2):
    found = [d["over"].get(f"{s.label((name, fmt, *h, mapper, b, level))} over {first}") for b in bits_of(fmt)]
    if None in found:
        return "-"
    worst = min(sum(x is not None and x >= 0.95 for x in v[what][1]) for v in found)
    return span([v[what][0] for v in found], digits) + (" same" if found[0][what][1][0] is None else LETTER[worst])


def best(d, fmt, level, h=(s.QWEN4, 16)):
    """The priced split behind today's bus that is fastest by the slower of the two mappers, among those that fit in this format."""
    names = [n for n in d["splits"] if d["areas"].get(f"{n}|{fmt}|{level}", {}).get("fits") and "bus" not in n and not n.startswith(("A", "D,"))]
    score = {n: min(min(rates(d, n, fmt, h, level, m) or [0]) for m in s.MAPPERS) for n in names}
    return max(score, key=score.get)


def equation_table():
    """Loader against bus, and the rows a clock that make them level on 512 columns."""
    lines = ["| | Bits a weight | Bus, weights a clock | Loader on 512 columns (BF16: 256), 8, 16, 32 rows a clock | Rows that fill the bus | Best split priced loads |", "|---|---:|---:|---|---:|---:|"]
    d = held()
    for f in SHOWN:
        bus, columns = s.limits(f, s.D)["bus"], int(512 * s.FORMATS[f]["share"])
        n = best(d, f, 1)
        load, all_columns = s.splits_named()[n]["load"], s.splits_named()[n].get("arrays", 8) * s.splits_named()[n].get("columns", 64) * s.FORMATS[f]["share"]
        lines.append(f"| {f} | {s.FORMATS[f]['weights']:g} | {bus:,.0f} | " + ", ".join(f"**{columns * r:,}**" if columns * r >= bus else f"{columns * r:,}" for r in (8, 16, 32)) + f" | {bus / columns:.1f} | {load} rows on {all_columns:,.0f} columns: {load * all_columns:,.0f} |")
    return lines


def experts_table():
    """The experts' time by the equation and by the engine, both in milliseconds a step."""
    d = held()
    names = ("A, sums beside the arrays", "D", "8 of 128x64, 16 rows, lanes x3", "8 of 128x64, 32 rows, lanes x2", "23 of 64x64, 8 rows, lanes x3", "16 of 128x32, 16 rows, lanes x2.5, bus x1.5", "16 of 128x32, 32 rows, lanes x2.5, bus x1.5")
    columns = [(f, b) for f in ("INT8", "INT4 weights", "NVFP4", "BF16") for b in bits_of(f)]
    whole = {"floor": 4, "ceil": 5}
    lines = ["| Experts, ms a step: equation, engine | " + " | ".join(f + (f", {whole[b]} bits" if b in whole else "") for f, b in columns) + " |", "|---|" + "---:|" * len(columns)]
    for n in names:
        cells = []
        for f, b in columns:
            p = d["points"].get(s.label((n, f, *s.HEADS[0], "accelforge", b, 1)), {})
            by = s.limits(f, s.splits_named()[n])
            cells.append(f"{s.experts_ms(f, s.splits_named()[n], whole.get(b)):.1f}, {p['experts_ms']:.1f} ({'loader' if by['loader'] < by['bus'] * s.FORMATS[f]['weights'] / whole.get(b, s.FORMATS[f]['weights']) else 'bus'})" if "experts_ms" in p else "does not fit")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return lines


CONTROLS = (("32 rows loaded, not 16 (8 of 128x64, lanes x2)", "8 of 128x64, 16 rows, lanes x2", "8 of 128x64, 32 rows, lanes x2"),
            ("bus 1.5 times as wide, 16 rows (16 of 128x32, lanes x2.5)", "16 of 128x32, 16 rows, lanes x2.5", "16 of 128x32, 16 rows, lanes x2.5, bus x1.5"),
            ("bus 1.5 times as wide, 32 rows (the same)", "16 of 128x32, 32 rows, lanes x2.5", "16 of 128x32, 32 rows, lanes x2.5, bus x1.5"))


def controls_table():
    d = held()
    shown = ("INT8", "INT4 weights", "NVFP4", "BF16")
    lines = ["| Tokens/s, times as fast, AccelForge / analytic | " + " | ".join(shown) + " |", "|---|" + "---:|" * len(shown)]
    for what, was, now in CONTROLS:
        cells = []
        for f in shown:
            two = [(rates(d, was, f, s.HEADS[0], 1, m), rates(d, now, f, s.HEADS[0], 1, m)) for m in s.MAPPERS]
            cells.append("does not fit" if any(None in x for x in two) else " / ".join(span([b / a for a, b in zip(*x)], 2) for x in two))
        lines.append(f"| {what} | " + " | ".join(cells) + " |")
    return lines


def screen_table():
    d = json.loads(s.SCREEN.read_text())["heads"]
    lines = ["| Best of the screen, over D in the same format | " + " | ".join(head(h) for h in s.HEADS[:2]) + " | the same, arrays at today's area: " + " | ".join(head(h) for h in s.HEADS[:2]) + " |", "|---|---|---|---|---|"]
    for f in s.FORMATS:
        cells = []
        for level in s.LEVELS:
            for h in s.HEADS[:2]:
                r = d["|".join(map(str, (f, *h)))]
                b = r["best"][f"{level}|1"][0]
                cells.append(f"{b['tokens_per_s'] / r['named']['D']:.2f}: {s.short(b['design'])}")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return lines


def answer_table(level):
    """The best split of each format over D, which no choice about the baseline's sums moves, and over the baseline both ways."""
    d, (h, dense) = held(), s.HEADS[:2]
    pair = level == 1                                        # an array's area does not change the baseline's time: its two ways are priced once
    lines = ["| Format | Best split priced | mm2 | tokens/s | **over D** | Energy over D: never idle; same traffic | " + ("over the baseline: sums beside the arrays; in the shared SRAM | " if pair else "") + "Qwen3-8B, over D | Answers on Qwen4-35B-A3B |",
             "|---|---|---:|---:|---:|---:|" + "---:|" * pair + "---:|---|"]
    for f in SHOWN:
        n = best(d, f, level)
        two = lambda first, what="speed", at=h: " / ".join(over(d, n, first, f, at, level, m, what) for m in s.MAPPERS)
        rate = " / ".join(span(rates(d, n, f, h, level, m), 0) for m in s.MAPPERS)
        cells = [f"**{f}**", d["splits"][n], f"{d['areas'][f'{n}|{f}|{level}']['used']:.0f}", rate, f"**{two('D') if n != 'D' else 'is D'}**", f"{two('D', 'energy')}; {two('D', 'energy_same_traffic')}" if n != "D" else "is D"]
        if pair:
            cells.append(f"{two(s.BESIDE)}; {over(d, n, s.SHARED, f, h, level, 'accelforge')}")
        lines.append("| " + " | ".join([*cells, two("D", at=dense) if n != "D" else "is D", QUALITY[f]]) + " |")
    return lines


def baseline_table():
    """The baseline both ways."""
    d = held()
    lines = ["| tokens/s, AccelForge / analytic | " + " | ".join(SHOWN) + " |", "|---|" + "---:|" * len(SHOWN)]
    for h in s.HEADS[:2]:
        for n in (s.BESIDE, s.SHARED, "D", "D, state kept in HBM"):
            lines.append(f"| {SHORT[h[0]]}: {n} | " + " | ".join(" / ".join(span(rates(d, n, f, h, 1, m), 1) for m in s.MAPPERS) for f in SHOWN) + " |")
    return lines


def matrix_table(level=1, h=(s.QWEN4, 16)):
    """Every split in every format, over D in that format."""
    d = held()
    shown = [f for f in SHOWN if rates(d, "D", f, h, level, "analytic")]
    names = [n for n in d["splits"] if n != "D" and not n.startswith(("A", "D,")) and any(rates(d, n, f, h, level, m) for f in shown for m in s.MAPPERS)]
    lines = [f"| {head(h)}: over D in the same format, AccelForge / analytic | " + " | ".join(shown) + " |", "|---|" + "---:|" * len(shown),
             "| D, tokens/s | " + " | ".join(" / ".join(span(rates(d, "D", f, h, level, m), 0) for m in s.MAPPERS) for f in shown) + " |"]
    for n in names:
        cells = []
        for f in shown:
            at = d["areas"].get(f"{n}|{f}|{level}")
            if at and not at["fits"]:
                cells.append(f"needs {at['used'] or 0:.0f} mm2")
            elif not at or not rates(d, n, f, h, level, "analytic"):
                cells.append("not priced")
            else:
                text = " / ".join(over(d, n, "D", f, h, level, m) for m in s.MAPPERS)
                cells.append(f"**{text}**" if n == best(d, f, level, h) else text)
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return lines


def blocks():
    return {"equation": equation_table(), "experts": experts_table(), "baseline": baseline_table(), "controls": controls_table(), "screen": screen_table(), "answer": answer_table(1), "matrix": matrix_table(), "matrix_dense": matrix_table(1, s.HEADS[1]), "one_user": matrix_table(1, s.HEADS[2]), "many_users": matrix_table(1, s.HEADS[3]), "today": answer_table(0)}


def main(write=False):
    made = blocks()
    if not write:
        print("\n".join(f"\n## {k}\n" + "\n".join(v) for k, v in made.items()))
        return
    TABLES.write_text(json.dumps(made, indent=1) + "\n")
    text = s.PAGE.read_text()
    for name, lines in made.items():
        text = re.sub(rf"(<!-- table:{name} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + "\n".join(lines) + "\n\n" + m[2], text, flags=re.S)
    s.PAGE.write_text(text)

"""The tables of docs/studies/codesign.md, from screen.json, engine.json, bandwidth.json and scale.json. Called by codesign_study.py."""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codesign_study as s  # noqa: E402

PAGE, TABLES = s.ROOT / "docs/studies/codesign.md", s.HERE / "tables.json"
BINDS = {"compute:mxu": "multipliers", "link:logic_controller_to_bank": "bus", "memory:local": "ports", "compute:vpu": "lanes", "memory:hbm": "HBM", "memory:sram": "shared SRAM"}
MAPPERS = ("accelforge", "analytic")
FAMILY = {"grouped": "all attention, grouped keys", "latent": "all attention, latent keys", "hybrid": "hybrid, as it is", "recurrent": "all recurrent"}


def load(name):
    path = s.HERE / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def ms(points, machine, head, mapper=None):
    """Milliseconds of a step by the engine: one mapper's, or the geometric mean of both."""
    get = lambda m: points.get(f"{machine}|{s.label(head)}|{m}", {}).get("ms")
    better = lambda m: min((x for x in (get(m), get(s.PINNED) if m == "accelforge" else None) if x), default=None)            # AccelForge's own plan, or with state and caches held in HBM
    found = [x for m in ([mapper] if mapper else MAPPERS) if (x := better(m))]
    return math.exp(sum(map(math.log, found)) / len(found)) if found else None


def ranked(points, head, pool=None):
    """[(ms, machine)] of the pool, best first."""
    pool = pool or list(s.MACHINES)
    return sorted((t, n) for n in pool if (t := ms(points, n, head)))


def what_binds(points, machine, head):
    b = points[f"{machine}|{s.label(head)}|analytic"]["bound"]
    return ", ".join(f"{BINDS.get(k, k)} {100 * v:.0f}%" for k, v in list(b.items())[:2])


def corner_table(contexts=(4096, 32768)):
    points = load("engine")["points"]
    lines = ["| 16 users, experts | Best machine | tokens/s, AccelForge / analytic | What binds (analytic) | Runner-up, behind | D, behind |", "|---|---|---:|---|---|---:|"]
    for ctx in contexts:
        for m in s.MIXERS:
            head = (m, "experts", "decode", 16, ctx)
            r = ranked(points, head)
            (t, best), (t2, second) = r[0], r[1]
            both = " / ".join(f"{16e3 / ms(points, best, head, x):.0f}" for x in MAPPERS)
            star = "*" if s.needs_gb(head) > 103 else ""
            lines.append(f"| {m}, {ctx // 1024}k{star} | {best} | {both} | {what_binds(points, best, head)} | {second}, {100 * (t2 / t - 1):.0f}% | {100 * (ms(points, 'D', head) / t - 1):.0f}% |")
    return lines


def matrix(points, heads, pool=None):
    """{family: (best machine, {machine's family: loss})}"""
    best = {m: ranked(points, h, pool)[0][1] for m, h in heads.items()}
    return {m: (best[m], {o: (ms(points, best[o], h) or math.nan) / ms(points, best[m], h) - 1 for o in heads}) for m, h in heads.items()}


def matrix_table(short=False):
    points = load("engine")["points"]
    lines = ["| Time lost by this model | on its own best | on the machine for " + " | for ".join(s.MIXERS) + " |", "|---|---|" + "---:|" * len(s.MIXERS)]
    for title, make, pool in (("4k", lambda m: (m, "experts", "decode", 16, 4096), None), ("32k", lambda m: (m, "experts", "decode", 16, 32768), None), ("dense thin, 32k", lambda m: (m, "thin", "decode", 16, 32768), [*s.MACHINES, "prompt"]),
                              ("prompt of 32k", lambda m: (m, "experts", "prefill", 1, 32768), ["E", "ports", "balanced", "lanes", *s.PROMPT_MACHINES])):
        if short and title not in ("4k", "32k"):
            continue
        for m, (best, loss) in matrix(points, {m: make(m) for m in s.MIXERS}, pool).items():
            lines.append(f"| {m}, {title} | {best} | " + " | ".join("0" if o == m else f"{100 * x:.0f}%" for o, x in loss.items()) + " |")
    return lines


def users_table():
    points = load("engine")["points"]
    lines = ["| 4k of context, experts | " + " | ".join(f"{u} user{'s' * (u > 1)}: best, tokens/s" for u in (1, 16, 64)) + " |", "|---|---|---|---|"]
    for m in s.MIXERS:
        cells = []
        for u in (1, 16, 64):
            head = (m, "experts", "decode", u, 4096)
            t, best = ranked(points, head)[0]
            cells.append(f"{best}, {1e3 * u / t:.0f}")
        lines.append(f"| {FAMILY[m]} | " + " | ".join(cells) + " |")
    return lines


def machine_table():
    lines = ["| Machine | Arrays | Rows loaded | Ports, bytes a clock | Lanes | Bus | mm2 |", "|---|---|---:|---:|---:|---:|---:|"]
    for n, d in {**s.MACHINES, **s.PROMPT_MACHINES}.items():
        if n == "prompt, latent":
            continue
        lines.append(f"| {n} | {d['arrays']} of {d['rows']}x{d['columns']} | {d['load']} | {8 * d['ports']:,} | x{d['vector'] / 8:g} | x{d['ratio'] / 2:g} | {s.used(d, 1):.0f} |")
    return lines


def check_table():
    """The equation against the engine, on every point the engine has."""
    points, out = load("engine")["points"], {}
    for key, r in points.items():
        n, mixer, forward, phase, users, ctx, mapper = key.split("|")
        if mapper in MAPPERS and "ms" in r and n in {**s.MACHINES, **s.PROMPT_MACHINES}:
            d = {**s.MACHINES, **s.PROMPT_MACHINES}[n]
            t = 1e3 * float(s.seconds(s.cells([d]), _ops((mixer, forward, phase, int(users), int(ctx))))[0])
            out.setdefault((mixer, mapper), []).append(t / r["ms"])
    lines = ["| Equation over engine, time: median, range | AccelForge | analytic |", "|---|---:|---:|"]
    for m in s.MIXERS:
        lines.append(f"| {m} | " + " | ".join((lambda v: f"{v[len(v) // 2]:.2f}, {v[0]:.2f} to {v[-1]:.2f}")(sorted(out[m, x])) for x in MAPPERS) + " |")
    return lines


def priced(head, x):
    """(ms, split, width) of the engine's best machine that fits at this price."""
    held = load("bandwidth_engine")
    pool = [n for n, xs in held["fits_at"].items() if x in xs]
    t, n = ranked(held["points"], head, pool)[0]
    return t, *json.loads(n)


def price_table():
    """(b) The best machine at each price of bandwidth, by the engine."""
    lines = ["| ms a step, 16 users, experts | bandwidth at today's price | 3 times cheaper | 10 times cheaper | faster by |", "|---|---:|---:|---:|---:|"]
    for ctx in s.PRICED_AT:
        for m in s.MIXERS:
            r = [priced((m, "experts", "decode", 16, ctx), x) for x in s.PRICES]
            lines.append(f"| {m}, {ctx // 1024}k | " + " | ".join(f"{x[0]:.1f}" for x in r) + f" | **{r[0][0] / r[-1][0]:.2f}** |")
    return lines


def balance_table():
    """(b) Times the recurrent model's step, by the equation: what a faster die and cheaper bandwidth do to the two kinds of attention."""
    chosen = load("bandwidth")["corners"]
    lines = ["| Step over the recurrent model's: grouped, latent (equation) | " + " | ".join(f"{c // 1024}k, bandwidth x{x} cheaper" for c in (4096, 32768) for x in ("1", "10")) + " |", "|---|" + "---:|" * 4]
    for y in (1, 4, 16, 32):
        cells = []
        for ctx in (4096, 32768):
            for x in ("1", "10"):
                t = {m: chosen[f"{m}|experts|decode|16|{ctx}|{y}"][x]["ms"] for m in s.MIXERS}
                a, b = t["grouped"] / t["recurrent"], t["latent"] / t["recurrent"]
                cells.append(f"**{a:.2f}**, {b:.2f}" if a <= b else f"{a:.2f}, **{b:.2f}**")
        lines.append(f"| die x{y} | " + " | ".join(cells) + " |")
    return lines


RACK = [n for n in s.MACHINES if n not in ("balanced", "multipliers")] + ["prompt"]


def scale_table():
    points, one, net = load("scale_engine")["points"], load("engine")["points"], load("scale")["corners"]
    lines = ["| 64 chips, 16 users each | Best machine | ms, AccelForge / analytic | What binds (analytic) | Runner-up, behind | Its best on one chip, ms | Network, ms: two estimates |", "|---|---|---:|---|---|---:|---:|"]
    for ctx in (4096, 32768):
        for m in s.MIXERS:
            head = (m, "experts", "decode", 16, ctx)
            r = ranked(points, head, RACK)
            both = " / ".join(f"{ms(points, r[0][1], head, x):.1f}" for x in MAPPERS)
            b = points[f"{r[0][1]}|{s.label(head)}|analytic"]["bound"]
            words = {"arrays": "multipliers", "multipliers": "multipliers"}
            binds = ", ".join(f"{BINDS.get(k, words.get(k, k))} {100 * v:.0f}%" for k, v in list(b.items())[:2])
            n = net[s.label(head)]["network_ms"]
            lines.append(f"| {m}, {ctx // 1024}k | {r[0][1]} | {both} | {binds} | {r[1][1]}, {100 * (r[1][0] / r[0][0] - 1):.0f}% | {ranked(one, head)[0][0]:.1f} | {n['a100']:.1f}, {n['gb200']:.1f} |")
    return lines


def scale_matrix_table():
    points = load("scale_engine")["points"]
    lines = ["| 64 chips: time lost | on its own best | on the machine for " + " | for ".join(s.MIXERS) + " | on one chip's best |", "|---|---|" + "---:|" * (len(s.MIXERS) + 1)]
    one = load("engine")["points"]
    for title, ctx in (("4k", 4096), ("32k", 32768)):
        heads = {m: (m, "experts", "decode", 16, ctx) for m in s.MIXERS}
        for m, (best, loss) in matrix(points, heads, RACK).items():
            home = ranked(one, heads[m], [n for n in RACK if n in s.MACHINES])[0][1]
            lines.append(f"| {m}, {title} | {best} | " + " | ".join("0" if o == m else f"{100 * x:.0f}%" for o, x in loss.items()) + f" | {100 * (ms(points, home, heads[m]) / ms(points, best, heads[m]) - 1):.0f}% |")
    return lines


def today_table():
    """At the engine's own array area: D, and the first of the screen."""
    points = load("engine")["points"]
    lines = ["| Today's array area, 16 users, ms | " + " | ".join(f"{m}, {c // 1024}k" for c in (4096, 32768) for m in s.MIXERS) + " |", "|---|" + "---:|" * 8]
    for n in ("D", *s.TODAY):
        lines.append(f"| {n}, {s.used(s.MACHINES.get(n) or s.TODAY[n], 0):.0f} mm2 | " + " | ".join(f"{ms(points, n, (m, 'experts', 'decode', 16, c)):.1f}" for c in (4096, 32768) for m in s.MIXERS) + " |")
    return lines


def pinned_moves():
    """(largest gain from holding state and caches in HBM, points): AccelForge's own plan over the pinned one, everywhere both ran."""
    gains = [r["ms"] / q["ms"] for f in ("engine", "scale_engine") for k, q in (load(f).get("points") or {}).items() if k.endswith(s.PINNED) and "ms" in q and "ms" in (r := load(f)["points"][k.removesuffix(", pinned")])]
    return max(gains), min(gains), len(gains)


_held = {}


def _ops(head):
    if head not in _held:
        _held[head] = s.operations(head)
    return _held[head]


def blocks():
    out = {"machines": machine_table(), "corners": corner_table(), "corners_long": corner_table((131072,)), "users": users_table(), "matrix": matrix_table(True), "matrix_all": matrix_table(), "check": check_table(), "today": today_table()}
    if load("bandwidth_engine"):
        out.update(price=price_table(), balance=balance_table())
    if load("scale_engine"):
        out.update(scale=scale_table(), scale_matrix=scale_matrix_table())
    return out


def main(write=False):
    made = blocks()
    if not write:
        print("\n".join(f"\n## {k}\n" + "\n".join(v) for k, v in made.items()))
        return
    TABLES.write_text(json.dumps(made, indent=1) + "\n")
    text = PAGE.read_text()
    for name, lines in made.items():                         # two pages hold only some of them; the script prints all
        if f"<!-- table:{name} -->" not in text:
            continue
        text, n = re.subn(rf"(<!-- table:{name} -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n" + "\n".join(lines) + "\n\n" + m[2], text, flags=re.S)
        assert n == 1, name
    PAGE.write_text(text)

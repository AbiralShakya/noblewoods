"""Every table of docs/results/fixed_area.md, from the priced points (run.py) and the RTL's clocks (ports_rtl.json).

    python repro/fixed_area/report.py            prints them;  --write puts them between the markers of the page"""
import json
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
                    mark = {"clear": "", "likely": "?", "tied": "="}[judged(a, r)["speed"]["verdict"]] if want else ""
                    two.append(f"{speed(r) / speed(a):.2f}{mark}")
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
            mark = {"clear": "", "likely": "?", "tied": "="}
            cells.append(f"{e['b_over_a']:.3f}{mark[e['verdict']]}, {s['b_over_a']:.3f}{mark[s['verdict']]}")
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


if __name__ == "__main__":
    P16 = [(m, "decode", 16) for m in ("qwen4_35b_a3b", "qwen3_8b", "muse_glimmer_30b")]
    print("\n".join(speed_table(predict.DESIGNS, P16)))
    print()
    print("\n".join(energy_table(predict.DESIGNS, P16)))
    print()
    print("\n".join(missed_table([n for n in predict.DESIGNS if n != "base"], P16)))
    for m in SHORT:
        print("\n" + m)
        print("\n".join(ledger_table(predict.DESIGNS, m, 16)))

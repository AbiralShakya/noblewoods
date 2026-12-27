"""Tables of docs/results/what_vlsr_adds.md from sheet.json and engine.json. Nothing is priced here."""
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIE = 0.03
SHORT = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B", "muse_glimmer_30b": "Muse Glimmer", "qwen3_5_2b": "Qwen3.5-2B"}
GROUPS = (("experts", "expert products"), ("attn_hc|mlp_hc|final_hc", "mixing of residual streams"), ("state_fused|qk_gates|conv1d|gated_norm|chunk|qk_l2|state_store", "recurrent layers' own work"),
          ("indexer_s|indexer_t|indexer_c|^attention", "attention's products and softmax"), ("proj|lm_head|mlp|^gate_|router|shared|ple.key|ple.value", "dense products"))


FUSED = {"qk": "attention", "softmax": "attention", "pv": "attention", "kv_select": "attention", "attn_operand_convert": "attention", "out_gate": "o_proj", "mlp.act": "mlp.gate_up", "moe.shared.act": "moe.shared.gate_up",
         "router_topk": "router", "shared_gate_apply": "shared_gate"}
# Clocks of one array in RTL, by the page that has them: docs/results/array_rtl.md (its own loader, HBM with refresh) and docs/results/fixed_area.md (the last row of ports). Kind of operation: how many a step has.
RTL = {"base": {"experts.gate_up": 14492, "experts.gate_up.rest": 41855, "experts.down": 7369, "experts.down.rest": 21049, "in_proj_qkv": 16700},
       "tall": {"experts.gate_up": 14584, "experts.gate_up.rest": 41929, "experts.down": 7480, "experts.down.rest": 21141, "in_proj_qkv": 8604}, "ports": {"in_proj_qkv": 8460}}
CLOCK = 165.97620565e6


def kernel(name):
    """One name for an operation on both sides: the engine prices some neighbours as one kernel, and splits others."""
    name = re.sub(r"\.(gemm_epilogue|square_sum|bf16_product_\d+|norm)$", "", name)
    return FUSED.get(name, name)


def merged(kinds):
    out = {}
    for name, (ms, by) in kinds.items():
        k = out.setdefault(kernel(name), [0.0, "-", 0.0])
        k[0] += ms
        if ms > k[2]:
            k[1:] = by, ms
    return {n: (v[0], v[1]) for n, v in out.items()}


def say(ratio):
    return 0 if 1 - TIE < ratio < 1 + TIE else 1 if ratio > 1 else -1


def group(name):
    return next((g for pattern, g in GROUPS if re.search(pattern, name)), "the rest")


def points(sheet, engine, starts):
    """[(design, start, head, mapper, sheet's ratio, engine's ratio)] for every change priced on both sides."""
    out = []
    for key, e in engine.items():
        name, head, mapper = key.split(" | ")
        start = starts.get(name)
        if not start or start == name or name == "base":
            continue
        e0 = engine.get(f"{start} | {head} | {mapper}", {})
        s, s0 = sheet.get(f"{name} | {head}"), sheet.get(f"{start} | {head}")
        if "rate" in e and "rate" in e0 and s and s0:
            out.append((name, start, head, mapper, s["rate"] / s0["rate"], e["rate"] / e0["rate"], (s["mj"] / s0["mj"], e["mj"] / e0["mj"])))
    return out


def level(sheet, engine, pick):
    """Spreadsheet's tokens/s over the engine's."""
    return [sheet[k.rsplit(" | ", 1)[0]]["rate"] / e["rate"] for k, e in engine.items() if "rate" in e and pick(*k.split(" | "))]


def counts(rows, energy=False):
    pairs = [(say(1 / a[0]), say(1 / a[1])) for *_, a in rows] if energy else [(say(r[4]), say(r[5])) for r in rows]
    n = len(pairs)
    return n, sum(a == b for a, b in pairs), sum(a * b < 0 for a, b in pairs)


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" + "---:|" * (len(head) - 1))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def main(version="sheet"):
    """``version``: sheet, the frozen one, or fitted, the second."""
    import sheet_or_engine
    sheet, engine = (json.loads((HERE / f"{n}.json").read_text()) for n in (version, "engine"))
    starts = {n: v[0] for n, v in sheet_or_engine.designs().items()}
    rows = points(sheet, engine, starts)
    refused = Counter(v["refused"][:80] for v in engine.values() if "refused" in v)
    print(len(engine), "engine points;", dict(refused), "\n")

    print("LEVEL AND DIRECTION")
    heads = sorted({(r[2], r[3]) for r in rows}, key=lambda h: (h[1], list(SHORT).index(h[0].split()[0]), h[0].split()[1], int(h[0].split()[2])))
    out = []
    for h, m in heads:
        mine = [r for r in rows if (r[2], r[3]) == (h, m)]
        lv = level(sheet, engine, lambda n, hh, mm: (hh, mm) == (h, m))
        n, same, opposite = counts(mine)
        size = st.median(max(r[4] / r[5], r[5] / r[4]) for r in mine)
        model, phase, users = h.split()
        out.append((m, SHORT[model], "prompt" if phase == "prefill" else users, f"{st.median(lv):.2f}", f"{min(lv):.2f} to {max(lv):.2f}", f"{size:.3f}", f"{same} of {n}", opposite, "{1} of {0}".format(*counts(mine, True))))
    table(("Mapper", "Model", "Users", "Sheet / engine, median", "Range", "Gain, median factor apart", "Same direction", "Opposite", "Energy, same direction"), out)
    for label, keep in (("decode, analytic", lambda r: r[3] == "analytic" and "decode" in r[2]), ("decode, AccelForge", lambda r: r[3] != "analytic" and "decode" in r[2]), ("prompts, analytic", lambda r: r[3] == "analytic" and "prefill" in r[2]),
                        ("prompts, AccelForge", lambda r: r[3] != "analytic" and "prefill" in r[2]), ("splits of fixed_area", lambda r: not r[0].startswith(("A, ", "D, "))), ("HBM, bus, lanes, buffers", lambda r: r[0].startswith(("A, ", "D, "))),
                        ("blind model", lambda r: "qwen3_5" in r[2]), ("all", lambda r: True)):
        mine = [r for r in rows if keep(r)]
        if mine:
            print(label, "n, same, opposite:", counts(mine), "energy:", counts(mine, True))
    a = {(r[0], r[2]): say(r[5]) for r in rows if r[3] == "analytic"}
    b = {(r[0], r[2]): say(r[5]) for r in rows if r[3] != "analytic"}
    both = [k for k in a if k in b]
    print("the two mappers, against each other: n, same, opposite:", len(both), sum(a[k] == b[k] for k in both), sum(a[k] * b[k] < 0 for k in both), "\n")

    print("OPPOSITE")
    for r in rows:
        if say(r[4]) * say(r[5]) < 0:
            print(f"  {r[0]:45s} {r[2]:28s} {r[3]:10s} sheet {r[4]:.2f} engine {r[5]:.2f}")
    print("\nDIRECTIONS LOST, by design")
    lost = Counter(r[0] for r in rows if say(r[4]) != say(r[5]))
    print("  ", lost.most_common(25))

    blame = defaultdict(Counter)
    for name, start, h, m, a, b, _ in rows:
        if say(a) != say(b):
            shares = []
            for new, old in ((sheet[f"{name} | {h}"], sheet[f"{start} | {h}"]), (engine[f"{name} | {h} | {m}"], engine[f"{start} | {h} | {m}"])):
                change, whole = Counter(), sum(v[0] for v in old["kinds"].values())
                for sign, side in ((1, new), (-1, old)):
                    for op, (ms, _) in merged(side["kinds"]).items():
                        change[group(op)] += sign * ms / whole
                shares.append(change)
            blame[m][max({**shares[0], **shares[1]}, key=lambda g: abs(shares[1][g] - shares[0][g]))] += 1
    print("  the group of operations that parts most, for each lost direction:", {m: c.most_common() for m, c in blame.items()})
    clear = [r for r in rows if say(r[5])]
    print("  the engine calls", sum(say(r[5]) > 0 for r in rows), "faster,", sum(say(r[5]) < 0 for r in rows), "slower,", len(rows) - len(clear), "the same; of the lost ones", sum(say(r[4]) != say(r[5]) and 0 in (say(r[4]), say(r[5])) for r in rows), "are the same on one side,",
          sum(say(r[4]) != say(r[5]) and abs(math.log(r[4] / r[5])) < 0.03 for r in rows), "differ by under 3%; median size of the engine's clear changes", round(st.median(math.exp(abs(math.log(r[5]))) for r in clear), 3))
    far = sorted(rows, key=lambda r: -abs(math.log(r[4] / r[5])))
    print("  gains furthest apart:", [(r[0], r[2], r[3], round(r[4], 2), round(r[5], 2)) for r in far[:12]])

    print("\nWHERE THE TIME PARTS: ms, engine less sheet")
    for name in ("base", "4 lanes x2.5"):
        for m in ("analytic", "accelforge"):
            for h in dict.fromkeys(h for h, _ in heads):
                k = f"{name} | {h}"
                if "rate" not in engine.get(f"{k} | {m}", {}):
                    continue
                e, s = merged(engine[f"{k} | {m}"]["kinds"]), merged(sheet[k]["kinds"])
                g = defaultdict(lambda: [0.0, 0.0])
                for i, side in enumerate((s, e)):
                    for op, (ms, _) in side.items():
                        g[group(op)][i] += ms
                total = [sum(v[i] for v in g.values()) for i in (0, 1)]
                worst = sorted(e, key=lambda o: -abs(e[o][0] - s.get(o, [0])[0]))[:4]
                print(f"  {name:14s} {h:28s} {m:10s} {total[0]:9.2f} {total[1]:9.2f}  " + "; ".join(f"{x} {v[1] - v[0]:+.2f}" for x, v in sorted(g.items(), key=lambda q: -abs(q[1][1] - q[1][0]))[:4]) + "  || " + "; ".join(f"{o} {s.get(o, [0, '-'])[0]:.2f} {s.get(o, [0, '-'])[1]} -> {e[o][0]:.2f} {e[o][1]}" for o in worst))

    print("\nAGAINST RTL: clocks of one array, Qwen4-35B-A3B at 16 users")
    out = []
    for name, ops in RTL.items():
        for op, rtl in ops.items():
            h, times = "qwen4_35b_a3b decode 16", 30 if op.startswith("in_proj") else 40
            s = sheet[f"{name} | {h}"]["kinds"][op][0] * 1e-3 / times * CLOCK
            e = [engine.get(f"{name} | {h} | {m}", {}).get("kinds", {}).get(op, [math.nan])[0] * 1e-3 / times * CLOCK for m in ("analytic", "accelforge")]
            out.append((name, op, f"{rtl:,}", *(f"{x:,.0f} ({x / rtl - 1:+.1%})" for x in (s, *e))))
    table(("Split", "Operation", "RTL", "Spreadsheet", "Engine, analytic", "Engine, AccelForge"), out)

    print("\nTHE CHOICE: the sheet's best split of fixed_area, in the engine's own numbers, over the engine's best")
    for h, m in heads:
        names = [n for n in starts if not n.startswith(("A, ", "D, ", "library")) and "rate" in engine.get(f"{n} | {h} | {m}", {}) and f"{n} | {h}" in sheet]
        by_s, by_e = max(names, key=lambda n: sheet[f"{n} | {h}"]["rate"]), max(names, key=lambda n: engine[f"{n} | {h} | {m}"]["rate"])
        loss = engine[f"{by_s} | {h} | {m}"]["rate"] / engine[f"{by_e} | {h} | {m}"]["rate"]
        order = [(sheet[f"{x} | {h}"]["rate"] / sheet[f"{y} | {h}"]["rate"], engine[f"{x} | {h} | {m}"]["rate"] / engine[f"{y} | {h} | {m}"]["rate"]) for i, x in enumerate(names) for y in names[:i]]
        clear = [(math.log(p), math.log(q)) for p, q in order if say(q)]
        print(f"  {h:28s} {m:10s} sheet {by_s!r}, engine {by_e!r}: {loss:.3f}; pairs the engine puts 3% apart: {sum(p * q > 0 for p, q in clear)} of {len(clear)} in the same order")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])

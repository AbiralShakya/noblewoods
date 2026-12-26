"""What the block-time equation says about every design, from the priced 64x64 baseline alone.

A tile of R rows and C columns that serves M tokens holds an array for

    t = max(M,  R / r,  8 C M A / P)  clocks,        8 C M A / P = 128 M / R  when R C A = 32,768 multipliers and P = 2,048 bytes a clock

r: rows of weights loaded a clock. P: bytes a clock of the local SRAM. A: arrays. A product has K N / (R C A) tiles an array. So, against the baseline,

    array time   x  max(M, R/r) / (R C A)      over the same of 64, 64, 8, 8
    sums' time   x  1 / (R P)
    vector time  x  1 / lanes
    shared SRAM  x  1 / R                      where a product keeps its sums there (AccelForge does, on Qwen3-8B: it has 4,096 bytes a clock); else unchanged
    HBM, bus, and what no boundary explains: unchanged

and an operation takes the slowest of its boundaries. Nothing here has seen another design priced, with one exception that is written down: ``SUM_SHARE``."""
import os
import re
import sys

import study

# Tokens a tile serves. Dense products: every user (decode) or the whole prompt (prefill). Experts: the mean of each group the engine forms with 8 of 256 experts a token.
EXPERTS = {1: (1, 1), 16: (2, 1), 64: (3, 2)}
# Share of attention's local SRAM traffic that is partial sums; the rest is keys, values and scores, and does not fall with R. From the outside audit's ledger of the 128x64 chip
# (attention 6.18 to 5.69 ms at 16 users), so that chip's attention is not a prediction.
SUM_SHARE = 0.185


def tokens(name, phase, batch):
    if re.search(r"attention|indexer_scores", name):
        return 1 if phase == "decode" else study.CONTEXT
    if "experts." in name:
        first, rest = EXPERTS[batch] if phase == "decode" else (128, 128)
        return rest if name.endswith(".rest") else first
    return batch if phase == "decode" else study.CONTEXT


def scales(d, name, phase, batch, sums_in_shared=False):
    rows, columns, arrays, load, ports, vector = (d.get(k, v) for k, v in (("rows", 64), ("columns", 64), ("arrays", 8), ("load", 8), ("ports", 256), ("vector", 8)))
    m = tokens(name, phase, batch)
    array = max(m, rows / load) / (rows * columns * arrays) / (max(m, 8) / 32768)
    share = SUM_SHARE if name.startswith("attention") else 1.0
    return {"compute:mxu": array, "logic_ingress:mxu": array, "memory:local": (share * 64 / rows + 1 - share) * 256 / ports, "compute:vpu": 8 / vector, "vector_dependency": 1.0,
            "memory:sram": 64 / rows if sums_in_shared else 1.0}


def step(base, d, phase, batch):
    """Predicted seconds of a step and of each kind of operation, from the baseline's ledger."""
    out = {}
    for name, o in base["kinds_of_op"].items():
        terms = {k: v for k, v in o["terms_s"].items() if k != "memory_completion"}
        late = o["time_s"] - max(terms.values(), default=0.0)
        by = scales(d, name, phase, batch, "mxu" in o["units"] and terms.get("memory:sram", 0.0) > 0.5 * o["time_s"])
        out[name] = late + max((v * by.get(k, 1.0) for k, v in terms.items()), default=0.0)
    return sum(out.values()), out


DESIGNS = {
    "base": {},
    "ports": dict(ports=512),
    "loader": dict(load=16, shared=15),
    "tall, old loader": dict(rows=128, arrays=4),
    "tall": dict(rows=128, arrays=4, load=16),
    "tall + ports": dict(rows=128, arrays=4, load=16, ports=512),
    "less shared": dict(shared=2),
    "more local": dict(local=4, shared=14),
    "more local + its ports": dict(local=4, shared=14, ports=1024),
    "more arrays": dict(arrays=11, shared=2),
    "more arrays + ports": dict(arrays=11, shared=2, ports=512),
    "more lanes": dict(vector=16, shared=2),
    "five tall": dict(rows=128, arrays=5, load=16, shared=2),
    "ports + lanes": dict(ports=512, vector=16, shared=2),
    "ports + 10 arrays + 1.5 lanes": dict(arrays=10, ports=512, vector=12, shared=2),
    "five tall + ports + 1.5 lanes": dict(rows=128, arrays=5, load=16, shared=2, ports=512, vector=12),
}

# From the published chip to the split the rule ranks first for the hybrid model among 64x64 arrays, one change at a time, then the last design with each change taken back.
FULL = dict(ports=1024, load=16, vector=20, local=4, shared=2)
PATH = {
    "1 ports": dict(ports=512),
    "2 shared SRAM to 2 MiB": dict(ports=512, shared=2),
    "3 loader, 16 rows": dict(ports=512, shared=2, load=16),
    "4 lanes x2.5": dict(ports=512, shared=2, load=16, vector=20),
    "5 local SRAM to 4 MiB": dict(ports=512, shared=2, load=16, vector=20, local=4),
    "6 its ports too": FULL,
    "full, old ports": {**FULL, "ports": 256},
    "full, old loader": {**FULL, "load": 8},
    "full, old lanes": {**FULL, "vector": 8},
}
# The rule's first choice for other mixes of work.
OTHERS = {
    "8 of 128x32, 32 rows, lanes x2.5": dict(rows=128, columns=32, arrays=8, load=32, ports=1024, local=4, shared=2, vector=20),
    "8 of 128x32, 32 rows, lanes x1.5": dict(rows=128, columns=32, arrays=8, load=32, ports=1024, local=4, shared=2, vector=12),
    "5 of 128x64, 32 rows, lanes x0.75": dict(rows=128, columns=64, arrays=5, load=32, ports=512, shared=2, vector=6),
    "10 of 128x32, 16 rows": dict(rows=128, columns=32, arrays=10, load=16, ports=1024, local=4, shared=2),
}
# Where the ports stop being worth it: a share of the added ports lost to wiring or to conflicts. And how many separate sums each shape needs.
LIMITS = {
    "ports, a quarter": dict(ports=320), "ports, half": dict(ports=384), "ports, three quarters": dict(ports=448),
    **{f"{n}, {k} sum{'s' * (k > 1)}": {**DESIGNS[n], "sums": k} for n in ("base", "ports", "tall") for k in (1, 2)},
}
# Eleven arrays on eight regions lose to eight. One region an array instead (added after that miss).
REGIONS = {
    "more arrays, a region each": dict(arrays=11, shared=2, regions=11),
    "more arrays + ports, a region each": dict(arrays=11, shared=2, ports=512, regions=11),
    "ports + 10 arrays + 1.5 lanes, a region each": dict(arrays=10, ports=512, vector=12, shared=2, regions=10),
}
# The same three chips timed in one library with every cost of docs/results/one_corner.md paid. Tiles, or the 64x64 chip does not fit.
_CORNER = dict(corner="library_deeper", weight_load="dot_tiles", sram_cell="wide", hbm_phy="soi32", hbm_standby="per_channel")
CORNER = {
    "library corner: base": dict(shared=15, **_CORNER),
    "library corner: ports": dict(shared=15, ports=512, **_CORNER),
    "library corner: tall": dict(rows=128, arrays=4, load=16, shared=15, **_CORNER),
}
# Why the "loader" chip loses on a prompt with AccelForge: its loader, or its 15 MiB? One of the two at a time.
ODD = {
    "old loader, 15 MiB shared": dict(shared=15),
    "16 rows, 14 MiB shared": dict(load=16, shared=14),
    "16 rows, 8 MiB shared": dict(load=16, shared=8),
}
SETS = {"designs": DESIGNS, "path": PATH, "others": OTHERS, "limits": LIMITS, "regions": REGIONS, "corner": CORNER, "odd": ODD}


def main():
    for mapper in (None, "analytic"):
        print(f"\n### Mapper: {mapper or 'accelforge'}\n")
        heads = [(m, p, b) for m in study.MODELS for p, b in study.POINTS if p == os.environ.get("ONLY", p)]
        if mapper is None and os.environ.get("ONLY") == "prefill":          # the dense models take minutes and gigabytes with AccelForge
            heads = [h for h in heads if h[0] == "qwen4_35b_a3b"]
        print("| Design | " + " | ".join(f"{study.MODELS[m].split(' ')[0]}, {'prefill' if p == 'prefill' else b}" for m, p, b in heads) + " |\n|---|" + "---:|" * len(heads))
        base = {h: study.point((study.design(mapper=mapper), *h)) for h in heads}
        for name, d in {'base': {}, **SETS[sys.argv[1] if len(sys.argv) > 1 else 'designs']}.items():
            cells = []
            for m, p, b in heads:
                r = base[m, p, b]
                if "refused" in r:
                    cells.append("refused")
                    continue
                now = r["step_s"] / step(r, d, p, b)[0]
                cells.append(f"{r['tokens'] / r['step_s']:.1f} tok/s" if name == "base" else f"{now:.3f}")
            print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

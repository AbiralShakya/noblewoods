"""FLOPs, bytes and element operations of each token mixer as formulas, checked against VLSR's own counts, and where each sits on three rooflines.
python intensity.py [--figure OUT.png]     (a few seconds)

One layer, one token of one user, S tokens of context, B users, 2,048 wide, bf16 weights and cache, fp32 state. Per token:
    F  FLOP of matrix products = 2 W + f S'       W: weights of the layer's projections
    M  bytes                   = 2 W / B + m S' + s
    E  element operations      = e S' + c         (a fused multiply-add counts 2, any other kind 1)
S' is the number of tokens a query really reads. Classic roofline: FLOP/s <= min(P, BW F/M). The missing limit: FLOP/s <= P_v F/E.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
d = 2048


def attention(h, k, w, gate=True, window=None):
    """h query heads, k key-value heads, width w. Projections: q (and gate), k, v, out."""
    def cost(S):
        n = min(S, window or S)
        return d * (h * w * (2 if gate else 1) + 2 * k * w + h * w), 4 * h * w * n, 2 * 2 * k * w * n, 7 * h * n
    return cost


def latent(h, r, rope, q, v, rq, index=None):
    """Latent attention: every head scores the whole latent row (r + rope) and mixes r values. index = (heads, width, kept)."""
    def cost(S):
        n = min(S, index[2]) if index else S
        W = d * rq + rq * h * (q + rope) + d * (r + rope) + h * v * d + h * r * (q + v)      # the last term: absorbing k_b and v_b
        f, m, e = 2 * h * (2 * r + rope) * n, 2 * (r + rope) * n, 7 * h * n
        if index:
            hi, wi, _ = index
            W += rq * hi * wi + d * wi + d * hi
            f, m, e = f + 2 * hi * wi * S, m + 2 * wi * S, e + (3 * hi + 1) * S
        return W, f, m, e
    return cost


def delta(h, k, v):
    """Gated DeltaNet and Kimi Delta Attention: decay, read by k, write, read by q: one multiply and three multiply-adds a state cell."""
    return lambda S: (d * (2 * h * k + h * v + h * v + 2 * h + h * v), 0, 2 * 4 * h * k * v, 7 * h * k * v)


def mamba2(h, p, n):
    """Mamba-2: one multiply and two multiply-adds a cell, the 5NP of the Mamba-3 paper's Table 2."""
    return lambda S: (d * (2 * h * p + 2 * n + h + h * p), 0, 2 * 4 * h * p * n, 5 * h * p * n)


MIXERS = {"gqa": ("GQA", attention(8, 2, 256)), "mla": ("MLA", latent(16, 512, 64, 128, 128, 1408)), "dsa": ("DSA", latent(16, 512, 64, 128, 128, 1128, (8, 128, 2048))),
          "window": ("Sliding window, 1,024", attention(8, 2, 256, window=1024)), "gdn": ("Gated DeltaNet", delta(11, 128, 128)), "kda": ("KDA", delta(11, 128, 128)), "mamba2": ("Mamba-2", mamba2(36, 64, 128))}
# matrix TFLOP/s, bytes TB/s, element TFLOP/s (fp32 multiply-adds), exponentials T/s. A100, H100: the presets. nw45_vlsr: book_draft/rooflines.md.
CHIPS = {"A100": (312.0, 2.039, 19.5, 2.44), "H100": (989.0, 3.35, 66.9, 4.18), "nw45_vlsr": (20.9, 4.08, 0.65, None)}


def terms(key, S, B, passes=1):
    """F, M, E per token. A looped model runs the layer ``passes`` times and reads its weights each time: all three scale, no ratio moves."""
    W, f, m, e = MIXERS[key][1](S)
    return passes * (2 * W + f), passes * (2 * W / B + m), passes * e


def check():
    table = json.loads((REPO / "vlsr/stack/steps/_model_ops.json").read_text())
    print("formula / VLSR's count - 1, worst over 1k to 128k tokens (element operations leave out norms, gates and the short convolution)")
    for key, row in table["mixers"].items():
        worst = [0.0, 0.0, 0.0]
        for i, S in enumerate(table["mixer_lengths"]):
            W, f, m, e = MIXERS[key][1](S)
            mine = (2 * W + f, m, e)
            theirs = [v[i] if isinstance(v, list) else v for v in (row["flops"], row["context_bytes"], row["elements"])]
            worst = [max(w, a / b - 1, key=abs) for w, a, b in zip(worst, mine, theirs)]
        print(f"  {key:7s} FLOP {worst[0]:+.1%}   context or state bytes {worst[1]:+.1%}   element operations {worst[2]:+.1%}")


def main():
    check()
    print("\nmixer                    S     B | FLOP/B  FLOP per element op | " + " | ".join(f"{c}: classic says, with the element limit" for c in CHIPS))
    for key in MIXERS:
        for S, B in ((1024, 1), (4096, 1), (4096, 16), (4096, 128), (32768, 16), (32768, 128)):
            F, M, E = terms(key, S, B)
            cells = []
            for P, BW, V, _ in CHIPS.values():
                t = {"matrix": F / P, "bytes": M / BW, "elements": E / V}
                classic = max(("matrix", "bytes"), key=t.get)
                real = max(t, key=t.get)
                cells.append(f"{classic}" + (f" -> {real} x{t[real] / t[classic]:.1f}" if real != classic else ""))
            print(f"{MIXERS[key][0]:22s} {S:6d} {B:4d} | {F / M:6.2f}  {F / E:8.0f} | " + " | ".join(cells))
    F1, _, E1 = terms("gqa", 1024, 1)
    print(f"\nAt one user and 1,024 tokens Gated DeltaNet does {terms('gdn', 1024, 1)[2] / E1:.0f} times GQA's element operations at {terms('gdn', 1024, 1)[0] / terms('gdn', 1024, 1)[1]:.2f} against {F1 / terms('gqa', 1024, 1)[1]:.2f} FLOP per byte")
    print("Largest FLOP per byte any batch can reach (B to infinity):", {k: round(terms(k, 32768, 1e12)[0] / terms(k, 32768, 1e12)[1], 1) for k in MIXERS})


def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ink, soft, grid = "#1f1f1e", "#6b6a66", "#e6e5e0"
    shown = {"gqa": ("#257de0", "o", "GQA"), "mla": ("#f47230", "s", "MLA"), "gdn": ("#00b894", "^", "Gated DeltaNet")}
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7), sharex="row", sharey="col")
    fig.patch.set_facecolor("white")
    for col, (chip, (P, BW, V, _)) in enumerate(CHIPS.items()):
        for row, (rate, label) in enumerate(((BW, "FLOP per byte"), (V, "FLOP per element operation"))):
            ax = axes[row][col]
            lo, hi = (0.5, 400) if row == 0 else (8, 3000)
            xs = [lo * (hi / lo) ** (i / 200) for i in range(201)]
            ax.plot(xs, [min(P, rate * x) for x in xs], color=ink, lw=2, zorder=1)
            for key, (color, mark, name) in shown.items():
                pts = []
                for S, B in ((4096, 1), (4096, 16), (4096, 128)):
                    F, M, E = terms(key, S, B)
                    pts.append((F / M if row == 0 else F / E, min(P, BW * F / M, V * F / E)))
                ax.plot(*zip(*pts), color=color, lw=1.2, zorder=2)
                ax.scatter(*zip(*pts), color=color, marker=mark, s=64, edgecolor="white", linewidth=1.2, zorder=3, label=name)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_xlabel(label, color=soft)
            ax.grid(True, color=grid, lw=0.6); ax.set_axisbelow(True)
            ax.tick_params(colors=soft, which="both", length=0)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            if col == 2:
                ax.set_yticks([2, 5, 10, 20])
            for side in ax.spines.values():
                side.set_visible(False)
            if row == 0:
                ax.set_title(chip, color=ink, fontsize=11, loc="left")
            if col == 0:
                ax.set_ylabel("Attainable TFLOP/s, one layer's mixer", color=soft)
    axes[0][0].legend(frameon=False, loc="lower right", labelcolor=ink, fontsize=9)
    fig.text(0.01, 0.005, "Decode at 4,096 tokens; the three points of a mixer are 1, 16 and 128 users, left to right in the top row and upward below it. Height is the lowest of the three limits:\n"
             "matrix arithmetic, bytes, element operations. A point under the black line is held by a limit that its plot does not show.", color=soft, fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
    if "--figure" in sys.argv:
        figure(sys.argv[sys.argv.index("--figure") + 1])

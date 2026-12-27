"""The drawing of docs/results/two_sides.md: two dies and their stacks to one scale, shaded by the share of upward metal the bus uses. python repro/two_sides/draw.py"""
from __future__ import annotations

from pathlib import Path

import wires as w

ROOT = Path(__file__).resolve().parents[2]
S, DEEP = 13.0, 11.0                             # px a mm; a stack's other side, mm
INK, SOFT, LINE = "#1f2328", "#59636e", "#8c959f"


def shade(u):
    """0 to half of the tracks: white to purple."""
    t = min(u / 0.5, 1.0)
    a, b = (255, 255, 255), (104, 66, 168)
    return "#%02x%02x%02x" % tuple(round(p + (q - p) * t) for p, q in zip(a, b))


def smooth(r, height, reach=1.25):
    """The use of each tile averaged with its mirror image top to bottom and over 2.5 mm: many routings are equally short, and the program returns one."""
    import numpy as np
    u = np.array(r["use"]["up"])
    u = (u + u[::-1]) / 2
    xs, ys = np.array(r["xs"]), np.array(r["ys"])
    X, Y, dx = (xs[1:] + xs[:-1]) / 2, ys[1:-1], np.diff(xs)
    out = np.zeros_like(u)
    for j in range(len(Y)):
        for i in range(len(X)):
            wide = dx * (abs(X - X[i]) <= reach)
            tall = (abs(Y - Y[j]) <= reach) if w.depth(45) < Y[j] < height - w.depth(45) else (Y == Y[j])
            out[j, i] = (u * wide * tall[:, None]).sum() / (wide.sum() * tall.sum())
    return out.tolist()


def panel(k, r, x0, y0, title, notes, names):
    W, H = k["width"], k["height"]
    X, Y = lambda x: x0 + x * S, lambda y: y0 + (H - y) * S
    box = lambda x, y, X1, Y1, **a: f'<rect x="{X(x):.1f}" y="{Y(Y1):.1f}" width="{(X1 - x) * S:.1f}" height="{(Y1 - y) * S:.1f}" ' + " ".join(f'{q.replace("_", "-")}="{v}"' for q, v in a.items()) + "/>"
    text = lambda x, y, s, size=12, fill=INK, anchor="middle", weight="normal": f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
    out = []
    xs, ys = r["xs"], r["ys"]
    for j, row in enumerate(r["use"]["up"]):
        lo, hi = (ys[j] + ys[j + 1]) / 2 if j else 0.0, (ys[j + 1] + ys[j + 2]) / 2 if j < len(r["use"]["up"]) - 1 else H
        for i, u in enumerate(row):
            if u > 0.004:
                out.append(box(xs[i], lo, xs[i + 1], hi, fill=shade(u)))
    for n, a in enumerate(k["arrays"]):
        out.append(box(*a, fill="none", stroke=LINE, stroke_width=1))
    deep = w.depth(k.get("node", 45))
    for side, left in k["stacks"]:
        y = (0.0, deep) if side == "bottom" else (H - deep, H)
        out.append(box(left, y[0], left + w.STACK, y[1], fill="none", stroke=INK, stroke_width=1.5, stroke_dasharray="5 3"))
        y = (-DEEP - 0.5, -0.5) if side == "bottom" else (H + 0.5, H + 0.5 + DEEP)
        out.append(box(left, y[0], left + w.STACK, y[1], fill="#eef1f4", stroke=LINE, stroke_width=1))
        out.append(text(X(left + w.STACK / 2), Y(sum(y) / 2) - 2, "HBM4 stack"))
        out.append(text(X(left + w.STACK / 2), Y(sum(y) / 2) + 14, "12.8 x 11 mm", 11, SOFT))
    out.append(box(0, 0, W, H, fill="none", stroke=INK, stroke_width=2))
    for (x, y), s in names:
        out.append(text(X(x), Y(y) + 4, s, 11))
    top = Y(H + 0.5 + DEEP) - 14
    out.append(text(x0, top - 18, title, 14, INK, "start", "bold"))
    out.append(text(x0, top, f"die {W:g} x {H:g} mm", 12, SOFT, "start"))
    for n, s in enumerate(notes):
        out.append(text(x0, Y(-DEEP - 0.5) + 22 + 17 * n, s, 12, INK, "start"))
    return out


def main():
    c = w.cases()
    a, b = c["45 nm, 32.3 x 26.0, two sides"], c["7 nm, 202, two sides"]
    ra, rb = w.solve(**a, step=0.5), w.solve(**b, step=0.5)
    ra["use"]["up"] = smooth(ra, 26.0)
    y0 = 70 + 11.5 * S
    x2 = 30 + 32.3 * S + 60
    dy = (26.0 - 14.2) / 2 * S
    middle = a["arrays"][:5] + a["arrays"][5:]
    names = [(((q[0] + q[2]) / 2, (q[1] + q[3]) / 2), "array") for q in middle]
    slot = w.slots(32.3, 26.0, (4, 4, 4), (w.depth(45),) * 2)[5]
    names.append((((slot[0] + slot[2]) / 2, (slot[1] + slot[3]) / 2), "no array"))
    body = panel(a, ra, 30, y0, "45 nm: the second side is mostly not there", [f"{ra['wires']:,.0f} wires from two stacks. Half the metal of both", "32.3 mm sides would be 60,560. The stacks cover 40%", "of each side, and all wires start there (dashed).", "Shading averaged over 2.5 mm."], names)
    body += panel(b, rb, x2, y0 + dy, "7 nm: it is there", [f"{rb['wires']:,.0f} wires: half the metal", "of both sides, the whole way", "through. 16 arrays."], [])
    width, height = round(x2 + 14.2 * S + 60), round(y0 + 26 * S + 11.5 * S + 96)
    lx, ly = x2, height - 58
    key = [f'<rect x="{lx + 18 * n:.0f}" y="{ly}" width="18" height="12" fill="{shade(n / 20)}" stroke="{LINE}" stroke-width="0.5"/>' for n in range(11)]
    key += [f'<text x="{lx}" y="{ly - 6}" font-size="11" fill="{INK}">share of the vertical tracks that carry the bus</text>', f'<text x="{lx}" y="{ly + 26}" font-size="11" fill="{SOFT}">0</text>',
            f'<text x="{lx + 198}" y="{ly + 26}" font-size="11" fill="{SOFT}" text-anchor="end">50%, the limit</text>']
    key += [f'<path d="M{30} {height - 14} h{5 * S}" stroke="{INK}" stroke-width="2"/>', f'<text x="{30 + 5 * S + 8}" y="{height - 10}" font-size="11" fill="{INK}">5 mm, both dies</text>']
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Helvetica, Arial, sans-serif"><title>Bus wires from two HBM4 stacks on a printed 45 nm die and on a 202 mm2 die at 7 nm, to scale</title><rect width="100%" height="100%" fill="white"/>' + "\n".join(body + key) + "</svg>\n"
    (ROOT / "docs/results/two_sides.svg").write_text(svg)


if __name__ == "__main__":
    main()

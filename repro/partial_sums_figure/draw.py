"""docs/images/partial_sums.svg: a tile of a dense product with 32 and 64 partial-sum ports an array, and the speeds of docs/results/fair_baseline.md at 16 users.

    python repro/partial_sums_figure/draw.py"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INK, MID, LINE, HOT, REST = "#1c1c1f", "#6b6b74", "#c9c9cf", "#6b3fa0", "#c4c4cb"


def text(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def box(x, y, w, h, fill, stroke="none"):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}"/>'


def line(x1, y1, x2, y2, stroke=INK, dash=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"


def speeds():
    """The 16-user rows of the page's own table."""
    page, model, out = (ROOT / "docs/results/fair_baseline.md").read_text(), None, []
    for row in re.findall(r"^\|(.+)\|$", page.split("<!-- table:pair -->")[1].split("<!-- end -->")[0], re.M):
        cell = [c.strip(" *") for c in row.split("|")]
        model = cell[0] or model
        if cell[1] == "16":
            out.append((model, float(cell[2]), float(cell[3]), cell[4]))
    return out


def main():
    b, left, px = [], 190, 9.4
    b.append(text(20, 26, "One tile of a dense layer, 16 users, in clocks", 14, weight=600))
    for y, ports, times in ((52, 32, (16, 8, 32)), (150, 64, (16, 8, 16))):
        slow = max(times)
        b += [text(20, y + 13, f"{ports} ports an array", 13, weight=600), text(20, y + 31, f"a tile every {slow} clocks", 12, MID)]
        for k, (name, t) in enumerate(zip(("multiply", "load weights", "move the sums"), times)):
            yy, hot = y + 23 * k, t == slow
            if k == 0 and t < slow:
                b += [box(left + 40 + t * px, yy, (slow - t) * px, 16, "url(#idle)", LINE)]
            b += [box(left + 40, yy, t * px, 16, HOT if hot else REST), text(left + 33, yy + 12.5, name, 12, INK if hot else MID, "end"),
                  text(left + 40 + (slow if k == 0 else t) * px + 6, yy + 12.5, f"{t}" + (f", then idle {slow - t}" if k == 0 and t < slow else ""), 12, HOT if hot else MID, weight=600 if hot else 400)]
        b.append(line(left + 40 + slow * px, y - 5, left + 40 + slow * px, y + 68, HOT, "3 3"))
    b.append(line(left + 40, 236, left + 40 + 32 * px, 236))
    for c in range(0, 33, 8):
        b += [line(left + 40 + c * px, 236, left + 40 + c * px, 241), text(left + 40 + c * px, 256, c, 12, anchor="middle")]
    x0, scale = 790, 0.52
    b.append(text(670, 26, "The whole step, simulated, in tokens a second", 14, weight=600))
    for k, (model, plain, ports, times) in enumerate(speeds()):
        y = 52 + 68 * k
        b += [text(x0 - 10, y + 24, model.replace(" 30B", ""), 13, anchor="end"), box(x0, y, plain * scale, 17, REST), box(x0, y + 20, ports * scale, 17, HOT),
              text(x0 + plain * scale + 6, y + 13, f"{plain:.0f}", 12, MID), text(x0 + ports * scale + 6, y + 33, f"{ports:.0f}, {times} times", 12, HOT, weight=600)]
    b += [box(x0, 246, 11, 11, REST), text(x0 + 17, 256, "32 ports", 12, MID), box(x0 + 84, 246, 11, 11, HOT), text(x0 + 101, 256, "64 ports, the same 835 mm²", 12, MID)]
    defs = f'<defs><pattern id="idle" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#a5a5ad"/></pattern></defs>'
    (ROOT / "docs/images/partial_sums.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 276" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">{defs}{box(0, 0, 1120, 276, "#ffffff")}{"".join(b)}</svg>\n')


if __name__ == "__main__":
    main()

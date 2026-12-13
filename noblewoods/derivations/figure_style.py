"""Shared look of the derivation figures: fixed categorical order, recessive grid, SVG output that is byte-stable
for the same data and matplotlib version (hash salt fixed, no date)."""
from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path

# Categorical slots in fixed order (blue, orange, aqua, yellow), text and grid inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


@contextmanager
def style():
    import matplotlib

    # Other studies and callers can set global typography, DPI and layout policy.
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update({
            "svg.hashsalt": "noblewoods-derivations", "svg.fonttype": "none", "font.size": 9, "axes.titlesize": 10,
            "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
            "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.markersize": 7,
            "legend.frameon": False})
        yield

def subplots(*args, figsize, **kwargs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure, figure.subplots(*args, **kwargs)


def save(fig, name: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.svg"

    fig.savefig(p, format="svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    svg = p.read_text(encoding="utf-8")
    # Matplotlib hashes the unrounded clip geometry, which can differ across processes.
    clip_ids = dict.fromkeys(re.findall(r'<clipPath id="(p[0-9a-f]+)"', svg))
    stable_ids = {key: f"clip{index}" for index, key in enumerate(clip_ids)}
    svg = re.sub(r'(?<=id=")p[0-9a-f]+|(?<=url\(#)p[0-9a-f]+',
                 lambda match: stable_ids.get(match[0], match[0]), svg)
    p.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
    return p

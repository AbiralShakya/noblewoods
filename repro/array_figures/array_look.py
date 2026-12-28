"""What the drawings of this folder share: one accent with greys, type that can be read at 700 pixels, files that come out the same twice."""
import io
import json
import lzma
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1] / "docs/figures"
ACCENT, TINT, INK, DARK, MID, LIGHT, PALE = "#6b3fa0", "#c3b1da", "#191919", "#555555", "#8f8f8f", "#d2d2d2", "#ececec"
WIDE = 7.0                                      # inches: 700 pixels at 100 a inch, so 8 points are 11 pixels


def start():
    matplotlib.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": DARK,
                         "axes.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK, "svg.hashsalt": "vlsr", "svg.fonttype": "none", "legend.frameon": False, "hatch.linewidth": 0.6})
    return plt


def save(fig, name, out=None, dpi=200):
    """docs/figures/NAME, or the same name in the folder ``out``."""
    path = Path(out or FIGURES) / name
    if name.endswith(".svg"):
        fig.savefig(path, metadata={"Date": None, "Creator": None})
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    else:
        fig.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    print(path)
    return path


def packed(name):
    """A data/*.npz.xz as a dictionary, its ``about`` as JSON."""
    d = dict(np.load(io.BytesIO(lzma.decompress((HERE / "data" / name).read_bytes()))))
    return {**d, "about": json.loads(str(d["about"]))}


def slice_of(name):
    """A routed slice: about, boxes (x, y, width, part) in um and sum wires (kind, metal, x0, y0, x1, y1) in um."""
    d = packed(f"slice_{name}.npz.xz")
    a = d["about"]
    y = np.repeat(d["rows"], d["cells_in_row"]) * a["row_um"] / 2
    starts = np.repeat(np.cumsum(d["cells_in_row"]) - d["cells_in_row"], d["cells_in_row"])
    run = np.cumsum(d["step"].astype(np.int64))
    x = (run - (run[starts] - d["step"][starts])) * a["site_um"]
    at = np.cumsum(d["wire_from"], axis=0) / 10
    wires = np.column_stack([d["wire_kind"], d["wire_metal"], at, at + d["wire_size"] / 10])
    return a, np.column_stack([x, y, d["width"] * a["site_um"], d["part"]]), wires

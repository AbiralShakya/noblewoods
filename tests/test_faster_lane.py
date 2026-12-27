"""docs/results/faster_lane.md shows the stored run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_page_shows_the_stored_run():
    page = (ROOT / "docs/results/faster_lane.md").read_text()
    g = {(r["chip"], r["corner"], r["users"]): r for r in json.loads((ROOT / "repro/faster_lane/rows.json").read_text())}
    for users in (1, 16, 64):
        for corner in ("library", "library_deeper"):
            b, d = (g[c, corner, users]["tokens_per_s"] for c in ("baseline", "split, 2x lanes"))
            line = [x.replace("*", "").split("|")[3:6] for x in page.splitlines() if f"{b:.1f}" in x and f"{d:.1f}" in x]
            assert [float(v) for v in line[0]] == [round(b, 1), round(d, 1), round(d / b, 2)]
    assert not g["split", "library_deeper", 16]["fits"] and g["split, 2x lanes", "library_deeper", 16]["fits"]

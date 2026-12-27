"""The scores against real hardware that README.md quotes: writes repro/front_page_scores.json from the stored predictions and measurements. A second; runs no engine.

    python repro/front_page_scores.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "a100_published")]
import a100_changes as ours  # noqa: E402
import judge  # noqa: E402


def own(rows, who="vlsr"):
    median, worst = ours.error(rows, who)
    return {"changes": len(rows), "median_percent": median, "worst_percent": worst}


def published(folder, column):
    rows = judge.load(folder=folder)
    median, worst, near, right, judged = judge.score(rows, column)
    return {"changes": len(rows), "answered": sum(r[3] is not None for r in rows), "median_percent": 100 * (median - 1), "worst_times": worst, "within_1.25": near, "wrong_way": judged - right}


def main():
    train = ours.training()
    counted = [r for r in train if r["count"]]
    model = next(r for r in counted if r["edit"] == "another model" and r["part"] == "forward")
    out = {"kind": "measurement against prediction", "training": own(train), "training, counting operations": own(counted, "count"), "serving, held out": own(ours.serving("held-out")),
           "serving, first attempt": own(ours.serving("calibration")), "another model, forward": {k: model[k] for k in ("measured", "vlsr", "count")},
           **{f"{name}, {who}": published(folder, column) for name, folder in (("published", judge.HERE), ("published, second set", judge.SECOND)) for who, column in (("vlsr", 3), ("roofline", 4))}}
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""The baseline and the split at the library's slow corner, with today's pipelines and with one more register in the slow blocks (docs/results/faster_lane.md).

    python repro/faster_lane/run.py        about two minutes; writes rows.json. A simulation; no chip exists."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro/fixed_area")]
CHIPS = {"baseline": {"shared": 2}, "split": {"ports": 512, "load": 16, "vector": 20, "shared": 2}, "split, 2x lanes": {"ports": 512, "load": 16, "vector": 16, "shared": 2}}
CORNERS = ("slow", "library", "library_deeper")
USERS = (1, 16, 64)


def one(job):
    import study
    chip, corner, users = job
    spec = study.design(**CHIPS[chip], **({} if corner == "slow" else {"corner": corner}))
    area = study.area(spec)
    row = {"chip": chip, "corner": corner, "users": users, "area_mm2": area.get("used"), "fits": "error" not in area}
    found = study.point((spec, "qwen4_35b_a3b", "decode", users))
    if "refused" in found:
        return {**row, "refused": found["refused"][:200]}
    return {**row, "tokens_per_s": users / found["step_s"], "mj_per_token": 1e3 * found["energy_j"] / users if "energy_j" in found else None}


def main(users=USERS):
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, [(c, k, u) for c in CHIPS for k in CORNERS for u in users]))
    (HERE / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r)
    return rows


if __name__ == "__main__":
    main(tuple(int(u) for u in sys.argv[1].split(",")) if sys.argv[1:] else USERS)

"""Chips the book names that no bundle holds, priced again: writes repro/book_variants.json. A simulation each; about 6 minutes on 2 cores, less where fixed_area/run.py has priced the point.

    python repro/book_variants.py [--workers 2]"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro" / "fixed_area"))
import study  # noqa: E402

V2 = yaml.safe_load((ROOT / "examples/chips/nw45_vlsr2.yaml").read_text())
V2["options"] = {**(V2.get("options") or {}), "mapper": "analytic"}
CHIPS = {"half the loader": study.design(load=4), "one vector bank an array": study.design(vector=1), "32 of 32x32": study.design(rows=32, columns=32, arrays=32), "16 of 64x32": study.design(rows=64, columns=32, arrays=16),
         "1 of 256x128, 16 rows": study.design(rows=256, columns=128, arrays=1, load=16), "2 MiB of shared SRAM": study.design(shared=2), "base, analytic mapper": study.design(mapper="analytic"), "v2, analytic mapper": V2}


def go(job):
    name, users = job
    r = study.point((CHIPS[name], "qwen4_35b_a3b", "decode", users))
    return f"{name}|{users}", {"refused": r["refused"]} if "refused" in r else {"tokens_per_s": r["tokens"] / r["step_s"], "mj_per_token": 1e3 * r["energy_j"] / r["tokens"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=2)
    with ProcessPoolExecutor(p.parse_args().workers) as pool:
        found = dict(pool.map(go, [(n, u) for u in (16, 1) for n in CHIPS]))
    Path(__file__).with_suffix(".json").write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    for k, v in sorted(found.items()):
        print(k, v)

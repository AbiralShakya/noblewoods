"""Pre-fetch the model catalog's Hub configs into a local cache so offline runs resolve Hub ids.

    python tools/seed_model_cache.py [CACHE_DIR]

Every model in data/models/catalog.json is resolved at its pinned commit through the same loader the
evaluator uses (so the cache holds exactly the files a run reads, plus the record of files the commit
lacks), and the repository's ``main`` ref is pointed at that commit. With ``VLSR_HF_CACHE`` set to
CACHE_DIR and ``HF_HUB_OFFLINE=1``, ``workload.model: Qwen/Qwen3-8B`` then runs without network access.
A repository the Hub refuses (gated, removed) falls back to the bundled config.json, which is listed.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    cache = Path(argv[1] if len(argv) > 1 else os.environ.get(
        "VLSR_HF_CACHE", Path.home() / ".cache" / "vlsr" / "hf")).resolve()
    os.environ["VLSR_HF_CACHE"] = str(cache)
    os.environ.pop("HF_HUB_OFFLINE", None)
    # Last, so that an installed vlsr is the one used and the checkout only stands in when there is none.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from vlsr._resources import resource_path
    from workloads.hf import load_config

    catalog = json.loads(resource_path("data", "models", "catalog.json").read_text())
    failed = []
    for model in catalog["models"]:
        repo, sha = model["hf_repo"], model["revision"]
        try:
            load_config(repo, revision=sha)
        except Exception as exc:   # gated or unreachable: the bundled directory still serves it
            failed.append(f"{repo}@{sha[:12]}: {type(exc).__name__}: {exc}")
            continue
        ref = cache / repo.replace("/", "--") / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(sha)
        print(f"cached {repo}@{sha[:12]}")
    for line in failed:
        print(f"bundled config only (Hub id not cached): {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

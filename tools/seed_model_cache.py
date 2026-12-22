"""Cache the model catalog's Hub configs so offline runs resolve Hub ids.

    python tools/seed_model_cache.py [CACHE_DIR]

Every model in data/models/catalog.json is resolved at its pinned commit through the same loader the
evaluator uses (so the cache holds exactly the files a run reads, plus the record of files the commit
lacks), and the repository's ``main`` ref is pointed at that commit. With ``VLSR_HF_CACHE`` set to
CACHE_DIR and ``HF_HUB_OFFLINE=1``, ``workload.model: Qwen/Qwen3-8B`` then runs without network access.
A model the Hub does not serve (gated, removed, unreachable) is cached from its bundled copy, and is listed.
Each model is then read back offline; the exit status is 1 if any does not resolve.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

CONFIG_FILES = ("config.json", "hf_quant_config.json")


def cache_bundled_copy(model: dict, cache: Path) -> None:
    """Write the bundled configuration as the cached files of its pinned commit."""
    from vlsr._resources import resource_path
    from workloads.hf import _write_atomic

    source = resource_path(model["path"]).parent
    files = json.loads((source / "_source.json").read_text(encoding="utf-8"))["files_sha256"]
    commit = cache / model["hf_repo"].replace("/", "--") / model["revision"]
    for name in CONFIG_FILES:
        if name not in files:
            _write_atomic(commit / ".no_exist" / name, b"")
            continue
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[name]:
            raise ValueError(f"{model['id']}: the bundled {name} differs from the sha256 in its _source.json")
        _write_atomic(commit / name, data)


def main(argv: list[str]) -> int:
    cache = Path(argv[1] if len(argv) > 1 else os.environ.get(
        "VLSR_HF_CACHE", Path.home() / ".cache" / "vlsr" / "hf")).resolve()
    os.environ["VLSR_HF_CACHE"] = str(cache)
    os.environ.pop("HF_HUB_OFFLINE", None)
    # Last, so that an installed vlsr is the one used and the checkout only stands in when there is none.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from vlsr import bundled
    from workloads.hf import _write_atomic, load_config, offline_scope

    warnings.simplefilter("ignore")     # fields the model does not read are reported by the runs that use it
    unresolved = 0
    for model in bundled.models().values():
        repo, sha = model["hf_repo"], model["revision"]
        name = f"{repo}@{sha[:12]}"
        try:
            try:
                load_config(repo, revision=sha)
                print(f"cached {name}")
            except Exception as exc:
                cache_bundled_copy(model, cache)
                print(f"cached {name} from the bundled copy: {type(exc).__name__}: {exc}", file=sys.stderr)
            _write_atomic(cache / repo.replace("/", "--") / "refs" / "main", sha.encode())
            with offline_scope():
                load_config(repo)
        except Exception as exc:
            unresolved += 1
            print(f"{name} does not resolve offline: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

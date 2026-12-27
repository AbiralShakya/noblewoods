"""One 840 mm2 die against four of 210 that share each step (tensor parallel, a ring of die-to-die ports), docs/results/die_size.md.

    python repro/die_size/four.py          one worker, a few minutes; writes four.json. The split is vlsr/chiplets.py's; a simulation."""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import chips  # noqa: E402

WAYS = {"plain": dict(ports=32, load=8, lanes=1.0), "rebalanced": dict(ports=64, load=16, lanes=1.5)}
SHARED = 1536                     # KiB on each small die, where two arrays bring 512: the ring needs 1 MiB of buffer. 12 mm2 more, and it still fits


def split(way, model, dies=4, side_arrays=2):
    """``dies`` dies of 210 mm2 with two arrays and one HBM4 stack each, as one machine."""
    from vlsr.chiplets import split_chip
    from vlsr.chipspec import compile_chip, runner
    whole = chips.chip(840, side_arrays * dies, stacks=dies, model=model, **WAYS[way])
    one = chips.chip(840 / dies, side_arrays, stacks=1, model=model, **WAYS[way])
    one["overrides"]["hardware.tiers.sram.size"] = f"{SHARED}KiB"             # the ring's buffers live in the shared SRAM
    whole.pop("overrides")
    part, design = split_chip(compile_chip(whole), dies)
    part.design_edits["overrides"].update(one["overrides"])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "chiplets.yaml"
        path.write_text(yaml.safe_dump(design, sort_keys=False))
        return runner.evaluate(replace(part, base_path=path), str(chips.ROOT / "data/models" / model / "config.json"), 16, 4096)


def main():
    out = HERE / "four.json"
    rows = json.loads(out.read_text()) if out.exists() else {}
    for model in ("qwen4_35b_a3b", "qwen3_8b"):
        for way in WAYS:
            name = f"{model} {way}"
            if name not in rows:
                try:
                    r = split(way, model)
                    rows[name] = {k: v for k, v in r.items() if isinstance(v, (int, float, str))} | {"parts": r.get("energy_j_per_token_by_component")}
                except ValueError as error:
                    rows[name] = {"refused": str(error)[:500]}
                out.write_text(json.dumps(rows, indent=1, default=str) + "\n")
            print(name, {k: v for k, v in rows[name].items() if k in ("tokens_per_s", "energy_j_per_token", "refused", "error", "parts")}, flush=True)


if __name__ == "__main__":
    main()

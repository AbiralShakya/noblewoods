"""One decode step of Qwen3-8B, 16 users, 4,096 tokens, in every recipe a chip runs. python repro/formats/table.py OUT_DIR CHIP FORMAT      CHIP: a100, h100, b200 (serving files) or b200_preset"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import published  # noqa: E402

CHIPS = {"a100": published.A100, "h100": published.H100, "b200": published.B200, "b200_preset": "nvidia_b200"}
out, chip, fmt = sys.argv[1:4]
r = published.step(CHIPS[chip], "qwen3_8b", 16, 4096, fmt)
if "error" not in r:
    r["tokens_per_s"] = 16 / r["step_ms"] * 1e3
Path(out).mkdir(parents=True, exist_ok=True)
Path(out, f"{chip}_{fmt}.json").write_text(json.dumps(r) + "\n")
print(chip, fmt, r.get("tokens_per_s"), r.get("error", ""))

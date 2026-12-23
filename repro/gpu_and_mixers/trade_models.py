"""Two of eight arrays traded for half as many more vector lanes on nw45_vlsr, whole models. python trade_models.py OUT.json base|a6v96 MODEL:USERS [...]   Decode at 4,096 tokens, dies at 25 C."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chip_levers  # noqa: E402

out, lever, points = sys.argv[1], sys.argv[2], sys.argv[3:]
chip, result = chip_levers.chip(lever), {}
for p in points:
    model, users = p.split(":")
    r = chip.evaluate(str(chip_levers.study.model_path(model)), "decode", int(users), 4096)
    result[p] = {k: r.get(k) for k in ("tokens_per_s", "energy_j_per_token", "feasible", "error")}
    print(lever, p, result[p], flush=True)
Path(out).write_text(json.dumps(result, indent=1) + "\n")

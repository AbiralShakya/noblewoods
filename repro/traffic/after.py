"""The runs already opened, priced again by VLSR as it is now. Not predictions: they show what the two changes made after the busy servers were opened did to each.
    python repro/traffic/after.py [requests_v12298.csv requests_v8918.csv]"""
import fcntl
import json
import sys
from pathlib import Path

import predict
import predict_busy as busy

HERE = Path(__file__).resolve().parent


def keep(rows):
    with open(HERE / "after.lock", "w") as lock:                # several may run at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        file = HERE / "after.json"
        file.write_text(json.dumps(dict(sorted({**(json.loads(file.read_text()) if file.is_file() else {}), **rows}.items())), indent=1) + "\n")
    (HERE / "after.lock").unlink(missing_ok=True)


if __name__ == "__main__":
    setups = json.loads((HERE / "busy.json").read_text())
    for name in [a for a in sys.argv[1:] if a in setups] or ([] if len(sys.argv) > 1 else setups):
        for board in busy.BOARDS:                       # every model here has 4 query heads for each cache head
            keep({f"{name}, {board}, main": busy.run(setups[name], board, 4.0), f"{name}, {board}, changed": busy.run(setups[name], board, 1.0)})
    for path in [a for a in sys.argv[1:] if a.endswith(".csv")]:
        name = Path(path).stem.rsplit("_", 1)[1]
        keep({f"{name}, {host}": seen for host, seen in predict.run(name, path).items()})

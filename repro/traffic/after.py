"""Every run already opened, priced again by VLSR as it is now, and scored. These are not predictions.
    python repro/traffic/after.py [names]           names: those of busy.json and later.json, users, and requests_v8918.csv, requests_v12298.csv
    python repro/traffic/after.py --table           what is stored in after.json beside the measurements"""
import fcntl
import json
import sys
from pathlib import Path

import predict
import predict_busy
import predict_later
import predict_users
import score
import score_busy
import score_later

from vlsr import traffic

HERE = Path(__file__).resolve().parent
BUSY, LATER = (json.loads((HERE / f).read_text()) for f in ("busy.json", "later.json"))


def keep(rows):
    with open(HERE / "after.lock", "w") as lock:                # several may run at once
        fcntl.flock(lock, fcntl.LOCK_EX)
        file = HERE / "after.json"
        file.write_text(json.dumps(dict(sorted({**(json.loads(file.read_text()) if file.is_file() else {}), **rows}.items())), indent=1) + "\n")


def price(name):
    if name in BUSY:            # every model here has 4 query heads for each cache head
        for board in predict_busy.BOARDS:
            keep({f"{name}, {board}": predict_busy.run(BUSY[name], board, mixed=traffic.repeated(4), ahead=True)})
    elif name in LATER:
        keep({name: predict_later.run(LATER[name], ahead=True)})
    elif name == "users":
        keep({f"users {n}": f for n, f in predict_users.run(json.loads((HERE / "users.json").read_text()), ahead=True).items()})
    else:
        which = Path(name).stem.rsplit("_", 1)[1]
        keep({f"{which}, {host}": seen for host, seen in predict.run(which, name).items()})


def table():
    """(run, quantity, measured, VLSR now)."""
    now = json.loads((HERE / "after.json").read_text())
    for key, said in now.items():
        name = key.split(",")[0].removeprefix("users ")
        if name in BUSY:
            rows = score_busy.pairs(score_busy.MEASURED[name]["main"], said)
        elif name in score.MEASURED:
            rows = [(f"{k[:-2].replace('_', ' ')} {q}", ms, 1e3 * said[k][q]) for k in ("first_token_s", "per_token_s") for q, ms in score.MEASURED[name][k].items()]
        else:
            rows = [(f"{what} {q or ''}".strip(), was, 1e3 * said[what][q] if q else said[what]) for what, q, was in {**score_later.LATER, **score_later.USERS}[name]]
        for what, was, is_ in rows:
            yield key, what, was, is_


if __name__ == "__main__":
    if sys.argv[1:] != ["--table"]:
        for name in sys.argv[1:] or [*BUSY, *LATER, "users"]:
            price(name)
    for key, what, was, said in table():
        print(f"{key:26s}{what:24s} measured {was:10.2f}   VLSR {said:10.2f}   {said / was - 1:+5.0%}")

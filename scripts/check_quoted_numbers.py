"""Do the numbers we quote still come out of the engine?  Runs each case of repro/quoted_numbers.json and compares, digit for digit.

usage: python scripts/check_quoted_numbers.py      about a minute; needs AccelForge (pip install -e ".[mapping]"), which our own chips are priced with

A number that moved is not always wrong. Change it in the pages that quote it and here, in the same commit as the change that moved it."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digits(value, like):
    """``value`` written with as many decimals as ``like``."""
    return f"{value:,.{len(like.partition('.')[2])}f}"


def main():
    wrong = []
    for case in json.loads((ROOT / "repro" / "quoted_numbers.json").read_text()):
        cmd = [sys.executable, "-m", "vlsr", "roofline", case["model"], case["chip"], "--batch", str(case["batch"]), "--context", "4096", "--json"]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(f"{' '.join(cmd[2:])}\n{run.stdout[-800:]}{run.stderr[-800:]}")
        summary = json.loads(run.stdout)["summary"]
        for key, now in (("tokens_per_s", summary["tokens_per_s"]), ("mj_per_token", 1e3 * summary["j_per_token"])):
            if key not in case:
                continue
            if digits(now, case[key]) != case[key]:
                wrong.append(f"{case['model']} on {case['chip']}: {key} is {digits(now, case[key])}, quoted {case[key]} in {', '.join(case['in'])}")
            wrong += [f"{page} no longer quotes {case[key]}, listed in repro/quoted_numbers.json" for page in case["in"] if case[key] not in (ROOT / page).read_text()]
        print(f"{case['model']} on {case['chip']}: {summary['tokens_per_s']:,.1f} tokens/s, {summary['j_per_token']:.4f} J a token")
    if wrong:
        raise SystemExit("\n" + "\n".join(wrong))


if __name__ == "__main__":
    main()

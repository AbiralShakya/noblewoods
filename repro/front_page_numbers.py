"""The answers that README.md, docs/LEARN.md, docs/COMPARE.md and docs/FOLLOW.md quote, from the commands those pages print.

    python repro/front_page_numbers.py                      runs what repro/front_page_numbers.json lacks, 3 at a time; needs AccelForge
    python repro/front_page_numbers.py --only follow --again

Each answer is the command's own --json, without the tables of single operations. scripts/check_docs_against_bundles.py reads the file through docs/number_sources.json.
Every number of a chip of ours is a simulation, and so is every speed of a GPU here: none was measured."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_suffix(".json")
CONFIGS = "docs/results/arch_models/configs"
A100, OURS = "nvidia_a100_sxm4_80gb", "nw45_vlsr_realistic"
COMMANDS = {
    "circuit": "circuit",
    "circuit sram half": "circuit sram --energy x0.5",
    "circuit bf16 better": "circuit mac:bf16 --energy -30% --period x0.8",
    "compare 64 and 128 rows": "compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr_realistic_128 --batch 1,16,64 --jobs 1",
    "compare v2": "compare qwen4_35b_a3b nw45_vlsr_realistic nw45_vlsr2 --batch 16 --jobs 1",
    **{f"{m} on {n}": f"roofline {CONFIGS}/{m}/config.json {c} --batch 16 --context 32768" for m in ("gqa", "mla") for n, c in (("a100", A100), ("ours", OURS))},
    "rack of 8": "rack qwen3_8b nw45_vlsr_realistic --gpus 8 --strategy tp --batch 16 --context 4096",
    "memory": "memory",
    "traffic": "traffic",
    "follow": "follow --chip nvidia_b200 --batch 4",
    "follow attention": "follow attention --faster 20% --chip nvidia_b200 --batch 4",
    "follow network": "follow network --faster 2x --chip nvidia_b200 --batch 4",
    "follow bf16": "follow mac:bf16 --period x0.8 --energy -30%",
    "one HBM stack": "the Python example of docs/OVERVIEW.md",
}
ONE_STACK = """
import json
from vlsr.ideas import Idea, compare
def one_stack(chip):
    chip["memory"]["hbm"]["stacks"] = 1
    return chip
rows = compare(Idea("one HBM stack in place of two", chip=one_stack), "qwen3_0p6b", "nw45_vlsr_realistic", phase="decode", batch=16, context=4096).rows()
print(json.dumps({r["what"]: {k: r[k] for k in ("before", "after", "ratio")} for r in rows if r["part"] == "step"}))
"""
LONG = 40                                       # a longer list is a table of operations or of draws: left out, its length kept


def short(x):
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    if isinstance(x, list):
        return [short(v) for v in x] if len(x) <= LONG else f"{len(x)} rows left out"
    if isinstance(x, str):
        return x.replace(f"{ROOT}/", "")                          # no path of the machine it ran on
    return x


def run(name):
    how = ["-c", ONE_STACK] if name == "one HBM stack" else ["-m", "vlsr.cli", *COMMANDS[name].split(), "--json"]
    done = subprocess.run([sys.executable, *how], cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        return name, None, (done.stderr or done.stdout).strip()[-400:]
    return name, {"command": COMMANDS[name] if name == "one HBM stack" else "vlsr " + COMMANDS[name], "answer": short(json.loads(done.stdout))}, ""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="")
    p.add_argument("--again", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    held = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = [n for n in COMMANDS if a.only in n and (a.again or n not in held)]
    failed = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(run, n) for n in names]):
            name, answer, error = f.result()
            if answer is None:
                failed += 1
                print(f"{name}: FAILED {error}", flush=True)
                continue
            held[name] = answer
            OUT.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n")
            print(name, len(json.dumps(answer)), flush=True)
    sys.exit(bool(failed))

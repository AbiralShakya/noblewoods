"""Whole decode steps of Qwen4-35B-A3B by how many tokens each expert gets.

usage: python repro/expert_tokens/steps.py [JOBS]        about 6 minutes on 3 cores; finished points are kept in steps.json
       python repro/expert_tokens/steps.py table

average: every touched expert the rounded average (the engine's default). binomial: independent tokens, uniform experts. measured: independent tokens,
the shares of a public trace by layer (traces.py). rank and busiest: one of 64 chips that deal the experts out, 4 each, with the average and with the most tokens."""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]
CHIPS = ("nw45_vlsr_realistic", "nw45_vlsr_realistic_128", "nw45_vlsr2")
USERS = (1, 16, 64, 128)
FILL = {"nw45_vlsr_realistic": 141, "nw45_vlsr_realistic_128": 205, "nw45_vlsr2": 205}      # clocks an operation takes beside its tiles (array_rtl.json, engine clocks)
CLOCK_S = 3.138e-9 * 1.92
CASES = {"average": {}, "binomial": {"expert_tokens": "distribution"}, "measured, average": {"expert_probs": 1}, "measured": {"expert_tokens": "distribution", "expert_probs": 1},
         "rank": {"ranks": 64}, "busiest": {"ranks": 64, "expert_tokens": "busiest_rank"}}


def point(job):
    from vlsr.split_step import StepEdit, _simulate
    chip, case, users = job
    build = dict(CASES[case])
    ranks = build.pop("ranks", 1)
    if "expert_probs" in build:
        held = json.loads((HERE / "picks.json").read_text())
        build["expert_probs"] = {int(k): [n / held["tokens"] for n in v] for k, v in held["picks_by_layer_and_expert"].items()}
    edit = StepEdit(parallelism={"dp": ranks, "ep": ranks} if ranks > 1 else {}, build=build)
    report, result = _simulate(str(ROOT / "data/models/qwen4_35b_a3b/config.json"), str(ROOT / f"examples/chips/{chip}.yaml"), edit,
                               dict(phase="decode", batch=users, context=4096, build=None, options=None, precision=None))
    ops = result["report"]["ops"]
    experts = [op for op in ops if re.search(r"experts\.(gate_up|down)", op["name"])]
    step = report["summary"]["step_time_s"]
    gemms = edit.workload.meta["moe_gemms"]
    # The engine fills and drains the arrays once an operation. Experts of another token count do not need that: taken off again beside the plain number.
    extra = len(experts) - (2 if ranks > 1 else 4) * len(gemms)
    return "|".join(map(str, job)), {"tokens_per_s": users / step, "step_ms": step * 1e3, "experts_ms": sum(op["time_s"] for op in experts) * 1e3, "expert_operations": len(experts),
                                     "tokens_per_s_without_added_fills": users / (step - max(0, extra) * FILL[chip] * CLOCK_S),
                                     "distinct": sum(g["unique_experts_per_microbatch"] for g in gemms.values()) / len(gemms),
                                     "pairs": sum(g["assignments_per_microbatch"] for g in gemms.values()) / len(gemms),
                                     "busiest_rank": next(iter(gemms.values())).get("busiest_rank"), "mj_per_token": report["summary"]["step_energy_j"] / users * 1e3}


def main(jobs):
    out = HERE / "steps.json"
    held = json.loads(out.read_text()) if out.exists() else {}
    todo = [(c, k, u) for u in USERS for k in CASES for c in CHIPS if f"{c}|{k}|{u}" not in held and not (u == 128 and "ranks" in CASES[k])]
    with ProcessPoolExecutor(jobs) as pool:
        for done in as_completed([pool.submit(point, j) for j in todo]):
            key, row = done.result()
            held[key] = row
            out.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n")
            print(key, f"{row['tokens_per_s']:.1f} tok/s, experts {row['experts_ms']:.2f} ms", flush=True)


def table():
    held = json.loads((HERE / "steps.json").read_text())
    for case in CASES:
        for users in USERS:
            row = [held.get(f"{c}|{case}|{users}") for c in CHIPS]
            if None in row:
                continue
            a, b, c = ([r[k] for k in ("tokens_per_s", "tokens_per_s_without_added_fills")] for r in row)
            print(f"{case:18s} {users:4d}  " + "  ".join(f"{x[0]:7.1f} ({x[1]:7.1f})" for x in (a, b, c)) + f"  128 over 64 rows {b[0] / a[0]:.3f} ({b[1] / a[1]:.3f})  distinct {row[0]['distinct']:.1f}  pairs {row[0]['pairs']:.1f}")


if __name__ == "__main__":
    table() if sys.argv[1:] == ["table"] else main(int(sys.argv[1]) if sys.argv[1:] else 3)

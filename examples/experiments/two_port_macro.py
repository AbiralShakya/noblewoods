"""Is a two-port SRAM macro worth more than a taller array of about the same area? For which models, users and contexts, and why.

    python examples/experiments/two_port_macro.py             the engine: a few minutes the first time, then seconds
    python examples/experiments/two_port_macro.py estimate    the whole-step estimate alone, seconds
"""
import sys

import vlsr
from vlsr.study import run_all
from vlsr.study_turns import estimates

# Put your own macro here. This one is INVENTED: ours with a second port, 1.3 times the area and a slower access.
MACRO = {"name": "4 KiB, two ports", "capacity": "4KiB", "ports": 2, "area_mm2": 0.062, "read_pj": 18.6, "write_pj": 20.2, "access_ns": 1.6, "leakage_w": 5.1e-4, "source": "invented for this example", "kind": "estimate"}
TALL = {"arrays": 4, "array.rows": 128, "array.load_rows": 16}
WHERE = [(users, 4096) for users in (1, 4, 16, 64)] + [(16, context) for context in (512, 16384, 32768)]


def three(model, users=16, context=4096):
    base = vlsr.study("nw45_vlsr_realistic", model, users=users, context=context, work="generate")
    return base, base.replace("sram", MACRO), base.change(chip=TALL)


def main(by="engine"):
    points = [(model, *w) for model in ("qwen4_35b_a3b", "qwen3_8b", "qwen3_5_2b") for w in WHERE]
    studies = [s for p in points for s in three(*p)]
    speed = estimates(studies) if by == "estimate" else [r and r.tokens_per_s for r in run_all(studies, refused=None)]
    print(f"by the {by}\n{'model':16s}{'users':>6s}{'context':>8s}{'base, tokens/s':>16s}{'macro':>8s}{'taller':>8s}{'macro over taller':>19s}")
    for (model, users, context), a, b, c in zip(points, speed[::3], speed[1::3], speed[2::3]):
        print(f"{model:16s}{users:6d}{context:8,d}{a:16.1f}{b / a:8.3f}{c / a:8.3f}{b / c:19.3f}" if a and b and c else f"{model:16s}{users:6d}{context:8,d}   does not run")
    if by == "engine":
        base, macro, tall = three("qwen4_35b_a3b")
        print("", macro.against(base), macro.why(base), macro.against(tall), sep="\n\n")
        print("", macro.turns_at("users", tall, between=(1, 64)), macro.turns_at("context", tall, between=(512, 32768)), *(f"{r['input']}: {r['value']} [{r['rests_on']}] {r['source']}" for r in macro.sources), sep="\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Do the 90% ranges of `vlsr compare` hold 90% of the measurements nobody tuned to?   python repro/range_coverage/score.py [--points]     about 10 s
Reads the frozen predictions, the measurements and steps.json (from price.py). Runs no engine."""
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vlsr import compare as c  # noqa: E402

DRAWS = 4000
STEPS = {k: v for f in ("steps.json", "steps_tpu.json") if (HERE / f).exists() for k, v in json.loads((HERE / f).read_text()).items()}
read = lambda path: json.loads((ROOT / path).read_text())


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_scored", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Draws:
    """The random errors of vlsr.compare._draws: one for each kind of boundary, and one of its own for each way a boundary is built."""

    def __init__(self, seed=c.SEED):
        self.rng, self.seen = np.random.default_rng(seed), {}

    def z(self, *key):
        if key not in self.seen:
            self.seen[key] = self.rng.normal(size=DRAWS)
        return self.seen[key]

    def time(self, step, own=()):
        """Seconds of one step in every draw. ``own``: the terms the two sides build differently."""
        table, count = np.array(step["table"]), np.array(step["count"])
        errors = []
        for k in step["columns"]:
            kind, built = step["kinds"][k]
            row = c._row("time", kind, {})
            log = self.z("time", kind) * math.log(row["factor"])
            if k in own:
                log = log + self.z("own", k, built) * math.log(row["own"])
            errors.append(np.exp(log))
        errors = np.array(errors).T
        rows, late = table[:, :-1], table[:, -1]
        out = np.array([count @ ((rows * e).max(axis=1) + late) for e in errors])
        return out * step["step_s"] / (count @ (rows.max(axis=1) + late))

    def machine(self, side=0):
        return np.exp(self.z("machine", side) * math.log(c._row("time", "machine", {})["factor"]))

    def energy(self, step, seconds):
        total = 0.0
        for k, (joules, kind, _) in step["energy"].items():
            error = np.exp(self.z("energy", kind) * math.log(c._row("energy", kind, {})["factor"]))
            total = total + joules * error * (seconds / step["step_s"] if kind == "standby" else 1.0)
        return total


def ends(logs):
    """5% and 95% of the draws, in logs, about the number the engine prints."""
    return [float(x) for x in np.quantile(logs, (0.05, 0.95))]


def ratio_range(over, under):
    """A change of setup, as `vlsr compare` judges two designs. ``over``, ``under``: [(weight, step)]."""
    if any("refused" in STEPS.get(s, {"refused": 1}) for _, s in over + under):
        return None
    d, builds = Draws(), defaultdict(set)
    for _, s in over + under:
        for k, v in STEPS[s]["kinds"].items():
            builds[k].add(v[1])
    own = {k for k, v in builds.items() if len(v) > 1}
    total = lambda side: sum(w * d.time(STEPS[s], own) for w, s in side)
    plain = lambda side: sum(w * STEPS[s]["step_s"] for w, s in side)
    logs = np.log(total(over) / total(under)) - math.log(plain(over) / plain(under))
    if own:
        logs = logs + np.log(d.machine(0) / d.machine(1))
    e = Draws(1)
    return ends(logs), ends(logs + (0 if own else np.log(e.machine(0) / e.machine(1))))


call = lambda k, n: [(n, k), (1, k + "p")]
train = lambda k, micro, passes, update: [(micro * passes, k + "fwd"), (micro, k + "bwd"), (1 / 8, update)]
SUMS = {"c01": (call("c01a", 100), call("c01b", 100)), "c03": ([(1, "c03a")], [(1, "c03b")]), "c04": (call("c04a", 2048), [(2048, "c04b")]),
        "c05": (train("c05a", 2, 2, "c05o"), train("c05b", 2, 2, "c05o")), "c07": (train("c07a", 8, 2, "c07o"), train("c07b", 8, 2, "c07o")),
        "c08": (train("c08a", 6, 1, "c08ao"), train("c08b", 4, 1, "c08bo")), "c10": ([(1, "c10a")], [(1, "c03a")]), "c26": ([(1, "c26a")], [(1, "c19b")]),
        "c20": (call("c20a", 2048), call("c20b", 2048)), "c27": (call("c27a", 100), call("c27b", 100)),
        "d01": (call("d01a", 2048), call("d01b", 2048)), "d02": (call("d02a", 128), call("d02b", 128)), "d03": (call("d03a", 128), call("d03b", 128)),
        "d07": (call("d07a", 256), call("d07b", 256)), "d09": (call("d09a", 1024), call("d09b", 1024)), "d10": (call("d10a", 200), call("d10b", 200)),
        "d11": (call("d11a", 200), call("d11b", 200)), "d12": (call("d12a", 32), call("d12b", 32))}
for name, f, b, o in (("d20", 16, 8, 1), ("d23", 1, 1, 1), ("d24", 2, 2, 1), ("d29", 1, 1, 1 / 8), ("d30", 8, 8, 1)):
    SUMS[name] = tuple([(f, name + s + "f"), (b, name + s + "b"), (o, name + s + "o")] for s in "ab")
for name in ("c06", "c09", "c11", "c15", "c16", "c19", "c22", "c28", "d04", "d05", "d06", "d22"):
    SUMS[name] = ([(1, name + "a")], [(1, name + "b")])


def alone(step, energy=False):
    d = Draws()
    seconds = d.time(STEPS[step]) * d.machine()
    return ends(np.log(d.energy(STEPS[step], seconds) / STEPS[step]["energy_j"]) if energy else np.log(seconds / STEPS[step]["step_s"]))


def by_factor(*kinds):
    """The range of a time that waits on one kind of boundary throughout, on a machine for sale."""
    logs = [math.log(c._row("time", k, {})["factor"]) for k in kinds]
    half = 1.645 * math.sqrt(sum(x * x for x in logs))
    return [-half, half]


def points():
    """(group, kind, source, point, measured / predicted, range in logs, the same with the machine's error on each side)"""
    judge = load("repro/a100_published/judge.py")
    for group, folder in (("published changes 1", judge.HERE), ("published changes 2", judge.SECOND)):
        sources = {x["id"]: x.get("full_title") or x.get("source_full_title") for x in (lambda a: a.get("answers") or a["changes"])(json.loads((folder / "answers.json").read_text()))}
        for name, _, real, ours, _ in judge.load(folder=folder):
            if ours is not None and (r := ratio_range(*SUMS[name])):
                yield group, "speed ratio", sources[name], name, real / ours, *r
    sets = read("data/validation/a100_vllm_graph.json")["sets"]
    held = {(x["batch"], x["context"]): x for x in sets[0]["points"]}
    for (b, s), x in held.items():
        if (k := f"vllm {b}x{s}") in STEPS:
            yield "decode, held-out run", "absolute time", "own vLLM run", k, 1 / x["predicted_over_measured"], alone(k), None
            step = STEPS[k]
            yield "decode, held-out run (joules)", "energy", "own vLLM run", k, x["measured_j_per_token"] * b / step["energy_j"], alone(k, True), None
    for b, s, b2, s2 in [(b, 16384, b, 8192) for b in (8, 32, 128)] + [(128, s, 32, s) for s in (8192, 16384)] + [(32, s, 8, s) for s in (8192, 16384)]:
        over, under = held[b, s], held[b2, s2]
        if (r := ratio_range([(1, f"vllm {b}x{s}")], [(1, f"vllm {b2}x{s2}")])):
            yield "own changes, serving", "speed ratio", "own vLLM run", f"{b}x{s} over {b2}x{s2}", over["measured_step_s"] / under["measured_step_s"] / (over["predicted_step_s"] / under["predicted_step_s"]), *r
    trained = {(x["model"], x["batch"], x["context"]): x for x in read("data/validation/a100_training_steps.json")["points"]}
    for (m, b, s), x in trained.items():
        for part, was in x["measured_ms"].items():
            if "columns" in STEPS.get(k := f"train {m} {b}x{s} {part}", {}):
                yield "training steps", "absolute time", "own training run", k, was / x["predicted_ms"][part], alone(k), None
    q, l = "qwen3_0p6b", "llama3_2_1b"
    for one, two in (((q, 1, 8192), (q, 1, 2048)), ((l, 1, 4096), (l, 1, 2048)), ((l, 2, 4096), (l, 1, 4096)), ((q, 1, 8192), (q, 2, 4096)), ((l, 1, 2048), (q, 1, 2048)), ((l, 2, 4096), (q, 2, 4096))):
        for part in ("forward", "backward"):
            name = lambda p: "train {} {}x{} {}".format(*p, part)
            if r := ratio_range([(1, name(one))], [(1, name(two))]):
                of = lambda table: trained[one][table][part] / trained[two][table][part]
                yield "own changes, training", "speed ratio", "own training run", f"{name(one)} over {two}", of("measured_ms") / of("predicted_ms"), *r
    for x in read("data/validation/crosscheck/tpu_scalesim.json")["rows"]:
        if "columns" in STEPS.get(k := f"tpu {x['chip']} {x['model']} {x['batch']}x{x['seq']}", {}):
            yield "TPU forward passes", "absolute time", x["chip"], k, x["measured_ms"] / x["ours_ms"], alone(k), None
    # Groups of kernels of two blind training runs, as their pages print them: predicted over measured - 1, in percent. Both groups run on the tensor cores: the narrowest range they can have.
    for model, rows in (("qwen3_0p6b", ((2, -1, -1, 0), (-10, -7, -3, -6), (-17, -10, -8, -13), (-46, -26, -3, -18))), ("smollm2_135m", ((-42, -19, 1, -18), (-28, -25, -22, -22), (-20, -20, -24, -24), (-37, 1, 22, 11))),
                        ("smollm2_360m", ((-2, -1, -1, -3), (-21, -16, -14, -16), (-22, -19, -12, -14), (-12, -8, -2, -6)))):
        for part, errors in zip(("backward attention", "backward products", "forward products", "forward attention"), rows):
            for i, e in enumerate(errors):
                yield "kernel groups in training", "absolute time", "own blind training runs", f"{model} {part} {i}", 1 / (1 + e / 100), by_factor("arrays", "machine"), None
    # Loops over tokens whose time is kernel launches. No error row covers a launch, so the whole machine's error is all there is.
    said = {(x["model"], x.get("state"), x["tokens"]): x["ms"] for x in read("repro/layer_blind/predictions.json")}
    for x in read("repro/layer_blind/measured.json")["rows"]:
        if x["model"] != "attention":
            yield "launch-bound loops", "absolute time", "ssm-bench", f"{x['model']} {x['state']} {x['tokens']}", x["median_ms"] / said[x["model"], x["state"], x["tokens"]], by_factor("machine"), None
    for x in read("data/validation/crosscheck/networks_astrasim.json")["rows"]:
        if x["held_out"] and x["system"].startswith("A100"):
            yield "collectives, sizes left out of the fit", "absolute time", "own NCCL run", f"{x['collective']} {x['gpus']} {x['bytes']}", x["measured_s"] / x["ours_s"], by_factor("network", "machine"), None


def needs(error, r):
    """How many times wider the range must be to hold the point."""
    log = math.log(error)
    edge = r[1] if log > 0 else -r[0]
    return abs(log) / edge if edge > 1e-9 else (0.0 if abs(log) < 1e-9 else math.inf)


def interval(k, n):
    """90% Clopper-Pearson interval of a share: the shares that would give k or more, and k or fewer, at least 5% of the time."""
    tail = lambda p, ks: sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in ks)

    def solve(low_side):
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            small = tail(mid, range(k, n + 1)) < 0.05 if low_side else tail(mid, range(k + 1)) > 0.05
            lo, hi = (mid, hi) if small else (lo, mid)
        return lo
    return solve(True) if k else 0.0, solve(False) if k < n else 1.0


def summary(rows, column=5):
    wide = sorted(needs(r[4], r[column]) for r in rows)
    k, n = sum(w <= 1 for w in wide), len(wide)
    low, high = interval(k, n)
    return {"n": n, "inside": k, "low": low, "high": high, "widen": wide[math.ceil(0.9 * n) - 1], "width": math.exp(float(np.median([(r[column][1] - r[column][0]) / 2 for r in rows]))),
            "error": math.exp(float(np.quantile([abs(math.log(r[4])) for r in rows], 0.9, method="inverted_cdf"))), "sources": len({r[2] for r in rows})}


def floor_needed(rows):
    """One more error for each side of a ratio, a factor like the others, so that 90% of the points are inside."""
    for step in range(0, 200):
        g = math.log(1 + step / 100)
        extra = 1.645 * math.sqrt(2) * g
        if sum(needs(r[4], [-math.hypot(r[5][0], extra), math.hypot(r[5][1], extra)]) <= 1 for r in rows) >= 0.9 * len(rows):
            return 1 + step / 100


def frozen():
    """The only ranges stored with a prediction. Neither was called a 90% range. (name, inside)"""
    found = load("repro/traffic/score_nanbeige.py")
    said, was = read("repro/traffic/nanbeige_predictions.json"), found.MEASURED["int4"]
    a, b = (said[f"int4, {board}"] for board in ("nvidia 90%", "vlsr 300 W"))
    inside = lambda x, y, z: min(x, y) <= z <= max(x, y)
    yield "request rate and times, 4-bit 33B model", inside(a["capacity"], b["capacity"], was["capacity"])
    for rate in ("0.5000", "0.7500"):
        for i, k in enumerate(("first_token_s p50", "first_token_s p99", "per_token_s p50", "per_token_s p99")):
            yield "request rate and times, 4-bit 33B model", inside(1e3 * a["rungs"][rate][k], 1e3 * b["rungs"][rate][k], was["rungs"][rate][i])
    for m in read("repro/architecture_review/blind_score.json")["machines"]:
        yield "eight accelerators, too fast by 1.2 to 1.6", 1.2 <= m["ours"] / m["best"] <= 1.6


def not_priced():
    """Held-out times of whole servers. Their range is not worked out: they get the widest a step on a machine for sale can have, so these counts are upper bounds."""
    widest = by_factor("vector", "machine")
    # Splitwise (ISCA 2024) as docs/studies/architecture.md prints it: ms measured, ms predicted; first token and each token, two loads, eight A100s and eight H100s.
    for was, ours in ((185, 135), (95, 66), (155, 94), (84, 48), (52, 18.7), (31, 15.0), (40, 18.7), (28, 15.0)):
        yield "Llama 2 70B on eight A100s or H100s", was / ours, widest
    later = load("repro/traffic/score_later.py")
    for name, _, was, ours in later.table():
        if name not in "1 2 4 8".split():                       # those rows were known in outline
            yield "one A100 server under vLLM of 2026", was / ours, widest
    busy = load("repro/traffic/score_busy.py")
    said = read("repro/traffic/busy_predictions.json")
    for name, arms in busy.MEASURED.items():
        for _, was, ours in busy.pairs(arms["main"], said[name]["nvidia 90%"]):
            yield "busy PCIe A100 servers", was / ours, widest


def seen_first():
    """TPU v1's power (docs/results/tpu_v1_power.md, middle of its ranges): read before ours was worked out, nothing fitted."""
    f = lambda k: 1.645 * math.log(c._row("energy", k, {})["factor"])
    for name, was, ours, half in (("idle, 28 W", 28, 19.8, f("standby")), ("work, 12 W, no zeros", 12, 31.7, f("arrays")), ("work, 12 W, half the activations zero", 12, 18.2, f("arrays")),
                                  ("total, 40 W, no zeros", 40, 51.5, 1.645 * math.hypot(19.8 * math.log(1.3), 31.7 * math.log(1.4)) / 51.5)):
        yield f"TPU v1 {name}: ours {ours} W", was / ours, [-half, half]


def sized_from():
    """Points the error file itself was sized from: no test of it. (name, measured / predicted, range)"""
    for m in read("repro/architecture_review/blind_score.json")["machines"]:
        yield "MLPerf, eight accelerators (machine error)", m["best"] / m["ours"], by_factor("arrays", "machine")
    for x in read("data/validation/crosscheck/a100_llmcompass.json")["rows"]:
        if x["held_out"] and x["suite"] in ("matmul", "softmax", "layernorm", "gelu"):
            yield "A100 single calls (arrays and lanes error)", x["measured_s"] / x["ours_s"], by_factor("arrays" if x["suite"] == "matmul" else "vector", "machine")
    for x in read("data/validation/crosscheck/networks_astrasim.json")["rows"]:
        if x["system"].startswith("GB200"):
            yield "GB200 ring, default latency (network error)", x["measured_s"] / x["ours_s"], by_factor("network", "machine")


if __name__ == "__main__":
    everything = list(points())
    if "--points" in sys.argv:
        for g, kind, source, name, error, r, wide in everything:
            print(f"{g:40s}{name:44s} measured/predicted {error:6.3f}   range {math.exp(r[0]):5.2f} to {math.exp(r[1]):5.2f}   {'in' if needs(error, r) <= 1 else 'OUT'}")
    print("| Kind | Group | Points | Sources | Typical range | Inside | 90% interval of that share | 90% of errors are under | Widen by |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
    line = lambda kind, g, s: print(f"| {kind} | {g} | {s['n']} | {s['sources']} | x {s['width']:.2f} | {s['inside']} ({s['inside'] / s['n']:.0%}) | {s['low']:.0%} to {s['high']:.0%} | x {s['error']:.2f} | {s['widen']:.2g} |")
    for kind in ("speed ratio", "absolute time", "energy"):
        some = [r for r in everything if r[1] == kind]
        for g in dict.fromkeys(r[0] for r in some):
            line(kind, g, summary([r for r in some if r[0] == g]))
        if some:
            line(kind, "**all**", summary(some))
    ratios = [r for r in everything if r[1] == "speed ratio"]
    published = [r for r in ratios if r[0].startswith("published")]
    if published:
        line("speed ratio", "both published sets", summary(published))
        line("speed ratio", "both published sets, x1.22 more on each side", summary(published, 6))
        one, two = ([r for r in published if r[0].endswith(x)] for x in "12")
        print(f"\nRanges narrower than 1% either way: {sum(r[5][1] - r[5][0] < 0.02 for r in ratios)} of {len(ratios)} ratios.")
        if one and two:
            g = floor_needed(one)
            extra = 1.645 * math.sqrt(2) * math.log(g)
            held = sum(needs(r[4], [-math.hypot(r[5][0], extra), math.hypot(r[5][1], extra)]) <= 1 for r in two)
            print(f"An error of its own for each side: x{g:.2f} holds 90% of the first set; the same number then holds {held} of {len(two)} of the second. Both sets together need x{floor_needed(published):.2f}.")
    own = [r for r in ratios if r[0].startswith("own")]
    if own:
        print(f"Our own changes, our own software: x{floor_needed(own):.2f} for each side.")
    for name, some in (("our own changes", own), ("one stack in eight accelerators, x1.22", None), ("both published sets", published)):
        g = 1.22 if some is None else floor_needed(some) if some else None
        if g:
            print(f"  With x{g:.2f} a side ({name}) a gap has to be over {math.expm1(1.645 * math.sqrt(2) * math.log(g)):.0%} for 95 of 100 scenarios to keep the order, before any other error.")
    for title, rows in (("Stored with the prediction", [(n, ok) for n, ok in frozen()]), ("Held out, whole servers, at the widest range (an upper bound)", [(n, needs(e, r) <= 1) for n, e, r in not_priced()]), ("Seen before ours was worked out, so apart", [(n, needs(e, r) <= 1) for n, e, r in seen_first()]), ("Used to size the errors, so no test", [(n, needs(e, r) <= 1) for n, e, r in sized_from()])):
        print(f"\n{title}:")
        for name in dict.fromkeys(n for n, _ in rows):
            some = [ok for n, ok in rows if n == name]
            print(f"  {name}: {sum(some)} of {len(some)} inside")

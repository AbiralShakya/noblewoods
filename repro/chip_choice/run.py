"""Which of four 840 mm2 chips an operator would pick, by traffic (docs/results/chip_choice_traffic.md). Every figure is a simulation.

    python repro/chip_choice/run.py [accelforge|analytic] [model]     # about a minute a model; reads prices/, writes results.json and prints the tables
    python repro/chip_choice/price.py accelforge                  # makes prices/ again

The server is ``serve`` of vlsr/traffic.py. Idle power is the engine's static power: clocks off, HBM in standby, nothing switched off."""
import json
import multiprocessing
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from vlsr.traffic import Server, draw, serve  # noqa: E402
from vlsr.traffic_prices import Steps, memory  # noqa: E402

NAMES = {"base": "base", "tall": "128x64", "vlsr2": "nw45_vlsr2", "D": "D"}
MODELS = {"qwen4_35b_a3b": "Qwen4-35B-A3B", "qwen3_8b": "Qwen3-8B"}
MIXES = {"mixed": [(512, 256)] * 12 + [(1024, 512)] * 5 + [(4096, 128)] * 3, "chat": [(512, 256)] * 12 + [(1024, 512)] * 5, "documents": [(4096, 128)]}
FIRST, PER = (5, 10, 20, 40), (0.05, 0.1, 0.2, 0.4)
LIMITS, STATED = [(f, p) for f in FIRST for p in PER], "10s|0.2s"
STEP_TOKENS = (512, 2048, 4096)
PACES = (0.05, 0.1)
PEAK = 10
LOADS = (0.98, 0.25)          # a fleet sized for its peak: each chip near its highest rate, then the same chips at a quarter of the load
SLOTS, REQUESTS = 64, 1000
CAPS = (40, 45, 50, 55, 60, 65, 70)


def prices(mapper):
    return json.loads((HERE / "prices" / f"{mapper}.json").read_text())


def steps(held, model, chip, cap=None):
    """The step table of one chip. With ``cap``, watts: a step that would draw more is stretched until it draws ``cap``, and pays its static power for the longer time."""
    decode, prefill = {}, {}
    for k, v in held.items():
        m, c, phase, batch, context = k.split("|")
        if (m, c) != (model, chip) or "refused" in v:
            continue
        s, j, static = v["s"], v["j"], v["static_w"]
        if cap:
            moving = j - static * s
            longer = max(s, moving / (cap - static))
            s, j = longer, moving + static * longer
        if phase == "decode":
            decode[int(batch), int(context)] = s, j
        else:
            prefill[int(context)] = s, j
    prefill.setdefault(1, decode[1, 256])          # the engine refuses a prompt of one token on the hybrid model; a pass over one token is a decode step for one user
    return Steps(decode, prefill)


def idle(held, model, chip):
    return held[f"{model}|{chip}|decode|1|256"]["static_w"]


def server(held, model, chip, tokens, room):
    return Server(slots=SLOTS, tokens=tokens, memory_tokens=room, idle_w=idle(held, model, chip), ahead=True)


def seen(mapper, model, chip, mix, rate, tokens, seed, room, cap=None, pace=0.0):
    """One run of the queue, with the share of requests that meet every limit in the sweep."""
    held = prices(mapper)
    table = steps(held, model, chip, cap)
    if pace:
        table = Paced(table, pace, idle(held, model, chip))
    arrive, prompt, output = draw(MIXES[mix], REQUESTS, seed)
    arrive = [x / rate for x in arrive]
    s = serve(arrive, prompt, output, table, server(held, model, chip, tokens, room))
    rows = [(s.first_s[k] - arrive[k], (s.last_s[k] - s.first_s[k]) / (output[k] - 1)) for k in range(REQUESTS // 10, REQUESTS)]        # the first tenth fills the server
    p99 = lambda v: sorted(v)[int(0.99 * len(v))]
    return {"met": {f"{f}s|{p}s": sum(x <= f and y <= p for x, y in rows) / len(rows) for f, p in LIMITS}, "first_p99": p99([x for x, _ in rows]), "per_p99": p99([y for _, y in rows]),
           "j_per_token": s.joules / sum(output), "watts": s.joules / s.end_s, "busy": s.busy_s / s.end_s, "in_the_batch": s.mean_running}


class Paced:
    """The same steps, none started sooner than ``pace`` seconds after the last: the chip idles in between and more requests share a step."""

    def __init__(self, table, pace, idle_w):
        self.table, self.pace, self.idle_w = table, pace, idle_w

    def decode(self, batch, context):
        s, j = self.table.decode(batch, context)
        longer = max(s, self.pace)
        return longer, j + self.idle_w * (longer - s)

    def read(self, generating, pieces):
        return self.table.read(generating, pieces)


def climb(job):
    """Every limit at once: the rate goes up by 5% until the loosest limit fails."""
    mapper, model, chip, tokens, room = job
    rate, runs = 0.02, []
    while True:
        got = seen(mapper, model, chip, "mixed", rate, tokens, 0, room)
        runs.append((rate, got["met"]))
        if got["met"][f"{max(FIRST)}s|{max(PER)}s"] < 0.99:
            break
        rate *= 1.05 if rate > 0.1 else 1.25
    out = {}
    for k in runs[0][1]:
        i = next(i for i, (_, met) in enumerate(runs) if met[k] < 0.99)
        if i == 0:
            out[k] = 0.0
        else:
            (r0, m0), (r1, m1) = runs[i - 1], runs[i]
            out[k] = r0 + (r1 - r0) * (m0[k] - 0.99) / (m0[k] - m1[k])
    return job, out


def best(job):
    """The highest rate within the stated limits, to 2%, of one chip, mix, cap, draw and pace."""
    mapper, model, chip, mix, tokens, cap, seed, pace, guess, room = job
    if cap and cap <= idle(prices(mapper), model, chip) + 2:
        return job, 0.0
    good = lambda r: seen(mapper, model, chip, mix, r, tokens, seed, room, cap, pace)["met"][STATED] >= 0.99
    low = high = guess
    if good(guess):
        while good(high := high * 1.2):
            low = high
    else:
        while not good(low := low / 1.3):
            high = low
            if low < 0.01:
                return job, 0.0
    while high / low > 1.02:
        middle = (low * high) ** 0.5
        low, high = (middle, high) if good(middle) else (low, middle)
    return job, low


def at(job):
    mapper, model, chip, rate, tokens, pace, room = job
    return job, seen(mapper, model, chip, "mixed", rate, tokens, 0, room, None, pace)


def room(model):
    m = memory(str(HERE.parents[1] / "data/models" / model / "config.json"), str(HERE.parents[1] / "examples/chips/nw45_vlsr_realistic.yaml"))         # the four chips have the same two stacks
    return (0.9 * m["capacity"] - m["weights"] - SLOTS * m["request"]) / m["token"]


def main():
    only = [a for a in sys.argv[1:] if a in MODELS] or list(MODELS)
    for mapper in [a for a in sys.argv[1:] if a not in MODELS] or ["accelforge", "analytic"]:
        held = prices(mapper)
        for model in only:
            if sum(k.startswith(model) for k in held) < (52 if mapper == "accelforge" else 68):
                print(f"\n{mapper}, {MODELS[model]}: not all steps are priced")
                continue
            space = room(model)
            with multiprocessing.get_context("fork").Pool() as pool:
                rates = dict(pool.imap_unordered(climb, [(mapper, model, c, t, space) for c in NAMES for t in STEP_TOKENS]))
                limits = {c: {k: max((rates[mapper, model, c, t, space][k], t) for t in STEP_TOKENS) for k in rates[mapper, model, c, 512, space]} for c in NAMES}
                top = {c: limits[c][STATED] for c in NAMES}
                guess = {c: top[c][0] or 0.03 for c in NAMES}
                extra = [("mixed", None, 1, 0.0), ("mixed", None, 2, 0.0), ("chat", None, 0, 0.0), ("documents", None, 0, 0.0)] + [("mixed", w, 0, 0.0) for w in CAPS] + [("mixed", w, s, 0.0) for w in CAPS[1:6] for s in (1, 2)] + [("mixed", None, 0, p) for p in PACES]
                name = lambda c, e: (mapper, model, c, e[0], top[c][1] or 2048, e[1], e[2], e[3], guess[c] * (0.7 if e[1] and e[1] < 50 or e[0] == "documents" else 1), space)
                more = dict(pool.imap_unordered(best, [name(c, e) for e in extra for c in NAMES]))
                more = {c: {e: more[name(c, e)] for e in extra} for c in NAMES}
                floor = min(guess.values())
                offered = sorted({round(floor * x, 4) for x in (0.1, 0.25, 0.5, 0.75)} | {round(0.98 * r, 4) for r, _ in top.values() if r})
                runs = dict(pool.imap_unordered(at, [(mapper, model, c, r, top[c][1] or 2048, p, space) for c in NAMES for r in offered for p in (0.0, *PACES)]))
                fleet = dict(pool.imap_unordered(at, [(mapper, model, c, round(guess[c] * x, 5), top[c][1] or 2048, 0.0, space) for c in NAMES for x in LOADS]))
            res = {"fleet": {c: {str(x): fleet[mapper, model, c, round(guess[c] * x, 5), top[c][1] or 2048, 0.0, space] | {"rate": guess[c] * x} for x in LOADS} for c in NAMES}, "idle_w": {c: idle(held, model, c) for c in NAMES}, "limits": limits, "draws": {c: [top[c][0], *(more[c]["mixed", None, s, 0.0] for s in (1, 2))] for c in NAMES},
                   "mixes": {c: {"mixed": top[c][0], **{m: more[c][m, None, 0, 0.0] for m in ("chat", "documents")}} for c in NAMES}, "caps": {c: {str(w): more[c]["mixed", w, 0, 0.0] for w in CAPS} for c in NAMES},
                   "cap_draws": {c: {str(w): [more[c]["mixed", w, s, 0.0] for s in (0, 1, 2)] for w in CAPS[1:6]} for c in NAMES},
                   "paced": {c: {str(p): more[c]["mixed", None, 0, p] for p in PACES} for c in NAMES},
                   "offered": {c: {str(r): {str(p): runs[mapper, model, c, r, top[c][1] or 2048, p, space] for p in (0.0, *PACES)} for r in offered} for c in NAMES}}
            out = json.loads((HERE / "results.json").read_text()) if (HERE / "results.json").exists() else {}          # read late: another run may have added its part
            out.setdefault(mapper, {})[model] = res
            (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
            show(mapper, model, res)


def show(mapper, model, r):
    row = lambda name, cells: print(f"| {name} | " + " | ".join(cells) + " |")
    head = lambda what: (print(), row(what, NAMES.values()), print("|---|" + "---:|" * len(NAMES)))
    print(f"\n## {MODELS[model]}, {mapper}")
    head("Idle, W")
    row("clocks off, HBM in standby", [f"{r['idle_w'][c]:.1f}" for c in NAMES])
    head("Highest rate, requests/s (tokens a step)")
    for k in r["limits"]["base"]:
        row(k.replace("|", ", "), [f"{r['limits'][c][k][0]:.3f} ({r['limits'][c][k][1]})" for c in NAMES])
    row("stated limits, three draws", [f"{min(r['draws'][c]):.3f} to {max(r['draws'][c]):.3f}" for c in NAMES])
    for m in ("chat", "documents"):
        row(f"{m}, stated limits", [f"{r['mixes'][c][m]:.3f}" for c in NAMES])
    for p in PACES:
        row(f"paced at {1e3 * p:.0f} ms", [f"{r['paced'][c][str(p)]:.3f}" for c in NAMES])
    head("Highest rate under a cap, W")
    for w in CAPS:
        row(str(w), [f"{r['caps'][c][str(w)]:.3f}" for c in NAMES])
    for w in CAPS[1:6]:
        row(f"{w}, three draws", [", ".join(f"{x:.2f}" for x in r["cap_draws"][c][str(w)]) for c in NAMES])
    if all(r["draws"][c][0] for c in NAMES):
        head(f"A fleet with a peak of {PEAK} requests/s")
        chips = {c: PEAK / r["draws"][c][0] for c in NAMES}
        row("chips", [f"{chips[c]:.1f}" for c in NAMES])
        row("kW at the peak", [f"{chips[c] * r['fleet'][c]['0.98']['watts'] / 1e3:.2f}" for c in NAMES])
        row("kW at a quarter load, no chip off", [f"{chips[c] * r['fleet'][c]['0.25']['watts'] / 1e3:.2f}" for c in NAMES])
        row("kW at a quarter load, three in four off", [f"{chips[c] / 4 * r['fleet'][c]['0.98']['watts'] / 1e3:.2f}" for c in NAMES])
        row("mJ a token at the peak", [f"{1e3 * r['fleet'][c]['0.98']['j_per_token']:.0f}" for c in NAMES])
        row("best requests/s a kW over the caps", ["{:.1f} at {} W".format(*max((1e3 * r["caps"][c][str(w)] / w, w) for w in CAPS)) for c in NAMES])
    for p in (0.0, *PACES):
        head(f"mJ a token at an offered rate, pace {1e3 * p:.0f} ms (busy, requests in the batch; * misses a limit)")
        for k in r["offered"]["base"]:
            row(k, [f"{1e3 * x['j_per_token']:.0f} ({x['busy']:.0%}, {x['in_the_batch']:.1f}){'' if x['met'][STATED] >= 0.99 else '*'}" for x in (r["offered"][c][k][str(p)] for c in NAMES)])


if __name__ == "__main__":
    main()

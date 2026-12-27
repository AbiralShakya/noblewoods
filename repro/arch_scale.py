"""How architectures scale from 1 to 72 chips and beyond a rack: every table of docs/results/arch_scale.md.

usage: python repro/arch_scale.py                                  tables from the stored rank steps (seconds)
       python repro/arch_scale.py --simulate [--workers N]         rerun the rank steps first (about 30 minutes on 4 cores)
       python repro/arch_scale.py --chip realistic [--simulate]    the same on examples/chips/nw45_vlsr_realistic.yaml, decode only (about an hour)

Rank steps: data/rack/arch_scale_steps.json. Tables: data/rack/arch_scale.json and stdout. The realistic chip's files end in _realistic and
hold how they were made; the Circuits tab reads those."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlsr import arch_scale as a, rack  # noqa: E402

REALISTIC = "--chip" in sys.argv[1:] and sys.argv[sys.argv.index("--chip") + 1:][:1] == ["realistic"]
END = "_realistic" if REALISTIC else ""
STEPS, OUT = ROOT / f"data/rack/arch_scale_steps{END}.json", ROOT / f"data/rack/arch_scale{END}.json"
CHIP = "examples/chips/nw45_vlsr_realistic.yaml" if REALISTIC else "repro/inputs/nw45_vlsr_fast.yaml"
COMMAND = "python repro/arch_scale.py --chip realistic --simulate" if REALISTIC else "python repro/arch_scale.py --simulate"
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv[1:] else 4
MODELS = {"qwen3_8b": ("Qwen3-8B (dense, GQA)", "data/models/qwen3_8b/config.json"),
          "qwen3_5_2b": ("Qwen3.5-2B (dense, GDN hybrid)", "data/models/qwen3_5_2b/config.json"),
          "mixtral": ("Mixtral-8x7B (8 experts, GQA)", "data/models/mixtral_8x7b/config.json"),
          "qwen4": ("Qwen4-35B-A3B (256 experts, GDN hybrid)", "examples/chips/qwen4_35b_a3b_config.json"),
          "all_attn": ("Qwen4, all attention", "repro/inputs/qwen4_all_attention/config.json"),
          "hc1": ("Qwen4, one residual stream", "repro/inputs/qwen4_one_stream/config.json")}
RANKS = {"qwen3_8b": {"tp": (2, 4, 8, 16, 32)}, "qwen3_5_2b": {"tp": (2, 4, 8)}, "mixtral": {"tp": (8, 16), "ep": (8,)},
         "qwen4": {"tp": (2, 4, 8, 16), "ep": (2, 4, 8, 16, 32, 64, 128, 256)}, "all_attn": {"tp": (8, 16), "ep": (64,)},
         "hc1": {"tp": (8, 16), "ep": (64,)}}
TRAIN = {"qwen3_0p6b": ("Qwen3-0.6B on A100", "data/models/qwen3_0p6b/config.json", "examples/chips/a100_class.yaml"),
         "qwen3_8b": ("Qwen3-8B on B300", "data/models/qwen3_8b/config.json", "examples/chips/b300_class.yaml"),
         "qwen4": ("Qwen4-35B-A3B on B300", "examples/chips/qwen4_35b_a3b_config.json", "examples/chips/b300_class.yaml")}
BATCH = 16


def _simulate(job):
    key, model, chip, strategy, n, batch, phase = job
    step = a.rank_step(str(ROOT / model), str(ROOT / chip), batch=batch, context=4096, phase=phase, strategy=strategy, n=n)
    if phase == "train":
        step.pop("ops")
    return key, step


def made():
    import datetime
    import subprocess
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    from vlsr.design import default_contraction_mapper
    from vlsr.engine_behaviour import ENGINE_BEHAVIOUR
    return {"date": datetime.date.today().isoformat(), "command": COMMAND, "chip": CHIP, "engine_commit": commit, "engine_behaviour": ENGINE_BEHAVIOUR,
            "mapper": default_contraction_mapper()}


def simulate():
    jobs = [(m, path, CHIP, "tp", 1, BATCH, "decode") for m, (_, path) in MODELS.items()]
    jobs += [(f"{m}/{s}{n}", MODELS[m][1], CHIP, s, n, BATCH, "decode") for m, r in RANKS.items() for s, ns in r.items() for n in ns]
    jobs += [("qwen4_b128", MODELS["qwen4"][1], CHIP, "tp", 1, 128, "decode")]
    if not REALISTIC:                                # training runs on GPUs, whichever of our chips decodes
        jobs += [(f"train/{m}", path, chip, "tp", 1, 1, "train") for m, (_, path, chip) in TRAIN.items()]
    steps = {"made": made()}                          # one engine for every step below: a ratio of two engines is not an efficiency
    with ProcessPoolExecutor(WORKERS) as pool:
        for done in as_completed([pool.submit(_simulate, job) for job in jobs]):
            key, step = done.result()
            steps[key] = step
            print(f"{len(steps)}/{len(jobs)} {key}: {step['step_s'] * 1e3:.3f} ms", file=sys.stderr, flush=True)
            STEPS.write_text(json.dumps(steps, indent=1, sort_keys=True) + "\n")


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def heading(made):
    """What every reader of these tables needs first."""
    other = "arch_scale_tables.md" if REALISTIC else "arch_scale_tables_realistic.md"
    print(f"""# Scaling tables on `{Path(CHIP).stem}`

**These are estimates, and they do not support choosing a network.** Two inputs decide the result and neither was measured:

- **The all-to-all is modelled from an all-reduce curve.** We have found no published all-to-all on this network. Under *GB200 latency*, sending S bytes to N chips costs what the published
  all-reduce of S / N bytes costs. Under *A100 latency* it is our fit to runs on 2 to 4 GPUs, carried to more. Every `ep` row rests on one of these.
- **The switch's power is scaled from another product.** NVIDIA does not publish it for this switch. We take the 747 W of a Quantum-2 InfiniBand switch (QM9700) by its number of lanes: 374 W a chip, and it could be half
  or one and a half times that. Every joule a token with a network in it rests on this.

Everything is an estimate: no rack ran this, and our chip does not exist. **Every row comes from one engine and one chip file**, one chip and rank alike: made {made['date']} by `{made['command']}`,
engine behaviour {made['engine_behaviour']}, commit {made['engine_commit']}, {made['mapper']}. Efficiency is tokens a second over N times those of one chip in the same column of the same table. Above 100% means that N chips hold N
batches and each reads fewer experts for more tokens; it is a bigger batch, not a better network.

Reading: {"[link_physics.md](link_physics.md), section 3" if REALISTIC else "[arch_scale.md](arch_scale.md)"}. The other chip: [{other}]({other}).""")


def ms(s):
    return f"{s * 1e3:.2f}"


def span(pair, f):
    return " to ".join(f(x) for x in pair)


def at(points, n):
    """The chip's own step at any N, log-log between the simulated chip counts."""
    for (n0, t0), (n1, t1) in zip(points, points[1:]):
        if n <= n1:
            return t0 * (t1 / t0) ** (math.log(n / n0) / math.log(n1 / n0))
    return None


def main():
    if "--simulate" in sys.argv[1:]:
        simulate()
    steps, out = json.loads(STEPS.read_text()), {}
    out["made"] = steps.pop("made")
    heading(out["made"])
    shapes = {m: rack.model_shape(str(ROOT / path), steps[m]["activation_format"]) for m, (_, path) in MODELS.items()}

    def run(m, s, n, **kw):
        rank = steps.get(f"{m}/{s}{n}") if kw.pop("rank", True) else None
        return a.scale(shapes[m], steps[m], n, strategy=s, rank=rank, **kw)

    # 1. every architecture, tensor and expert parallel
    rows, keep = [], []
    for m, (label, _) in MODELS.items():
        for s, ns in RANKS[m].items():
            for n in [x for x in ns if x in (8, 16, 32, 64) and x <= 72]:
                ideal = run(m, s, n, rank=False)
                old, new = run(m, s, n), run(m, s, n, latency="gb200")
                keep += [ideal, old, new]
                rows.append([label, f"{s} {n}", ms(steps[m]["step_s"]), ms(ideal["compute_s"]), ms(new["compute_s"]),
                             f"{ms(old['comm_s'])} / {ms(new['comm_s'])}", f"{ideal['scaling_efficiency']:.0%}",
                             f"{old['scaling_efficiency']:.0%} ({span(old['efficiency_range'], '{:.0%}'.format)})",
                             f"{new['scaling_efficiency']:.0%} ({span(new['efficiency_range'], '{:.0%}'.format)})",
                             f"{steps[m]['energy_j_per_step'] / BATCH:.3f}", f"{new['j_per_token']:.3f}",
                             f"{run(m, s, n, latency='gb200', port_fraction=1 / 8)['j_per_token']:.3f}"])
    out["scaling"] = keep
    table("Decode, batch 16 (per chip for ep), 4,096 tokens, in-switch reduction, full NVLink-5 port",
          ["model", "split", "one chip ms", "chip ms, rack's rule", "chip ms, own graph", "network ms, A100 / GB200", "efficiency today",
           "own graph, A100 latency", "own graph, GB200 latency", "J/token, one chip", "J/token, full port", "J/token, 1/8 port"], rows)

    # 1b. is expert parallelism's gain only a bigger batch?
    big, x = steps["qwen4_b128"], run("qwen4", "ep", 8, latency="gb200", port_fraction=1 / 8)
    chips = x["energy_j_per_step"]["chips_compute_j"] + x["energy_j_per_step"]["chips_waiting_j"]
    out["batching"] = {"one_chip_b128": big["step_s"], "ep8_b16": x["step_s"]}
    table("128 requests: one chip, or 8 chips that split the experts (1/8 port, GB200 latency)", ["", "step ms", "tok/s per chip", "chips J/token", "HBM GB per chip per step"],
          [["1 chip, batch 128", ms(big["step_s"]), f"{128 / big['step_s']:.0f}", f"{big['energy_j_per_step'] / 128:.3f}", f"{big['hbm_bytes'] / 1e9:.1f}"],
           ["8 chips, batch 16 each", ms(x["step_s"]), f"{x['tokens_per_s'] / 8:.0f}", f"{chips / 128:.3f}", f"{steps['qwen4/ep8']['hbm_bytes'] / 1e9:.1f}"],
           ["1 chip, batch 16", ms(steps["qwen4"]["step_s"]), f"{16 / steps['qwen4']['step_s']:.0f}", f"{steps['qwen4']['energy_j_per_step'] / 16:.3f}", f"{steps['qwen4']['hbm_bytes'] / 1e9:.1f}"]])

    # 2. what repeats
    rows, groups = [], {"hyper-connections": ("_hc.",), "attention over the KV cache": ("attention", "k_proj", "v_proj"), "router": ("router", "shared_gate"),
                        "expert combine": ("moe_combine", "moe_permute"), "indexer": ("indexer",), "norms, residual adds": ("norm", "residual"),
                        "recurrent state": ("state_fused", "conv1d"), "expert reads": ("experts.select",)}
    out["repeated"] = {}
    for m, (label, _) in MODELS.items():
        n = 16 if f"{m}/tp16" in steps else 8
        one, rank = steps[m], steps[f"{m}/tp{n}"]
        used, cells = set(), []
        for name, keys in groups.items():
            ops = {o for o in {**one["ops"], **rank["ops"]} if o not in used and any(k in o for k in keys)
                   and not (name == "attention over the KV cache" and ("norm" in o or "residual" in o or "_hc." in o))}
            used |= ops
            w, p = sum(one["ops"].get(o, 0) for o in ops), sum(rank["ops"].get(o, 0) for o in ops)
            cells.append("" if w < 1e-6 else f"{ms(w)} to {ms(p)}")
        r = a.replicated_share(one, rank)
        out["repeated"][m] = {"ranks": n, "r": r, "groups": dict(zip(groups, cells))}
        rows.append([label, n, f"{r:.1%}", f"{rank['step_s'] * n / one['step_s'] - 1:.0%}", *cells])
    table("What a rank repeats under tensor parallelism (ms on one chip, then on each rank)",
          ["model", "chips", "r", "chip time over ideal", *groups], rows)

    # 3. crossover: hand formula against the model
    rows, out["crossover"] = [], []
    terms = rack.measured_terms()["terms"]
    for m, s, how in [(m, "tp", h) for m in MODELS for h in ("ring", "switch")] + [("qwen4", "ep", "ring")]:
        ns = [n for n in RANKS[m][s] if n <= 72]
        points = [(1, steps[m]["step_s"])] + [(n, steps[f"{m}/{s}{n}"]["step_s"]) for n in ns]
        r = a.replicated_share(steps[m], steps[f"{m}/{s}{ns[-1]}"])
        size, count = [(o[1], o[2]) for o in rack.traffic(shapes[m], s, ns[-1], BATCH)["ops"]][0]
        for latency in a.LATENCIES:
            kind = "all_reduce" if s == "tp" else "all_to_all"

            def one_call(n):
                level = rack.scaleup_level("nvl72", 72)
                with a.collective_times(latency):
                    return rack.flat(kind, size, n, level, how)["seconds"]
            if latency == "a100":
                a0, a1, eta = (float(terms[kind][k]) for k in ("latency_us", "latency_per_peer_us", "bandwidth_efficiency"))
                wire = size / (eta * a.PORT_MEASURED) * (2 if how == "ring" and s == "tp" else 1)
                fixed, per = a0 * 1e-6 + wire, a1 * 1e-6
                if how == "switch":
                    fixed, per = fixed + per, 0.0
            elif how == "switch":
                fixed, per = one_call(ns[-1]), 0.0
            else:
                per = (one_call(64) - one_call(4)) / 60
                fixed = one_call(4) - 3 * per
            hand = a.crossover(steps[m]["step_s"], r, count, fixed, per)
            n, found = 1.5, None
            while n <= ns[-1]:
                if count * one_call(n if n >= 2 else 2) >= at(points, n):
                    found = n
                    break
                n += 0.05
            out["crossover"].append({"model": m, "strategy": s, "algorithm": how, "latency": latency, "hand": hand, "model_n": found, "limit": ns[-1], "r": r})
            rows.append([MODELS[m][0], f"{s}, {'all-to-all' if s == 'ep' else how}", latency, "never" if hand is None else f"{hand:.1f}" if hand <= ns[-1] else f"above {ns[-1]}",
                         f"{found:.1f}" if found else f"above {ns[-1]}"])
    table("Chip count where the network takes as long as the chip", ["model", "split", "latency", "hand formula", "model"], rows)

    # 4. ring, tree, in-switch
    rows, out["reduction"] = [], []
    for m, s, n in (("qwen4", "tp", 8), ("qwen4", "tp", 16), ("qwen3_8b", "tp", 32)):
        for how in ("ring", "tree", "switch"):
            pair = [run(m, s, n, algorithm=how, latency=lat) for lat in a.LATENCIES]
            out["reduction"] += pair
            rows.append([MODELS[m][0], f"{s} {n}", how, *(ms(x["comm_s"]) for x in pair), *(f"{x['scaling_efficiency']:.0%}" for x in pair)])
    table("Ring, tree and in-switch reduction", ["model", "split", "reduction", "network ms, A100", "network ms, GB200", "efficiency, A100", "efficiency, GB200"], rows)

    # 5. port size
    rows, out["ports"] = [], []
    for m, s, n in (("qwen4", "tp", 8), ("qwen4", "tp", 16), ("qwen4", "ep", 64), ("qwen3_8b", "tp", 32)):
        base = None
        for f in (1, 1 / 2, 1 / 4, 1 / 8, 1 / 16):
            x = run(m, s, n, port_fraction=f, latency="gb200")
            base = base or x
            lv, e, t = x["levels"]["nvl72"], x["energy_j_per_step"], x["rack_tokens_per_step"]
            out["ports"].append(x)
            rows.append([f"{MODELS[m][0]}, {s} {n}", f"{f:g}", x["network"]["nvl72"]["switches"], f"{lv['ports_used']}/{lv['ports_installed']}",
                         f"{ms(x['step_s'])} ({x['step_s'] / base['step_s'] - 1:+.1%})", f"{(e['chips_compute_j'] + e['chips_waiting_j']) / t:.3f}",
                         f"{lv['switch_j'] / t:.3f}", f"{lv['lanes_idle_j'] / t:.4f}", f"{lv['lane_use']:.2%}", f"{x['j_per_token']:.3f}"])
    table("Port size, GB200 latency", ["model, split", "port", "switches", "switch ports used", "step ms", "chips J/token", "switches J/token",
                                       "idle lanes J/token", "lanes busy", "total J/token"], rows)

    # 6. copper and optics
    rows, out["media"] = [], []
    for rate in a.LANE_RATES:
        for hosts in (8.0, 16.0):
            c = [a.medium(rate, x, hosts) for x in (0.5, 1.0, 2.0, 3.0)]
            out["media"] += c
            rows.append([f"{rate} Gb/s", f"{hosts:g} dB", f"{c[0]['reach_m']:.2f}", *(f"{x['medium']} {x['pj_per_bit']:.2f}" for x in c), c[0]["basis"]])
    table("Copper or co-packaged optics (pJ/bit)", ["lane", "both hosts, at 53 GHz", "copper reach m", "0.5 m", "1 m", "2 m", "3 m", "loss budget"], rows)
    full, x = rack.scaleup_level("nvl72", 64), run("qwen4", "ep", 64, latency="gb200")
    rows = []
    for name, pj in (("copper, 200 Gb/s at 1 m", a.medium(200, 1.0)["copper_pj_per_bit"]), ("co-packaged optics", rack.optical_pj_per_bit())):
        # both directions of every GPU-to-switch lane; the switch's typical power already holds its own copper lanes
        watts = 2 * 64 * a.PORT_MEASURED * 8 * pj * 1e-12
        rows.append([name, f"{pj:.2f}", f"{watts / 1e3:.2f}", f"{watts * x['step_s'] / 1024:.4f}", f"{watts / 8 * x['step_s'] / 1024:.4f}"])
        out.setdefault("media_rack", []).append({"medium": name, "pj_per_bit": pj, "watts_full_port": watts})
    rows.append(["the switches themselves", "", f"{full.switches * full.switch_w / 1e3:.2f}", f"{full.switches * full.switch_w * x['step_s'] / 1024:.4f}",
                 f"{5 * full.switch_w * x['step_s'] / 1024:.4f}"])
    table("64 chips, every lane on: links against switches", ["", "pJ/bit", "kW, full port", "J/token, full port", "J/token, one-eighth port"], rows)

    # 7. beyond one switched domain (fitted terms: nothing published covers the scale-out)
    rows, out["beyond"] = [], []
    for s, topo, ns in (("ep", "dgx_h100_nvswitch", (8, 64, 128, 256)), ("dp", "nvl72", (72, 144)), ("pp", "nvl72", (8, 32))):
        for n in ns:
            for lat in ("gb200",):
                x = run("qwen4", s, n, topology=topo, latency=lat)
                out["beyond"].append(x)
                far = x["levels"].get("scale_out")
                # all-to-all latency between domains is our 4-GPU per-peer term times the peers: an upper bound. Bytes alone: a lower one.
                x["bytes_only_efficiency"] = x["scaling_efficiency"] * x["step_s"] / (x["step_s"] - (far["latency_s"] if far else 0))
                rows.append([f"{s} {n}", f"{topo}, {n // rack.components()['domains'][topo]['gpus'] or 1} domain(s)", ms(x["compute_s"]), ms(x["comm_s"]),
                             f"{ms(far['seconds'])} ({ms(far['bandwidth_s'])})" if far else "", f"{x['scaling_efficiency']:.0%} ({span(x['efficiency_range'], '{:.0%}'.format)})", f"{x['bytes_only_efficiency']:.0%}",
                             f"{x['j_per_token']:.3f}"])
    table("Qwen4 beyond one switched domain", ["split", "network", "chip ms", "network ms", "of it between domains (bytes alone)", "efficiency", "with bytes alone between domains", "J/token"], rows)

    # 8. training
    rows, out["training"] = [], []
    for m, (label, path, _) in ({} if REALISTIC else TRAIN).items():
        one = steps[f"train/{m}"]
        shape = rack.model_shape(str(ROOT / path), one["activation_format"])
        for s, ns in (("dp", (8, 64, 512)), ("ep", (8, 64, 256)), ("pp", (8,))):
            for n in ns:
                if s == "ep" and not shape["experts"]:
                    continue
                try:
                    x = a.scale(shape, one, n, topology="dgx_h100_nvswitch", strategy=s, algorithm="ring")
                except ValueError as refused:
                    rows.append([label, f"{s} {n}", "", "", "", "", f"does not fit: {str(refused).split('each chip ')[-1]}"])
                    continue
                out["training"].append(x)
                rows.append([label, f"{s} {n}", ms(x["compute_s"]), ms(x["comm_s"]), ms(x["levels"].get("scale_out", {}).get("seconds", 0)), ms(x["bubble_s"]),
                             f"{x['scaling_efficiency']:.0%} ({span(x['efficiency_range'], '{:.0%}'.format)})"])
        # 8 pipeline stages in a domain, data parallel across domains: each chip sums its own stage's gradients over its own port
        for n in (64, 512):
            grads, hop = one["training"]["gradient_bytes"] / 8, 0.0
            level = rack.scaleout_level(n // 8, 8)
            sync = rack.flat("all_reduce", grads, n // 8, level, "ring")["seconds"]
            pipe = a.scale(shape, one, 8, topology="dgx_h100_nvswitch", strategy="pp", algorithm="ring") if not one.get("memory") else None
            if pipe:
                step = pipe["step_s"] + sync
                eff = one["step_s"] / step
                out["training"].append({"model": m, "strategy": "pp8 x dp", "gpus": n, "step_s": step, "sync_s": sync, "bubble_s": pipe["bubble_s"], "scaling_efficiency": eff})
                rows.append([label, f"pp 8 x dp {n // 8}", ms(pipe["compute_s"]), ms(pipe["comm_s"] + sync), ms(sync), ms(pipe["bubble_s"]), f"{eff:.0%}"])
    if REALISTIC:
        out["network_range"] = a.network_range()
        OUT.write_text(json.dumps(out, indent=1, default=str) + "\n")
        return
    table("Training, EXTRAPOLATED: batch 1 x 4,096 tokens per chip, 8-chip domains, one 400 Gb/s port per chip, ring",
          ["model", "split", "chip ms", "network ms", "of it between domains", "pipeline fill and drain ms", "efficiency"], rows)
    out["network_range"] = a.network_range()
    OUT.write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()

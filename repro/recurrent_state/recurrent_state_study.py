"""A recurrent state twice as wide: what it costs, on which machine, and what belongs to the machine (docs/studies/recurrent_state.md).

    python repro/recurrent_state/recurrent_state_study.py hand            # the equation, filled in; no engine
    python repro/recurrent_state/recurrent_state_study.py price GROUP ... # simulate the points of a group that points.json lacks
    python repro/recurrent_state/recurrent_state_study.py tables          # write the study's tables from points.json

``S_t = a_t S_(t-1) + b_t (v_t - a_t S_(t-1) k_t) k_t^T``, FP32, one a head. No chip here but the A100, H100 and TPU v6e exists. Nothing is said about how well a model learns."""
from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
POINTS = HERE / "points.json"
MODEL = ROOT / "data/models/qwen4_35b_a3b/config.json"
LAYERS, WIDTH, MIB = 30, 2048, 2**20

# name: (state rows, state columns, query and key heads, value heads). ``released`` is Qwen4-35B-A3B's own layer: 32 states of 128 x 128, each key shared by two of them.
VARIANTS = {"released": (128, 128, 16, 32), "keys32": (128, 128, 32, 32), "wide": (256, 256, 16, 32), "wide_half": (256, 256, 8, 16), "heads64": (128, 128, 32, 64)}
LABELS = {"released": "32 of 128 x 128 (as released)", "keys32": "the same with 32 key heads", "wide": "32 of 256 x 256: twice the state, same heads",
          "wide_half": "16 of 256 x 256: same width", "heads64": "64 of 128 x 128: twice the heads"}


# ---------------------------------------------------------------- the equation

def cells(variant):
    k, v, _, heads = VARIANTS[variant]
    return k * v * heads


def state_bytes(variant, users=1, layers=1):
    return 4 * cells(variant) * users * layers


def projection_weights(variant):
    """Weights of the layer's four products with stored matrices: q, k and v; the output gate; a and b; the way out."""
    k, v, keys, heads = VARIANTS[variant]
    return WIDTH * (2 * keys * k + heads * v + heads * v + 2 * heads + heads * v)


# Element operations a state cell: how the update is written. Each lane does one multiply, add or multiply-add a clock.
#   six_pass, fused : decay (1 multiply), S k, the rank-1 write, S q (3 multiply-adds)      the engine's
#   scaled          : the decay kept as one number beside the state, S = c T, so T takes only the 3 multiply-adds; exact in real arithmetic, T is rescaled now and then
#   deferred(w)     : T is read at k and q together (2), the last w inputs are added as low rank, 2 (w - 1)/2 (k + v) a head, and T is written once in w steps (w multiply-adds a cell each time) and rescaled then
def lane_ops(variant, how="fused", window=16):
    k, v, _, _ = VARIANTS[variant]
    return {"six_pass": 4.0, "fused": 4.0, "scaled": 3.0, "deferred": 3.0 + 1 / window + (window - 1) * (k + v) / (k * v)}[how]


def bytes_a_cell(variant, how="fused", window=16):
    k, v, _, _ = VARIANTS[variant]
    if how == "deferred":           # the whole state read, 1/w of it written; w/2 stored pairs of k + v numbers read, one written
        return 4 * (1 + 1 / window) + 4 * ((window - 1) / 2 + 1) * (k + v) / (k * v)
    return {"six_pass": 32.0, "fused": 8.0, "scaled": 8.0}[how]


# rate of lane operations (one a lane and clock) and bytes a second to the memory that holds the state, as each chip's file states them
MACHINES = {
    "a100": {"name": "A100", "lane_ops": 108 * 64 * 1.41e9, "memory": 2.039e12 * 0.857, "sram_mib": 40},
    "h100": {"name": "H100", "lane_ops": 132 * 128 * 1.98e9, "memory": 3.35e12 * 0.89, "sram_mib": 50},
    "tpu_v6e": {"name": "TPU v6e", "lane_ops": 1024 * 1.750946e9, "memory": 1.638e12 * 0.89, "sram_mib": 128},
    "base": {"name": "Base, 45 nm", "lane_ops": 1024 * 165.976e6, "memory": 0.90e12, "sram_mib": 16},
    "split": {"name": "Split, 45 nm", "lane_ops": 2560 * 165.976e6, "memory": 0.90e12, "sram_mib": 2},
}


def floor(machine, variant, users=16, how="fused", layers=LAYERS, memory=1.0, lanes=1.0):
    """Seconds of the state's update over ``layers``: (on the lanes, on the memory). The longer one binds."""
    m, n = MACHINES[machine], cells(variant) * users * layers
    return lane_ops(variant, how) * n / (m["lane_ops"] * lanes), bytes_a_cell(variant, how) * n / (m["memory"] * memory)


# ---------------------------------------------------------------- the engine

def config(variant=None, mixer=None, layers=None):
    """The released model with another recurrent layer, or grouped-query attention in all layers (``gqa``), or all recurrent."""
    c = json.loads(MODEL.read_text())
    t = c.get("text_config", c)
    if variant:
        t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_num_key_heads"], t["linear_num_value_heads"] = VARIANTS[variant]
    if mixer == "gqa":
        c["vlsr_swap"] = {"mixer": dict(type="gqa", n_heads=16, n_kv_heads=2, head_dim=256, qk_norm=True, output_gate="fused_q", rotary_dim=64)}
    if isinstance(mixer, str) and mixer.startswith("written:"):
        import recurrent_state_mixers  # noqa: F401  registers gdn_written
        rows, cols, keys, heads = VARIANTS[variant]
        c["vlsr_swap"] = {"mixer": dict(type="gdn_written", how=mixer.split(":")[1], rows=rows, cols=cols, keys=keys, heads=heads),
                          "layers": [i for i, kind in enumerate(t["layer_types"]) if kind == "linear_attention"]}
    if layers == "recurrent":
        t["layer_types"], t["full_attention_interval"] = ["linear_attention"] * t["num_hidden_layers"], None
    return c


@contextmanager
def machine_edit(memory=1.0, sram_mib=None, sram_rate=None, capacity=True, one_kernel=False):
    """A machine nobody built: ``memory`` times the rate of the off-chip memory and its channel (not of the bus on the die), ``sram_mib`` of on-chip SRAM at ``sram_rate`` bytes a second.
    ``capacity``: room for a model that does not fit, at the same rates. Area is not checked here: the page states it."""
    import vlsr.design as design
    load = design._load_design_hardware

    def edited(*a, **k):
        hw = load(*a, **k)
        levels = []
        for m in hw.memory:
            if m.name == "hbm":
                ceilings = {f: getattr(m, f) * memory for f in ("bandwidth_bytes_per_s", "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s") if getattr(m, f)}
                m = replace(m, **ceilings, capacity_bytes=m.capacity_bytes * (4096 if capacity else 1))
            if sram_mib and m.name in ("sram", "l2", "vmem"):
                m = replace(m, capacity_bytes=float(sram_mib * MIB), bandwidth_bytes_per_s=sram_rate or m.bandwidth_bytes_per_s)
            levels.append(m)
        links = {n: replace(x, lane_rate_gbps=x.lane_rate_gbps * memory) if n.startswith("hbm_") and x.lane_rate_gbps else x for n, x in hw.links.items()} if memory != 1 and hw.name.startswith(("nvidia", "google")) else hw.links
        # Our own chips keep the lane rate of their channel: 80 Gb/s does not close at 45 nm, and the channel is not what binds them.
        # The TPU's file states no rate for the integers of the model's n-gram hash (0.01% of the step) and refuses the model. Given its rate for comparisons, an assumption.
        units = [replace(c, vector_rates={**dict.fromkeys(("int_add", "int_and", "int_compare", "int_mul", "int_shift_left", "int_sub"), c.vector_rates["compare"]), **c.vector_rates}) if hw.name.startswith("google") and c.vector_rates else c
                 for c in hw.compute]
        # What lies between a user's projections is one kernel, as the built-in layer's update is.
        fusion = replace(hw.fusion, patterns=(*hw.fusion.patterns, "open_core"), overlap={**(hw.fusion.overlap or {}), "open_core": True}) if one_kernel else hw.fusion
        return replace(hw, memory=levels, links=links, compute=units, fusion=fusion)
    design._load_design_hardware = edited
    try:
        yield
    finally:
        design._load_design_hardware = load


@contextmanager
def fused(how):
    """How the update is launched. ``None``: as the engine decides, which on the H100 and the TPU is six passes: their files do not name the fused kernel. True: one pass, which GPUs run (the A100's file quotes the kernel) and any vector unit can. False: six passes."""
    import vlsr.gpu_sampler as g
    decide = g.fused_recurrence
    if how is not None:
        g.fused_recurrence = lambda build, hw: {"gdn_fused_decode": how}
    try:
        yield
    finally:
        g.fused_recurrence = decide


FILES = {"a100_board": "examples/systems/nvidia_a100_sxm4_80gb_hgx4.yaml", "a100": "examples/systems/nvidia_a100_sxm4_80gb_vllm_graph.yaml", "h100": "examples/systems/nvidia_h100_sxm_vllm_graph.yaml", "tpu_v6e": "vlsr/presets/hw/real/google_tpu_v6e.yaml"}
SPLITS = {"base": {}, "ports": dict(ports=512), "lanes": dict(vector=20, shared=2), "split": dict(ports=512, load=16, vector=20, shared=2)}
KIND = (("optimizer", r"optim|adamw|grad_"), ("all-reduce", r"allreduce|all_reduce"), ("state", r"open_core|open_state|open_around|state_|kv_mem|delta$|readout|gdn_recurrent|chunk"), ("around the state", r"conv1d|qk_l2norm_gates|qk_gates|gated_norm"),
        ("projections", r"in_proj|out_proj|open_\w+_proj"), ("experts", r"experts|router|moe|mlp(?!_hc)|shared"), ("residual streams", r"_hc|hc_"))


def kind(op, recurrent):
    leaf = re.sub(r"^L\d+\.", "", op)
    for name, pattern in KIND:
        if re.search(pattern, leaf) and not (name in ("projections", "state", "around the state") and not recurrent):
            return name
    return "attention" if op.startswith("L") else "head and sampling"


def price(job):
    """One simulated step. ``job``: machine, variant or mixer, users, context, phase, how (None, True, False), and edits of the machine."""
    import yaml
    import vlsr.asserted
    vlsr.asserted.sensitivities = lambda *a, **k: {}        # a report beside the answer; changes no result
    job = dict({"variant": "released", "users": 16, "context": 4096, "phase": "decode", "how": None}, **job)
    m = job["machine"]
    with tempfile.TemporaryDirectory() as tmp, fused(job["how"]), machine_edit(**job.get("edit", {}), one_kernel=str(job.get("mixer")).startswith("written")):
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(config(job["variant"], job.get("mixer"), job.get("layers"))))
        try:
            if m in SPLITS:
                from repro.fixed_area.study import design
                from vlsr.chipspec import compile_chip, runner
                r = runner.evaluate(compile_chip(design(mapper="analytic", **SPLITS[m])), str(path), job["users"], job["context"], job["phase"], keep_result=True, options={"estimate_range": False})
                if r.get("error"):
                    return {**job, "refused": str(r["error"])[:300]}
                full = r.get("result") or r
                ops, step, joules = full["report"]["ops"], r["step_time_s"], r["energy_j_per_token"]
                rate = r["tokens_per_s"]
            else:
                from vlsr.design import evaluate_config
                file = ROOT / FILES[m]
                build = {"gdn_chunk_size": 64, **({"hybrid_training": True} if job["phase"] == "train" else {"sampling_implementation": "gumbel_max"})}
                full = evaluate_config({"hardware": yaml.safe_load(file.read_text()),
                                        "workload": {"model": str(path), "phase": job["phase"], "batch": job["users"], "context": job["context"], "build": build, **({"parallelism": {"tp": job["chips"]}} if job.get("chips") else {}),
                                                     **({"optimizer": "adamw"} if job["phase"] == "train" else {}), "precision": {"weights": "bf16" if job["phase"] == "train" else "int8", "activations": "bf16", "kv_cache": "bf16", "compute": "bf16"}},
                                        "options": {"exclude_terms": ["launch"], "estimate_range": False, **({"fmt_fallback": {"fp32": "bf16"}} if m == "tpu_v6e" else {})}}, detail="operation_times", config_dir=file.parent)
                ops, res = full["report"]["ops"], full["results"]
                step, rate = res["step_time_s"], res["tokens_per_s"]
                joules = sum((res.get("energy_by_component") or {}).values()) / (rate * step) if rate and res.get("energy_by_component") else None
        except (ValueError, KeyError) as error:
            return {**job, "refused": f"{type(error).__name__}: {error}"[:300]}
    recurrent = {o["name"].split(".")[0] for o in ops if re.search(r"^L\d+\.(state_|gdn_rec|chunk|in_proj_qkv|open_qkv)", o["name"])}
    out = {**job, "tokens_per_s": rate, "step_s": step, "joules_a_token": joules, "kinds": {}, "state": {"bound": {}, "bytes": {}, "terms_s": {}}, "layer_mixer_s": {}}
    for o in ops:
        layer = o["name"].split(".")[0]
        what = kind(o["name"], layer in recurrent)
        row = out["kinds"].setdefault(what, {"time_s": 0.0, "energy_j": 0.0})
        row["time_s"] += o["time_s"]
        row["energy_j"] += o["energy_j"] or 0.0
        if what in ("state", "around the state", "projections", "attention"):
            out["layer_mixer_s"][layer] = out["layer_mixer_s"].get(layer, 0.0) + o["time_s"]
        if what == "state":
            s = out["state"]
            s["bound"][o["bound_by"]] = s["bound"].get(o["bound_by"], 0.0) + o["time_s"]
            for a, table in (("bytes_by_level", "bytes"), ("terms_s", "terms_s")):
                for k, v in (o.get(a) or {}).items():
                    s[table][k] = s[table].get(k, 0.0) + v
    return out


def short(x):
    """Seven digits are kept."""
    return float(f"{x:.7g}") if isinstance(x, float) else {k: short(v) for k, v in x.items()} if isinstance(x, dict) else x


def key(job):
    return json.dumps(job, sort_keys=True)


def jobs(group):
    real, ours = ("a100", "h100", "tpu_v6e"), ("base", "split")
    if group == "splits":           # which part of the die the larger state asks for
        return [dict(machine=m, variant=v) for m in SPLITS for v in ("released", "wide", "wide_half")]
    if group == "main":
        return [dict(machine=m, variant=v, users=u, how=True) for m in real + ours for v in VARIANTS for u in (1, 16, 64)]
    if group == "launches":
        return [dict(machine=m, variant=v, users=u, how=h) for m in real for v in ("released", "wide") for u in (1, 16, 64) for h in (False,)]
    if group == "attention":        # one layer of each kind; the length where they cost the same
        return [dict(machine=m, variant=None, mixer="gqa", users=u, context=c) for m in real + ours for u in (1, 16) for c in (1024, 2048, 4096, 8192, 16384, 32768, 131072)]
    if group == "memory":
        return [dict(machine=m, variant=v, users=16, how=True, edit=dict(memory=10.0)) for m in real + ours for v in ("released", "wide")]
    if group == "sram":
        return [dict(machine=m, variant=v, users=u, how=True, edit=dict(sram_mib=mib)) for m in real + ours for v, u, mib in (("released", 1, 64), ("released", 16, 1024), ("wide", 1, 256))]
    if group == "chips":
        return [dict(machine="a100_board", variant=v, users=u, how=True, chips=n) for v in ("released", "wide") for u in (1, 16, 64) for n in (1, 2, 4)]
    if group == "written":
        return [dict(machine=m, variant=v, mixer=f"written:{h}") for m in real + ours for v in ("released", "wide") for h in ("fused", "scaled", "deferred", "deferred_arrays")]
    if group == "training":
        return [dict(machine=m, variant=v, users=1, phase="train") for m in ("a100", "h100") for v in ("released", "wide", "wide_half", "heads64")]
    if group == "prompt":
        return [dict(machine=m, variant=v, users=1, phase="prefill") for m in real + ours for v in ("released", "wide", "wide_half", "heads64")]
    raise SystemExit(f"no group {group}")


def load():
    return json.loads(POINTS.read_text()) if POINTS.exists() else {}


def run(groups, workers=12):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    held = load()
    todo = {key(j): j for g in groups for j in jobs(g) if "tokens_per_s" not in held.get(key(j), {})}
    with ProcessPoolExecutor(workers) as pool:
        waiting = {pool.submit(price, j): k for k, j in todo.items()}
        for f in as_completed(waiting):
            held[waiting[f]] = short(f.result())
            r = f.result()
            print({k: r.get(k) for k in ("machine", "variant", "mixer", "users", "context", "phase", "how")}, r.get("tokens_per_s") or r.get("refused"), flush=True)
            POINTS.write_text(json.dumps(held, indent=0, sort_keys=True) + "\n")


def hand():
    print("variant, state MiB a user and layer, all layers GiB at 16 users, read and written GiB, weights around it M")
    for v in VARIANTS:
        print(f"{v:10s} {state_bytes(v) / MIB:5.1f} {state_bytes(v, 16, LAYERS) / 2**30:7.3f} {2 * state_bytes(v, 16, LAYERS) / 2**30:7.3f} {projection_weights(v) / 1e6:6.1f}")
    print("ms over 30 layers, 16 users: lanes, memory")
    for m in MACHINES:
        for v in ("released", "wide", "wide_half"):
            print(f"{m:8s} {v:10s}", {h: tuple(round(1e3 * x, 2) for x in floor(m, v, how=h)) for h in ("fused", "scaled", "deferred")})


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "hand"
    if command == "hand":
        hand()
    elif command == "price":
        run(sys.argv[2:])
    else:
        import recurrent_state_tables
        recurrent_state_tables.main()

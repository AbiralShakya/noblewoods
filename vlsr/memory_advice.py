"""What fills an accelerator's memory for one step, biggest first, and which choices would make the step fit.

Counts come from the workload builder's own graph of the step in the formats the run uses, so they are the bytes the simulator places. ``advise`` tries each choice that people use for the
model at hand and recounts; it never changes a run. ``vlsr.roofline`` and ``vlsr.api`` add its text to a refusal for lack of memory, and the architecture answer carries the same table.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

NAMES = {"experts": "experts", "ngram_table": "n-gram lookup table", "linear_attn": "linear attention", "attn": "attention", "shared_expert": "shared experts", "mlp": "feed-forward",
         "moe_latent": "projections around the experts", "router": "routers", "embed_tokens": "embedding", "lm_head": "output head", "vector": "norms and small vectors",
         "hc": "hyper-connections", "indexer": "sparse-attention index", "compressor": "attention compressor", "ple_proj": "lookup projections"}
STATE = OrderedDict(kv_cache="key-value cache", recurrent_state="recurrent state", activation="activations", gradient="gradients", master_weight="master weights",
                    optimizer_state="optimizer moments")


def table(wl) -> List[Dict[str, Any]]:
    """The step's memory by component: name, class, format, bytes and place, biggest first."""
    from vlsr.lookup_tables import FETCH, is_table
    from vlsr.split_step import held_bytes, weight_bytes
    rows = [{"component": row["component"], "name": NAMES.get(row["component"], row["component"]), "class": "weights", "format": row["format"], "bytes": row["bytes"], "place": "chip"}
            for row in weight_bytes(wl)]
    held = held_bytes(wl)
    rows += [{"component": cls, "name": name, "class": cls, "format": None, "bytes": held[cls], "place": "chip"} for cls, name in STATE.items() if held.get(cls)]
    for op in wl.ops:
        if op.name.endswith(FETCH):
            rows += [{"component": "ngram_table", "name": NAMES["ngram_table"], "class": "weights", "format": a.tensor.fmt, "bytes": a.tensor.bytes, "place": "host"}
                     for a in op.accesses if is_table(a.tensor.name)]
    return sorted(rows, key=lambda row: -row["bytes"])


def _graph(cfg, point: Mapping[str, Any], precision, **edit):
    from vlsr.lookup_tables import off_chip
    from vlsr.run import make_scenario
    from vlsr.split_step import StepEdit, rank_workload
    lookup = edit.pop("lookup", None)
    phase = "train" if str(point["phase"]).startswith("train") else point["phase"]
    build = point.get("build") or {}
    optimizer = (build.get("optimizer") or "adamw") if phase == "train" else None
    options = {"hybrid_training": True, **({"muon_ns_iterations": 5} if optimizer == "muon" else {})} if phase == "train" else {}
    wl = rank_workload(cfg, make_scenario(phase, point["batch"], point["context"], precision or {}, None, optimizer), None, StepEdit(build=options, **edit))
    return off_chip(wl, lookup)[0] if lookup else wl


def run_formats(chip: Any, precision: Optional[Mapping[str, str]], training: bool, own: Optional[str] = None) -> Dict[str, Optional[str]]:
    """The formats a run on ``chip`` takes when it states none: the checkpoint's ``own``, or what the chip's file states."""
    from vlsr import api
    roles = ("weights", "activations", "kv_cache", "compute")
    if training:
        return {**dict.fromkeys(roles, "bf16"), **(precision or {})}
    data = api._read(chip)[0] or {}
    if api._is_chip_spec(data):
        from vlsr.chipspec import compile_chip
        compiled = compile_chip(chip)
        if compiled.kind != "design":
            return dict.fromkeys(roles, "bf16")
        from vlsr.design import _read_mapping
        data = _read_mapping(compiled.base_path)
    return {**dict.fromkeys(roles, own), **((data.get("workload") or {}).get("precision") or {}), **(precision or {})}


def advise(model: str, chip: Any, *, phase: str, batch: int, context: int, precision=None, build=None, capacity_bytes: Optional[float] = None, reserved_bytes: float = 0.0,
           formats: Optional[str] = None, lookup: Optional[str] = None, train_format: Optional[str] = None, train_table: Optional[str] = None, recompute: Optional[str] = None) -> Dict[str, Any]:
    """What the step holds, what the chip has, and each choice's new total."""
    from vlsr.lookup_tables import is_table, link_of
    from workloads.hf import load_config
    cfg = load_config(str(model))
    training = str(phase).startswith("train")
    point = dict(phase=phase, batch=batch, context=context, build=build)
    stated = run_formats(chip, precision, training, cfg.weight_dtype)
    hw = _hardware(chip, model, batch, context)
    if capacity_bytes is None:
        from vlsr.mappers.base import level_capacity
        capacity_bytes = max(level_capacity(hw, m) for m in hw.memory if m.kind != "cache")
    now = _graph(cfg, point, stated, formats=formats, lookup=lookup, **({"train_format": train_format, "train_table": train_table, "recompute": recompute} if training else {}))
    # The graph is the whole training step; a backward pass alone has no optimizer beside it.
    mine = lambda wl: [r for r in table(wl) if phase != "train_bwd" or r["class"] not in ("master_weight", "optimizer_state")]
    rows = mine(now)
    total = lambda wl: reserved_bytes + sum(r["bytes"] for r in mine(wl) if r["place"] == "chip")
    need = total(now)
    has_table = lookup is None and any(is_table(name) for name in now.tensors())
    choices: List[Dict[str, Any]] = []

    def offer(what, ask, wl, cost):
        size = total(wl)
        if size < need * 0.995:
            choices.append({"what": what, "ask": ask, "needed_bytes": size, "saves_bytes": need - size, "fits": size <= capacity_bytes, "cost": cost, "by_component": mine(wl)})

    host = {"lookup": "host"} if has_table else {"lookup": lookup}
    if training:
        asked = {k: v for k, v in dict(train_format=train_format, train_table=train_table, recompute=recompute).items() if v}
        adam = ((build or {}).get("optimizer") or "adamw") == "adamw"
        table_part = {"train_table": "host" if link_of(hw) else "rows"} if has_table and not train_table else {}
        for what, more, cost in (("the lookup table updated by rows and kept in host memory" if table_part.get("train_table") == "host" else "the lookup table updated by rows", table_part, ""),
                                 ("BF16 gradients and 16-bit remainders of the master weights (Megatron's precision-aware optimizer)", {"train_format": "precision-aware"} if adam else {}, ""),
                                 ("Megatron's precision-aware optimizer with BF16 moments as well", {"train_format": "precision-aware-bf16"} if adam else {}, "quality: check on the model; Megatron offers it, off by default"),
                                 ("8-bit moments (bitsandbytes)", {"train_format": "adamw-8bit"} if adam else {}, "quality: the paper finds no loss on its tasks"),
                                 ("each layer run again in the backward pass", {"recompute": "layers"}, "about one more forward pass of time"),
                                 ("together: " + ", ".join([*(["the table by rows"] if table_part else []), *(["BF16 gradients and moments"] if adam else []), "layers run again"]), {**table_part, **({"train_format": "precision-aware-bf16"} if adam else {}), "recompute": "layers"}, "")):
            if more and any(asked.get(k) != v for k, v in more.items()):
                offer(what, more, _graph(cfg, point, stated, **{**asked, **more}), cost)
    elif has_table:
        link = link_of(hw)
        offer("the lookup table in host memory, as servers keep it", {"lookup": "host"}, _graph(cfg, point, stated, formats=formats, **host),
              "the rows are read while earlier layers run" if link else "this chip has no host link: it would need one")
    if not training:
        others = dict(stated)
        if cfg.checkpoint_formats and formats is None:
            offer("the checkpoint's released formats", {"formats": "released"}, _graph(cfg, point, stated, formats="released", lookup=lookup), "as published by the model's authors")
            if has_table:
                offer("released formats and the table in host memory", {"formats": "released", "lookup": "host"}, _graph(cfg, point, stated, formats="released", **host), "")
        if formats is None and stated["weights"] in ("bf16", "fp16", "fp32"):
            others["weights"] = "int8"
            offer("weights in 8 bits", {"precision": {"weights": "int8"}}, _graph(cfg, point, others, lookup=lookup), "quality: check the model's own 8-bit release")
            if has_table:
                offer("weights in 8 bits and the table in host memory", {"precision": {"weights": "int8"}, "lookup": "host"}, _graph(cfg, point, others, **host), "")
    cache = sum(r["bytes"] for r in rows if r["class"] in ("kv_cache", "recurrent_state"))
    if not training and batch > 1 and cache > 0.02 * need:
        offer("one sequence at a time", {"batch": 1}, _graph(cfg, {**point, "batch": 1}, stated, formats=formats, lookup=lookup), "less work in parallel")
    chips = math.ceil(need / capacity_bytes)
    out = {"needed_bytes": need, "capacity_bytes": capacity_bytes, "fits": need <= capacity_bytes, "by_component": rows, "options": sorted(choices, key=lambda c: (not c["fits"], -c["needed_bytes"] if c["fits"] else c["needed_bytes"])),
           "chips_at_least": chips, "formats": {k: v for k, v in stated.items() if v} if formats is None else formats}
    out["text"] = text(out, Path(str(model)).parent.name if Path(str(model)).name == "config.json" else str(model))
    return out


def _hardware(chip, model, batch, context):
    from vlsr import api
    from vlsr.design import _hardware_config, _load_design_hardware
    data, root = api._read(chip)
    if data is not None and api._is_chip_spec(data):
        from vlsr.chipspec import compile_chip
        from vlsr.chipspec.runner import hardware_spec
        return hardware_spec(compile_chip(chip), str(model), batch, context)
    if data is None:
        data = {"hardware": {"extends": chip}}
    config = data if "hardware" in data else {"hardware": data}
    return _load_design_hardware(_hardware_config(dict(config), root or Path.cwd()))


def text(advice: Mapping[str, Any], model: str = "the model") -> str:
    """The advice in words, for a refusal."""
    gb = lambda size: f"{size / 1e9:,.1f} GB"
    on_chip = [r for r in advice["by_component"] if r["place"] == "chip"]
    big = [r for r in on_chip if r["bytes"] >= 0.01 * advice["needed_bytes"]][:6]
    rest = sum(r["bytes"] for r in on_chip) - sum(r["bytes"] for r in big)
    lines = [f"{model} needs {gb(advice['needed_bytes'])} and the chip has {gb(advice['capacity_bytes'])}. It holds "
             + ", ".join(f"{r['name']} {gb(r['bytes'])}" + (f" ({r['format']})" if r["format"] else "") for r in big) + (f", everything else {gb(rest)}" if rest > 0 else "") + "."]
    fits = [c for c in advice["options"] if c["fits"]]
    for c in fits[:4]:
        lines.append(f"It fits with {c['what']}: {gb(c['needed_bytes'])}, {gb(advice['capacity_bytes'] - c['needed_bytes'])} free" + (f" ({c['cost']})" if c["cost"] else "") + f". Ask: {_ask(c['ask'])}.")
    if not fits:
        for c in advice["options"][:3]:
            lines.append(f"Not enough alone: {c['what']}, {gb(c['needed_bytes'])}. Ask: {_ask(c['ask'])}.")
        least = min([advice["needed_bytes"], *(c["needed_bytes"] for c in advice["options"])])
        lines.append(f"It takes at least {math.ceil(least / advice['capacity_bytes'])} of these chips to hold it (vlsr rack --strategy ep_tp or pp_ep_tp).")
    if advice["options"]:
        lines.append("Each Ask is a field of the workbench's architecture request and of vlsr.split_step.StepEdit in Python"
                     + ("; vlsr rack takes recompute as --recompute layers, with --formats chip." if any("recompute" in c["ask"] for c in advice["options"]) else "."))
    return " ".join(lines)


def _ask(ask: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}: {v}" if not isinstance(v, Mapping) else ", ".join(f"{k}.{a}: {b}" for a, b in v.items()) for k, v in ask.items())


def explain(refused: BaseException, model: str, chip: Any, **point) -> BaseException:
    """``refused`` with the advice after its own words. When the count itself fails, the refusal stays as it was."""
    try:
        path = Path(str(model)).expanduser()
        found = advise(str(path / "config.json" if path.is_dir() else path), chip, **point)
        if not found["fits"]:
            refused.args = (f"{str(refused).rstrip('. ')}. {found['text']}",)
    except Exception:           # the advice is a courtesy: a model or chip it cannot count must not hide the refusal
        pass
    return refused

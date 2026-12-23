"""The step operation by operation: every distinct layer kind, forward and backward, joined to what the simulator priced. JSON: docs/design/architecture_view.md.

The operations are the workload builder's (shapes, tensors, who feeds whom); time, energy and bytes come from the simulator's kernels. A kernel that runs
several operations at once (attention's score, softmax and value products) is priced as one, so those operations name one kernel and share its numbers:
add times over kernels, not over operations.
"""
from __future__ import annotations

import json
import re
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vlsr.split_step import application

VERSION = 1

_NORM, _RES = "scales each vector to unit mean square and applies a learned gain", "adds the block's output to the residual stream"
DOES: Dict[str, str] = {
    "embed": "looks up one row of the embedding table for each token", "embed_norm": _NORM, "input_norm": _NORM, "post_attn_norm": _NORM, "final_norm": _NORM,
    "attn_out_norm": _NORM, "mlp_out_norm": _NORM, "attn_residual_add": _RES, "mlp_residual_add": _RES,
    "lm_head": "scores every vocabulary entry against the last hidden vector", "cross_entropy": "loss of the right next token under the softmax of the scores",
    "sample": "picks the next token from the scores",
    # attention
    "q_proj": "makes the queries", "k_proj": "makes the keys", "v_proj": "makes the values", "kv_proj": "makes keys and values in one row",
    "qk_norm": "normalizes queries and keys", "q_norm": "normalizes the queries", "kv_norm": "normalizes the key and value row", "qk_clip": "limits the size of queries and keys",
    "rope": "rotates queries and keys by their positions", "out_rope": "undoes the position rotation on the values read", "kv_append": "writes the new keys and values into the cache",
    "attn_operand_convert": "casts cached keys and values to the format of the product", "qk": "scores every cached key against every query",
    "softmax": "turns scores into weights that add to one", "pv": "averages the values with those weights", "o_proj": "mixes the heads back to the model width",
    "gate_proj": "makes the output gate", "out_gate": "multiplies the output by its gate", "sink_proj": "makes extra keys that tokens may attend to instead of text",
    "rel_proj": "makes the relative-position query", "rel_logits": "scores relative positions", "rel_clip": "limits the relative-position scores",
    "kv_select": "gathers the chosen cached rows", "kv_concat": "joins the window's rows and the compressed rows", "kv_mem": "reads the learned memory rows",
    "kv_short_conv": "mixes each key and value with the few tokens before it",
    # latent attention
    "q_a_proj": "squeezes the input to the query rank", "q_a_norm": "normalizes the squeezed query", "q_b_proj": "expands the squeezed query to all heads",
    "kv_a_proj": "squeezes the input to one latent row for keys and values", "kv_a_norm": "normalizes the latent row", "k_b_proj": "expands the latent row to keys",
    "v_b_proj": "expands the latent row to values", "k_concat": "joins the two parts of the key", "q_absorb": "carries the query through the key expansion, so the cache can stay latent",
    "v_absorb": "expands the latent result to values", "o_a_proj": "squeezes the heads, group by group", "o_b_proj": "expands the squeezed heads to the model width",
    # the index of sparse attention and the compressor
    "indexer_q_proj": "makes the small queries of the index", "indexer_k_proj": "makes the small key of the index", "indexer_k_norm": "normalizes the index key",
    "indexer_proj": "makes the index's queries and keys", "indexer_rope": "rotates the index's queries and keys", "indexer_append": "writes the index key into its cache",
    "indexer_scores": "scores every cached index key", "indexer_weights": "weighs the index heads", "indexer_combine": "adds the index heads into one score a token",
    "indexer_topk": "keeps the best-scoring tokens", "indexer_pool": "pools index keys", "indexer_compress": "pools neighbouring index keys into one",
    "indexer_compressor_proj": "prepares index keys for pooling", "indexer_compressor_append": "writes the pooling state", "indexer_compressor_pool": "pools index keys into one row",
    "compressor_proj": "prepares tokens for pooling", "compressor_append": "writes the pooling state", "compressor_pool": "pools neighbouring tokens into one row",
    "compressor_norm": "normalizes the pooled row",
    # linear attention
    "in_proj_qkv": "makes queries, keys and values", "in_proj_z": "makes the output gate", "in_proj_ab": "makes the write strength and the forget gate",
    "beta_proj": "makes the write strength", "forget_a": "squeezes the input to the forget gate's rank", "forget_b": "expands it to one forget factor a channel",
    "gate_a": "squeezes the input to the output gate's rank", "gate_b": "expands the output gate", "conv1d": "mixes each channel with the few tokens before it",
    "qk_l2norm_gates": "normalizes queries and keys to length one and applies the gates", "delta": "error of the state's answer to the new key",
    "state_decay": "forgets a little of the state", "state_update": "writes the correction into the state", "readout": "reads the state with the query",
    "state_store": "writes the state back", "gated_norm": "normalizes the output and applies its gate", "out_proj": "mixes the heads back to the model width",
    "chunk_kk": "products of the chunk's keys with each other", "chunk_solve": "solves the chunk's triangular system, in place of token-by-token updates",
    "chunk_qk": "products of the chunk's queries and keys", "chunk_intra_av": "adds the values written inside the chunk", "chunk_state_k": "reads the state with the chunk's keys",
    "chunk_state_q": "reads the state with the chunk's queries", "chunk_state_update": "writes the whole chunk into the state", "chunk_decay": "applies the chunk's forget factors",
    "chunk_channel_decay": "applies the chunk's forget factors channel by channel",
    # Mamba-2
    "ssm_in_proj": "makes the input, output, step and gate of the state space", "ssm_conv1d": "mixes each channel with the few tokens before it", "ssm_step": "turns the step into a decay",
    "ssm_update": "decays the state, adds the token and reads the output", "ssm_gated_norm": "normalizes the output and applies its gate", "ssm_out_proj": "mixes the heads back to the model width",
    "ssm_chunk_decay": "decay between every two tokens of the chunk", "ssm_chunk_gram": "output and input directions of the chunk's tokens against each other",
    "ssm_chunk_mix": "output from the chunk's own tokens", "ssm_chunk_state": "state each chunk adds", "ssm_chunk_scan": "carries the state from chunk to chunk",
    "ssm_chunk_readout": "output from the state before the chunk", "ssm_chunk_add": "adds the two outputs",
    # feed-forward and experts
    "mlp.gate_up": "widens the vector twice: a gate and a value", "mlp.act": "applies the activation and multiplies by the gate", "mlp.down": "returns to the model width",
    "router": "scores every expert for each token", "router_topk": "keeps the best experts and their weights", "latent_down": "squeezes the vector to the experts' width",
    "latent_norm": "normalizes the experts' sum", "latent_up": "expands the experts' sum to the model width", "moe_permute": "sorts token copies by expert",
    "experts.select": "reads the chosen experts' weights", "experts.gate_up": "widens each token copy with its expert's matrix", "experts.act": "applies the activation and the gate",
    "experts.down": "returns each copy to the experts' width", "moe_combine": "adds each token's experts, weighted by the router", "moe.shared.gate_up": "widens with the shared expert",
    "moe.shared.act": "applies the activation and the gate", "moe.shared.down": "returns from the shared expert", "shared_add": "adds the shared expert's output",
    "shared_gate": "scores the shared expert", "shared_gate_apply": "scales the shared expert and adds it",
    # n-gram memory
    "ple.hash": "hashes the last few tokens to table rows", "ple.gather": "reads those rows", "ple.key_proj": "makes a key from the rows", "ple.value_proj": "makes a value from the rows",
    "ple.gate": "gates the value by query and key and adds it", "ple.gate_conv": "gates the value, mixes it over a few tokens and adds it",
    "post_attn_conv": "mixes the output with a few earlier tokens", "post_mlp_conv": "mixes the output with a few earlier tokens", "block_state_push": "saves the stream for later layers to read",
}
_PART = {"norm": "normalizes", "scores": "scores the saved states", "softmax": "turns the scores into weights", "mix": "averages with the weights", "weights": "makes the mixing weights",
         "proj": "makes the mixing weights", "collapse": "joins the streams into one input", "inject": "spreads the output over the streams", "inject_w": "makes the spreading weights",
         "inject_act": "bounds the spreading weights", "hc_norm": "normalizes the joined streams", "mix_down": "squeezes the streams", "mix_up": "expands to the mixing weights",
         "mix_act": "bounds the mixing weights", "apply": "applies the gate", "down": "squeezes the message", "forget_gain": "makes the gate and its gain"}
_WHOLE = (("attn_hc.", "residual streams before attention"), ("mlp_hc.", "residual streams before the feed-forward block"), ("final_hc.", "residual streams before the head"),
          ("attn_res_in.", "attention over earlier blocks, for the mixer's input"), ("attn_res_mlp.", "attention over earlier blocks, for the feed-forward input"),
          ("attn_res_final.", "attention over earlier blocks, for the head"), ("message_in.", "messages from the previous pass"), ("loop.", "gate on the previous pass's message"))
# What a backward operation computes. X, W, Y: input, weight and output of the forward product; dX is the gradient of the loss with respect to X.
BACKWARD = {"dx": ("gradient of the input of {}", "dX = dY W^T"), "dw": ("gradient of the weights of {}", "dW = X^T dY"),
            "d0": ("gradient of the first factor of {}", "dA = dC B^T"), "d1": ("gradient of the second factor of {}", "dB = A^T dC"),
            "recompute": ("runs {} again, because its result was not kept", None), "accumulate": ("adds the gradient from {} to those other consumers sent", "dT = dT + part"),
            "grad_zero": ("clears the gradient table of {}", None), "scatter": ("sends the gradient of each row {} read back to where the row came from", None),
            "bwd": ("multiplies the incoming gradient by the derivative of {}", "dX = J^T dY"), "cast": ("casts an operand of the backward product of {}", None)}


def leaf(name: str) -> str:
    """An operation's name without its layer and pass: ``L12.p1.mlp.down`` -> ``mlp.down``."""
    return re.sub(r"^((?:opt\.|partial\.|mb\d+\.)?)L\d+\.(?:p\d+\.)?", r"\1", name)


def direction(name: str, phase: str) -> Tuple[str, Optional[str], Optional[str]]:
    """(forward | backward | optimizer, the forward operation it belongs to, which part of its backward pass it is)."""
    if phase == "optimizer":
        return "optimizer", None, name.rsplit(".", 1)[-1]
    if phase != "train_bwd":
        return "forward", None, None
    for pattern, part in ((r"^(.*?)\.(?:bwd|bwd_\w+)\.accumulate\..*$", "accumulate"), (r"^(.*?)\.bwd\w*\.operand\..*$", "cast"), (r"^(.*)\.bwd_d([xw01])$", None),
                          (r"^(.*)\.bwd_scatter(?:_add)?$", "scatter"), (r"^(.*)\.recompute$", "recompute"), (r"^(.*)\.grad_zero$", "grad_zero"), (r"^(.*)\.bwd$", "bwd")):
        found = re.match(pattern, name)
        if found:
            return "backward", found.group(1), part or "d" + found.group(2)
    return "backward", None, None


def does(name: str) -> str:
    """A forward operation in plain words."""
    short = re.sub(r"\.rest$", "", leaf(name))
    if short in DOES:
        return DOES[short]
    if short.startswith("sample"):
        return DOES["sample"]
    for prefix, where in _WHOLE:
        if short.startswith(prefix):
            part = _PART.get(short.rsplit(".", 1)[-1])
            return f"{part}: {where}" if part else where
    stem = short.rsplit(".", 1)[0]
    if short.endswith(".dequant"):
        return f"widens the stored weights of {stem} to the format of the product"
    if short.endswith(".quant_act"):
        return f"scales and narrows the input of {stem}"
    if short.endswith(".block_scale"):
        return f"applies the weight and input scales to the partial sums of {stem}"
    if short.endswith("_in_norm"):
        return DOES["input_norm"]
    if short.endswith("_conv_proj"):
        return DOES["kv_short_conv"]
    return DOES.get(stem, short.replace("_", " ").replace(".", " "))


def _source_class(tensor) -> Optional[str]:
    return {"weight": "weights", "embedding_table": "weights", "kv_cache": "cache", "recurrent_state": "state", "optimizer_state": "optimizer state",
            "master_weight": "master weights", "gradient": "gradients"}.get(tensor.cls)


def _tensor(name: str, run) -> str:
    return leaf(name) if application(name) == run else name


def lifetimes(ops: Sequence[Any]) -> Tuple[Dict[str, List[dict]], Dict[str, List[dict]]]:
    """Activations the backward pass needs: ``kept[forward op]`` with the last operation that reads each, and ``released[operation]``.

    The builder rewrites some tensors in place (queries normalized, then rotated). A backward operation needs the value its own forward operation
    read, so each rewriting that a later backward operation still wants is a tensor of its own here."""
    wrote: Dict[Tuple[str, int], Tuple[str, Any]] = {}
    version: Dict[str, int] = {}
    seen: Dict[Tuple[str, str], int] = {}               # the version each forward operation read, or wrote where it only writes
    last: Dict[Tuple[str, int], str] = {}
    for op in ops:
        kept = [a for a in op.accesses if a.tensor.cls == "activation" and not a.tensor.transient and not a.tensor.address_index]
        if op.phase == "train_fwd":
            for a in kept:
                if a.read_bytes and a.tensor.name in version:
                    seen[op.name, a.tensor.name] = version[a.tensor.name]
            for a in kept:
                if a.write_bytes:
                    version[a.tensor.name] = version.get(a.tensor.name, 0) + 1
                    wrote[a.tensor.name, version[a.tensor.name]] = op.name, a.tensor
                    seen.setdefault((op.name, a.tensor.name), version[a.tensor.name])
        elif op.phase == "train_bwd":
            forward = direction(op.name, op.phase)[1]
            for a in kept:
                if a.read_bytes and a.tensor.name in version:
                    last[a.tensor.name, seen.get((forward, a.tensor.name), version[a.tensor.name])] = op.name
    kept, released = defaultdict(list), defaultdict(list)
    for key, until in last.items():
        by, tensor = wrote[key]
        row = {"tensor": key[0], "bytes": tensor.bytes, "format": tensor.fmt}
        if version[key[0]] > 1:
            row["version"] = f"as {leaf(by)} left it"
        kept[by].append({**row, "until": until})
        released[until].append(row)
    return kept, released


def _kernels(rows: Sequence[Mapping[str, Any]], names: Mapping[str, Any]) -> Dict[str, List[Mapping[str, Any]]]:
    """Priced kernels by builder operation. The engine splits some operations into steps (``norm.square_sum``): those belong to the longest name they extend."""
    # A copied layer's sum over a gradient is named for the simulated layer's neighbour: match those by everything but that layer's number.
    plain = lambda name: re.sub(r"(\.accumulate\.grad\.)L\d+", r"\1L", name)
    sums = {plain(name): name for name in names if ".accumulate.grad.L" in name}
    out = defaultdict(list)
    for row in rows:
        for member in row.get("ops") or [row["name"]]:
            name = member if member in names else sums.get(plain(member), member)
            while name not in names and "." in name:
                name = name.rsplit(".", 1)[0]
            if name in names and row not in out[name]:
                out[name].append(row)
    return out


def _floors(row: Mapping[str, Any], name: str) -> Dict[str, Dict[str, float]]:
    """The operation's own bytes at each boundary, by direction (the engine's compulsory traffic, before it adds staging copies)."""
    floor = row.get("physical_floor") or {}
    floor = (floor.get("members") or {}).get(name) or floor
    out: Dict[str, Dict[str, float]] = {}
    for r in (floor.get("resources") or {}).values():
        if r.get("work_unit") == "B" and r.get("direction") in ("read", "write"):
            out.setdefault(r["resource"], {})[f"{r['direction']}_bytes"] = r["charged_work"]
    return out


def _price(rows: Sequence[Mapping[str, Any]], op_name: str, run) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    terms, energy, moved, links, own = defaultdict(float), defaultdict(float), defaultdict(float), {}, {}
    for row in rows:
        for table, key in ((terms, "terms_s"), (energy, "energy_by_component"), (moved, "bytes_by_level")):
            for name, value in (row.get(key) or {}).items():
                table[name] += value or 0.0
        for name, way in (row.get("bytes_by_link") or {}).items():
            at = links.setdefault(name, {"read_bytes": 0.0, "write_bytes": 0.0})
            for key in at:
                at[key] += float(way.get(key) or 0.0)
        for name, ways in _floors(row, op_name).items():
            for key, value in ways.items():
                own.setdefault(name, {}).setdefault(key, 0.0)
                own[name][key] += value
    longest = max(rows, key=lambda r: r["time_s"])
    boundaries = OrderedDict()
    for name in sorted({*terms, *(f"memory:{k}" for k in moved), *(f"link:{k}" for k in links), *own}):
        row = {"seconds": terms.get(name)}
        kind, _, short = name.partition(":")
        if kind == "memory" and short in moved:
            row["kernel_bytes"] = moved[short]
        if kind == "link" and short in links:
            row.update({f"kernel_{key}": value for key, value in links[short].items()})
        row.update(own.get(name, {}))
        boundaries[name] = row
    members = [leaf(m) if application(m) == run else m for row in rows for m in row.get("ops") or ()]
    return {"kernels": [_tensor(row["name"], run) for row in rows], "shared_by": members, "units": sorted({u for row in rows for u in row.get("units") or ()}),
            "time_s": sum(row["time_s"] for row in rows), "waited_on": longest["bound_by"], "terms_s": dict(terms), "boundaries": boundaries,
            "energy_j": sum(row.get("energy_j") or 0.0 for row in rows), "energy_by_component_j": dict(energy)}


def _edges(ops: Sequence[Any]):
    """For each operation the producer of every tensor it reads, and for each written tensor its readers."""
    writer: Dict[str, str] = {}
    source: Dict[Tuple[int, str], Optional[str]] = {}
    readers: Dict[Tuple[int, str], List[str]] = defaultdict(list)
    at: Dict[str, int] = {}
    for i, op in enumerate(ops):
        for a in op.accesses:
            if a.read_bytes or a.operand_bytes:
                name = a.tensor.name
                source[i, name] = writer.get(name)
                if name in at:
                    readers[at[name], name].append(op.name)
        for a in op.accesses:
            if a.write_bytes:
                writer[a.tensor.name], at[a.tensor.name] = op.name, i
    return source, readers


def _row(i, op, run, source, readers, kernels, kept, released) -> Dict[str, Any]:
    way, forward, part = direction(op.name, op.phase)
    base = leaf(op.name)
    local = lambda name: leaf(name) if name and application(name) == run else name

    def where(t):
        found = source.get((i, t.name))
        return local(found) if found else (_source_class(t) or ("the previous layer" if application(t.name) != run or t.name.startswith("buf.") else "input"))

    inputs = [{"tensor": local(a.tensor.name), "class": a.tensor.cls, "bytes": a.read_bytes or a.operand_bytes, "format": a.tensor.fmt, "from": where(a.tensor)}
              for a in op.accesses if a.read_bytes or a.operand_bytes]
    outputs = [{"tensor": local(a.tensor.name), "class": a.tensor.cls, "bytes": a.write_bytes, "format": a.tensor.fmt,
                "to": list(OrderedDict.fromkeys(local(n) for n in readers.get((i, a.tensor.name), ())))} for a in op.accesses if a.write_bytes]
    weights = [a for a in op.accesses if a.tensor.cls in ("weight", "embedding_table") and (a.read_bytes or a.operand_bytes)]
    text = does(op.name)
    row = {"name": base, "does": text, "direction": way, "forward_op": leaf(forward) if forward else None, "kind": op.kind,
           "m": op.m, "k": op.k, "n": op.n, "copies": op.count, "flops": op.flops, "format": op.compute_fmt,
           "inputs": inputs, "outputs": outputs, "weight_bytes": sum(a.read_bytes or a.operand_bytes or 0.0 for a in weights),
           "weight_format": weights[0].tensor.fmt if weights else None}
    if op.kind == "vector" and op.vector_ops:
        row["element_ops"] = {k: v for k, v in op.vector_ops.items() if v}
    if op.kind == "gather":
        row.update(rows=op.gather_rows, row_bytes=op.gather_row_bytes)
    if way == "backward" and part in BACKWARD:
        what, formula = BACKWARD[part]
        row.update(part=part, does=what.format(leaf(forward)), forward_does=does(forward), formula=formula)
    if way == "optimizer":
        row.update(does="updates the parameters from their gradients", part=part)
    price = _price(kernels.get(op.name, ()), op.name, run)
    row["price"] = price
    row["activations_kept"] = [{**k, "tensor": local(k["tensor"]), "until": local(k["until"])} for k in kept.get(op.name, ())]
    row["activations_released"] = [{**k, "tensor": local(k["tensor"])} for k in released.get(op.name, ())]
    return row


def architecture(cfg, edit, result: Mapping[str, Any], report: Mapping[str, Any]) -> Dict[str, Any]:
    """Every distinct layer kind of the priced step, its operations, and which layer is of which kind."""
    from vlsr.stack.steps.model import _mixer, _mlp, _streams
    ops = [op for op in edit.workload.ops if op.kind != "collective"]
    names = {op.name: op for op in ops}
    rows = result["report"]["ops"]
    kernels = _kernels(rows, names)
    source, readers = _edges(ops)
    kept, released = lifetimes(ops)
    plan = edit.plan
    by_run = OrderedDict()
    for i, op in enumerate(ops):
        by_run.setdefault(application(op.name), []).append((i, op))
    table: List[Dict[str, Any]] = []
    index: Dict[str, int] = {}

    def entry(i, op, run):
        row = _row(i, op, run, source, readers, kernels, kept, released)
        key = json.dumps(row, sort_keys=True, default=str)
        if key not in index:
            index[key] = len(table)
            table.append(row)
        return index[key]

    def total(chosen):
        """Time, energy and bytes over the kernels of these runs, each kernel once."""
        own = {id(row): row for _, op in chosen for row in kernels.get(op.name, ())}
        out = {"time_s": sum(r["time_s"] for r in own.values()), "energy_j": sum(r.get("energy_j") or 0.0 for r in own.values())}
        out["waited_on_s"] = defaultdict(float)
        out["bytes_by_level"] = defaultdict(float)
        out["time_s_by_direction"] = defaultdict(float)
        for r in own.values():
            out["waited_on_s"][str(r["bound_by"])] += r["time_s"]
            out["time_s_by_direction"][{"train_bwd": "backward", "optimizer": "optimizer"}.get(r["phase"], "forward")] += r["time_s"]
            for level, size in (r.get("bytes_by_level") or {}).items():
                out["bytes_by_level"][level] += size
        return {k: dict(v) if isinstance(v, defaultdict) else v for k, v in out.items()}

    kinds, families, layers = OrderedDict(), OrderedDict(), []
    for run, kind in zip(plan.runs, plan.kinds):
        layer = cfg.layers[run[0]]
        mixer, mlp = _mixer(layer.mixer), _mlp(layer.mlp)
        family = families.setdefault(json.dumps([mixer, mlp], sort_keys=True), len(families))
        # One entry a kind, from a layer whose neighbours are layers: the last run of the kind that is not the last of the model.
        row = kinds.setdefault(kind, {"id": len(kinds), "family": family, "mixer": mixer, "feed_forward": mlp, "runs": []})
        row["runs"].append(list(run))
        layers.append({"layer": run[0], "pass": run[1], "kind": row["id"]})
    for row in kinds.values():
        run = tuple(row["runs"][-2] if len(row["runs"]) > 1 and tuple(row["runs"][-1]) == plan.runs[-1] else row["runs"][-1])
        row.update(shown=list(run), operations=[entry(i, op, run) for i, op in by_run[run]], **total(by_run[run]))
    outside = by_run.get(None, [])
    first = min((i for i, op in enumerate(ops) if application(op.name)), default=0)
    sampling = [(i, op) for i, op in outside if op.name.startswith("sample")]
    plain = [(i, op) for i, op in outside if not op.name.startswith("sample")]
    before = [(i, op) for i, op in plain if i < first]
    after = [(i, op) for i, op in plain if i >= first]
    edge = {name: {"operations": [entry(i, op, None) for i, op in part], **total(part)} for name, part in (("before", before), ("after", after)) if part}
    if sampling:
        edge["sampling"] = {"does": DOES["sample"], "operation_count": len(sampling), "operations": [], **total(sampling)}
    memory = report["hooks"]["split_step"]
    out = {"version": VERSION, "model": cfg.name, "width": cfg.hidden_size, "vocabulary": cfg.vocab_size, "tied_embedding": cfg.tie_word_embeddings, "streams": _streams(cfg),
           "phase": report["phase"], "batch": report["batch"], "context": report["context"], "formats": report["hooks"]["precision"],
           "step_time_s": report["summary"]["step_time_s"], "step_energy_j": report["summary"]["step_energy_j"],
           "layers": layers, "layer_kinds": list(kinds.values()), "outside_layers": edge, "operations": table,
           "memory": {**{k: memory[k] for k in ("level", "needed_bytes", "capacity_bytes", "held_bytes", "weights", "fits")},
                      "enlarged": not memory["fits"],
                      "note": None if memory["fits"] else (f"This model needs {memory['needed_bytes'] / 1e9:,.1f} GB and the chip has {memory['capacity_bytes'] / 1e9:,.1f} GB of "
                                                           f"{memory['level']}. The numbers are those of the same chip with enough memory at the same speed: a cost of the "
                                                           "architecture, not a machine that exists.")},
           "simulated_layers": memory["layer_reuse"]}
    if kept:
        out["activations_kept_bytes"] = sum(row["bytes"] for rows_ in kept.values() for row in rows_)
    return out

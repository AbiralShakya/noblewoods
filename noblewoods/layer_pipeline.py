"""Compile layer cuts into rank-local programs and typed pipeline boundaries."""

from dataclasses import dataclass, replace
from itertools import accumulate

from noblewoods.evaluate import BITS_PER_BYTE
from noblewoods.ir import Access, FORMAT_BITS, Op, Parallelism, Tensor
from noblewoods.mappers.base import EvaluationError
from noblewoods.pipeline_schedule import saved_slots, stage_order
from noblewoods.run import build_options

_SINGLE = Parallelism()
_NEXT_STAGE = 1


@dataclass(frozen=True)
class StageSpec:
    name: str
    layers: int
    ranks: tuple[int, ...] | None = None


@dataclass(frozen=True)
class PipelineSpec:
    schedule: str
    stages: tuple[StageSpec, ...] = ()
    relay_ranks: tuple[int, ...] | None = None


def pipeline_spec(raw, scenario):
    p = scenario.parallelism
    field = "workload.pipeline"
    training = scenario.phase == "train"
    if p.pp == 1 and raw is not None:
        raise ValueError(f"{field} requires workload.parallelism.pp greater than one")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or raw.keys() - {"schedule", "stages", "relay_ranks"}:
        raise ValueError(f"{field}: expected a mapping with schedule and optional stages and relay_ranks")
    schedule = raw.get("schedule", "gpipe" if training else "forward")
    allowed = ("gpipe", "1f1b") if training else ("forward",)
    if schedule not in allowed:
        raise ValueError(f"{field}.schedule must be {' or '.join(allowed)} for workload.phase {scenario.phase}")
    stages = []
    if "stages" in raw:
        rows = raw["stages"]
        if not isinstance(rows, list) or len(rows) != p.pp:
            raise ValueError(f"{field}.stages must list {p.pp} stages in layer order")
        for index, row in enumerate(rows):
            path = f"{field}.stages[{index}]"
            if not isinstance(row, dict) or not {"name", "layers"} <= row.keys() <= {"name", "layers", "ranks"}:
                raise ValueError(f"{path}: expected name, layers and optional ranks")
            name, layers, ranks = row["name"], row["layers"], row.get("ranks")
            if not isinstance(name, str) or not name.strip() or any(item.name == name for item in stages):
                raise ValueError(f"{path}.name must be a unique nonempty stage name")
            if type(layers) is not int or layers <= 0:
                raise ValueError(f"{path}.layers must be a positive layer application count")
            if "ranks" in row and (not isinstance(ranks, list) or len(ranks) != p.tp * p.dp or
                                   any(type(r) is not int or r < 0 for r in ranks)):
                raise ValueError(f"{path}.ranks must list {p.tp * p.dp} nonnegative integer rank IDs")
            stages.append(StageSpec(name, layers, tuple(ranks) if ranks is not None else None))
        layouts = [stage.ranks for stage in stages if stage.ranks is not None]
        if layouts and len(layouts) != len(stages):
            raise ValueError(f"{field}.stages: declare ranks for every stage or omit every rank list")
        if layouts and len(set().union(*layouts)) != p.chips:
            raise ValueError(f"{field}.stages[].ranks must give each rank exclusive stage ownership")
    relays = raw.get("relay_ranks")
    if "relay_ranks" in raw and (not isinstance(relays, list)
                                 or any(type(rank) is not int or rank < 0 for rank in relays)
                                 or len(set(relays)) != len(relays)):
        raise ValueError(f"{field}.relay_ranks must list distinct nonnegative rank IDs")
    return PipelineSpec(schedule, tuple(stages), tuple(relays) if relays is not None else None)


def _balance(costs, stages):
    """Minimize the largest contiguous stage's operation count by dynamic programming."""
    prefix = [0, *accumulate(costs)]
    count = len(costs)
    # Suffix optima determine the global limit before selecting the first cut.
    suffix = [{count: float()}]
    for remaining in range(1, stages + 1):
        suffix.append({
            start: min(max(prefix[end] - prefix[start], peak)
                       for end, peak in suffix[-1].items() if end > start)
            for start in range(count - remaining + 1)
        })
    limit = suffix[stages][0]
    start = 0
    result = []
    for remaining in reversed(range(stages)):
        end = next(end for end, peak in suffix[remaining].items()
                   if end > start and max(prefix[end] - prefix[start], peak) <= limit)
        result.append(end - start)
        start = end
    return tuple(result)


def _automatic(cfg, wave, options):
    from workloads.builders import build_workload

    # Initial split by forward FLOPs. The evaluator maps and checks the selected stages.
    whole = build_workload(cfg, replace(wave, parallelism=replace(wave.parallelism, pp=_SINGLE.pp)), options)
    costs = [0.0] * len(cfg.schedule)
    applications = whole.meta["serving_ops"]
    for op in whole.ops:
        if op.phase in ("train_bwd", "optimizer"):
            continue
        region = applications.get(op.name, {})
        index = region.get("application")
        if index is None:
            index = 0 if region.get("region") == "embedding" else len(costs) - 1
        costs[index] += op.flops
    counts = _balance(costs, wave.parallelism.pp)
    return tuple(StageSpec(f"stage_{index}", count) for index, count in enumerate(counts))


def compile_stages(source, scenario, spec, installed):
    from workloads.builders import build_workload

    p = scenario.parallelism
    if source.is_fixed:
        raise EvaluationError("workload.model: pipeline parallelism needs a model configuration with every layer")
    if "pp_stage" in source.build:
        raise EvaluationError("workload.build.pp_stage selects a partial program; omit it for pipeline parallelism")
    if scenario.phase not in ("decode", "prefill", "train"):
        raise EvaluationError("workload.phase: pipeline parallelism needs prefill, decode or a full train step")
    if p.chips > installed:
        raise EvaluationError(f"workload.parallelism needs {p.chips} ranks but hardware.system installs {installed}")
    if p.tp % p.ep and p.ep % p.tp:
        raise EvaluationError("workload.parallelism.ep must divide workload.parallelism.tp or be a multiple of it")
    if scenario.batch % (p.dp * p.microbatches):
        raise EvaluationError("workload.batch must be divisible by workload.parallelism.dp × microbatches")
    cfg = source.model_config()
    if cfg.max_position_embeddings and scenario.seq_len > cfg.max_position_embeddings:
        raise EvaluationError(f"workload.context requests {scenario.seq_len} tokens, but the model supports "
                              f"{cfg.max_position_embeddings}")
    if p.pp > len(cfg.schedule):
        raise EvaluationError(f"workload.parallelism.pp={p.pp} exceeds the {len(cfg.schedule)} layer applications")
    if p.ep > 1 and not cfg.is_moe:
        raise EvaluationError("workload.parallelism.ep requires a model with experts")
    if cfg.attn_residual is not None:
        raise EvaluationError("workload.pipeline.stages: this model needs residual-history boundary tensors")
    if any(layer.ngram is not None for layer in cfg.layers) and not build_options(source.build).pipeline_token_ids:
        raise EvaluationError("workload.parallelism.pp: n-gram layers require a token-ID boundary for pipeline "
                              "parallelism; use pp=1 or workload.build.pipeline_token_ids: true")
    if scenario.phase == "train" and cfg.tie_word_embeddings:
        raise EvaluationError("workload.model: training tied embedding and head across stages needs shared-gradient synchronization")
    options = build_options(source.build)
    wave = replace(scenario, batch=scenario.batch // p.microbatches,
                   parallelism=replace(p, microbatches=_SINGLE.microbatches))
    mapping = spec.stages or _automatic(cfg, wave, options)
    layers = tuple(stage.layers for stage in mapping)
    if sum(layers) != len(cfg.schedule):
        raise EvaluationError(f"workload.pipeline.stages[].layers must cover exactly {len(cfg.schedule)} layer applications")
    if any(rank >= installed for stage in mapping for rank in (stage.ranks or ())):
        raise EvaluationError(f"workload.pipeline.stages[].ranks must use installed rank IDs from 0 to {installed - 1}")
    workloads = []
    for index, stage in enumerate(mapping):
        try:
            workload = build_workload(cfg, wave, options, pp_stage=index, layer_counts=layers)
        except (ValueError, NotImplementedError) as exc:
            message = str(exc).replace("BuildOptions.", "workload.build.")
            raise EvaluationError(f"workload.pipeline.stages[{index}] ({stage.name}): {message}") from exc
        parallelism = {**workload.meta["parallelism"], "pp": _SINGLE.pp}
        meta = {**workload.meta, "parallelism": parallelism, "chips": p.tp * p.dp,
                "scenario": {**workload.meta["scenario"], "parallelism": parallelism}}
        workloads.append(_collective_endpoints(replace(workload, meta=meta)))
    return mapping, workloads


def boundary_transfers(workloads, mapping, network, microbatches, training):
    out = []
    phases = [("activation", "pp.send", "pp.receive", _NEXT_STAGE)]
    if training:
        phases.append(("gradient", "pp.gradient.send", "pp.gradient.receive", -_NEXT_STAGE))
    for kind, send, receive, direction in phases:
        for index in range(len(workloads) - 1):
            left = index + (direction == -1)
            right = left + direction
            src = {op.name: op for op in workloads[left].ops}
            dst = {op.name: op for op in workloads[right].ops}
            a, b = src[send + ".read"].accesses[0], dst[receive].accesses[0]
            payload = src[send].collective_bytes
            if (a.tensor.fmt != b.tensor.fmt or a.read_bytes != payload or b.write_bytes != payload):
                raise EvaluationError(f"workload.pipeline.stages[{left}]: incompatible {kind} boundary to stage {right}")
            sequences = workloads[left].batch
            queries = workloads[left].meta["per_chip"]["new_tokens_per_sequence"]
            width = round(payload * BITS_PER_BYTE / (FORMAT_BITS[a.tensor.fmt] * sequences * queries))
            out.append({"kind": kind, "source": mapping[left].name, "destination": mapping[right].name,
                        "source_stage": left, "destination_stage": right,
                        "source_tensor": a.tensor.name, "destination_tensor": b.tensor.name,
                        "format": a.tensor.fmt, "shape": (sequences, queries, width),
                        "bytes_per_rank_per_microbatch": payload,
                        "rank_pairs": list(zip(network.ranks[left], network.ranks[right])),
                        "sharding": "replicated across tensor ranks; distinct sequences per data replica",
                        "microbatches": microbatches,
                        "logical_bytes_per_step": payload * network.width * microbatches})
    return out


def resident_copies(workload, index, spec, p, training):
    counts = {}
    if training:
        order = stage_order(spec.schedule, index, p.pp, p.microbatches)
        saved = saved_slots(order)
        fwd, bwd = set(), set()
        for op in workload.ops:
            for access in op.accesses:
                if access.tensor.cls == "activation" and op.phase == "train_fwd" and access.write_bytes:
                    fwd.add(access.tensor.name)
                if access.tensor.cls == "activation" and op.phase == "train_bwd" and access.read_bytes:
                    bwd.add(access.tensor.name)
        counts.update(dict.fromkeys(fwd & bwd, saved))
        for op in workload.ops:
            if op.name in {"pp.receive", "pp.gradient.receive"}:
                counts[op.accesses[0].tensor.name] = p.microbatches
    else:
        counts.update({name: p.microbatches for name, tensor in workload.tensors().items()
                       if tensor.cls in {"kv_cache", "recurrent_state"}})
    return counts


def _collective_endpoints(workload):
    """Declare full buffer traffic and price the rank's share of ring reductions."""
    ops = []
    previous = None
    for op in workload.ops:
        if op.kind != "collective":
            previous = op
            ops.append(op)
            continue
        info = workload.meta["collectives"][op.name]
        size = info["group_size"]
        if size <= 1 or op.collective == "p2p":
            ops.append(op)
            continue
        payload = op.collective_bytes
        read, write = payload, payload
        if op.collective == "all_gather":
            read /= size
        if op.collective == "reduce_scatter":
            write /= size
        accesses = op.accesses
        if not accesses:
            candidates = [a.tensor for a in previous.accesses if a.write_bytes == read
                          and a.tensor.bytes >= write and not a.tensor.transient] if previous else []
            buffer = (candidates[0] if len(candidates) == 1 else
                      Tensor(f"{op.name}.collective_buffer", "activation", max(read, write), op.compute_fmt,
                             shared_across_batch=False))
            accesses = (Access(buffer, read_bytes=read, write_bytes=write),)
        phase = "optimizer" if op.name.startswith("grad_sync.") else op.phase
        reads = tuple(Access(a.tensor, read_bytes=a.read_bytes) for a in accesses if a.read_bytes)
        writes = tuple(Access(a.tensor, write_bytes=a.write_bytes) for a in accesses if a.write_bytes)
        ops.append(Op(f"{op.name}.read", "vector", phase, float(), op.compute_fmt, accesses=reads))
        ops.append(replace(op, accesses=()))
        if op.collective in ("all_reduce", "reduce_scatter"):
            for index, access in enumerate(accesses):
                # Ring reduce-scatter performs one add per received element.
                fmt = access.tensor.fmt
                adds = access.read_bytes * BITS_PER_BYTE / FORMAT_BITS[fmt] * (size - 1) / size
                ops.append(Op(f"{op.name}.reduce.{index}", "vector", phase, adds, fmt,
                              vector_ops={"add": adds}))
        ops.append(Op(f"{op.name}.write", "vector", phase, float(), op.compute_fmt, accesses=writes))
    return replace(workload, ops=ops)


def accumulated_gradients(workload):
    """Accumulate new values in the gradient format; existing scatter-adds already do so."""
    ops = []
    additions = {}
    tails = {op.fusion_group: op.name for op in workload.ops if op.fusion_group}
    for op in workload.ops:
        extra = [a for a in op.accesses if a.tensor.cls == "gradient" and a.write_bytes and not a.read_bytes
                 and op.phase == "train_bwd" and op.kind != "collective"]
        if extra:
            op = replace(op, accesses=tuple(replace(a, read_bytes=a.write_bytes) if a in extra else a
                                            for a in op.accesses))
        ops.append(op)
        for index, a in enumerate(extra):
            fmt = a.tensor.fmt
            adds = a.write_bytes * BITS_PER_BYTE / FORMAT_BITS[fmt]
            tail = tails.get(op.fusion_group, op.name)
            additions.setdefault(tail, []).append(Op(f"{op.name}.accumulate.{index}", "vector", op.phase,
                                                      adds, fmt, vector_ops={"add": adds}))
        ops.extend(additions.pop(op.name, ()))
    return replace(workload, ops=ops)

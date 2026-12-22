"""Sequential model stages on shared hardware, and cached speculative decoding rounds."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from vlsr.evaluate import Report, workload_chips
from vlsr.ir import Access, Parallelism, Scenario, Tensor, Workload, format_bytes, renamed_spans
from vlsr.mappers import EvaluationError
from vlsr.run import ModelSource, run_point
from vlsr.spec import HardwareSpec
from vlsr.tokenizer import verify_tokenizers
from workloads.builders import BuildOptions


def compose_pipeline(stages: Sequence[Tuple[str, Workload]]) -> Workload:
    """Compose inference stages that use the same chip/rank set and run in sequence.

    A stage label is its model/storage namespace. Reusing it (e.g. one call per draft token) keeps one set of model
    weights and reserves the maximum size of that model's caches and named scratch buffers. Distinct model labels
    use distinct tensor allocations. The last stage gives the number of outputs per full pipeline step.
    """
    if not stages:
        raise EvaluationError("a pipeline needs at least one stage")
    first = stages[0][1]
    chips = workload_chips(first)
    mesh = first.meta.get("parallelism", {})
    if mesh.get("pp", Parallelism.pp) != 1:
        raise EvaluationError("a multi-model pipeline requires pp=1; layer pipeline schedules are priced separately")
    names: Dict[str, Any] = {}
    tensors: Dict[str, Tensor] = {}
    vector_tensors: Dict[str, Tensor] = {}
    metadata: Dict[str, Any] = {"weights": {}, "expert_banks": {}, "collectives": {}, "pipeline_stages": []}
    ops = []
    origins = {}
    previous_stage_sinks: Tuple[str, ...] = ()
    for index, (label, workload) in enumerate(stages):
        if not re.fullmatch(r"[A-Za-z][\w-]*", label):
            raise EvaluationError(f"stage name {label!r} must contain only letters, numbers, '_' or '-'")
        par = workload.meta.get("parallelism", {})
        if (workload_chips(workload) != chips or workload.batch != first.batch
                or any(par.get(dim, getattr(Parallelism, dim)) != mesh.get(dim, getattr(Parallelism, dim))
                       for dim in ("tp", "pp", "dp"))):
            raise EvaluationError("pipeline stages must use the same sequence batch and TP/DP ranks")
        if not workload.ops or workload.phase not in ("decode", "prefill"):
            raise EvaluationError("pipeline stages need non-empty inference workloads")
        source = (workload.meta.get("model", workload.name), workload.meta.get("provenance"))
        if label in names and names[label] != source:
            raise EvaluationError(f"stage label {label!r} would alias memory across distinct models")
        names[label] = source
        tensor_map = {}
        for name, tensor in workload.tensors().items():
            full_name = f"{label}.{name}"
            namespaced = replace(tensor, name=full_name)
            prior = tensors.get(full_name)
            if prior is not None:
                if replace(prior, bytes=tensor.bytes) != namespaced:
                    raise EvaluationError(f"pipeline tensor {full_name!r} changes format or type across calls")
                if tensor.cls in ("weight", "embedding_table") and prior.bytes != tensor.bytes:
                    raise EvaluationError(f"pipeline model tensor {full_name!r} changes size across calls")
                namespaced = replace(namespaced, bytes=max(prior.bytes, tensor.bytes))
            tensors[full_name] = namespaced
            tensor_map[name] = full_name
        for name, original in workload.meta.get("placement_aliases", {}).items():
            metadata.setdefault("placement_aliases", {})[tensor_map[name]] = f"{label}.{original}"
        retained = sorted(workload.retained_activations())
        if retained:
            prior = metadata.setdefault("retained_activations", [])
            prior.extend(tensor_map[name] for name in retained if tensor_map[name] not in prior)
        prefix = f"{label}.{index}"
        call_names = tuple(f"{prefix}.{op.name}" for op in workload.ops)
        depended_on = set()
        for op_index, op in enumerate(workload.ops):
            deps = tuple(f"{prefix}.{name}" for name in op.deps)
            if not deps:
                deps = (call_names[op_index - 1],) if op_index else previous_stage_sinks
            depended_on.update(deps)
            acc = tuple(replace(a, tensor=tensors[tensor_map[a.tensor.name]]) for a in op.accesses)
            vector_acc = []
            for access in op.vector_extra_accesses:
                name = f"{label}.{access.tensor.name}"
                current = vector_tensors.get(name)
                tensor = replace(access.tensor, name=name)
                if current is not None:
                    if replace(current, bytes=tensor.bytes) != tensor:
                        raise EvaluationError(f"pipeline vector table {name!r} changes format or type across calls")
                    tensor = replace(tensor, bytes=max(tensor.bytes, current.bytes))
                vector_tensors[name] = tensor
                vector_acc.append(replace(access, tensor=tensor))
            origins[call_names[op_index]] = workload.operation_origins.get(op.name, op.name)
            ops.append(replace(op, name=call_names[op_index], accesses=acc, deps=deps,
                               ordered_spans=renamed_spans(op, tensor_map),
                               vector_extra_accesses=tuple(vector_acc),
                               fusion_group=f"{prefix}.{op.fusion_group}" if op.fusion_group else None))
        previous_stage_sinks = tuple(name for name in call_names if name not in depended_on)
        for group in ("weights", "expert_banks", "collectives"):
            namespace = prefix if group == "collectives" else label
            for name, info in workload.meta.get(group, {}).items():
                key = f"{namespace}.{name}"
                if key in metadata[group] and metadata[group][key] != info:
                    raise EvaluationError(f"pipeline workload changes {group} metadata for {key!r} across calls")
                metadata[group][key] = info
        metadata["pipeline_stages"].append({"stage": label, "call": index, "workload": workload.name,
                                            "phase": workload.phase, "context": workload.seq_len,
                                            "outputs": workload.tokens_per_step, "source": source[1],
                                            "routing_estimate": bool(workload.meta.get("moe_gemms"))})

    # A later call can grow the same KV cache. Every access carries the shared, maximum-size resident object;
    # individual accesses still use their own read and write counts.
    ops = [replace(op, accesses=tuple(replace(a, tensor=tensors[a.tensor.name]) for a in op.accesses),
                   vector_extra_accesses=tuple(replace(a, tensor=vector_tensors[a.tensor.name])
                                               for a in op.vector_extra_accesses))
           for op in ops]
    last = stages[-1][1]
    metadata.update({"parallelism": dict(mesh), "chips": chips, "scenario": {"phase": last.phase,
                     "batch": last.batch * mesh.get("dp", Parallelism.dp), "seq_len": last.seq_len}})
    return Workload("pipeline:" + "+".join(names), last.phase, last.batch, last.seq_len, last.tokens_per_step,
                    ops, metadata, operation_origins=origins)


def evaluate_pipeline(
    hw: HardwareSpec, stages: Sequence[Tuple[str, Workload]], *,
    placement: Optional[Sequence[Mapping[str, Any]]] = None,
    options: Optional[Mapping[str, Any]] = None,
) -> Report:
    """Price one ordered pipeline on the existing evaluator and one shared capacity ledger."""
    opts = dict(options or {})
    if opts.get("comm_overlap"):
        raise EvaluationError("pipeline stages run in order; comm_overlap cannot cross a model stage boundary")
    if placement is not None:
        opts["placement"] = placement
    from vlsr.fixed_plan import product_decision

    shape = tuple((label, id(workload)) for label, workload in stages)
    workload = product_decision(("composed pipeline", shape), lambda: compose_pipeline(stages), immutable=True)
    report, _ = run_point(hw, workload, opts)
    return report


def _call_workload(src: ModelSource, scenario: Scenario, *, context: int, width: int = BuildOptions.decode_tokens) -> Workload:
    # Use the same per-source builder options and provenance as a normal inference run.
    call = src
    if width > 1:
        call = ModelSource(src.ref, src.revision, {**src.build, "decode_tokens": width}, base_dir=src.base_dir)
        call.cfg = src.cfg
    return call.workload(replace(scenario, seq_len=context))


@dataclass(frozen=True)
class SpeculativeCalls:
    draft_calls: Tuple[Workload, ...]
    verifier: Workload
    catchup: Optional[Workload]
    catchup_probability: float
    no_catchup_probability: float
    committed_tokens: float
    tokenizer: Dict[str, Any]


def prepare_speculative(
    draft: ModelSource, target: ModelSource, scenario: Scenario, *,
    draft_scenario: Optional[Scenario] = None, proposal_tokens: int, acceptance: float,
    draft_tokenizer: str | Path | None = None, target_tokenizer: str | Path | None = None,
    assume_compatible_tokenizers: bool = False,
) -> SpeculativeCalls:
    """Create model calls and outcome probabilities for any speculative schedule."""
    draft_scenario = draft_scenario or scenario
    if scenario.phase != "decode" or draft_scenario.phase != "decode" or draft_scenario.batch != scenario.batch:
        raise EvaluationError("speculative draft and target need decode scenarios with the same global batch")
    if draft_scenario.seq_len != scenario.seq_len:
        raise EvaluationError("speculative draft and target need the same cached context length")
    if type(proposal_tokens) is not int or proposal_tokens < 1:
        raise EvaluationError("speculative lookahead must be a positive integer")
    if type(acceptance) not in (int, float) or not math.isfinite(acceptance) or not 0 <= acceptance <= 1:
        raise EvaluationError("speculative acceptance must be a number in [0, 1]")
    if draft.is_fixed or target.is_fixed:
        raise EvaluationError("speculation needs draft and target model configs to build cached query shapes")
    if any(src.build.get("decode_tokens", BuildOptions.decode_tokens) != BuildOptions.decode_tokens
           for src in (draft, target)):
        raise EvaluationError("speculation sets its own cached query widths; omit decode_tokens from the model options")

    batch = scenario.batch
    cached = scenario.seq_len
    if cached < 0:
        raise EvaluationError("speculative cached context length must be non-negative")
    proposal_end = cached + proposal_tokens
    last_position = proposal_end + 1
    draft_config, target_config = draft.model_config(), target.model_config()
    draft_end = last_position if acceptance > 0 else proposal_end
    for src, config, end in ((draft, draft_config, draft_end), (target, target_config, last_position)):
        limit = config.max_position_embeddings
        if limit and end > limit:
            raise EvaluationError(f"speculative round reaches context {end}, beyond {src.ref}'s limit {limit}")
    tokenizer = verify_tokenizers(draft, target, draft_file=draft_tokenizer, target_file=target_tokenizer,
                                  assume_compatible=assume_compatible_tokenizers)
    draft_base = _call_workload(draft, draft_scenario, context=cached + 1)
    draft_calls = [draft_base] + [
        _call_workload(draft, draft_scenario, context=cached + offset)
        for offset in range(2, proposal_tokens + 1)
    ]
    verifier = _call_workload(target, scenario, context=last_position, width=proposal_tokens + 1)

    full_acceptance = acceptance ** proposal_tokens
    if full_acceptance == 1:
        log_no_catchup = -math.inf
    elif acceptance > 0 and full_acceptance < sys.float_info.min:
        # Below the normal range log(1-q) rounds to -q. Scale before rounding q to a float.
        log_no_catchup = -math.exp(math.log(batch) + proposal_tokens * math.log(acceptance))
    else:
        log_no_catchup = batch * math.log1p(-full_acceptance)
    probability = -math.expm1(log_no_catchup)
    no_catchup_probability = math.exp(log_no_catchup)
    # Reachability depends on the requested policy, even when the probability underflows.
    catchup = _call_workload(draft, draft_scenario, context=last_position) if acceptance > 0 else None
    committed = batch * sum(acceptance ** i for i in range(proposal_tokens + 1))
    return SpeculativeCalls(tuple(draft_calls), verifier, catchup, probability, no_catchup_probability, committed, tokenizer)


def _proposal_outputs(workload, index):
    """Write each candidate and its local score shard directly to its round-long home."""
    tensors = workload.tensors()
    scores = tensors["buf.logits"]
    outputs = {
        scores.name: replace(scores, name=f"proposal_scores.{index}", transient=False, scratch=False),
    }
    candidate = Tensor(f"proposal_token.{index}", "activation", format_bytes(workload.batch, "int32"),
                       "int32", shared_across_batch=False)
    uniform = tensors.get("buf.sample_uniform")
    if uniform is not None:
        outputs[uniform.name] = replace(uniform, name=f"proposal_uniform.{index}")
    token = tensors.get("buf.sampled_token")
    if token is not None:
        outputs[token.name] = replace(token, name=candidate.name, scratch=False)
    ops = []
    for op in workload.ops:
        accesses = tuple(replace(a, tensor=outputs[a.tensor.name]) if a.tensor.name in outputs else a
                         for a in op.accesses)
        # The single-rank fused sampling epilogue ordinarily returns its ID
        # directly. The round needs its result in addressable storage.
        if token is None and op.projection_epilogue == "row_sample":
            accesses += (Access(candidate, write_bytes=candidate.bytes),)
        ops.append(replace(op, accesses=accesses, ordered_spans=renamed_spans(
            op, {name: tensor.name for name, tensor in outputs.items()})))
    retained = {outputs.get(name, tensors[name]).name for name in workload.retained_activations()}
    retained.update((outputs[scores.name].name, candidate.name))
    aliases = {physical.name: original for original, physical in outputs.items()}
    aliases[candidate.name] = "buf.sampled_token"
    return replace(workload, ops=ops, meta={**workload.meta, "retained_activations": sorted(retained),
                                            "placement_aliases": aliases})


def shared_speculative_calls(calls):
    proposals = tuple(_proposal_outputs(w, i) for i, w in enumerate(calls.draft_calls))
    # The unpriced acceptance/correction kernel consumes target score shards
    # after sampling. Preserve their producer writes through the end of the call.
    verifier = calls.verifier
    scores = verifier.tensors()["buf.logits"]
    saved = replace(scores, transient=False, scratch=False)
    ops = [replace(op, accesses=tuple(replace(a, tensor=saved) if a.tensor.name == scores.name else a
                                      for a in op.accesses)) for op in verifier.ops]
    return proposals, replace(verifier, ops=ops)

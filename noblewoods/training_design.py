"""Configuration and reporting for a serial training stage on a named rank pool."""

from noblewoods.fabric import _keys


def evaluate_training_stage(data, root, detail):
    from noblewoods.design import _evaluate_config, _mapping, _positive_integer
    from noblewoods.serving import _named_rows, _placements

    _keys(data, ["pools", "stages", "schedule"], ["transfers", "options", "cost"])
    pools = _mapping(data["pools"], "pools")
    stages = _named_rows(data["stages"], "stages")
    if len(stages) != 1 or len(pools) != 1:
        raise ValueError("schedule.policy training requires one stage on one named pool")
    _keys(data["schedule"], ["policy"], ["order", "require_memory_completion", "attention_execution"])
    attention_execution = data["schedule"].get("attention_execution")
    if attention_execution is not None and attention_execution != "materialized_operators":
        raise ValueError("schedule.attention_execution: expected materialized_operators")
    require_completion = data["schedule"].get("require_memory_completion", False)
    if type(require_completion) is not bool:
        raise ValueError("schedule.require_memory_completion must be true or false")
    name, stage = next(iter(stages.items()))
    if "workload" not in stage:
        raise ValueError(f"stages.{name}.workload is required")
    if "pool" not in stage:
        raise ValueError(f"stages.{name}.pool is required")
    _keys(stage, ["name", "pool", "workload"], ["placement"])
    pool_name = stage["pool"]
    if not isinstance(pool_name, str) or not pool_name or pool_name not in pools:
        raise ValueError(f"stages.{name}.pool must name the installed training pool")
    if data["schedule"].get("order", [name]) != [name]:
        raise ValueError(f"schedule.order must list the training stage {name!r} once")
    if data.get("transfers", []) != []:
        raise ValueError("transfers between training stages require a multi-stage training schedule; "
                         "declare the rank interconnect inside the pool's hardware")
    prefix = f"pools.{pool_name}"
    pool = _mapping(pools[pool_name], prefix)
    _keys(pool, ["hardware"], ["parallelism", "placement", "replicas"])
    if _positive_integer(pool.get("replicas", 1), f"{prefix}.replicas") != 1:
        raise ValueError(f"{prefix}.replicas must be 1; use parallelism.dp for synchronized ranks")
    field = f"stages.{name}.workload"
    cfg = dict(_mapping(stage["workload"], field))
    cfg["parallelism"] = {**_mapping(pool.get("parallelism", {}), f"{prefix}.parallelism"),
                          **_mapping(cfg.get("parallelism", {}), f"{field}.parallelism")}
    if cfg.get("phase") != "train":
        raise ValueError(f"{field}.phase must be train for schedule.policy training")
    placement = _placements(pool.get("placement", ()), prefix) + _placements(stage.get("placement", ()), f"stages.{name}")
    normalized = {"hardware": pool["hardware"], "workload": cfg, "placement": list(placement),
                  "options": data.get("options", {}), "cost": data.get("cost")}
    try:
        result = _evaluate_config(normalized, root, detail, require_memory_completion=require_completion,
                                  attention_execution=attention_execution)
    except ValueError as exc:
        raise ValueError(str(exc).replace("workload.", f"{field}.")) from exc
    result["schedule"].update({"policy": "training", "order": [name], "pool": pool_name})
    return result


def training_schedule(report, scenario, workload, *, attention_execution=None):
    """Phase service totals are sums of scheduled kernel durations per active rank."""
    components = {}
    sync = set(workload.meta.get("gradient_sync_ops", ()))
    for row in report.ops:
        phase = "gradient_sync" if sync.intersection(row.ops or (row.name,)) else row.phase
        total = components.setdefault(phase, {"kernel_seconds": float(), "kernels": int()})
        total["kernel_seconds"] += row.time_s
        total["kernels"] += 1
    loss_tokens = (workload.tokens_per_step if report.phase != "optimizer" and not workload.meta.get("source")
                   else None)
    weights = workload.meta["weights"].values()
    formats = {role: sorted({row["fmt"] for row in weights if row["is_matrix"] == matrix})
               for role, matrix in (("matrix", True), ("vector", False))}
    attention = {}
    if attention_execution is not None:
        resolved = workload.meta["build_options"]["attention_impl"]
        prefix = resolved == "skip_masked"
        attention["attention_execution"] = {
            "policy": attention_execution,
            "resolved_attention_impl": resolved,
            "launch_boundary": "aggregate causal prefix work" if prefix else "separate materialized operator service",
            "measurement_scope": ("Per-query prefix launch and replay sequence is unqualified."
                                  if prefix else "Device operators only. Framework auxiliary launches are unqualified."),
            "point_qualified": False,
        }
    return {"microbatches": scenario.parallelism.microbatches, "data_parallel_ranks": scenario.parallelism.dp,
            "loss_tokens_per_system_step": loss_tokens, "parameter_storage_formats": formats,
            "token_rate_basis": ("associated training tokens per second" if report.phase == "optimizer"
                                 else "processed training tokens per second"),
            "phase_service": components,
            "loss_gradient_scale": "Reciprocal of system loss tokens, applied before summing replica gradients",
            "host_submission_s": None, "update_wall_s": None,
            "time_boundary": "Elapsed scheduled device service; host submission and software kernel overhead are excluded",
            **attention}


def validate_training_workload(source, scenario):
    """Resolve the supported floating-point graph before constructing its ledger."""
    from dataclasses import asdict

    from noblewoods.design import _positive_integer
    from workloads.builders import supports_serial_training

    if scenario.parallelism.tp != 1 or scenario.parallelism.ep != 1:
        raise ValueError("workload.parallelism training supports data parallelism with tp=1 and ep=1")
    try:
        model = source.model_config(training=True)
    except (ValueError, OSError) as exc:
        if str(exc).startswith("workload.model"):
            raise
        raise ValueError(f"workload.model: {exc}") from exc
    hybrid = source.build.get("hybrid_training") is True
    if not hybrid and not supports_serial_training(model):
        raise ValueError("workload.model requires a dense training graph with full or sliding attention and gated SiLU "
                         "(or workload.build.hybrid_training: true for the general backward pass)")
    formats = ("fp32", "bf16", "fp16")
    precision = asdict(scenario.precision)
    for role, value in precision.items():
        if value is not None and value not in formats:
            raise ValueError(f"workload.precision.{role} must be a floating-point training format (fp32, bf16, fp16)")
    act = precision["activations"] or model.weight_dtype
    for role, value in (("activations", act), ("compute", precision["compute"] or model.weight_dtype or act),
                        ("weights", precision["weights"] or model.weight_dtype)):
        if value not in formats:
            raise ValueError(f"workload.precision.{role}: resolved format {value!r} must be fp32, bf16 or fp16")
    if model.weight_dtype is not None and model.weight_dtype not in formats:
        raise ValueError("workload.model dtype must be floating point for biases and norm parameters")
    if precision["weights"] is None and model.checkpoint_formats:
        raise ValueError("workload.precision.weights must specify floating-point weights for a quantized model")
    if precision["kv_cache"] not in (None, act):
        raise ValueError("workload.precision.kv_cache must match activations for training")
    build = source.build
    allowed_build = {"attention_impl", "muon_ns_iterations", "score_fmt"}
    if hybrid:
        allowed_build |= {"hybrid_training", "gdn_chunk_size", "sparse_table_updates", "sequence_parallel"}
    for field in sorted(set(build) - allowed_build):
        raise ValueError(f"workload.build.{field}: unsupported training option")
    for field, allowed in (("score_fmt", formats), ("attention_impl", ("skip_masked", "dense_masked"))):
        if field in build and (type(build[field]) is not str or build[field] not in allowed):
            raise ValueError(f"workload.build.{field} must be one of {', '.join(allowed)}")
    if "muon_ns_iterations" in build or scenario.optimizer == "muon":
        _positive_integer(build.get("muon_ns_iterations"), "workload.build.muon_ns_iterations")


def training_local_ring(hw, scenario):
    dp = scenario.parallelism.dp
    if dp > hw.system.chips:
        raise ValueError(f"workload.parallelism.dp requests {dp} ranks but hardware installs {hw.system.chips}")
    if hw.system.collective_hierarchy and dp > 1:
        local = hw.system.collective_hierarchy["ranks_per_package"]
        if dp > local and dp % local:
            raise ValueError("workload.parallelism.dp must fill whole packages for a multi-package gradient ring")
        return min(dp, local)
    return None

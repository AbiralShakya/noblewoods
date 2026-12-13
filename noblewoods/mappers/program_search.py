"""Run alternative programs against the same incoming physical state."""

from copy import deepcopy

from noblewoods.fixed_plan import product_active, product_mapping_decision


def program_key(kind, hw, workload):
    return (kind, hw.name, workload.name, workload.phase, workload.batch, workload.seq_len,
            tuple((op.name, op.m, op.n, op.k, op.count) for op in workload.ops))


def select_program(key, options, compare, commit):
    """Compare private probes, then price the selected decision on the live call.

    A stateless call can return its already priced winner. Product capture
    records only the winning decision, and replay prices it without any probes.
    """
    window = options.get("_cache_window")

    def probe_options():
        return options if window is None else {**options, "_cache_window": deepcopy(window)}

    def choose():
        decision, evidence, report = compare(probe_options)
        priced.append(report)
        return decision, evidence

    priced = []
    if not product_active() and window is None:
        _, evidence = choose()
        selected, = priced
    else:
        decision, evidence = product_mapping_decision(key, choose)
        selected = commit(decision)
    return selected, evidence


def price_program(evaluate, hw, workload, options, search):
    from noblewoods.mappers.fusion_search import evaluate_fusion
    from noblewoods.mappers.schedule_search import evaluate_schedules

    def priced(hardware, program, **opts):
        if search == "final":
            return evaluate_schedules(evaluate, hardware, program, opts)
        if search != "auto" or program.expert_program:
            return evaluate(hardware, program, **opts)

        def compare(probe_options):
            nominal = evaluate(hardware, program, **probe_options())
            limited = bool(nominal.clock_limited_by)
            return limited, limited, nominal

        key = program_key("mapping clock search", hardware, program)

        def commit(limited):
            # The selected alternative owns the live window below.
            return None if limited else evaluate(hardware, program, **opts)

        nominal, limited = select_program(key, opts, compare, commit)
        return evaluate_schedules(evaluate, hardware, program, opts) if limited else nominal

    if (options.get("mapper_options") or {}).get("coverage") == "all":
        return evaluate_fusion(priced, hw, workload, options)
    if search == "final" and not workload.expert_program:
        return evaluate_schedules(evaluate, hw, workload, options)
    return evaluate(hw, workload, **options)

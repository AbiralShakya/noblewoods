"""Command-line interface for technology-backed design evaluation."""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from noblewoods.evaluate import EvaluationError, HZ_PER_GHZ


_DRAM_LOSS_TERMS = ("refresh", "DQ turnaround", "column cadence", "command bus",
                    "activation spacing", "bank row cycle")


def _kv(items: Optional[Sequence[str]], what: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for it in items or []:
        for part in it.split(",") if what == "precision" else [it]:
            if "=" not in part:
                raise SystemExit(f"--{what} expects key=value, got {part!r}")
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="noblewoods", description="Technology-backed language-model inference modeling",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("design", help="validate and run a technology-backed system and workload")
    d.add_argument("config", nargs="?", help="system and workload or serving graph YAML. Relative input paths start "
                                            "at its directory. Prefix an ambiguous model file path with ./")
    mode = d.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list reference architecture classes and exploratory examples")
    mode.add_argument("--catalog", action="store_true", help="list memory, attachment and compute options")
    mode.add_argument("--show", metavar="SYSTEM", help="print a copyable reference or exploratory configuration")
    mode.add_argument("--inspect", action="store_true", help="validate hardware and show derived quantities")
    d.add_argument("--json-out", help="write rates, constraints and provenance as JSON")
    d.add_argument("--detail", action="store_true", help="include per-kernel records in the JSON")
    d.add_argument("--offline", action="store_true",
                   help="read Hugging Face models only from the local cache (same as HF_HUB_OFFLINE=1)")
    d.add_argument("--mapper-option", action="append", metavar="K=V",
                   help="set options.mapper_options.K for this run, overriding the YAML, "
                        "e.g. attention_split=disabled")
    return parser


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def _write_design_json(path: Path, result: dict) -> None:
    from noblewoods.design import _check_finite_numbers

    _check_finite_numbers(result, "result")
    payload = json.dumps(result, indent=1, default=str, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _public_label(key, tiers):
    kind, _, name = key.partition(":")
    label = {
        "on_die": "on-die wire", "interposer_25d": "silicon interposer", "board_serdes": "board SerDes",
        "fabric_within": "intra-package link", "fabric_between": "inter-package link",
        "within": "intra-package link", "between": "inter-package link", "mxu": "matrix compute",
        "vpu": "vector compute", "static": "idle power",
    }
    if kind == "memory":
        return f"{_friendly_name(tiers.get(name, {}).get('technology', name))} ({name})"
    if kind == "link":
        return label.get(name, _friendly_name(name))
    if kind == "logic_ingress":
        return f"{label.get(name, _friendly_name(name))} operand intake"
    if kind == "compute":
        unit, _, op = name.partition(":")
        operation = "exponential" if op == "exp" else _friendly_name(op)
        return label.get(unit, _friendly_name(unit)) + (f" ({operation})" if operation else "")
    return label.get(key, _friendly_name(key))


def _friendly_name(value):
    return str(value).replace("_", " ").replace(":", " ").strip()


def _format_quantity(value, digits=None):
    if digits is None:
        digits = 2
    if 0 < abs(value) < 10 ** -digits:
        return f"{value:.4g}"
    return f"{value:,.{digits}f}"


def _bandwidth(rate):
    return _format_quantity(rate / 1e9, 1) if rate is not None else "—"


def _print_reference_classes(result):
    for title, systems, prefix in (("Reference classes", result["reference_systems"], ""),
                                   ("Exploratory examples", result["exploratory_examples"], "Template ")):
        print(title)
        for name, config in systems.items():
            tiers = ", ".join(dict.fromkeys(tier["technology"] for tier in config["tiers"]))
            label = prefix + name
            print(f"  {label:<39} {tiers}")


def _print_catalog(result):
    print("Memory technology and supported attachments")
    for name, device in result["memory"].items():
        print(f"  {name:<27} {', '.join(device['attachments'])}")
    print("DRAM timing profiles include command timings, organization and the source of each device assumption.")
    print("Attachment and physical medium")
    media = {"wire_2d": "on-die wire", "interposer_25d": "silicon interposer",
             "hybrid_bond_3d": "vertical hybrid bond", "microbump_3d": "vertical microbump",
             "serdes": "board SerDes", "offchip": "off-chip link"}
    for name, attachment in result["attachments"].items():
        print(f"  {name:<27} {media.get(attachment['kind'], _friendly_name(attachment['kind']))}")
    print("Logic profile")
    for name, logic in result["logic"].items():
        print(f"  {name:<27} {logic['description']}")
    print("Exponential issue profiles (results per FP32 lane per cycle)")
    for name, issue in result["exponential_issue"].items():
        rate = issue["exp_results_per_cycle"] / issue["fp32_results_per_cycle"]
        print(f"  {name:<27} {rate:g} ({issue['kind']})")
    print("Editable fields include logic.array_count, logic.formats, logic.exponential_issue, "
          "tiers[].instances, tiers[].size and system.packages.")
    print("Use --show SYSTEM for copyable hardware. In an extends overlay, null removes an inherited field.")


def _print_inspection(result):
    if result.get("kind") == "serving_graph":
        for name, inspection in result["pools"].items():
            print(f"Pool {name}")
            _print_inspection(inspection)
        return
    fabric = result["fabric"]
    if fabric.get("classification") == "timing_validation":
        _print_timing_limits(fabric)

    print("Weight-delivery ceilings per rank (GB/s)")
    print(f"  {'Tier':<14} {'Pin peak':>10} {'Stream':>10} {'Attach':>10} {'Controller':>11} "
          f"{'Staging':>10} {'Intake':>10} {'Effective':>10}  Binding limit")
    for name, tier in fabric["memory"].items():
        band = tier.get("bandwidth")
        if band is None:
            continue
        cells = [_bandwidth(band.get(label + "_bytes_per_s")) for label in
                 ("device_peak", "device_stream", "attachment", "controller_path", "staging",
                  "weight_port", "effective_weight")]
        binding = _friendly_name(band.get("binding") or "tier does not hold weights")
        print(f"  {name:<14} {cells[0]:>10} {cells[1]:>10} {cells[2]:>10} {cells[3]:>11} "
              f"{cells[4]:>10} {cells[5]:>10} {cells[6]:>10}  {binding}")
        phy = tier.get("phy")
        if phy and phy.get("lanes") is not None:
            print(f"    {phy['lanes']:,} lanes at {phy['lane_rate_gbps']:g} Gb/s per lane "
                  f"({phy.get('scope', 'rank')})")
        if band.get("supply_exceeds_weight_ports"):
            print(f"    Warning: {name} can supply weight data faster than the logic can accept it.")
        if tier.get("dram_timing"):
            _print_dram_timing(name, tier["dram_timing"])
    ports = fabric.get("logic", {}).get("ingress", {}).get("peak_bytes_per_s", {})
    if ports:
        print("  Peak array weight ports  " + ", ".join(f"{fmt} {_bandwidth(rate)} GB/s" for fmt, rate in ports.items()))
    _print_exponential_issue(fabric)
    print("  DRAM stream rates use a pure-read, bank-striped pattern. Workload mixes are priced during evaluation.")
    _print_proxy_inputs(fabric)


def _print_proxy_inputs(fabric):
    if fabric.get("classification") == "exploratory":
        print("  Design classification  exploratory")
    proxies = list(fabric.get("proxy_inputs", {}).items())
    for name, tier in fabric["memory"].items():
        proxies.extend((f"{name} {label}", record) for label, record in tier.get("proxy_inputs", {}).items())
    for name, proxy in proxies:
        print(f"  Model proxy | {_friendly_name(name)}")
        print(f"    Source  {proxy['source']}")
        print(f"    Scope   {proxy['scope']}")


def _print_dram_timing(name, timing):
    rated = timing["rated_per_instance_bytes_per_s"] / 1e9
    effective = timing["effective_per_instance_bytes_per_s"]
    if effective is None:
        print(f"    {name} DRAM  pin peak {rated:,.2f} GB/s per instance | no transfers in this call")
        return
    print(f"    {name} DRAM ({timing['instances']} instances)  pin peak {rated:,.2f} GB/s per instance | "
          f"deliverable {effective / 1e9:,.2f} GB/s per instance")
    if timing.get("charged_service_s") is not None:
        terms = timing["loss_seconds"]
        print(f"      Charged device service {timing['charged_service_s'] * 1e3:,.3f} ms/rank | {timing['binding']}")
        wire_bytes = timing["wire_bytes"]
        if wire_bytes:
            print(f"      Read share {timing['wire_read_bytes'] / wire_bytes:.1%} of "
                  f"{wire_bytes / 2**20:,.2f} MiB on device wires")
        loss_terms = dict.fromkeys((*_DRAM_LOSS_TERMS, *terms))
        print("      Extra service (µs/rank)  " + ", ".join(
            f"{term} {terms.get(term, float()) * 1e6:,.3f}" for term in loss_terms))
    else:
        org = timing["organization"]
        print(f"      {org['channels_per_instance']} channels / {org['pseudochannels_per_instance']} pseudochannels"
              f" | {timing['refresh_mode'].replace('_', ' ')} refresh "
              f"({timing['refresh_blocked_fraction']:.1%} busy) | {timing['binding']}")
        terms = timing["ns_per_burst"]
        print("      Timing constraints (ns/burst)  " + ", ".join(
            f"{term} {terms[term]:.3f}" for term in ("DQ burst", "DQ turnaround", "column cadence",
                                                   "command bus", "activation spacing", "bank row cycle", "refresh")))


def _print_infeasibility(reasons):
    print("noblewoods design: infeasible", file=sys.stderr)
    for reason in reasons or ["no feasible power or thermal operating point"]:
        print(f"  {reason}", file=sys.stderr)


def _print_cost(cost, *, title="Installed cost proxy"):
    if not cost:
        return
    interval = cost["total_usd"]
    kind = cost.get("token_kind")
    density = cost.get("prompt_tokens_per_s_per_usd") if kind == "prompt" else cost.get("output_tokens_per_s_per_usd")
    text = (f"  {title}  {interval['central']:,.2f} USD "
            f"(range {interval['low']:,.2f}–{interval['high']:,.2f} USD)")
    if density is not None:
        noun = "prompt tokens/s" if kind == "prompt" else "tokens/s"
        text += f" | {density['central']:,.4g} {noun} per USD"
    print(text)


def _print_timing_limits(hardware):
    print("  Nominal timing at stated service ceilings | energy, thermal and cost unavailable")
    for limitation in hardware["limitations"]:
        print(f"    {limitation}")


def _print_service_latency(result):
    latency = result.get("latency", {})
    if latency.get("ttft_s") is not None:
        print(f"  TTFT {latency['ttft_s'] * 1e3:.3f} ms", end="")
        if latency.get("tpot_s") is not None:
            print(f" | TPOT {latency['tpot_s'] * 1e3:.3f} ms", end="")
        basis = latency.get("ttft_basis")
        print(f" ({basis})" if basis else "")
    if latency.get("slo") is not None:
        unit = "prompt tokens/s" if latency.get("slo_token_kind") == "prompt" else "tokens/s"
        line = f"  SLO-constrained throughput {_format_quantity(latency['slo_tokens_per_s'])} {unit}"
        attainment = latency.get("slo_attainment")
        if attainment is not None:
            line += f" | {attainment:.1%} of requests meet latency targets"
        print(line)


def _print_weight_delivery(tiers):
    for name, tier in tiers.items():
        band = tier.get("bandwidth")
        if not band:
            continue
        device = _bandwidth(band["device_peak_bytes_per_s"])
        stream = _bandwidth(band["device_stream_bytes_per_s"])
        intake = band["weight_port_bytes_per_s"]
        effective = band["effective_weight_bytes_per_s"]
        binding = band["binding"]
        ineligible = binding == "tier does not hold weights" or "weight placement is ineligible" in band.get("scope", "")
        scope = "tier delivery" if ineligible else "weight delivery"
        logic = "weight placement ineligible" if ineligible else "logic intake unavailable"
        if intake is not None:
            logic = f"logic intake {_bandwidth(intake)} GB/s"
        limit = "effective rate unavailable" if effective is None else f"effective {_bandwidth(effective)} GB/s"
        print(f"    {name} {scope} per rank  installed {device} GB/s, stream {stream} GB/s, "
              f"{logic}, {limit} | binding constraint: {binding}")
        if band.get("supply_exceeds_weight_ports"):
            print(f"      Warning: {name} can supply weight data faster than the logic can accept it.")


def _print_exponential_issue(fabric):
    issue = fabric.get("logic", {}).get("exponential_issue")
    if issue:
        rate = _format_quantity(issue["operations_per_s_per_rank"] / HZ_PER_GHZ)
        print(f"  Exponential issue per rank  {rate} Gexp/s at nominal clock "
              f"({issue['operations_per_cycle_per_bank']:g} exp/cycle per bank, "
              f"{issue['banks_per_rank']} banks at {issue['clock_ghz']:g} GHz; {issue['profile']}, {issue['kind']})")


def _format_speculative_summary(metrics, schedule):
    committed = _format_quantity(metrics["tokens_per_request"], 4)
    catchup = _format_quantity(100 * schedule["catchup_probability"], 4)
    return (f"  Expected committed output  {committed} tokens/round "
            f"across {schedule['sequences_per_round']} sequences | full-batch catch-up probability {catchup}%")


def _print_serving_result(result):
    metrics = result["results"]
    if not metrics["feasible"]:
        _print_infeasibility(metrics["infeasibility_reasons"])
        for stage in result["stages"]:
            _print_mapper_constraints(stage["constraints"], file=sys.stderr)
            _print_floor_constraints(stage["constraints"], file=sys.stderr)
            _print_memory_completion(stage["constraints"], file=sys.stderr)
        return
    schedule = result["schedule"]
    print(f"Serving graph | {_friendly_name(schedule['policy'])}")
    token_kind = "prompt tokens" if metrics.get("token_kind") == "prompt" else "output tokens"
    rate = metrics["tokens_per_s"]
    efficiency = metrics["tokens_per_j"]
    throughput = f"{_format_quantity(rate)} tokens/s ({token_kind})" if rate is not None else "throughput unavailable"
    energy = f"{_format_quantity(efficiency)} tokens/J" if efficiency is not None else "energy unavailable"
    print(f"  {throughput} | {energy}")
    for name, pool in result.get("hardware", {}).get("pools", {}).items():
        print(f"  Pool {name} (replicas: {pool['replicas']})")
        fabric = pool["fabric"]
        if fabric.get("classification") == "timing_validation":
            _print_timing_limits(fabric)
        _print_weight_delivery(fabric["memory"])
        _print_exponential_issue(fabric)
        _print_proxy_inputs(fabric)
    if schedule["policy"] == "speculative":
        print(_format_speculative_summary(metrics, schedule))
    print(f"  Request latency estimate  {schedule['expected_request_latency_s'] * 1e3:.3f} ms")
    print(f"  Binding resource          {result['binding']}")
    _print_service_latency(result)
    tokenizer = schedule.get("tokenizer", {})
    if tokenizer.get("status") == "asserted":
        print("  Conditional estimate: tokenizer compatibility was asserted and could not be verified.")
    _print_cost(result.get("cost_proxy"))
    simulation = result.get("simulation")
    if simulation:
        print(f"  Simulated SLO search  {len(simulation['candidates'])} offered loads")
        best = simulation["best"]
        if best:
            print(f"  Best SLO goodput  {_format_quantity(best['slo_output_tokens_per_s'])} tokens/s | "
                  f"{best['slo_attainment']:.1%} of arrivals meet latency targets")
            _print_cost(result.get("slo_cost_proxy"), title="Installed cost at selected SLO load")
        else:
            print("  No offered load met the requested SLO attainment.")
    for stage in result["stages"]:
        energy = stage["energy_j_per_request"]
        energy_text = f", {energy * 1e3:.3f} mJ/request" if energy is not None else ""
        print(f"  {stage['name']} on {stage['pool']} ({stage['active_ranks']}/"
              f"{stage['installed_ranks_per_replica']} ranks per replica, {stage['replicas']} replicas)  "
              f"{stage['service_seconds_per_request'] * 1e3:.3f} ms/request{energy_text}")
        _print_sampling(stage)
        times = stage["constraints"]["critical_path_seconds"]
        if times:
            limit, seconds = next(iter(times.items()))
            if limit.startswith("compute:") and limit.endswith(":exp"):
                print(f"    Largest schedule component  {_public_label(limit, {})} "
                      f"({seconds * 1e3:.3f} ms attributed kernel time)")
        _print_mapper_constraints(stage["constraints"])
        _print_floor_constraints(stage["constraints"], mapped_seconds=stage.get("seconds_per_call"))
        _print_dram_constraints(stage["constraints"])
        _print_memory_completion(stage["constraints"])
    for transfer in result["transfers"]:
        print(f"  {transfer['from']} → {transfer['to']} over {transfer['link']} "
              f"({_friendly_name(transfer['tensor'])}, {transfer['bytes_per_call'] / 2**20:.3f} MiB/call)  "
              f"{transfer['seconds_per_request'] * 1e3:.3f} ms/request, "
              f"{transfer['energy_j_per_request'] * 1e3:.3f} mJ/request")
        _print_floor_constraints(transfer)
        _print_memory_completion(transfer)
    for name, memory in schedule.get("shared_pool_capacity", {}).items():
        print(f"  Shared capacity in {name} (MiB/rank)")
        for tier, sizes in memory.items():
            reticle = (f" | busiest reticle {sizes['busiest_reticle_bytes'] / 2**20:.2f} / "
                       f"{sizes['reticle_capacity_bytes'] / 2**20:.2f}" if "busiest_reticle_bytes" in sizes else "")
            print(f"    {tier}  {sizes['persistent_bytes'] / 2**20:.2f} resident + "
                  f"{sizes['workspace_bytes'] / 2**20:.2f} workspace / {sizes['capacity_bytes'] / 2**20:.2f}{reticle}")


def _print_sampling(workload):
    sampler = workload.get("sampling")
    if not sampler:
        return
    detail = f"{sampler['implementation']} {sampler['policy']}, {sampler['rows_per_rank']} rows/rank"
    if sampler["implementation"] == "streaming":
        detail += (f", {sampler['passes']} score passes, {sampler['tiles_per_pass']} tiles/pass, "
                   f"{sampler['tile_bytes_per_rank']} B/tile per rank")
    print(f"    Token selection  {detail}")


def _print_design_result(result):
    metrics = result["results"]
    constraints = result["constraints"]
    if not metrics["feasible"]:
        _print_infeasibility(constraints["infeasibility_reasons"] or constraints["warnings"])
        _print_mapper_constraints(constraints, file=sys.stderr)
        _print_floor_constraints(constraints, file=sys.stderr)
        _print_memory_completion(constraints, file=sys.stderr)
        return
    workload = result["workload"]
    formats = ", ".join(f"{_friendly_name(name)} {fmt}" for name, fmt in workload["precision"].items())
    print(f"{workload['model']} | {workload['phase']} | batch {workload['batch']} | context {workload['context']} "
          f"| {workload['active_ranks']}/{workload['installed_ranks']} ranks")
    print(f"  Precision         {formats}")
    _print_sampling(workload)
    _print_proxy_inputs(result["hardware"])
    token_kind = "prompt tokens" if workload["phase"] == "prefill" else "output tokens"
    rate = f"{_format_quantity(metrics['tokens_per_s'])} tokens/s ({token_kind})"
    if metrics["tokens_per_j"] is None:
        print(f"{rate} | energy unavailable")
        _print_timing_limits(result["hardware"])
    else:
        print(f"{rate} | {_format_quantity(metrics['tokens_per_j'])} tokens/J")
    _print_cost(result.get("cost_proxy"))
    _print_service_latency(result)
    tiers = result["hardware"]["memory"]
    print("  Capacity per active rank (MiB)")
    for level, cap in constraints["capacity_bytes"].items():
        tier = tiers.get(level, {})
        reserved = cap["reserved_staging"] + cap["reserved_scratch"]
        physical = f"{_friendly_name(tier.get('technology', level))}, {_friendly_name(tier.get('attachment', 'local'))}"
        reticle = (f" | busiest reticle {cap['busiest_reticle'] / 2**20:.2f} / {cap['reticle_total'] / 2**20:.2f}"
                   if "busiest_reticle" in cap else "")
        print(f"    {level} ({physical})  {cap['used'] / 2**20:.2f} resident + {reserved / 2**20:.2f} reserved "
              f"/ {cap['total'] / 2**20:.2f}{reticle}")
    for role, levels in constraints["resident_bytes_by_role"].items():
        for tier, classes in levels.items():
            print(f"    {role} in {tier}  " + ", ".join(f"{_friendly_name(cls)} {value / 2**20:.2f} MiB"
                                                         for cls, value in sorted(classes.items())))
    if constraints.get("expert_layer_assignments_by_tier"):
        counts = constraints["expert_layer_assignments_by_tier"]
        print("  Routed layer-expert placements  " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
        print(f"  Routing inputs     {workload['expert_routing']}")
    times = constraints["critical_path_seconds"]
    schedule_label = "Schedule limits"
    energy_label = "Energy per rank"
    print(f"  {schedule_label}   " + ", ".join(
        f"{_public_label(label, tiers)} ({time * 1e3:.3f} ms)" for label, time in list(times.items())[:4]))
    energy = constraints["energy_j_per_rank"]
    if energy is not None:
        print(f"  {energy_label}  " + ", ".join(
            f"{_public_label(label, tiers)} ({value * 1e3:.3f} mJ)"
            for label, value in sorted(energy.items(), key=lambda x: -x[1]) if value))
    for name, path in constraints["collective_path_per_rank"].items():
        print(f"  {_public_label(name, tiers)} per rank  {path['seconds'] * 1e3:.3f} ms, "
              f"{path['energy_j'] * 1e3:.4f} mJ")
    _print_weight_delivery(tiers)
    _print_exponential_issue(result["hardware"])
    _print_mapper_constraints(constraints)
    _print_floor_constraints(constraints, mapped_seconds=metrics["step_time_s"])
    _print_dram_constraints(constraints)
    _print_memory_completion(constraints)
    limits = constraints["clock_limited_by"]
    print("  Clock limits      " + (", ".join(limits) if limits else "none in the evaluated model"))


def _print_memory_completion(constraints, *, file=None):
    item = constraints.get("memory_completion")
    if not item:
        return
    print(f"  Memory completion {item['status']}", file=file)
    if item["status"] != "disabled":
        print(f"    Added modeled service {item['added_kernel_s'] * 1e6:.3f} µs (summed across scheduled components)",
              file=file)
    if item["missing"]:
        print("    Missing: " + ", ".join(item["missing"]), file=file)
    if item.get("mapped_boundary_kernels"):
        print(f"    Native wave boundaries for {item['mapped_boundary_kernels']} kernels", file=file)


def _print_mapper_constraints(constraints, *, file=None):
    mapping = constraints.get("mapping")
    if mapping:
        analytic = sum(mapping["analytic_gemms_by_reason"].values())
        print(f"  GEMM mapping      {mapping['native_gemms']:,} AccelForge | {analytic:,} analytic", file=file)
        if mapping["native_attention_groups"]:
            print(f"  Attention mapping {mapping['native_attention_groups']:,} AccelForge fused", file=file)
        if mapping.get("native_online_attention_groups"):
            print(f"    Online softmax    {mapping['native_online_attention_groups']:,} fused", file=file)
        if mapping.get("native_split_attention_groups"):
            print(f"    Split-KV softmax    {mapping['native_split_attention_groups']:,} fused", file=file)
        if mapping["native_attention_groups"] and mapping.get("attention_split") == "disabled":
            print("    Split-KV softmax    not searched (mapper option attention_split: disabled)", file=file)
        if mapping.get("native_projection_groups"):
            print(f"  Projection mapping {mapping['native_projection_groups']:,} AccelForge fused", file=file)
        gemv = mapping.get("projection_gemv_activity")
        if gemv:
            print(f"  Projection GEMV array utilization  {gemv['installed_utilization']:.2%} installed, "
                  f"{gemv['occupied_bank_utilization']:.2%} occupied banks "
                  f"({gemv['column_tiled_kernels']:,} column tiled, "
                  f"{gemv['single_wave_kernels']:,}/{gemv['kernels']:,} single wave)", file=file)
        for message in mapping.get("fallback_messages", ()):
            print(f"    {message}", file=file)
    for stage in constraints.get("stage_constraints", []):
        if stage["constraints"].get("mapping"):
            print(f"  Pipeline stage {stage['stage']}", file=file)
            _print_mapper_constraints(stage["constraints"], file=file)


def _print_dram_constraints(constraints):
    for name, timing in constraints.get("dram_timing", {}).items():
        _print_dram_timing(name, timing)
    for stage in constraints.get("stage_constraints", []):
        if stage["constraints"].get("dram_timing"):
            print(f"  Pipeline stage {stage['stage']}")
            _print_dram_constraints(stage["constraints"])


def _print_floor_constraints(constraints, *, file=None, mapped_seconds=None):
    def rate(value):
        return "unstated" if value is None else f"{value / 1e9:.9g} GB/s"

    def label(resource):
        if resource.startswith("intake:"):
            return _public_label(resource.replace("intake:", "compute:", 1), {}) + " intake"
        return _public_label(resource, {})

    def show(floor, context=""):
        for branch, result in floor.get("branches", {}).items():
            show(result, f" ({_friendly_name(branch)})")
        if "seconds" not in floor:
            return
        seconds = floor["seconds"]
        evaluated = floor.get("evaluated_seconds", mapped_seconds if not context else None)
        if evaluated is not None:
            print(f"    Mapped call{context}    {evaluated:.9g} s", file=file)
        if seconds is None:
            print(f"    Physical floor{context} unavailable. {floor.get('reason', 'No applicable rate ceiling.')}",
                  file=file)
            return
        key = floor["limiting_resource"]
        term = floor["resources"].get(key)
        bind = f" ({label(term['resource'])}, {_friendly_name(term['direction'])})" if term else ""
        time_unit = floor.get("time_unit", "call")
        calls = f", {floor['calls_in_branch']} calls" if "calls_in_branch" in floor else ""
        print(f"    Physical floor{context} {seconds:.9g} s per {time_unit}{bind}{calls}", file=file)
        for path in floor.get("weight_delivery", ()):
            print(f"      {path['home']} {path['format']} weight delivery  "
                  f"installed {rate(path['installed_supply_bytes_per_s'])}, "
                  f"logic intake {rate(path['logic_intake_bytes_per_s'])}, "
                  f"effective ceiling {rate(path['effective_bytes_per_s'])} "
                  f"({label(path['limiting_resource'])})", file=file)

    if "physical_floor" in constraints:
        show(constraints["physical_floor"])
    else:
        for stage in constraints.get("stage_constraints", ()):
            if "physical_floor" in stage["constraints"]:
                show(stage["constraints"]["physical_floor"], f" (pipeline stage {stage['stage']})")


def _cmd_design(a: argparse.Namespace) -> int:
    from noblewoods.design import evaluate_config, inspect_config, reference_catalog, system_paths

    if a.offline:
        # Worker processes inherit the same switch.
        os.environ["HF_HUB_OFFLINE"] = "1"
    if a.list or a.catalog:
        catalog = reference_catalog()
        if a.json_out:
            _write_design_json(Path(a.json_out), catalog)
        _print_reference_classes(catalog)
        if a.catalog:
            _print_catalog(catalog)
        return 0
    if a.show:
        path = system_paths().get(a.show)
        if path is None:
            raise ValueError(f"unknown system {a.show!r}. See noblewoods design --list.")
        print(path.read_text(), end="")
        return 0
    if not a.config:
        raise ValueError("give a YAML config, or use --list, --show or --catalog")
    overrides = None
    if a.mapper_option:
        from noblewoods.evaluate import _coerce

        overrides = {k: _coerce(v) for k, v in _kv(a.mapper_option, "mapper-option").items()}
    if a.inspect and overrides:
        raise ValueError("--mapper-option applies to an evaluation, not --inspect")
    result = (inspect_config(a.config) if a.inspect else
              evaluate_config(a.config, detail=a.detail, mapper_options=overrides))
    if a.json_out:
        _write_design_json(Path(a.json_out), result)
    if a.inspect:
        _print_inspection(result)
    elif result["kind"] == "serving_graph":
        _print_serving_result(result)
    else:
        _print_design_result(result)
    for group, values in ({} if a.inspect else result["option_overrides"]).items():
        settings = ", ".join(f"{key}={value}" for key, value in values.items())
        print(f"  Command-line options  {group}: {settings} (not in the configuration file)")
    return 0 if a.inspect or result["results"]["feasible"] else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _cmd_design(args)
    except (EvaluationError, FileNotFoundError, KeyError, ValueError, TypeError) as error:
        print(f"noblewoods design: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

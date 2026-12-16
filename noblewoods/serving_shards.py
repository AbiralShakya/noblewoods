"""Price a synchronous serving transfer over dedicated chip-to-chip traces."""

from collections import defaultdict
from dataclasses import asdict, replace

from noblewoods.hardware_coverage import nullable_sum
from noblewoods.marginal_trace import maximum
from noblewoods.range_transport import MessageLeg, message_cost_records, message_leg
from noblewoods.serving_transport import TransferLeg, adapter_handoff_model


def validate_shard_layout(name, tensor, source, target, pools):
    field = f"transfers (links.{name})"
    left, right = (stage.scenario.parallelism for stage in (source, target))
    if (left.tp, left.dp, left.ep) != (right.tp, right.dp, right.ep) or left.ep != 1:
        raise ValueError(f"{field}: placed shards need matching tensor and data parallelism without expert sharding")
    if tensor not in {"kv_cache", "activation"} or (tensor == "activation" and (left.pp != 1 or right.pp != 1)):
        raise ValueError(f"{field}: placed shard ownership supports KV and non-pipelined activation transfers")
    for stage in (source, target):
        hw = pools[stage.pool].hardware
        p = stage.scenario.parallelism
        if p.tp * p.dp * p.pp != hw.system.chips:
            raise ValueError(f"{field}: stages.{stage.name}.workload.parallelism must assign every placed chip")
        if hw.system.collective_hierarchy.get("rank_order"):
            raise ValueError(f"{field}: rank_order requires explicit matching physical shard ownership")


def kv_chip_messages(sizes, source_owners, target_owners, count, name):
    if source_owners != target_owners:
        raise ValueError(f"transfers (links.{name}): KV tensors need the same shard owners on the paired chips")
    messages = [0.0] * count
    for tensor, size in sizes.items():
        chips = source_owners[tensor]
        for chip in chips:
            messages[chip] += size / len(chips)
    return [(size,) if size else () for size in messages]


def chip_rate(link):
    return min(link["bandwidth_bytes_per_s"],
               *(adapter.effective_bandwidth_bytes_per_s for adapter in link["endpoints"].values()))


def installed_bundle(path):
    hops = path["chip_links"]
    return {
        "bandwidth_bytes_per_s": sum(link["bandwidth_bytes_per_s"] for link in hops),
        "aggregate_capacity_bytes_per_s": sum(chip_rate(link) for link in hops),
        **{key: max(link[key] for link in hops) for key in ("latency_s", "propagation_s", "length_mm")},
    }


def price_shards(path, source, target, messages, *, pace):
    """Drain send adapters, parallel half-duplex wires, then receive adapters.

    The enclosing transfer is a barrier between phases. Holds exclude completion
    delay, and the last wire completion is measured from the common launch.
    """
    rows, send, receive, wires, range_costs = [], [], [], [], defaultdict(dict)
    for chip, (link, sizes) in enumerate(zip(path["chip_links"], messages, strict=True)):
        if not sizes:
            continue
        payload = sum(sizes)
        if path.get("range_costs"):
            link = {**link, "range_costs": path["range_costs"]}
        wire = message_leg(link, payload, len(sizes), message_sizes=sizes)
        legs = []
        for pool in (source, target):
            adapter = link["endpoints"][pool]
            leg = adapter.cost(payload, len(sizes), message_sizes=sizes)
            legs.append(replace(leg, seconds=pace(pool, chip, leg.seconds, leg.energy_j)))
        first, last = legs
        send.append(first)
        receive.append(last)
        wires.append(wire)
        installed = link["bandwidth_bytes_per_s"]
        rates = {pool: link["endpoints"][pool].effective_bandwidth_bytes_per_s for pool in (source, target)}
        clock_model = adapter_handoff_model(
            first.seconds + wire.seconds + last.seconds, nullable_sum(first.energy_j, wire.dynamic_j, last.energy_j),
            {"source": (link["endpoints"][source], first, 0), "target": (link["endpoints"][target], last, 0)},
            occupied_s=first.seconds + wire.hold_s + last.seconds)
        rows.append({
            "chip": chip, "source_pin_mm": link["pins_mm"][source], "target_pin_mm": link["pins_mm"][target],
            "source_port": f"serving/{link['endpoints'][source].name}",
            "target_port": f"serving/{link['endpoints'][target].name}",
            "bytes_per_call": payload, "messages_per_call": len(sizes),
            "length_mm": link["length_mm"], "propagation_s": link["propagation_s"],
            "installed_bytes_per_s": installed, "adapter_bytes_per_s": rates,
            "effective_bytes_per_s": chip_rate(link),
            "wire_hold_s_per_call": wire.hold_s, "wire_completion_s_per_call": wire.completion_s,
            "wire_j_per_call": wire.dynamic_j, "wire_pj_per_bit": link["energy_pj_per_bit"],
            **({"transceiver": link["transceiver"]} if "transceiver" in link else {}),
            "source_adapter": {**asdict(first), "idle_w": link["endpoints"][source].idle_w},
            "target_adapter": {**asdict(last), "idle_w": link["endpoints"][target].idle_w},
            **({"adapter_clock_handoff": clock_model} if clock_model else {}),
        })
        for term, parts in message_cost_records(link, wire, len(sizes), 1).items() if link.get("range_costs") else ():
            for key, value in parts.items():
                range_costs[term][key] = range_costs[term].get(key, 0.0) + value

    def adapter_batch(legs):
        return TransferLeg(maximum((leg.seconds for leg in legs), default=0.0), sum(leg.energy_j for leg in legs),
                           sum(leg.wire_bytes for leg in legs),
                           peak_rank_energy_j=max((leg.energy_j for leg in legs), default=0.0))

    for (kind, _), (term, value) in path.get("range_costs", {}).items():
        if kind == "serving_standby":
            range_costs[term] = {"event_count": 0, "local_added_s": 0.0, "local_added_j": 0.0,
                                 "installed_w": value * len(path["chip_links"])}
    hold = maximum((wire.hold_s for wire in wires), default=0.0)
    completion = maximum((wire.seconds for wire in wires), default=0.0) - hold
    wire = MessageLeg(hold, completion, nullable_sum(*(leg.dynamic_j for leg in wires)), {})
    return wire, adapter_batch(send), adapter_batch(receive), rows, dict(range_costs)

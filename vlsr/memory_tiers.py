"""``vlsr memory``: where the KV cache should live: the chip's own memory, the server's DRAM, or CXL memory.

    vlsr memory                                    Qwen3-8B on an A100, 16 users, 8k, 32k and 128k of context
    vlsr memory --users 4 --context 131072
    vlsr memory --tiers my_tiers.yaml              your own memories, in the form of data/host/memory_tiers.yaml

The chip's step comes from the simulator, with nothing of it changed. What a tier adds is worked out here, from ``data/host/memory_tiers.yaml``:

    loaded latency   unloaded + queue(u) - queue(0), queue(u) = (u s + r^2/T) / (2 (1 - r/T) (1 - u)), u the share of the peak rate in use,
                     s the time of one line on one channel, r and T the length and the period of a refresh, both from the DRAM standard
    streamed         every cached byte crosses the link for every token; the next layer's part comes while this layer computes
    taking turns     only the users that fit are active; one place is always being filled with the next user's cache
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from vlsr._resources import resource_path


@lru_cache(maxsize=None)
def shipped() -> Dict[str, Any]:
    return yaml.safe_load(resource_path("data", "host", "memory_tiers.yaml").read_text(encoding="utf-8"))


def number(row: Mapping[str, Any], name: str) -> float:
    found = row[name]
    return float(found["value"] if isinstance(found, Mapping) else found)


# ---------------------------------------------------------------- a memory under load

def loaded_latency(tier: Mapping[str, Any], used: float, refresh: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """Latency from the CPU when ``used`` (0 to 1) of the tier's peak rate is in use: the mean, and what one read in a hundred exceeds.

    One channel is a queue with one server. Lines take ``s`` each and arrive at random; a refresh is a rare, long job that goes first (Cobham's priority queue).
    The tail is that of a queue near saturation, exponential, and never less than a whole refresh."""
    if not 0 <= used < 1:
        raise ValueError(f"loaded latency: a share of the peak rate from 0 to below 1 (got {used:g}); at the peak the queue grows until the senders stop")
    pause = refresh or shipped()["refresh"][tier["refresh"]]
    r, every = pause["busy_s"], pause["every_s"]
    line = tier["granule_bytes"] * number(tier, "channels") / number(tier, "read_bytes_per_s")
    queue = lambda u: (u * line + r * r / every) / (2 * (1 - r / every) * (1 - u))
    idle = number(tier, "latency_s")
    mean = idle + queue(used) - queue(0)
    return {"mean_s": mean, "p99_s": idle + max(r, queue(used) * math.log(100)), "used": used}

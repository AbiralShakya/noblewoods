"""Change one part of a model's architecture and keep the rest: ``"vlsr_swap": {...}`` in a ``config.json``.

    "vlsr_swap": {"mixer": {"type": "mla", "n_heads": 16, "kv_lora_rank": 512, ...}, "layers": [0, 1, 2]}

``mixer`` replaces the token mixer of every layer (or of ``layers``), ``mlp`` the feed-forward block, ``residual`` the
residual streams, and ``loop`` stores the first ``layers`` layers and runs them ``passes`` times. A config without the key
is read exactly as before. The fields are those of the spec classes in :mod:`workloads.hf`; an unknown one is refused.

A looped recurrent layer is priced on every pass, but the builder counts its resident state once (small beside any cache).

The swapped model is an arithmetic object: it has no weights and nothing here says how well it would learn.
:func:`matched_mixer` sizes a mixer so that it has as many parameters as the one it replaces.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, fields, replace
from typing import Any, Callable, Dict, Mapping, Tuple

from workloads.hf import (AttentionSpec, HyperConnectionSpec, KimiDeltaAttentionSpec, LatentAttentionSpec,
                          LatentIndexerSpec, LinearAttentionSpec, Mamba2Spec, ManifoldHyperConnectionSpec, MLPSpec,
                          ModelConfig, mixer_params)

KEY = "vlsr_swap"
MIXERS: Dict[str, Tuple[type, Dict[str, Any]]] = {
    "gqa": (AttentionSpec, {"kind": "full"}),
    "mla": (LatentAttentionSpec, {}),
    "dsa": (LatentAttentionSpec, {}),
    "gdn": (LinearAttentionSpec, {"state_fmt": "fp32", "gate_act": "silu"}),
    "kda": (KimiDeltaAttentionSpec, {"state_fmt": "fp32", "gate_act": "sigmoid"}),
    "mamba2": (Mamba2Spec, {"state_fmt": "fp32"}),
}
RESIDUALS = {"hyper_connections": (HyperConnectionSpec, {}), "mhc": (ManifoldHyperConnectionSpec, {"final": "mean"})}


def _make(cls: type, stated: Mapping[str, Any], defaults: Mapping[str, Any], where: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    values = {**defaults, **{k: v for k, v in stated.items() if k != "type"}}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"{KEY}.{where}: unknown field {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    missing = [k for k, f in known.items() if k not in values and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise ValueError(f"{KEY}.{where}: missing {', '.join(missing)}")
    return cls(**values)


def _pick(table: Mapping[str, Any], stated: Any, where: str) -> Tuple[str, Any]:
    kind = stated.get("type") if isinstance(stated, Mapping) else None
    if kind not in table:
        from workloads.open_mixer import REGISTRY
        more = f", or an open mixer: {', '.join(REGISTRY)} (docs/OPEN_MIXERS.md)" if table is MIXERS else ""
        raise ValueError(f"{KEY}.{where}.type: one of {', '.join(table)}{more}")
    return kind, table[kind]


def make_mixer(stated: Mapping[str, Any]) -> Any:
    from workloads import mixers, open_mixer  # noqa: F401  (mixers registers the open mixers that ship)
    if isinstance(stated, Mapping) and stated.get("type") in open_mixer.REGISTRY:
        return open_mixer.make(stated)
    kind, (cls, defaults) = _pick(MIXERS, stated, "mixer")
    stated = dict(stated)
    if kind == "dsa":
        if not isinstance(stated.get("indexer"), Mapping):
            raise ValueError(f"{KEY}.mixer: dsa needs an indexer")
        stated["indexer"] = _make(LatentIndexerSpec, stated["indexer"], {}, "mixer.indexer")
    elif stated.get("indexer") is not None:
        raise ValueError(f"{KEY}.mixer: only type dsa takes an indexer")
    return _make(cls, stated, defaults, "mixer")


def swapped(cfg: ModelConfig, swap: Any) -> ModelConfig:
    """``cfg`` with the parts ``swap`` names replaced."""
    allowed = ("mixer", "layers", "mlp", "residual", "loop")
    if not isinstance(swap, Mapping) or not swap or set(swap) - set(allowed):
        raise ValueError(f"{KEY}: an object with any of {', '.join(allowed)}")
    n = len(cfg.layers)
    chosen = swap.get("layers", list(range(n)))
    if not isinstance(chosen, (list, tuple)) or any(type(i) is not int or not 0 <= i < n for i in chosen):
        raise ValueError(f"{KEY}.layers: a list of layer indexes from 0 to {n - 1}")
    layers = list(cfg.layers)
    if "mixer" in swap:
        mixer = make_mixer(swap["mixer"])
        for i in chosen:
            layers[i] = replace(layers[i], mixer=mixer)
    if "mlp" in swap:
        if not isinstance(swap["mlp"], Mapping):
            raise ValueError(f"{KEY}.mlp: an object")
        mlp = _make(MLPSpec, swap["mlp"], {}, "mlp")
        if mlp.kind not in ("dense", "moe"):
            raise ValueError(f"{KEY}.mlp.kind: dense or moe")
        for i in chosen:
            layers[i] = replace(layers[i], mlp=mlp)
    changes: Dict[str, Any] = {}
    if "residual" in swap:
        if cfg.hyper_connections is not None or cfg.attn_residual is not None:
            raise ValueError(f"{KEY}.residual: the model already has residual streams of its own")
        _, (cls, defaults) = _pick(RESIDUALS, swap["residual"], "residual")
        changes["hyper_connections"] = _make(cls, swap["residual"], defaults, "residual")
        layers = [replace(layer, hyper_connection=True) for layer in layers]
    if "loop" in swap:
        loop = swap["loop"]
        if cfg.loop is not None or not isinstance(loop, Mapping) or set(loop) != {"layers", "passes"} \
                or any(type(v) is not int or v < 1 for v in loop.values()) or loop["layers"] > n:
            raise ValueError(f"{KEY}.loop: {{layers: 1 to {n}, passes: 1 or more}}, on a model that has no loop")
        layers = [replace(layer, looped=True) for layer in layers[:loop["layers"]]]
        changes["schedule"] = tuple((i, p) for p in range(loop["passes"]) for i in range(loop["layers"]))
    provenance = dict(cfg.provenance)
    provenance["unrecognized_fields"] = [k for k in provenance.get("unrecognized_fields", ()) if k != KEY]
    provenance["config_sha256"] = hashlib.sha256(json.dumps([provenance.get("config_sha256"), swap],
                                                            sort_keys=True).encode()).hexdigest()
    provenance["notes"] = [*provenance.get("notes", ()), f"{KEY}: hypothetical architecture, cost only: {dict(swap)}"]
    return replace(cfg, layers=tuple(layers), provenance=provenance, **changes)


def matched_mixer(make: Callable[[int], Mapping[str, Any]], target: int, hidden_size: int, sizes: range) -> Dict[str, Any]:
    """``make(size)`` for the size whose parameter count is nearest ``target``."""
    def miss(size: int) -> int:
        return abs(sum(mixer_params(make_mixer(make(size)), 0, hidden_size).values()) - target)
    return dict(make(min(sizes, key=miss)))

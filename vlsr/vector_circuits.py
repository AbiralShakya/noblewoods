"""Opt-in vector-unit circuits derived from Qwen4-35B-A3B's operation mix (``hardware.logic.vector_circuits``).

Two routed NanGate45 circuits (vlsr-report ``qwen4_circuits/``), each replacing work the FPnew bank does
on its lanes or its iterative divider:

* ``pipelined_divider``: a fully pipelined, correctly rounded fp32 divider (reciprocal seed, two Newton-Raphson
  steps, one remainder test), one result per cycle per divider. ``div`` moves from the FPnew iterative divider
  (12-cycle issue) to a new resource ``pdiv`` of ``count`` dividers; ``sqrt`` stays on the FPnew divider at its
  own rate. Phases still serialize with the other instruction classes, as for every resource.
* ``port_converters``: a format converter on each lane's operand and result path (bf16/int8 <-> fp32 and the
  fp32 -> three-bf16 split). The cast opcodes move to a resource ``port`` of ``count`` converters; because the
  converters sit in the load/store path, their cycles overlap the lane phases (``vector.service`` takes the
  maximum of the port stream and the serialized lane phases instead of their sum).

Declaration::

    hardware:
      logic:
        vector_circuits:
          pipelined_divider: {count: 64, latency_cycles: 9, energy_pj: 90.4, area_um2: 21268,
                              leakage_w: 4.84e-4, idle_pj_per_cycle: 3.1, source: "..."}
          port_converters:   {count: 128, latency_cycles: 3, energy_pj: 1.5, area_um2: 4200,
                              leakage_w: 3.0e-5, idle_pj_per_cycle: 0.4, opcodes: [...], source: "..."}

``count`` is per die (spread evenly over the vector units); ``area_um2`` and ``leakage_w`` are per circuit
(routed core area); ``idle_pj_per_cycle`` is the circuit's clock-tree energy per cycle, charged as powered-idle
clock power for the whole step like the FPnew bank's own idle term.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from vlsr.spec import check_option

PORT_PREFIX = "port"
CAST_OPCODES = ("bf16_to_float", "float_to_bf16", "int8_to_float", "float_to_int8")
_REQ = ("count", "latency_cycles", "energy_pj", "area_um2", "leakage_w", "idle_pj_per_cycle", "source")


def _check(name: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise ValueError(f"logic.vector_circuits.{name} must be a mapping")
    missing = [k for k in _REQ if k not in spec]
    if missing:
        raise ValueError(f"logic.vector_circuits.{name} needs {', '.join(missing)}")
    out = dict(check_option(spec, f"logic.vector_circuits.{name}", _REQ[:-1]))
    for k in _REQ[:-1]:
        if not float(out[k]) >= 0:
            raise ValueError(f"logic.vector_circuits.{name}.{k} must be nonnegative")
    if int(out["count"]) <= 0:
        raise ValueError(f"logic.vector_circuits.{name}.count must be positive")
    ops = out.get("opcodes")
    if ops is not None and (not isinstance(ops, (list, tuple)) or not all(isinstance(op, str) for op in ops)):
        raise ValueError(f"logic.vector_circuits.{name}.opcodes: give a list of opcode names")
    return out


def apply(profile: Dict[str, Any], spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Rewrite the compiled logic profile's vector unit for the declared circuits. Returns a summary."""
    check_option(spec, "logic.vector_circuits")
    unknown = set(spec) - {"pipelined_divider", "port_converters"}
    if unknown:
        raise ValueError(f"logic.vector_circuits: unknown circuit(s) {sorted(unknown, key=str)}")
    vec = next(u for u in profile["compute"] if u.get("kind") == "vector")
    units = vec["count"]
    clock = vec["freq_ghz"]
    summary: Dict[str, Any] = {}
    for name, raw in spec.items():
        c = _check(name, raw)
        n = int(c["count"])
        if n % units:
            raise ValueError(f"logic.vector_circuits.{name}.count {n} must divide evenly over {units} vector units")
        per_unit = n // units
        if name == "pipelined_divider":
            resource, opcodes = "pdiv", ("div",)
        else:
            resource = PORT_PREFIX
            opcodes = tuple(c.get("opcodes") or CAST_OPCODES)
        # A bank characterized without separate issue resources (e.g. a routed-process bank) gains them here.
        vec["vector_resource_width"] = dict(vec.get("vector_resource_width") or {}, **{resource: per_unit})
        vec.setdefault("vector_resources", {})
        vec.setdefault("vector_instructions", {})
        for op in opcodes:
            # Port converters are the cast hardware, so they also supply casts a bank has no instruction for (the
            # routed ASAP7 bank); a divider must replace an instruction the bank has.
            if op not in vec["vector_rates"] and name != "port_converters":
                raise ValueError(f"logic.vector_circuits.{name}: the bank has no instruction {op!r}")
            vec["vector_resources"][op] = resource
            vec["vector_rates"][op] = float(per_unit)               # one result per circuit per cycle
            vec["vector_instructions"][op] = int(c["latency_cycles"])
            vec["energy_pj_per_vector_op"][op] = float(c["energy_pj"])
        area_mm2 = n * float(c["area_um2"]) * 1e-6
        vec["area_mm2"] += area_mm2
        vec["leakage_w"] += n * float(c["leakage_w"])
        profile["logic_area_estimate_mm2"] += area_mm2
        idle_w = n * float(c["idle_pj_per_cycle"]) * clock / 1000
        if "powered_idle_w" in profile and vec["name"] in profile["powered_idle_w"]:
            profile["powered_idle_w"][vec["name"]] += idle_w
        profile.setdefault("sources", []).append(f"vector_circuits.{name}: {c['source']}")
        summary[name] = {"count": n, "per_unit": per_unit, "resource": resource, "opcodes": list(opcodes),
                         "area_mm2": area_mm2, "leakage_w": n * float(c["leakage_w"]), "idle_clock_w": idle_w,
                         "energy_pj": float(c["energy_pj"]), "latency_cycles": int(c["latency_cycles"])}
    profile["vector_circuits"] = summary
    return summary


def overlapped(unit, opcode: str) -> bool:
    """Whether an opcode's issue stream overlaps the lane phases (a port circuit in the load/store path)."""
    res = getattr(unit, "vector_resources", None) or {}
    return str(res.get(opcode, "")).startswith(PORT_PREFIX)

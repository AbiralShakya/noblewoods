"""Opt-in concurrent kernels (``hardware.logic.kernel_concurrency``).

VLSR' list schedule lets two kernels of one rank overlap only if (1) neither depends on the other and (2) their
compute units list each other in ``concurrent_with`` (docs/SCHEDULING.md section 4). Two things keep every reference
design serial: no unit declares ``concurrent_with``, and ``evaluate._operation_dependencies`` makes every op depend on
the op before it unless it declares explicit ``deps`` (the workload builders declare none). This option changes both,
and adds a bound on what concurrency is allowed to share.

Declaration::

    hardware:
      logic:
        kernel_concurrency:
          units: [mxu, vpu]               # physically independent units, made mutually concurrent
          dependencies: dataflow          # drop the implicit previous-op edge; keep every tensor hazard
          shared_bandwidth: floor         # floor | reserve | none

Rules (reported under ``Report.options['kernel_concurrency']``):

1. **Dependencies.** With ``dataflow``, an op depends only on its explicit deps and on read-after-write,
   write-after-read and write-after-write hazards on named tensors. An op that touches no tensor keeps the
   previous-op edge (it has no hazard to order it).
2. **Units.** The listed units are made ``concurrent_with`` each other. Kernels that use both the array and the
   vector bank (GEMM epilogues) then take max instead of sum of the two compute terms, as the evaluator already does
   for concurrent units inside one kernel.
3. **Shared bandwidth.** The list schedule does not divide a memory's or link's bandwidth among concurrent kernels:
   each runs at its full term ("no memory-bandwidth contention between concurrent kernels"). With ``floor``, the step
   is raised to at least the total service time of every shared memory level (scope not per-unit) and every link
   summed over the step's kernels: concurrency may overlap compute with transfers, never two transfers' use of the
   same port beyond its rate. With ``reserve``, the evaluator's own ``reserve_shared_ports`` behaviour holds each
   used shared port for the kernel's whole interval (a pessimistic bound). ``none`` is the optimistic schedule.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from vlsr.spec import check_option

_STATE: Dict[str, Any] = {}
_STATE_DISPATCH: float = 0.0          # options.kernel_dispatch_us, set per evaluation (evaluate.evaluate)
LAST: Dict[str, Any] = {}


def parse(spec: Optional[Mapping[str, Any]]):
    if not spec:
        return None
    check_option(spec, "logic.kernel_concurrency")
    unknown = set(spec) - {"units", "dependencies", "shared_bandwidth"}
    if unknown:
        raise ValueError(f"logic.kernel_concurrency: unknown key(s) {sorted(unknown, key=str)}")
    units = spec.get("units", [])
    if not isinstance(units, (list, tuple)) or not all(isinstance(u, str) for u in units):
        raise ValueError("logic.kernel_concurrency.units: give a list of unit names")
    c = {"units": list(units), "dependencies": spec.get("dependencies", "dataflow"),
         "shared_bandwidth": spec.get("shared_bandwidth", "floor")}
    if c["dependencies"] not in ("dataflow", "program_order"):
        raise ValueError("logic.kernel_concurrency.dependencies must be dataflow or program_order")
    if c["shared_bandwidth"] not in ("floor", "reserve", "none"):
        raise ValueError("logic.kernel_concurrency.shared_bandwidth must be floor, reserve or none")
    if len(c["units"]) < 2:
        raise ValueError("logic.kernel_concurrency.units: name at least two units")
    return c


def configure(hw) -> Optional[Dict[str, Any]]:
    """Read the option from the compiled hardware (called at the start of each evaluation)."""
    _STATE.clear()
    cfg = parse(hw.meta.get("kernel_concurrency") or (hw.meta.get("fabric", {}) or {}).get("logic", {}).get("kernel_concurrency"))
    if cfg is not None:
        _STATE.update(cfg)
    return cfg


def active() -> bool:
    return bool(_STATE)


def dataflow() -> bool:
    return _STATE.get("dependencies") == "dataflow"


def concurrent(a: str, b: str) -> bool:
    units = _STATE.get("units", ())
    return a != b and a in units and b in units


def shared_floor(all_terms: Sequence[Mapping[str, float]], shared: Sequence[str]) -> Dict[str, float]:
    """Total service time of every shared memory level and link over the step."""
    tot: Dict[str, float] = {}
    for row in all_terms:
        for k, v in row.items():
            if k in shared or k.startswith("link:"):
                tot[k] = tot.get(k, 0.0) + v
    return tot

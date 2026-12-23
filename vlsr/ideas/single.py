"""Price a few operations of your own on a chip, without a language model around them.

    from vlsr.ideas import operation, price

    found = price("tenstorrent_wormhole_n150", [operation("gemm", m=2048, n=2048, k=2048, fmt="bf16")])
    print(found)                  # one line an operation: time, share of the peak rate, what it waited for
    found.operations              # the rows behind it, for pandas

This is what a paper's microbenchmark is: one product, one layer. ``chip`` is a preset's name, a YAML path or a dict, with its nests if it has any.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from vlsr.ir import FORMAT_BITS, Access, Op, Tensor, Workload


def operation(name: str, m: int, n: int, k: int, fmt: str = "bf16", *, count: int = 1, a: str = "activation", b: str = "weight",
              input_bytes: Optional[float] = None, weight_bytes: Optional[float] = None, output_bytes: Optional[float] = None, flops: Optional[float] = None) -> Op:
    """C[m,n] = A[m,k] B[k,n], ``count`` times. ``a`` and ``b``: the class of each input, which says where it may live. Bytes follow from the shape and
    ``fmt``; state them where elements are shared or stored differently, as in a convolution (``input_bytes``)."""
    if min(m, n, k, count) < 1:
        raise ValueError(f"{name}: a product needs m, n, k and count of at least 1, got {m}, {n}, {k}, {count}")
    if fmt not in FORMAT_BITS and None in (input_bytes, weight_bytes, output_bytes):
        raise ValueError(f"{name}: no storage size for format {fmt!r}: give input_bytes, weight_bytes and output_bytes, or one of {', '.join(sorted(FORMAT_BITS))}")
    size = FORMAT_BITS.get(fmt, 0.0) / 8 * count
    put = lambda role, cls, stated, elements, **way: Access(Tensor(f"{name}.{role}", cls, elements * size if stated is None else stated, fmt),
                                                            **{key: elements * size if stated is None else stated for key in way})
    return Op(name, "matmul", "decode", 2.0 * m * n * k * count if flops is None else flops, fmt,
              (put("in", a, input_bytes, m * k, read_bytes=1), put("w", b, weight_bytes, k * n, read_bytes=1), put("out", "activation", output_bytes, m * n, write_bytes=1)), m=m, n=n, k=k, count=count)


@dataclass
class Priced:
    operations: List[Dict[str, Any]]            # one row an operation
    time_s: float
    energy_j: Optional[float]                   # None when the chip states no energy for a part it used
    report: Any = field(repr=False, default=None)     # the engine's whole answer

    def __str__(self) -> str:
        lines = [f"{'operation':24s}{'time':>12s}{'of peak':>9s}  {'operands in':18s}waited for"]
        for r in self.operations:
            lines.append(f"{r['operation']:24s}{r['time_s'] * 1e6:>9.4g} us{r['of_peak']:>9.0%}  {', '.join(dict.fromkeys(map(str, r['operands_in']))):18s}{r['bound_by']}" +
                         (f"; the power limit holds the clock at {r['clock']:.0%}" if r["clock"] and r["clock"] < 1 else ""))
        notes = dict.fromkeys(n for r in self.operations for n in r["notes"])
        return "\n".join([*lines, *(f"note: {n}" for n in notes)])


def price(chip: Union[str, Mapping[str, Any]], ops: Sequence[Op], *, mapper: str = "analytic", exclude: Sequence[str] = ("thermal",)) -> Priced:
    """The operations, one after the other, by the engine's own evaluation. A nest given with ``dataflow`` is used where it matches; ``mapper`` plans the rest.
    ``exclude``: cost terms to leave out (``vlsr.evaluate.EXCLUDABLE_TERMS``), such as ``power_limit`` for a chip whose energies are not known part by part."""
    from vlsr import api, bundled
    from vlsr.evaluate import evaluate
    from vlsr.ideas.memory import hardware
    from vlsr.spec import hardware_from_dict
    if not ops:
        raise ValueError("price: give at least one operation")
    if isinstance(chip, str):
        read = api._read(bundled.chip(chip))[0]
        chip = {"extends": chip} if read is None else read
    hw = hardware_from_dict(hardware(chip))
    report = evaluate(hw, Workload("operations", "decode", 1, 1, 1, list(ops)), mapper=mapper, exclude_terms=tuple(exclude))
    how = report.provenance.get("mapping_decisions", {})
    lives = {r.tensor: r.level for r in report.residency}
    silent = {u.name for u in hw.compute if u.launch_overhead_us is None and not hw.fusion.launch_overhead_us}
    said = lambda op, r: [*r.notes, *(f"{u} states no launch time, so none is counted" for u in r.units if u in silent)]
    rows = [{"operation": r.name, "time_s": r.time_s, "energy_j": None if r.missing_energy else r.energy_j, "flops": r.flops, "of_peak": r.utilization * (r.clock_factor or 1.0), "clock": r.clock_factor, "bound_by": r.bound_by,
             "terms_s": dict(r.terms_s), "bytes_by_level": dict(r.bytes_by_level), "operands_in": [lives.get(a.tensor.name) for a in op.accesses], "notes": said(op, r), **{k: v for k, v in (how.get(r.name) or {}).items() if k in ("cycles", "lost", "nest", "copies_used")}}
            for op, r in zip(ops, report.ops)]
    return Priced(rows, report.step_time_s, report.chip_energy_j, report)

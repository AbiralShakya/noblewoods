"""Writes predictions.json: clocks of one array for every case, by (a), (b) and (c). No RTL. Usage: python repro/array_changes/predict.py [OUT.json]

(c) is this repository's engine: its analytic mapper on the chip nw45_vlsr_realistic with the case's arrays, loader and ports, one sum a block, sum_readback counted. The time is the larger of
the arrays' cycles and the sums' bytes over the local SRAM's bytes a clock. HBM, bus and activations are left out, as in the RTL, whose operands come from a table.
The engine mixes the blocks of all products. Where a case finishes one product at a time, it is asked for one, and the tiles' clocks are added up: ``c``. ``c_as_shipped`` is without that."""
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "repro/fixed_area")]
import study  # noqa: E402
from cases import BASES, CHANGES, K, N, base, name, roofline, shape, spreadsheet, spreadsheet_and_wait, tiles  # noqa: E402

from vlsr import accuracy, roofline as steps  # noqa: E402
from vlsr.ir import Access, Op, Tensor  # noqa: E402
from vlsr.mappers import sum_readback  # noqa: E402
from vlsr.mappers.builtin import AnalyticMapper  # noqa: E402

HARDWARE = {}


def hardware(rows, load, ports, **accuracy_):
    """The chip as the engine builds it, taken from a one-layer step."""
    key = rows, load, ports, *accuracy_.items()
    if key not in HARDWARE:
        spec = study.design(rows, 64, 512 // rows, load, 256 * ports, sums=1, shared=2, mapper="analytic", **accuracy_)          # 2 MiB of shared SRAM, as in the best split: sixteen arrays with this loader and 16 MiB do not fit the die
        inner, seen = AnalyticMapper.map, []

        def watch(self, op, unit, hw, home):
            seen.append((unit, hw)) if unit.kind == "systolic" else None
            return inner(self, op, unit, hw, home)
        config = json.loads((ROOT / "data/models/qwen3_8b/config.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps({**config, "num_hidden_layers": 1}))
            AnalyticMapper.map = watch
            try:
                steps._evaluate_one(str(path), spec, "decode", 16, 4096, None, None, None)
            finally:
                AnalyticMapper.map = inner
        # The engine also tries fewer arrays in use; every prediction here is for all of them.
        unit, hw = next((u, h) for u, h in seen
                        if u.shape[0] == rows and round(u.shape[1] * u.macs_per_pe_per_cycle["int8"]) == 64 and round(u.shape[1] * u.macs_per_pe_per_cycle["bf16"]) == 32 and u.count == 512 // rows and u.weight_load_rows_per_cycle == load)
        HARDWARE[key] = unit, hw
    return HARDWARE[key]


def engine(c, together=None):
    unit, hw = hardware(c.rows, c.load, c.ports)
    _, arrays, products, *_ = shape(c)
    one = (together or products) * arrays
    size = 1 if c.fmt == "int8" else 2
    moved = lambda label, kind, r, w, fmt=c.fmt: Access(Tensor(label, kind, r + w, fmt), r, w)
    op = Op("product", "matmul", "decode", 2.0 * c.tokens * N * K * one, c.fmt, m=c.tokens, n=N, k=K, count=one,
            accesses=(moved("w", "weight", N * K * one * size, 0.0), moved("x", "activation", c.tokens * K * one * size, 0.0), moved("y", "activation", 0.0, c.tokens * N * one * size)))
    levels = {m.name: m for m in hw.memory}
    with accuracy.scope({"sum_readback": "counted"}), sum_readback.sums(1):
        found = AnalyticMapper().map(op, unit, hw, {"w": levels["hbm"], "x": levels["sram"], "y": levels["sram"]})
    local = levels["local"]
    per_clock = local.bandwidth_bytes_per_s / (unit.freq_ghz * 1e9)
    assert abs(per_clock - 2048 * c.ports) < 1, per_clock
    sums = found.accesses["local"]["y"]
    ends = unit.fill_drain_cycles(c.fmt)
    rounds = products / (together or products)
    return max((found.array_cycles - ends) * rounds + ends, (sums.read_bytes + sums.write_bytes) * rounds / per_clock)


def predict(c):
    products = shape(c)[2]
    mixed = products if c.tokens == 16 else min(products, c.experts)
    return {"case": name(c), **c._asdict(), "base": name(base(c)), "tiles": tiles(c), "a": roofline(c), "b": spreadsheet(c), "b_and_wait": spreadsheet_and_wait(c), "c": engine(c, mixed), "c_as_shipped": engine(c)}


def main():
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(predict, BASES + CHANGES))
    for p in out:
        print(f"{p['case']:60s} (a) {p['a']:7,.0f}  (b) {p['b']:7,.0f}  and wait {p['b_and_wait']:7,.0f}  (c) {p['c']:7,.0f}  as shipped {p['c_as_shipped']:7,.0f}")
    Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "predictions.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()

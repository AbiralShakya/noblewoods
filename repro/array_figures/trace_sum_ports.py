"""data/sum_port_trace.json: the sum macros' ports clock by clock, from the RTL of repro/tile_schedule, for the schedule that collides (written back
66 clocks after the read) and the one that does not (67). Needs Icarus Verilog 12.

usage: python repro/array_figures/trace_sum_ports.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILE = HERE.parent / "tile_schedule"
sys.path.insert(0, str(TILE))
CASES = (("collides", 0), ("works", 1))         # name, registers added before the write port
LAST = 160                                      # clocks kept


def main():
    import replay
    import sum_ports
    out = {"kind": "RTL simulation, Icarus Verilog", "product": "5 blocks, 2 folds, 16 tokens, 64 x 64 array, INT8, 16 clocks a tile, bank = lowest bit of the token number",
           "fields": ["clock", "column pair", "read", "read bank", "read address", "first", "write", "write bank", "write address", "bank 0 enable", "bank 0 write enable", "bank 1 enable", "bank 1 write enable"], "cases": {}}
    with tempfile.TemporaryDirectory() as folder:
        for name, extra in CASES:
            trace = Path(folder) / f"{name}.txt"

            def build(simulator, params):
                binary = Path(folder) / f"{name}.vvp"
                subprocess.run(["iverilog", "-g2012", "-o", str(binary), "-s", "tb", "-s", "port_probe", f'-DTRACE_FILE="{trace}"', *(f"-Ptb.{k}={v}" for k, v in params.items()),
                                str(TILE / "rtl/tile_replay.sv"), str(TILE / "rtl/tb.sv"), str(HERE / "port_probe.sv")], check=True)
                return binary
            replay.build = build
            found = sum_ports.case(name, 1, extra, "token bit 0", blocks=5, folds=2, simulator="icarus")
            rows = [[int(v) for v in line.split()] for line in trace.read_text().splitlines()]
            out["cases"][name] = {**{k: found[k] for k in ("latency", "clocks", "conflicts", "clocks_with_a_conflict", "clocks_with_a_read_and_a_write", "checked", "wrong")}, "trace": [r for r in rows if r[0] < LAST]}
            print(name, {k: v for k, v in out["cases"][name].items() if k != "trace"}, len(rows))
    (HERE / "data/sum_port_trace.json").write_text(json.dumps(out, separators=(",", ":")).replace("]],", "]],\n") + "\n")


if __name__ == "__main__":
    main()

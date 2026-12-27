# A slice of the array with everything that feeds it

INT8 cells, the weight loader's skew registers and bus, the activation skew, the sums' SRAM macros with their registers and bank select, clock gates, clock tree and power grid: 64 or 128 rows, a few columns, on NanGate45. Results: [array_layout.md](../../../docs/results/array_layout.md). Predictions, written first: [array_layout.md](../../../docs/predictions/array_layout.md).

| Design | Rows | Rows loaded a clock | Sum accesses a column pair a clock |
|---|---:|---:|---:|
| A, as the chip file | 64 | 8 | 1 |
| C, twice the sum ports | 64 | 8 | 2 |
| B, the tall array | 128 | 16 | 2 |

`X=0` writes a sum back R + 3 clocks after reading it, `X=1` R + 5, with a register on each side of the macros.

```bash
bash check_rtl.sh                                          # every form against exact products, a minute; two rows must fail
mkdir W; docker run --rm -v $PWD/W:/w openroad/orfs cp /OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib /w/typ.lib
# slow.lib, fast.lib: OpenROAD's test/Nangate45/Nangate45_{slow,fast}.lib, into W
python3 make_macro.py W; python3 ../sim/lib2verilog.py W/typ.lib W/cells.v --specify --skip-unsupported      # then put clkgate.v in place of its CLKGATE stubs
X=0 bash run.sh W a67c8 64 8 8 1 6.2 0.60                  # NAME R C LR A period utilization; 40 minutes on 4 cores, 5 GB. GATE_MAX=32 for 128 rows
```

After routing: `dump.tcl` and `measure.py` (area and wire by part), `sta.tcl` at slow and typical, `sim.sh` (gates checked against exact products, activity, power), `collect.py`.

**What it is not.** One slice of a wider array, so the triangle of activation registers weighs more here than in 64 columns: `collect.py` keeps parts apart for that. The macro is OpenRAM's by size and timing, with an outline, pins and drive of our own (`make_macro.py`). BF16, the shared SRAM and the HBM side are not in it. Pins at the edge are timed against an ideal clock and not checked for hold.

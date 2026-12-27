# The array slice in BF16

64 rows by 4 columns of BF16 x BF16 + FP32 cells with the loader, activation skew, sum macros, clock gates, clock tree and power grid of [array_slice](../array_slice/README.md), through the same flow. Results: [array_layout_bf16.md](../../../docs/results/array_layout_bf16.md).

4 BF16 columns have the weight wires (64 bytes for 8 rows) and the sum bytes a clock of 8 INT8 columns. The cell has two registers inside, three clocks a row, on Berkeley HardFloat 1. A sum returns 195 clocks after it was read.

| Slice | Rows loaded a clock | Macros for two columns | Floorplan |
|---|---:|---:|---|
| `a_bf16` | 8 | 2 | `PLAN=stacked` |
| `d_bf16` | 16 | 4, two of them busy in a clock at most | `PLAN=facing WIDER=130` |

W holds what array_slice/README.md puts there, and `hf.v`: HardFloat-1.zip (jhauser.us, sha256 6b3757c9...03b14b, BSD), its `HardFloat_primitives, HardFloat_rawFN, fNToRecFN, recFNToFN, mulAddRecFN, isSigNaNRecFN` and `RISCV/HardFloat_specialize` joined, with the `.vi` files beside it.

```bash
bash check_rtl_bf16.sh W                                   # RTL against exact sums, a minute and a half on 12 cores; three rows must fail
D="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/s:ro -v W:/w openroad/orfs"
$D bash /s/synth_bf16.sh a_bf16 4 8 2 8.5; $D bash /s/synth_bf16.sh d_bf16 4 16 4 8.5      # NAME C LR NB period
X=0 THREADS=14 PLAN=stacked MARGIN=20 bash ../array_slice/run_d.sh W a_bf16 64 4 8 2 8.5 0.60          # it finds the netlist and lays it out
X=0 THREADS=14 PLAN=facing WIDER=130 MARGIN=20 bash ../array_slice/run_d.sh W d_bf16 64 4 16 4 8.5 0.60
bash ../array_slice/post.sh W a_bf16 8.8 3.1               # timing with extracted wires at slow and typical, area and wire by part
python3 array_area_bf16.py W/out/a_bf16/measure_routed.json W/out/d_bf16/measure_routed.json
```

**What differs from the INT8 slices, for both sides alike.** The flow, `flow_d.tcl`, is untouched. The period asked is 8.5 ns and not 6.2, which the cell alone misses by 2 ns. Synthesis flattens each multiply-add and builds Kogge-Stone adders for abc at 1.5 ns, as for the stored BF16 cell. Activations wait 3r + 1 clocks for row r and lane i of the loader c + 3i + 1.

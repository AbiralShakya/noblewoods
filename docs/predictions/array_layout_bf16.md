# Prediction: a slice of the array in its BF16 mode

Written on 27 December 2026, 01:20 UTC, before any run of this RTL, any synthesis of this slice and any BF16 run of split D. Results and misses go to `docs/results/array_layout_bf16.md`.

## What is compared

The chip has two meshes an array, 64 x 64 in INT8 and 64 x 32 in BF16 beside it, on one set of sum macros and one weight bus. We lay out **4 BF16 columns: the share of the weight bus and of the sum macros that 8 INT8 columns have.**
8 rows of 4 BF16 weights are the 64 bytes a clock that 8 rows of 8 INT8 weights are, and 4 FP32 sums in and 4 out a clock are the 32 bytes that 4 macros give.

| | Weight rows a clock | Macros for a pair of BF16 columns | Used in a clock at full rate |
|---|---:|---:|---:|
| A, today's ports | 8 | 2 | 2 |
| D, doubled ports | 16 | 4 | **2**: BF16 sums cannot use the other two |

The cell is the engine's kind: BF16 x BF16 on Berkeley HardFloat added to an FP32 sum, two registers inside, three clocks a row. Known before this page: that cell alone, in a 2 x 2 block, needs 8.35 ns at the slow library and 2.95 at typical (one_corner.md), INT8's 6.08 and 2.18.
So it cannot meet the 6.2 ns that the INT8 slices were asked for. Both BF16 slices are asked for **8.5 ns**, 1.02 times the cell's own period, as 6.2 is 1.02 times INT8's. A single 2 x 2 block is asked for 6.2 to show how far it falls short.

## By hand

| | Quantity | Prediction |
|---|---|---|
| F1 | RTL sums against exact ones, both forms | all right; one block too few (24 blocks of 8 clocks, 192 of the 195 needed) fails |
| F2 | Standard cells, 4 columns, A | 1.92 mm2: 5,420 um2 a cell, 97,792 activation skew bits at 4.85 um2, loader 0.04, control 0.02; within 8% |
| F3 | D over A in cells | +4 to +8%, nearly all the loader's 19,000 more skew bits |
| F4 | Overflow in global routing | none in either: a column is about 120 um wide and its weights take under a third of metal 4 and 6 |
| F5 | Route violations | 0 in both |
| F6 | Period, slow library, extracted wires | 8.5 to 8.9 ns; D within 2% of A |
| F7 | Period, typical | 2.9 to 3.2 ns: at the engine's 3.138, so the engine's typical clock holds or nearly |
| F8 | The multiply-add sets it | in both |
| F9 | 2 x 2 block asked for 6.2 ns, slow | 8.2 to 8.6 with two registers, 6.6 to 6.9 with three: neither meets 6.2 |
| F10 | A 64 x 32 mesh with its feeding, at 60% | A 20.5 mm2, D 22.5; the engine charges 46.8 and 48.7, from a routed 8 x 8 block at 49% use with a larger cell. So 2.1 to 2.4 times too much |
| F11 | Weight bus wire a multiplier | A 13 mm, D 10 to 20 |

## In tokens

With 2,048 bytes a clock a BF16 tile of $M$ tokens waits $8 \cdot 32 \cdot 8 M / 2048 = M$ clocks for its sums, no longer than it computes. So the added ports buy nothing in a dense BF16 product. The 16-row loader still halves an expert's tile, if HBM can bring twice the bytes.

| | D over A, 16 users | INT8 weights (known) | BF16 weights and activations |
|---|---|---:|---:|
| F12 | Qwen3-8B, dense | 1.52 | 1.00 to 1.10 |
| F13 | Qwen4-35B-A3B, if it fits in HBM | 1.61 | 1.15 to 1.35 |
| F14 | The ports alone, either model | 1.20 to 1.28 | 1.00 to 1.03 |
| F15 | Both at the BF16 cell's own slow period in place of 6.02 ns | | tokens/s of A and D fall by 20 to 29%, their ratio by less than 5% |

## Added at 02:00 UTC, before the second pair of runs

Seen: at margin 20 D did not close hold after its clock tree (1.32 ns short after 31,024 hold buffers) and its legalizer was still moving 3,000 cells after 1,000 passes; stopped. The clock-tree tool had hung 764 of its clock pins more than 1.5 mm from their buffer, up to 4.2 mm; in A 24, up to 2.2 mm. A closed hold with 5,928 buffers and is still in global routing after 20 minutes.
Both are laid out again from the netlist with margin 30 (the INT8 pair needed it) and clock pins over 400 um from their leaf moved to the nearest one (`NEARER=400`, already in the flow). Same shapes; A's block is 442 um wide and D's 577.

| | Quantity | Prediction |
|---|---|---|
| F16 | Hold before routing, D | closes, with under 10,000 hold buffers |
| F17 | Global routing | F4 stands: no overflow in either |
| F18 | Load and slew violations with extracted wires, slow and typical | 0 in both at margin 30 |
| F19 | Placed cells over synthesis | A +15 to 20%, D the same within 3 points |

## Added at 02:17 UTC

Seen: early global routing of the first pair, from the placed blocks. D, 577 um wide, has no overflow and needs no extra pass, metal 4 at 56% and metal 6 at 61%. A, 442 um wide, is still in extra passes after seven. So F4 is a miss for A so far, and the baseline is the one that is short of tracks. The first A, margin 20, is stopped for that. A is laid out a third time in D's width (`WIDER=130`, stacked, margin 30, `NEARER=400`), as the INT8 pair now is.

| | Quantity | Prediction |
|---|---|---|
| F20 | A at D's width | no overflow, metal 4 and 6 under D's 56 and 61% |
| F21 | D's wire over that A's | +3 to +10% |

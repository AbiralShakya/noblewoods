# Arrays at the area of our own slices: why the stored blocks are larger, and the split again. Prediction

Written on 27 December 2026, 02:35 UTC, before any synthesis of the stored cell and before any split was ranked or priced at another array area.

**Read so far.** The BF16 slice's page (46.8 mm2 charged, 18.7 by synthesis at 60%). The stored blocks' records: BF16 10,169 um2 of cells a multiplier at 49% use, INT8 1,230 at 50%. INT8 slices: 941 (A) and 954 (D) um2 a cell, routed at 60%. The scripts: both stored blocks were synthesized with their hierarchy kept (`SYNTH_HIERARCHICAL = 1`), and Gemmini's BF16 cell widens both operands to FP32 in a module of their own before the multiply-add.

## 1. Why they differ

| | Prediction |
|---|---|
| Hierarchy kept: the multiplier is 24 x 24 bits, though 16 bits of each operand are always zero | the largest part: 3,000 to 4,000 of the 4,700 um2 between the stored cell and our routed one of 5,491. The flow's, not a cost |
| Weights that step down the array through 3 registers a row, control with them; our slice has a bus | 600 to 900 um2, in the stored cell only. The engine charges the bus loader on top, so this is counted twice |
| Two 32-bit weight registers against 16 | none: Gemmini's cell for this dataflow has 16 |
| Gates sized for 3.138 ns typical against 8.5 slow | under 500 um2 |
| INT8: 1,230 against 941 | the weight chain of 32 bits and control, about 45 flip-flops, 200 um2; the rest clock and hold buffers. The multiplier is no wider than it need be |
| Utilization, 49 to 60% | a fifth of the area in both. Shown for INT8 by routed slices, for BF16 not yet |
| What our slice leaves out and a chip needs | nothing over 5% |

The same stored cell flattened: 5,500 to 6,500 um2 by synthesis; with the hierarchy 8,500 to 9,500.

## 2. The split

Arrays with feeding, by hand from the slices: 27 mm2 (8 rows loaded) and 30 (16 rows), where the engine has 62 and 66.

| Qwen4-35B-A3B, INT8 weights, 16 users | Arrays that fit with 16 rows loaded, their ports, 2.5 times the lanes | Best split | Over D (510 tokens/s) |
|---|---:|---|---:|
| Today's area | 8 | D, or one within 3% of it | 1.00 to 1.03 |
| Halfway | 10 or 11 | 10 of 64x64 | 1.08 to 1.15 |
| The slices' | 16 | 14 to 16 of 64x64, 3 to 4 times the lanes | **1.25 to 1.40** |

- The experts stay at the bus from the HBM controllers and do not gain: 14 of D's 31 ms.
- At one user less, 1.10 to 1.20: the bus again. At 64 users more, 1.35 to 1.55.
- Qwen3-8B, 16 users: 1.5 to 1.8 over D at the slices' area, since its dense products and attention have no bus in the way.
- BF16 weights: the bus sets over half of D's step, so 1.10 to 1.25.

## 3. The answer I expect

D stops being the best split at the slices' area. "Ports, loader and lanes before more multipliers" stays true for the first 8 arrays; after that more arrays, each with its ports and loader, are the best use of the area that is left. Growing arrays without their ports stays a loss.

**What would show me wrong:** the flattened stored cell over 8,000 um2; a gain over D under 1.10 at the slices' area.

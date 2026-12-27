# The slow blocks mended, in a whole chip (Dec 27, 2026)

**One more register in the vector lane and in the BF16 cell makes both chips 1.54 to 1.57 times as fast, with its area and delay paid.** At the slow corner of the library its blocks are laid out in, the split of [fixed_area.md](fixed_area.md) then gives 424 tokens a second at 16 users against the baseline's 272, 1.56 times. With today's circuits it was 273 against 175.

Qwen4-35B-A3B, decode, 4,096 tokens, INT8 weights, partial sums beside the arrays. Simulations by this engine; the blocks' periods and sizes are layouts ([one_corner.md](one_corner.md)). No chip exists. Predictions, written first: [faster_lane.md](../predictions/faster_lane.md). `python repro/faster_lane/run.py`: two minutes.

| Tokens a second | Clock | Baseline | The split, 2 times the lanes | Ratio |
|---|---:|---:|---:|---:|
| **1 user**: today's circuits | 10.77 ns | 65.6 | 84.5 | 1.29 |
| mended | 6.79 | 101.6 | 130.1 | 1.28 |
| **16 users**: today's circuits | 10.77 | 174.9 | 273.2 | 1.56 |
| **mended** | 6.79 | **272.5** | **423.8** | **1.56** |
| *the engine's published clock* | *6.02* | *305.7* | *475.8* | *1.56* |
| **64 users**: today's circuits | 10.77 | 212.8 | 354.9 | 1.67 |
| mended | 6.79 | 333.5 | 553.9 | 1.66 |
| Die used, mm2, today and mended | | 649, 707 | 746, 805 | |

- **What it costs.** 57 to 60 mm2: a BF16 cell 13% larger, an INT8 cell 9%, a lane 3%. A BF16 row takes 4 clocks and not 3, so its sums come back a third later. The gain is 1 to 3% under the 1.59 of the clock alone.
- **The split as published does not fit when mended.** With 2.5 times the lanes it needs 840.3 of 840 mm2. With twice the lanes it takes 805 and gives up 3% of its speed. The engine draws its arrays about twice too large, so at their real size it would fit: not run here.
- **The baseline has 2 MiB of shared SRAM here**, not 16. It loses no speed by it, and the mended cells would not fit otherwise.
- **[closed_loop.md](closed_loop.md) is confirmed.** It put the two chips at 174.6 and 279.5 at 10.77 ns by stretching the published step; the engine, asked for that clock, says 174.9 and 282.4.

## Against a plain chip of the same size

The baseline above leaves 133 mm2 of the die empty, so 1.56 flatters the split. Nine plain arrays of the baseline's kind, each with its 32 ports and its lanes, take 784 mm2 when mended and give **300.6 tokens a second at 16 users: the split is 1.41 times that**, in 805. At the engine's published clock ten plain arrays (773 mm2) give 352.0 on Qwen4-35B-A3B and 297.7 on Qwen3-8B, and the split with 2.5 times the lanes (780 mm2) 1.40 and 1.33 times as much. At the arrays' real size more plain arrays would fit; not run here.

## Against the predictions

| | Predicted | Found |
|---|---|---|
| Both chips gain | 1.52 to 1.57 | 1.54 to 1.57 |
| Ratio at 16 users | 1.55 to 1.65 | 1.56 |
| Added area | 50 to 60 mm2, the split at the edge | 57 to 60; over by 0.3 mm2 |

## Not shown

Each block was laid out alone, not in an array or a lane bank with its registers. The published memory allowance is used, not the replay. A better lane is the largest single step we know for these circuits; it is not a claim about lanes in general, since low-threshold transistors would move the clock too.

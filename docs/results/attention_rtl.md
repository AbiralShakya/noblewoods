# Attention's value product waits for its own sums

Dec 22 2026. Qwen3-8B, 16 users, 4,096 keys, on `nw45_vlsr_realistic` with 64x64 and 128x64 arrays (BF16: 32 columns). Nothing here has been built. Prediction, committed first:
[PREDICTIONS.md](../../repro/architecture_review/PREDICTIONS.md), part H.

## Answer

**With one sum for each output block, 128x64 falls from 328.5 to 142.5 tok/s and 64x64 from 263.0 to 200.3. The taller array then loses.** The engine does not have this wait.
Four separate sums a block restore 328.5; two restore 263.0. They cost 6 KB and 2 KB an array more, and an addition at the end that takes no time on the sums' SRAM.

| Sums a block | 64x64: clocks a wave | tok/s | 128x64: clocks a wave | tok/s |
|---:|---:|---:|---:|---:|
| none would wait | 4,096 | 263.0 | 2,048 | 328.5 |
| **1** | **12,632** | **200.3** | **12,184** | **142.5** |
| 2 | 6,264 | 263.0 | 5,944 | 232.1 |
| 3 | 4,232 | 263.0 | 3,984 | 289.1 |
| 4 | 4,248 | 263.0 | 2,872 | 328.5 |
| 5 | 4,112 | 263.0 | 2,416 | 328.5 |
| 6 | 4,112 | 263.0 | 2,048 | 328.5 |

A wave is one head's value product with the next head's score product filling the gaps. Clocks are from RTL, steady state. The tok/s put those clocks in place of the engine's array time where they are longer. The engine charges 4,992 and 2,880 clocks a wave,
its drains included, and that slack is why four sums are enough on 128 rows and not six.

**Wrong sums: 0 of 6,690,816 in 72 runs.** With the wait ignored, every sum checked is wrong, all 1,024 of the value product among them.

## The wait is 3 R + 2 clocks, not R + 2

A sum passes one row a clock in INT8. A BF16 cell adds in three stages, so it takes three. A block's next fold can read the sum back after

$$D = 3R + 2 = 194\ \text{clocks on 64 rows},\quad 386\ \text{on 128}.$$

The four output blocks of a value product come round every 32 clocks. The first count, with one clock a row, gave 4,158 and 4,030; the RTL at that timing gives 4,568 and 4,248, because tiles start on multiples of 8 clocks.

## A rule for the engine

For $F$ folds a block, $S$ sums, $B$ blocks, $P$ clocks a tile and $D$ rounded up to whole tiles, a wave takes the larger of the time without waiting and

$$\left(\left\lceil \tfrac{F}{S} \right\rceil - 1\right) D + \left((F - 1) \bmod S + 1\right) B P.$$

It gives the RTL's clocks exactly in the rows above where waiting sets the time, and is within 4.3% of every one-head run. Here $F$ is 64 or 32, $B = 4$, $P = 8$. The fold times in `vlsr/mappers/attention.py` (from line 674) and
`service` in `vlsr/mappers/online_stripes.py` give `col_folds x red_folds x P` and one drain. The spare stripes those plans keep let different blocks overlap. They do not help folds of one block, which follow each other every 8 clocks.

## What the final addition costs

- **SRAM accesses: none extra.** The first fold of each sum starts from zero, so its read slot is free and brings an old sum out. With $S$ sums there are $S$ such slots.
- **Hardware:** one 32-bit adder for each of 32 columns, and a running sum for each query and block being closed. In place of adders, the vector lanes can do it: 2,048 additions a head at five sums, about 0.3% of the attention kernel's time.
- **Memory:** 512 bytes a sum. 128 rows with four sums: 8 KB an array for the value product, in place of 2.
- **Latency:** the last sums of a program leave one $D$ after its last tile, 200 or 392 clocks, once.
- **The last bit changes.** Adding FP32 numbers in another order rounds differently. The RTL uses integers and cannot show this.

## Another way, without more sums

Let the value products of several heads take turns. With one sum a block that takes 4 heads on 64 rows (4,156 clocks) and 8 on 128 (2,052). Each head's scores must then stay in local SRAM until its turn, 32 KB or more a head. Separate sums are cheaper.

## Limits

- Integers with BF16 timing: the count of clocks and the order of reads and writes are tested, not BF16 arithmetic.
- Weights always arrive in time here, so HBM and refresh waits are left out, and so is contention with softmax for local SRAM. The wait for softmax between a head's two products is not in it either.
- The sums' SRAM serves two accesses a column a clock in both shapes. The 128-row chip has ports for four.
- One model, one context, 16 users. **Not checked:** Qwen4-35B-A3B's sparse attention, and dense BF16 products. Those are safe only when enough blocks take turns, `B P >= D`: 49 blocks at 8 clocks a tile on 128 rows, 25 on 64.

## Against the prediction

| | Predicted | Found |
|---|---|---|
| BF16, 1 sum, 64 / 128 rows | 12,222 / 11,966 | 12,632 / 12,184 |
| 2 sums | 6,000 to 6,300 / 5,800 to 6,200 | 6,264 / 5,944 |
| 5 sums | 4,096 / 2,300 to 2,500 | 4,112 / 2,416 |
| Sums for no wait | 4 / 7 | 5 / 6, within 0.5% |
| Sums needed for the engine's speed | not predicted | 2 / 4 |

```bash
python repro/architecture_review/attention_rtl.py        # about a minute after the builds; needs verilator 5 and g++
```

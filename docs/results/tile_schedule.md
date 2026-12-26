# One tile, clock by clock

26 December 2026. Schedules as tables, replayed in RTL of one array and compared with exact products. Prediction, committed first: [experts_and_schedule.md](../predictions/experts_and_schedule.md), section 4.

**The table is the schedule: edit it, replay it, and see whether the sums are still right.** Every schedule here is a CSV in `repro/tile_schedule/schedules/`, one row a clock. The replay takes when weights, vectors, reads and writes happen from the table and adds nothing of its own.

![An expert tile on 128 rows: the read that comes too early, and two schedules that work](../figures/tile_schedule.svg)

## What limits a tile

$R$ rows, $h$ rows of weights loaded a clock, $P$ clocks from one tile to the next, INT8. Column 0; column $c$ is $c$ clocks later.

1. **A sum must be there before it is read.** Read in clock $t$, it leaves the array and is written in $t + R + 1$, and can be read from $t + R + 2$.
2. **A weight group has a window.** Group $g$ of a tile whose first token enters in clock $s$ must be on the bus in $[\,s - P + gh,\ s + gh - 1\,]$. Earlier, and it overwrites weights the tile before has not taken over. Later, and its own tile has already passed.
3. **The bus carries one group a clock**, so $P \ge R / h$.
4. **A macro does one access a clock**: [sum_ports.md](sum_ports.md).

## Results

Wrong sums, of all that leave the array. Two folds.

| | Expert, 1 token, 64 rows | Expert, 1 token, 128 rows | Dense, 16 tokens, 64 rows | Dense, 16 tokens, 128 rows |
|---|---:|---:|---:|---:|
| Clocks a tile | 8 | 8 | 32 | 16 |
| **Read too early:** blocks in turn | 8 | 16 | 2 | 8 |
| ... wrong | **512 of 512** | **1,024 of 1,024** | **2,048 of 2,048** | **8,192 of 8,192** |
| **One more block**, no stall | 9: 0 wrong | 17: 0 wrong | 3: 0 wrong | 9: 0 wrong |
| **Stall, loader's steps unchanged** | 8 clocks: 0 wrong | 8: 0 | 2: 0 | 8: 0 |
| **Stall, groups by deadline** | **2 clocks: 0 wrong** | **2: 0** | **2: 0** | **2: 0** |
| **Loader, groups $h$ apart:** bus asked twice in a clock | 576 of 576 | 1,088 of 1,088 | | |
| **Loader, groups 1 apart:** weights overwritten | 576 of 576 | 1,088 of 1,088 | | |

- **One expert of this model has exactly 16 blocks on 128 rows, one too few.** An array that finishes one expert at a time must stall 2 clocks in 130 (1.5%), or take in one block of the next expert.
- **What the early read does.** Block 0, column 0, 128 rows: fold 0 gives 125,513 and fold 1 gives -30,458, so the sum is 95,055. The failing schedule gives -30,458. It read the word one clock before fold 0 was written into it. In the CSV, clock 136 reads bank 0 word 0 and clock 137 writes it.
- **A stall need not be a whole tile.** With groups a fixed $h + 1$ clocks apart, a start 2 clocks late puts two groups on the bus at once, and the next start that works is a tile later. Sending in each clock the group whose last possible clock is nearest finds room for all of them. It holds for 8 folds in a row, 0 wrong, on three of the four. It needs a stored order in place of a counter. The engine rounds this wait up to a whole tile (`vlsr/mappers/sum_readback.py`), so it is up to 6 clocks a fold too slow for an array with such a loader. We left it as it is.

## Read a table

`clock, weight_group, weight_tile, vector, vector_tile, read_enable, read_bank, read_address, read_opens, write_enable, write_bank, write_address, write_tile, stall, because`

A tile is `block.fold`. `read_opens` marks a block's first fold: the array gets zero, and what is read leaves the chip as a finished sum. `because` names the sum or the bus behind each stalled clock. Two groups in one clock are written `1;0`: the bus carries only the last.

```bash
python repro/tile_schedule/tile.py                                   # all 20 tables, seconds after a first build of about half a minute
cp repro/tile_schedule/schedules/expert_128_read_too_early.csv mine.csv     # then edit it
python repro/tile_schedule/tile.py replay mine.csv expert_128        # rules it breaks, clocks, wrong sums
```

Kinds: `expert_64`, `expert_128`, `dense_64`, `dense_128`. A better schedule is one with fewer clocks, or fewer sums held at once, and 0 wrong. Needs Verilator 5 and g++.

## How it was checked

- The rules above, written as a checker, flag all 8 failing tables and none of the 12 others, and the RTL agrees on every one.
- Icarus gives the same clocks and the same number of wrong sums as Verilator on 8 of the 20 tables, both 128-row expert cases included. The others were not run there.
- The full array of [array_rtl.md](array_rtl.md), with its own sequencer, loader and HBM model, was run on the same four 64-row cases: 8 blocks and 2 blocks all wrong, 9 and 3 all right.

## Against the prediction

- Right: all four early reads, 2 clocks early with every sum wrong; one more block mends each; both loader failures; a dense tile on 64 rows needs only 2 clocks.
- **Wrong, twice.** I wrote that an expert tile must stall for a whole tile of 8 clocks, since its bus is never free. Two clocks are enough. And I wrote that groups 1 clock apart spare the first group's rows. Each sum adds up all rows, so no sum is spared.
- Half right: a dense tile on 128 rows needs 2 clocks only if its groups move; with the loader's steps unchanged it is 8.

## Limits

- One array, INT8, two folds of random operands. The control is a table, not a circuit, and nothing is laid out.
- 32-bit sum macros here. With two sums in a 64-bit word a sum comes back one or two clocks later, and each stall grows by as much.
- No HBM and no refresh. A weight group that arrives late stops the whole array, and that is measured in [array_rtl.md](array_rtl.md).
- BF16 follows the same rules with 3 clocks a row: [full_rate.md](full_rate.md).

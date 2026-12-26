# BF16, activations on the same ports, and 16 rows of weights a clock

26 December 2026. RTL of one array of 64 rows, simulated, every sum compared with the exact product. Prediction, committed first: [full_rate.md](../predictions/full_rate.md). It continues [sum_ports.md](sum_ports.md).

- **BF16 follows the same rule.** A sum is written 195 clocks after it is read, 195 is odd, and the bank is the lowest bit of the token. No conflict, every sum right.
- **The doubled ports are full, not free, when a product also reads its activations from local SRAM at full rate.** That costs 2.3% with a good schedule and 12.5% with the plain one. In our simulated step only expert products do so, and at 16 users they leave most of the ports idle.
- **16 rows a clock into 64 rows works**: the same clocks for a dense tile, half for an expert tile of one token, if two experts take turns. The weight bus is then full in every clock.

## BF16

2,048 inputs, 16 tokens, 32 blocks and 32 folds on 64 rows by 32 columns. 16 blocks take turns; at least 13 must.

| L | Bank | Clocks with a conflict | Clocks | Wrong sums |
|---:|---|---:|---:|---:|
| 194 | lowest bit | every one with a read and a write | 16,912 | **16,384 of 16,384** |
| 194, the array waits | lowest bit | the same | 33,326 | 0 |
| 194 | second bit | none | 16,912 | 0 |
| **195** | **lowest bit** | **none** | **16,913** | **0** |

**This matters for today's chip.** 32 columns read 16 words and write 16 in a clock, which is all that today's ports give. The engine already counts BF16 at that rate, so it already assumes the right mapping. With doubled ports half of the macros are spare in BF16.

The cells multiply integers and pass a sum on after 3 clocks. The operands have 8 bits, which BF16 holds exactly, and every sum on the way stays below 2^24, which FP32 holds exactly. So a BF16 cell would return the same numbers. Rounding itself is not tested here.

## Activations from the same macros

INT8, 64 x 64, 16 tokens. The sums use 64 macros a clock, all there are. The activations need 8 more.

| Activations | Clocks of the tiles | Macros busy | Wrong sums |
|---|---:|---:|---:|
| from elsewhere | 8,192 | 100% | 0 |
| read for every tile, 16 clocks a tile | 8,192 | 112.5% asked | **all 16,384** |
| read for every tile, 18 clocks a tile | 9,216 (+12.5%) | 100% | 0 |
| read once a turn, no idle clocks | 8,192 | 102.4% asked | **all 16,384** |
| **read once a turn, 2 idle clocks a turn** | **8,382 (+2.3%)** | 100% | **0** |

- A turn is the 5 or 6 blocks that take turns in one fold. They use the same activations, so one read serves them all.
- Two idle clocks and not one: an odd shift breaks the mapping.
- **How the words lie.** A word holds 8 rows of one token. Pair of columns $u$ holds rows $8 \lfloor u/4 \rfloor$ on, of token $4q + u \bmod 4$. A pair works 2 clocks after the one before it and a row 1 clock after the one before it, so a read that moves over the pairs brings each word when its rows need it. Two buffers of 1 KB of registers an array hold them.
- **Where it applies.** In our step at 16 users, dense products take their activations from shared SRAM, and local SRAM carries only their sums. Expert products read them from local SRAM, 11 to 12% of its bytes, and have 1 to 3 tokens. The limit is felt from about 8 tokens an expert with 8 rows a clock, and from 4 with 16.

## 16 rows a clock into 64 rows

A tile takes the larger of its tokens and 64 / 16 = 4 clocks. Doubled ports, L = 67. Experts read their activations from local SRAM here.

| Tile | Clocks a tile | Blocks in turn | Clocks of the tiles | Bus busy | Wrong sums |
|---|---:|---:|---:|---:|---:|
| Dense, 16 tokens | 16 | 5 or 6 | 8,192, as with 8 rows | 25% | 0 |
| Expert, 1 token, one expert at a time | 4 | 16 | 2,048 | 100% | **all 1,024**: read 4 clocks early |
| **Expert, 1 token, two experts in turn** | 4 | 32 | **4,096**, 8,192 with 8 rows | 100% | 0 |
| Expert, 1 token, one at a time, 6 clocks a tile | 6 | 16 | 3,072 | 67% | 0 |
| Expert, 4 tokens, two in turn | 4 | 32 | 4,096 | 100% | **all 8,192**: activations find no port |
| The same, 2 idle clocks a turn | 4 | 32 | 4,222 (+3.1%) | 97% | 0 |

- **One expert again has one block too few.** 16 blocks of 4 clocks are 64, and a sum comes back after 68. So this split needs two experts in turn, as the 128-row array does.
- **The bus of the chip may not keep up.** Eight arrays ask for 32 KB every 4 clocks of 6.02 ns: 1.36 TB/s. In our step of `nw45_vlsr_realistic` the bus from the HBM controllers carried 0.90 TB/s to the same products, which is 6 clocks a tile. At 6 clocks one expert at a time is enough. A speed quoted for this split must state its bus.

## Against the prediction

- Right: all of BF16; 18 clocks a tile, and 2 idle clocks a turn at 2.3%; dense unchanged; one expert alone 4 clocks early; two experts right in half the time (4,374 clocks with start and end, about 4,350 predicted).
- **Not foreseen:** at 4 tokens and 4 clocks a tile the 2 idle clocks must come two tiles before the activations change. Placed right at the change they free the ports too late for one expert and too early for the next.
- **Found by the replay:** our first schedule wrote over a buffer 7 clocks too soon, because the last of a word's 8 rows uses it 7 clocks after the first.

## A second simulator

All 17 cases, shortened to 3 folds, give the same clocks, conflicts and wrong sums in Verilator 5 and Icarus 12.

At first they did not. With activations from the macros Icarus had every sum wrong. The fault was ours: a cast kept the sign of a loop index, so the last four of the eight groups of rows went to negative addresses. Icarus follows the standard there, and Verilator read the index as meant. The RTL is mended, and no result in Verilator changed.

## Limits

- No layout, no HBM, no refresh. The weights come from a table, however fast it asks.
- The activations are in the macros at the start. Writing them there also takes ports: 8 words a token and fold, as much as one read of them. That was not replayed.
- BF16 with activations from local SRAM needs 48 of the 64 macros a clock with doubled ports. That is arithmetic, not a replay.
- Random operands, one array.

```bash
python repro/tile_schedule/full_rate.py          # two minutes; needs verilator 5 and g++
python repro/tile_schedule/full_rate.py both     # shortened, Verilator against Icarus 12
```

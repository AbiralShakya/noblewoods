# BF16, activations from local SRAM, and 16 rows a clock into 64: predictions

Written on 26 December 2026, before any of these was replayed. The rule being tested is that of [sum_ports.md](../results/sum_ports.md): L clocks from a sum's read to its write, bank by the lowest bit of the token if L is odd.

An array has 64 local macros with 64-bit words: today half of them work in a clock, with the doubled ports all.

## 1. BF16, 64 rows, 32 columns

The adder has three stages, so a sum takes 3 clocks a row: L = 3 x 64 + 1 = 193, 194 with two columns a word, 195 with one more register. 32 columns read 16 words and write 16 in a clock, 32 macros. **That is all that today's ports give, so BF16 at full rate needs the right mapping today**, and with doubled ports half of the macros are spare.

A product of 2,048 inputs and 16 tokens, 32 blocks an array, 32 folds, 16 clocks a tile. At least 196 / 16, so 13 blocks take turns.

| L | Bank by token bit | Predicted |
|---:|---|---|
| 194 | lowest | conflict in every clock, every sum wrong; waiting, twice the time |
| 194 | second | no conflict |
| 195 | lowest | no conflict |

About 16,900 clocks for 16,384 of work.

## 2. Activations from the same macros, INT8, 64 x 64, 16 tokens

An array takes 64 bytes of activations a clock, 8 words. The sums take 64 words. **72 words do not fit in 64 macros, so the ports are not free at full rate.**

| Activations | Clocks | Predicted |
|---|---|---|
| read for every tile, 16 clocks a tile | 8,192 of work | conflicts, sums wrong: impossible |
| read for every tile, 18 clocks a tile | 9,216 | works, with every macro busy in every clock. 12.5% slower, as the engine's bytes over ports say |
| read once for the blocks that take turns, since they use the same ones, with 2 idle clocks a turn | 8,384 | works, 2.3% slower |

- 18 and not 17: an odd tile breaks the mapping.
- The words of one tile lie two in each macro. A pair of columns does everything 2 clocks after the pair before, and a row of the array 1 clock after the row before, so words can be laid out to arrive as they are needed. Two buffers of 1 KB of registers an array are enough.
- For BF16 with doubled ports: 32 words of sums and 16 of activations, 48 of 64. Room is left, by arithmetic. It is not replayed.

## 3. 16 rows of weights a clock into 64 rows, doubled ports, INT8

A tile needs max(tokens, 64 / 16 = 4) clocks.

| Tile | Clocks a tile | Blocks needed for 68 clocks | Predicted |
|---|---:|---:|---|
| Dense, 16 tokens | 16 | 5 | right, the same 8,441 clocks as with 8 rows: loading was not the limit |
| Expert, 1 token, one expert at a time | 4 | 17, and it has 16 | sums read 4 clocks early, all wrong |
| Expert, 1 token, two experts in turn, activations from local SRAM | 4 | 32 | right, about 4,350 clocks for 64 folds of 16 blocks, half of the time with 8 rows |

- The weight bus is full: 4 groups in 4 clocks.
- **The chip may not deliver those weights.** A tile is 4 KB, and eight arrays ask for 32 KB every 4 clocks of 6.02 ns, 1.36 TB/s. The realistic chip's bus from the HBM controllers gave 0.90 TB/s to the same products in our simulated step. At that rate a tile takes 6 clocks, not 4. The replay feeds weights from a table and does not see this.

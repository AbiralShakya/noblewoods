# Every sum macro busy in every clock: is there a conflict?

26 December 2026. RTL of one array, simulated. Prediction, committed first: [sum_ports.md](../predictions/sum_ports.md).

**No conflict, if the bank is chosen right. One 64x64 array finishes `in_proj_qkv` in 8,441 clocks with two sum accesses a clock, against 16,681 with one, and all 16,384 sums are exact.** The cost is one clock of latency a product and none a tile. With the obvious bank choice and no added register, a read and a write meet in every clock, and the whole gain is lost.

## The question

A 64x64 array has 64 of the chip's 512 local macros, each 512 words of 64 bits with one port. At full rate a dense tile of 16 tokens takes 16 clocks, and each clock reads 64 sums (32 macros) and writes 64 (the other 32). No macro is idle.

A word holds two 32-bit sums. [array_rtl.md](array_rtl.md) used 32-bit macros, one sum a word, and could not see the problem: the second column of a word works a clock after the first, so the word is written a clock later.

## The rule

A sum read in clock $t$ is written in clock $t + L$. With 64 rows, $L = 65$ for one sum a word and $66$ for two; each added register gives one more. The read and the write in clock $t$ belong to tokens $L$ clocks apart, and need different banks:

- **$L$ odd: bank = lowest bit of the token number.** Works for every even number of clocks a tile.
- **$L$ = 66: bank = second bit.** Works when the clocks a tile are a multiple of 4.
- In general, with $B$ blocks in turn and $P$ clocks a tile, all busy, two banks suffice if and only if $BP / \gcd(BP, L)$ is even.

**Build $L$ = 67**: one 64-bit register a pair of columns before the write port, 2,048 bits an array, beside the 2,048 that hold one sum of each pair. It needs only an even tile.

## Results

One array, 2,048 inputs in 32 folds, 16 blocks, 16 tokens; 5 or 6 blocks take turns. Conflicts are clocks in which some macro is asked to read and write, over the clocks with both.

| Word holds | L | Bank | Conflicts | Clocks | Wrong sums |
|---|---:|---|---:|---:|---:|
| two columns, one access a clock (today) | 67 | token bit 0 | none | 16,681 | 0 |
| one column (32-bit macros) | 65 | token bit 0 | 0 of 8,192 | 8,439 | 0 |
| two columns | 66 | token bit 0 | **8,192** | 8,440 | **all 16,384** |
| the same, the array waits | 66 | token bit 0 | 8,192 | 16,694 | 0 |
| two columns | 66 | token bit 1 | 0 | 8,440 | 0 |
| two columns | 66 | block | 4,224 | 8,440 | 8,448 |
| the same, the array waits | 66 | block | 4,224 | 16,694 | 0 |
| **two columns** | **67** | **token bit 0** | **0** | **8,441** | **0** |
| two tokens, one macro a column | 66 | none | all 4,096 writes | 8,440 | all 16,384 |
| two tokens, one macro a column | 67 | none | 0 | 8,441 | 0 |

The array waits as a whole, and columns are skewed, so a conflict in half of the clocks of each pair already costs all of the gain.

**Other numbers of tokens**, 5 blocks, 8 folds:

| Tokens | Clocks a tile | L | Conflicts | Wrong |
|---:|---:|---:|---:|---:|
| 17 | 17 | 67 | 40 of 680 | 320 of 5,440 |
| 17 | 18 | 67 | 0 | 0 |
| 18 | 18 | 67 | 0 | 0 |
| 18 | 18 | 66, token bit 1 | 240 of 720 | 1,920 of 5,760 |

So an odd number of tokens costs one clock a tile at most (6% at 17).

## A second simulator

Icarus Verilog 12 agrees with Verilator 5 to the clock. Four of the full cases were run in it on another computer:

| Case | Clocks | Conflicts, all macros | Wrong sums |
|---|---:|---:|---:|
| one access a clock, today | 16,681 | 0 | 0 |
| two, lowest token bit, L = 66 | 8,440 | 262,144 | 16,384 |
| the same, the array waits | 16,694 | 262,144 | 0 |
| two, lowest token bit, L = 67 | 8,441 | 0 | 0 |

`sum_ports.py both` runs all 14 cases on a short product (5 blocks, 2 folds) in the two: same clocks, conflicts and wrong sums in each.

## Against the prediction

- Right: a full-rate schedule exists, by the second bit or one more register; the lowest bit at L = 66 fails in every clock; waiting makes it as slow as half the ports. Predicted 1.95 times as fast, found 1.98.
- **Wrong:** banking by block was to collide in 14 of 16 clocks. It collides in 52%, because 5 blocks in turn do not alternate evenly.
- **Not foreseen:** weight groups 9 clocks apart collide on the loader's bus when a tile takes 18 clocks. They must go to the earliest free clock instead.

## What this does not show

- **No layout.** Twice the words a clock need twice the wires between macros and array. That area, their energy and their delay are not here.
- INT8 only. BF16 has L = 3 x 64 + 3 = 195 with the added register, odd, so the same rule applies. Not run.
- Local SRAM carries only sums in this product. Expert products also read their activations from it, 11% of the bytes of `experts.gate_up`. At one or two tokens they do not fill the ports. From about 8 tokens on, sums alone fill two accesses a clock, and the activations need clocks of their own. That was not run.
- The table drives the array directly: no HBM, no refresh. A late weight group stops everything together and does not change which accesses meet.

```bash
python repro/tile_schedule/sum_ports.py      # under a minute after the first build; needs verilator 5 and g++
python repro/tile_schedule/sum_ports.py both     # Verilator against Icarus, three minutes
```

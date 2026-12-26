# Two sum accesses a clock on 64x64 arrays: prediction

Written on 26 December 2026, before the RTL. The question: with every local SRAM macro used in every clock, can a sum be read back and another written with no conflict?

**Given.** One array of 64 x 64 in INT8 has 64 of the chip's 512 local macros. A macro has 512 words of 64 bits and one port, so a word holds two 32-bit sums. A dense tile of 16 tokens at full rate takes 16 clocks. In each of them the array reads 64 sums (32 macros) and writes 64 (the other 32). The projection is `in_proj_qkv`: 2,048 inputs in 32 folds, 16 output blocks an array. The activations come from shared SRAM, so local SRAM carries only sums.

**Reasoning.** Vector m of tile k is read in clock t = 16 k + m and written L clocks later. The bank must differ between t and t - L, and a sum must come back to the bank it was in. With B blocks in turn and P clocks a tile, two banks can do that if and only if B P / gcd(B P, L) is even. The bank is then bit v of t, where 2^v is the largest power of two in L.

| Word holds | Macros a clock | L | Bank by | Predicted |
|---|---|---:|---|---|
| one column's sum (32-bit macros, what `array_rtl.md` assumed) | 2 a column | 65 | lowest bit of the vector | no conflict |
| two neighbouring columns | 2 a pair | 66: the second column is a clock later | lowest bit of the vector | **conflict in every clock** |
| the same | | 66 | second bit of the vector | **no conflict, full rate** |
| the same | | 66 | block | conflict in 14 of 16 clocks |
| the same, one more register before the write | | 67 | lowest bit | no conflict |
| two following vectors of one column | 1 a column | 66 | none, one macro | conflict on every write |
| the same, one more register | | 67 | none | no conflict |

- **A schedule at full rate exists.** It costs one clock of latency once a product, two 32-bit holding registers a pair of columns (2,048 bits an array), and no clocks a tile.
- The whole projection takes 8,192 clocks and about 200 to start and drain, against 16,384 and about 300 with one access. About 1.95 times as fast.
- With the wrong bank and an array that waits when two accesses meet, a tile takes 32 clocks for 16: as slow as half the ports. Without the wait every sum is wrong.
- At least 5 blocks must take turns, since 5 x 16 clocks cover the 67 until a sum can be read again. This projection has 16.
- What would break it: a number of tokens for which B P is odd, or not a multiple of 4. 17 tokens and 5 blocks have no mapping at L = 66, and must spend a clock a tile.

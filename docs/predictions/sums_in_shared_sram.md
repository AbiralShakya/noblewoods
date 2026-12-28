# Prediction: what do partial sums in the shared SRAM cost?

Written on 27 December 2026, 03:55 UTC, before any run with a longer wait, any RTL and any layout of the path. Results and misses go to `docs/results/sums_in_shared_sram.md`.

Known: [fixed_area.md](../results/fixed_area.md) has A at 305.6 tokens/s with sums in local SRAM and 337.6 with dense products' sums in shared SRAM, D at 491.9 (AccelForge, Qwen4-35B-A3B, 16 users, INT8). I ran those three again and got the same. Per product, all of the difference is in dense products with weights (`in_proj_qkv`, `out_proj`, `lm_head` and ten more); no expert product moves.

## 1. By hand (analytical estimates)

**Where.** The engine has no plan of this die: it knows areas only. So this is my plan. One eighth of the die is 105 mm2: the array, its 64 local macros at the feet of the columns, and under them its eighth of the shared SRAM, 512 macros. A macro takes 220 x 253 um with its margins, as in our slices. A column is 56 um wide (the wide slice), so 64 columns are 3.6 mm and 16 macros stand across.

| From the feet of the columns, one way | Path, mm |
|---|---:|
| Past the local SRAM, 4 macros deep | 1.0 |
| **Near:** the 64 shared macros right behind it, 4 deep | 1.0 to 2.0 |
| **Tree:** to the middle of the eighth (28.5 mm2, 5.3 mm a side), then through the engine's tree to any macro | 3.7, then 4.95 |
| of it not charged by the engine | 3.7 |

**Near** needs the sums to stay in 64 fixed macros of 512, 256 KiB an array. **Tree** is what the engine prices: any word anywhere.

**Wires.** 64 columns, 4 bytes in and 4 out a clock: 4,096, and about 700 of address and enables.

| | Tracks over 3.6 mm | Share taken |
|---|---:|---:|
| Metal 6, free over a macro | 12,900 | 37% |
| Metal 8 instead, 0.8 um pitch | 4,500 | 107%: does not fit |
| Metal 4 | none over a macro | |

**Clocks each way**, slow library, 6.3 ns, at the 0.9 ns/mm of slow wire measured in [array_width.md](../results/array_width.md), 2 ns for flip-flop, setup and skew: 4.7 mm a clock. The macro gives its data 1.6 ns after the middle of the clock, so it needs a register beside it.

| | Registers added each way | Read to write back |
|---|---:|---:|
| A today | 0 | R + 3 |
| Near | 1 | R + 5 |
| Tree, 8.7 mm | 3 | R + 9 |

**Energy.** M6 costs 0.061 pJ/bit/mm in the engine. A sum moves 64 bits there and back and serves 64 multiply-adds, so 0.061 pJ a multiply-add for each mm. Near, 1.5 mm at the mean: **+0.09 pJ**, 4% of A's 2.41. Tree, 3.7 mm not charged: **+0.23 pJ**, 9%; all 8.7 mm: 0.53, 22%.

**Registers:** 4,096 bits a stage an array: 0.03 mm2 at 60% use, so under 1 mm2 a chip even for the tree.

## 2. The wait

A block's next fold starts after the read-to-write distance. With S sums a block, B blocks and t clocks a tile, nothing stalls while S B t >= R + 2 + E. `in_proj_qkv` leaves 16 blocks an array at 16 clocks a tile: 256 clocks against 66 + E.

| | Quantity | Prediction |
|---|---|---|
| S1 | Tokens/s of A at E = 2, 6 and 8 more clocks | 337.6 to 336.5: under 0.4% lost |
| S2 | At E = 64 | over 330 |
| S3 | Which products stall first | those with few output blocks: `mix_down`, `inject_w`, the router; they stay in local SRAM or have many sums, so nothing at E = 8 |
| S4 | Experts on A | no change: their sums stay local |
| S5 | RTL: every sum exact at R + 5 and R + 9, dense and expert tiles; one block too few gives wrong sums | yes |
| S6 | Two banks and an odd distance: no conflict at a tile every 16 clocks | yes |
| S7 | D with sums in its 2 MiB of shared SRAM | same speed within 0.5%: it has as many ports there as in local SRAM |

## 3. The layout (8 columns of A, the common flow, `MARGIN=30`)

| | Near | Tree |
|---|---|---|
| S8, routes at 60% cell use | yes | yes |
| S9, period, slow | 6.25 to 6.45 ns | 6.3 to 6.7 ns |
| S10, energy at 16 vectors a tile, no glitches, against a_wide30's 2.41 pJ at half the rate | -2 to +6%: the clock is spread over twice the products | +12 to +25% |

## 4. So

I expect the 1.46 to stand for an A that is wired for it, at a cost of 4 to 10% in the energy of a dense product, and 1.61 for the A we laid out. And I expect the cheaper way for A to get the same ports to be the half of its local macros that rests: that is the split called "ports", 365.7 tokens/s, against which D is 1.35.

# How to split 840 mm2 between multipliers, SRAM ports, loader and lanes (Dec 26, 2026)

**Every figure here is a simulation by this repository's engine, except the RTL clocks, the layout table just below and one hand estimate of wires, all marked.** No such chip exists.
The predictions were committed first: [fixed_area.md](../predictions/fixed_area.md). What is fixed: one 840 mm2 die at 45 nm, two HBM4 stacks, the corrections of `nw45_vlsr_realistic`, 4,096 tokens of context, 25 C, **weights in INT8**, keys and values in BF16.

**The answer below rests on an array that is drawn too large, and changes when it is not.** The engine charges 60 mm2 for an array where our own slices need 27 to 30: the stored BF16 block was synthesized with a 24 x 24 bit multiplier where 8 x 8 bits are used. With that corrected some 265 of the 840 mm2 come free, and at 16 users and more this page's best split is not the best any more:

| Qwen4-35B-A3B, INT8 weights, tokens/s (simulation; areas are estimates from slices) | 1 user | 16 users | 64 users | Used at the slices' area |
|---|---:|---:|---:|---:|
| Base | 117 | 312 | 381 | 558 mm2 |
| This page's best split: eight 64x64, all ports, 16-row loader, lanes x2.5 | 154 | 510 | 669 | 559 |
| Eight 128x64, each with its own ports and 16-row loader, lanes x3 | 0.99 times that | **1.22 times** | **1.33 times** | 828 |
| Eight 128x64, the same with lanes x2 | 0.97 times | **1.15 times** | 1.22 times | 760 |
| Twenty 64x64 with the base's ports each, its loader and its lanes | | **0.84 times** | | 757 |

**What stands at both areas, for this model in INT8: ports, a full loader and lanes come before a ninth array.** It is not a general rule. On dense models ports come first and then arrays: at the best split's own area twelve small arrays with their ports and the old lanes beat it by 1.14 on Qwen3-8B and 1.34 on Muse Glimmer, and lose on the hybrid model, 0.88. In BF16 the hybrid model does not settle it. What falls: "keep the eight old arrays". **The 1.22 fits the die only if the BF16 mesh grows by under 3.6% in layout, and our routed cell is 12 to 21% larger; 1.15, with twice the lanes, is the figure to rely on.** The 1.22 is kept in 99, 91 and 75 of 100 assumed scenarios at x1.04, x1.10 and x1.22, costs about 10% more energy a token at the same traffic. An 8-column INT8 slice of its 128-row array routes, at 6.34 ns against 6.32 for today's, but is not clean: 8 loads and 4 slews over their limits and 5 hold misses at the slow library, and a clock tree of 33,752 cells that takes more than twice the energy it should ([array_layout.md](array_layout.md)). It needs 1,024 ports. Our slices did not test the wires of so many ports across the chip; if they needed the 43 mm2 of the hand estimate [below](#are-the-ports-real), it would not fit with three times the lanes, and with twice the lanes it gives 1.15. [array_area.md](array_area.md). Everything from here on is at the engine's area.

**The base below is held back by our own planner, so the gains of this page are too large with one of the two mappers (found on 26 December, 7:40 PM; a chip file can ask for the other order since, `memory: {placement_order: faster}`, and the default is as before: [placement.md](placement.md)).** The planner fills the shared SRAM with recurrent state before it looks for room for partial sums. On the hybrid model at 16 users the sums then go through the local SRAM, at half the ports. With state and caches kept in HBM and nothing else changed:

| Qwen4-35B-A3B, 16 users, INT8 weights, tokens/s (simulation) | AccelForge, as on this page | AccelForge, sums first | Analytic mapper, either way |
|---|---:|---:|---:|
| Base | 305.6 | **337.6** | 300.5 |
| Ports | 365.6, 1.20 | 365.7, **1.08** | 362.6, 1.21 |
| 128x64, 16 rows loaded | 351.2, 1.15 | 351.3, **1.04** | 348.7, 1.16 |
| The best split of this page | 491.3, 1.61 | 491.9, **1.46** | 486.2, 1.62 |
| Both chips complete, best split over base | 510 against 312, 1.63 | 511 against 346, **1.48** | 503 against 307, 1.64 |

To see it, add `placement: [{class: recurrent_state, level: hbm}, {class: kv_cache, level: hbm}]` under `memory:` in a chip file and run `vlsr run --exact`. Complete chips at 64 users go from 1.76 to 1.55, at one user from 1.31 to 1.33, a prompt from 1.39 to 1.32 (AccelForge).

**So the best split over the base is 1.61 if every partial sum stays in the SRAM beside its array, as in our RTL and in every slice we laid out, and 1.46 if sums may live in the shared SRAM.** The reason is the same one: a product waits for the ports its sums pass, and the shared SRAM is a second way to have them: 512 bytes a clock for each array, as many as the best split has beside it.
What decides between them is not checked. The engine counts those ports, the wires inside an array's eighth of the shared SRAM (3.3 ns of a 6.0 ns clock) and the macros' energy. It does not count the wires from the array to there, nor a longer wait for a sum, and no RTL or layout of ours keeps sums there. Qwen3-8B and Muse Glimmer do not move in this test because AccelForge has their sums there already: their 1.52 and 1.56 rest on the same assumption. With AccelForge held to sums beside the arrays Qwen3-8B on the base runs at 224 and not 261 tokens/s, and the best split gains 1.77; the hybrid model stays at 305.7 and 491.9, 1.61. The analytic mapper, which never puts sums there, gives the dense models 1.8 to 2.0.

**The gain depends on the number format (simulation).** With weights and products in BF16 the best split's 1.61 on Qwen4-35B-A3B becomes **1.33**, and its 1.52 on Qwen3-8B **1.15**: the array has half as many multipliers in BF16, so today's ports already feed a dense one, and the ports alone give 1.04. In BF16 Qwen4-35B-A3B needs 113 GB where the chip's two stacks hold 103, so that row has taller stacks on both sides. [array_layout_bf16.md](array_layout_bf16.md).

**Can it be wired? A slice of it can, at the same period (layout).** Slices of the 64x64 array, INT8, 8 columns, 60% cell use, NanGate45 in open tools, both 130 um wider than first drawn and both repaired by one flow:

| | Route, load, slew and hold violations, slow and typical | Period, slow | Standard cells | Wire | pJ a multiply-add, 16 and 2 vectors a tile |
|---|---:|---:|---:|---:|---:|
| Today's ports, 8 rows loaded | 0 | 6.32 ns | 0.597 mm2 | 5.05 m | 2.41, 3.94 |
| **Twice the ports and 16 rows loaded** | **0** | **6.28 ns** | 0.654, 9.7% more | 6.44, 27% more | 2.28, **4.66** |

The two periods are equal within the scatter of our runs. What the change costs is the loader's registers and their clock: with 2 vectors a tile, near what many experts have, a product takes 18% more energy. The doubled ports alone, with the old loader, cost 3% there (4.06 pJ against 3.93 in the same flow, at a margin that left 19 pins over their limits) and save 12% with 16 vectors. At the fast library 22 paths miss hold by 26 ps at most, and 2 in today's array.
In the first floorplan the doubled ports failed, by 316 tracks: they need the wider block. At 16 columns, in one shape and by the same flow, today's array is clean at 6.29 ns and the changed one takes 6.36, 1.1% longer, with 11 hold misses left, 22 ps at worst. The signal that starts the loader crosses every column without a register: as laid out it would miss the clock from about 26 columns in the changed array and 45 in today's (estimate), and registers every 16 columns, some 150 flip-flops, would mend it ([array_width.md](array_width.md)). **Not laid out: any array of 64 columns; BF16 is under way.** Read the gains below as those of a design whose slice closes, not of a chip that does. Pages: [array_layout_d.md](array_layout_d.md), [array_layout.md](array_layout.md).
The layout also showed registers that the engine leaves out: they add 8 mm2 to the base and to the best split, 829 and 788 mm2, and change no speed.
**Its refresh buffer is too small.** The best split needs 640 to 768 KiB where it has 256; that is 28 to 38 mm2 more, an estimate, and still fits: [hbm_replay.md](hbm_replay.md).

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## The answer

**No chip here was ever built, so no one can say how large the model's error on each is. The counts below are given for three sizes of an error that each side has of its own and that never cancels ([comparison_error.md](comparison_error.md)). They are shares of assumed scenarios, not chances.** At x1.29, the size that machines for sale needed, the best split over the base keeps its order in 88 of 100. Until the evening of 26 December this page gave one verdict without that error; the best split over the base read 100 of 100 and now reads 92 at the largest size.

<!-- table:verdicts -->

| Of 100 assumed scenarios, how many keep the order | B / A | x1.04 a side | x1.10 | x1.22 |
|---|---:|---:|---:|---:|
| The best split over the base: tokens/s | 1.608 | 99 | 99 | 92 |
| The best split over the base: joules, never idle | 0.753 | 98 | 91 | 76 |
| The best split over the base: joules, same traffic | 0.961 | 67 | 58 | 53 |
| Ports over the base: tokens/s | 1.196 | 99 | 88 | 72 |
| Ports over the base: joules, never idle | 0.910 | 85 | 69 | 59 |
| Ports over the base: joules, same traffic | 1.001 | 52 | 51 | 51 |
| 128x64 over the base: tokens/s | 1.149 | 94 | 80 | 67 |
| 128x64 over the base: joules, never idle | 0.929 | 75 | 63 | 56 |
| 128x64 over the base: joules, same traffic | 1.000 | 48 | 49 | 48 |
| Ports over 128x64: tokens/s | 1.041 | 67 | 59 | 55 |
| Ports over 128x64: joules, never idle | 0.980 | 56 | 52 | 51 |
| Ports over 128x64: joules, same traffic | 1.000 | 51 | 51 | 50 |
| The best split over 128x64: tokens/s | 1.399 | 98 | 94 | 83 |
| The best split over 128x64: joules, never idle | 0.811 | 94 | 83 | 71 |
| The best split over 128x64: joules, same traffic | 0.958 | 68 | 59 | 55 |

<!-- end -->

The headline was: eight 64x64 arrays loaded 8 rows a clock become four 128x64 arrays loaded 16, and Qwen4-35B-A3B at 16 users runs 1.149 times as fast.

**0. It is a gain over our earlier chip.** Ten plain arrays with their ports fit the same die today, and against them the best split gains 1.2 on the hybrid model and nothing on Qwen3-8B ([split_by_scale.md](split_by_scale.md)). Under a power cap of 45 to 55 W it serves the least or nearly so, and below 0.32 requests a second a chip the choice hardly matters ([chip_choice_traffic.md](chip_choice_traffic.md)).

**1. The number reproduces. Its reason was wrong.** The gain belongs to the ports of the local SRAM, not to the height of the array. The 2 MiB of local SRAM are 512 macros of 4 KiB, and the chip reads or writes 256 of them a clock.
Use all 512 and keep the 64x64 arrays and the old loader, and the same model gains 1.20. The same holds on the two dense models, with both mappers.

**2. Ports against the tall array is a tie at 16 users, not a win** (67, 59 and 55 of 100 assumed scenarios keep the order at x1.04, x1.10 and x1.22). The case for ports is that they need no new array, and that they need fewer separate sums for each block: with two, the tall array loses 27% on Qwen3-8B and the ports design under 1%. On the hybrid model both lose 7 to 8%.

**3. At the engine's area the best split keeps the eight old arrays.** All 512 ports in use, 16 rows loaded a clock, 2.5 times the vector lanes, and 2 MiB of shared SRAM where there were 16: **491 tokens/s against 305.6, 1.61 times, in 780 mm2.** The two mappers agree within 1.2%. On Qwen3-8B the same chip gains 1.52 and on Muse Glimmer 1.56, nearly all of it from the ports and the loader.
**With the refresh buffer and the registers each chip needs, it is 510 against 312, 1.63 times, in 826 mm2** ([the_chip.md](the_chip.md)). The base then has to give up 2 of its 16 MiB of shared SRAM to fit.

**4. At the same traffic no split saves energy in 95 of 100 scenarios, at any size.** The best split takes 25% less a token when it is never idle, which keeps the order in 98, 91 and 76 of 100, and 4% less when both chips serve the same traffic, in 67, 58 and 53. **With the arrays' energy as laid out in place of the engine's, the 4% less becomes about 3% more** (estimate from layout, [the_chip.md](the_chip.md)), and that is not settled either. The case for the split is speed. Most of the 25% is standby spread over more tokens. Changes that add the faster loader reach 5 to 7% on the hybrid model, in at most 82 of 100 scenarios.

**5. It turns round** in favour of the tall array if fewer than 63% of the added ports can be used (82% for Qwen3-8B). The ports alone keep their lead over the base in 95 of 100 scenarios only at x1.04, and there until on-die times are between 5 and 10% longer than modelled; the whole split does up to 20% longer at x1.04, up to 10% at x1.10, and at x1.22 not even as modelled. And Muse Glimmer at 16 users and more wants the lanes' area for arrays, 128 rows high. See [the conditions](#where-the-recommendation-turns-round).

## The equation

A tile of $R$ rows and $C$ columns serving $M$ tokens holds one of $A$ arrays for

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8\,C M A}{P}\right)\ \text{clocks}$$

with $r$ rows of weights loaded a clock and $P$ bytes a clock from the local SRAM. Every tile reads and writes a 4-byte sum for each column and token: that is the 8. With 32,768 multipliers and 2,048 bytes a clock the last term is $128M/R$.

| Design | Dense product, $M = 16$ | One expert, $M = 1$ or 2 |
|---|---:|---:|
| 64x64, 8 rows, 2,048 bytes | max(16, 8, **32**) = 32 | max(2, **8**, 4) = 8 |
| 64x64, 8 rows, **4,096 bytes** | max(**16**, 8, 16) = 16 | 8 |
| **128x64**, 16 rows, 2,048 bytes | max(**16**, 8, 16) = 16 | 8 |
| 128x64, 8 rows, 2,048 bytes | 16 | max(2, **16**, 2) = 16 |
| 64x64, **16 rows**, 4,096 bytes | 16 | **4** |

Doubling the rows and doubling the ports remove the same term. Only the loader helps an expert.

## Where the area goes

<!-- table:areas -->

| mm2 | Arrays | of which loader | Lanes | Local SRAM | Shared SRAM | HBM controllers | Used of 840 | Local ports, bytes a clock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 490 | 19 | 68 | 25 | 196 | 42 | 821 | 2,048 |
| ports | 490 | 19 | 68 | 25 | 196 | 42 | 821 | 4,096 |
| tall | 493 | 24 | 68 | 25 | 196 | 42 | 824 | 2,048 |
| loader | 518 | 47 | 68 | 25 | 184 | 42 | 837 | 2,048 |
| 2 shared SRAM to 2 MiB | 490 | 19 | 68 | 25 | 25 | 42 | 649 | 4,096 |
| 3 loader, 16 rows | 518 | 47 | 68 | 25 | 25 | 42 | 677 | 4,096 |
| 4 lanes x2.5 | 518 | 47 | 171 | 25 | 25 | 42 | 780 | 4,096 |
| 5 local SRAM to 4 MiB | 518 | 47 | 171 | 49 | 25 | 42 | 805 | 4,096 |
| 6 its ports too | 518 | 47 | 171 | 49 | 25 | 42 | 805 | 8,192 |
| 8 of 128x32, 32 rows, lanes x2.5 | 529 | 52 | 171 | 49 | 25 | 42 | 815 | 8,192 |
| 8 of 128x32, 32 rows, lanes x1.5 | 529 | 52 | 103 | 49 | 25 | 42 | 747 | 8,192 |
| 5 of 128x64, 32 rows, lanes x0.75 | 664 | 83 | 51 | 24 | 24 | 42 | 806 | 4,080 |
| 10 of 128x32, 16 rows | 612 | 21 | 68 | 49 | 25 | 42 | 796 | 8,192 |
| five tall + ports + 1.5 lanes | 611 | 30 | 103 | 24 | 24 | 42 | 805 | 4,080 |

<!-- end -->

"Of which loader" is the write path and its delay registers, an analytical estimate, inside the arrays' figure.

## One change at a time

Times as fast as the base, AccelForge / analytic mapper. The mark says how large an error of its own each side may have while at least 95 of 100 assumed scenarios keep the order: no mark, x1.22 and so all three sizes; `b`, x1.10; `a`, x1.04; `=`, not even that; `same`, the engine gives both one number and there is no verdict. It is a share of assumed scenarios, not a confidence. The marks mean the same in every table below.

<!-- table:path -->

| Split | Qwen4-35B-A3B, 16 | Qwen3-8B, 16 | Muse Glimmer, 16 |
|---|---:|---:|---:|
| base | 305.6 / 300.5 | 261.0 / 225.9 | 102.8 / 83.0 |
| 1 ports | 1.20a / 1.21a | 1.28a / 1.54b | 1.52b / 1.84 |
| 2 shared SRAM to 2 MiB | 1.20a / 1.21a | 1.28a / 1.54b | 1.52b / 1.84 |
| 3 loader, 16 rows | 1.34a / 1.35b | 1.50b / 1.66b | 1.52b / 1.84 |
| 4 lanes x2.5 | 1.61b / 1.62b | 1.52b / 1.81 | 1.56b / 1.96 |
| 5 local SRAM to 4 MiB | 1.61b / 1.62b | 1.60b / 1.81 | 1.59b / 1.96 |
| 6 its ports too | 1.65b / 1.68b | 1.63b / 1.93 | 1.64b / 2.15 |
| full, old ports | 1.27a / 1.27a | 1.03= / 1.11= | 1.02= / 1.03= |
| full, old loader | 1.44b / 1.46b | 1.42b / 1.76 | 1.64b / 2.15 |
| full, old lanes | 1.37b / 1.40b | 1.61b / 1.75 | 1.59b / 2.01 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.68b / 1.73b | 1.56b / 1.93 | 1.57b / 2.15 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.54b / 1.58b | 1.55b / 1.84 | 1.55b / 2.09 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.27a / 1.31a | 1.60b / 1.84 | 1.68b / 2.31 |
| 10 of 128x32, 16 rows | 1.39b / 1.43b | 1.47b / 1.90 | 1.76 / 2.43 |

<!-- end -->

"Full" is row 6. The three rows after it take one change back. Without the ports almost nothing is left on the dense models.

**What each change took off the step, Qwen4-35B-A3B, 16 users:**

<!-- table:steps -->

| ms saved by | experts | attention | mixing of residual streams | recurrent state, on lanes | dense products | the rest, on lanes | in all | tokens/s after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 ports | 0.00 | 2.61 | 0.44 | 0.00 | 5.53 | 0.00 | 8.58 | 365.6 |
| 2 shared SRAM to 2 MiB | 0.00 | 0.00 | 0.00 | -0.00 | 0.00 | 0.01 | 0.01 | 365.6 |
| 3 loader, 16 rows | 4.68 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 4.74 | 410.1 |
| 4 lanes x2.5 | 0.00 | 0.57 | 0.00 | 4.15 | 0.09 | 1.64 | 6.45 | 491.3 |
| 5 local SRAM to 4 MiB | -0.00 | -0.00 | 0.00 | 0.00 | -0.00 | 0.00 | -0.00 | 491.3 |
| 6 its ports too | 0.00 | 0.86 | 0.00 | 0.00 | 0.02 | 0.00 | 0.87 | 504.9 |

<!-- end -->

- **Ports** remove the wait for partial sums: `lm_head` and the recurrent projections, and most of attention, whose keys, values and scores pass the same ports.
- **The loader** shortens experts only. They go from 8 clocks a tile to the bus's 6, not to 4: the controller bus binds next.
- **Lanes** shorten the recurrent state and the norms.
- **Local capacity** does nothing here, and **shared SRAM** did nothing to begin with: 14 of its 16 MiB are 171 mm2 that decode does not use.

**The same for Qwen3-8B:**

<!-- table:steps_dense -->

| ms saved by | experts | attention | mixing of residual streams | recurrent state, on lanes | dense products | the rest, on lanes | in all | tokens/s after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 ports | 0.00 | 2.69 | 0.00 | 0.00 | 10.77 | 0.00 | 13.45 | 334.3 |
| 2 shared SRAM to 2 MiB | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 334.3 |
| 3 loader, 16 rows | 0.00 | 6.91 | 0.00 | 0.00 | 0.08 | 0.00 | 6.99 | 391.5 |
| 4 lanes x2.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.45 | 0.45 | 395.8 |
| 5 local SRAM to 4 MiB | 0.00 | 2.01 | 0.00 | 0.00 | 0.00 | 0.00 | 2.01 | 416.5 |
| 6 its ports too | 0.00 | 0.82 | 0.00 | 0.00 | 0.00 | 0.00 | 0.82 | 425.6 |

<!-- end -->

## The negative controls

<!-- table:controls -->

| Split | Qwen4-35B-A3B, 16 | Qwen3-8B, 16 | Muse Glimmer, 16 |
|---|---:|---:|---:|
| base | 305.6 / 300.5 | 261.0 / 225.9 | 102.8 / 83.0 |
| ports | 1.20a / 1.21a | 1.28a / 1.54b | 1.52b / 1.84 |
| loader | 1.10= / 1.10= | 1.04= / 1.05= | 1.00= / 1.00= |
| tall, old loader | 0.82a / 0.84a | 0.96= / 1.14= | 1.37b / 1.70 |
| tall | 1.15= / 1.16a | 1.25a / 1.46b | 1.39b / 1.70 |
| tall + ports | 1.21a / 1.25a | 1.25a / 1.61b | 1.45b / 2.01 |
| less shared | 1.00= / 1.00= | 1.00= / 1.00= | 1.00= / 1.00= |
| more local | 1.00= / 1.00= | 1.01= / 1.00= | 1.00= / 1.00= |
| more local + its ports | 1.22a / 1.24a | 1.41b / 1.62b | 1.59b / 2.01 |
| more arrays | 1.09= / 1.09= | 0.77b / 1.05= | 0.77b / 1.00= |
| more arrays + ports | 1.34a / 1.35a | 1.19a / 1.65b | 1.28b / 1.87 |
| more lanes | 1.11= / 1.11= | 1.01= / 1.04= | 1.01= / 1.03= |
| five tall | 1.25a / 1.26a | 1.43b / 1.53b | 1.60b / 1.70 |
| ports + lanes | 1.36b / 1.37b | 1.29a / 1.64b | 1.55b / 1.94 |
| ports + 10 arrays + 1.5 lanes | 1.43b / 1.44b | 1.12= / 1.71 | 1.21a / 1.93 |
| five tall + ports + 1.5 lanes | 1.51b / 1.56b | 1.51b / 2.01 | 1.73 / 2.54 |
| more arrays, a region each | 1.08= / 1.09= | 0.99= / 1.04= | 0.97= / 0.99= |
| more arrays + ports, a region each | 1.33a / 1.34a | 1.44b / 1.64b | 1.53b / 1.85 |
| ports + 10 arrays + 1.5 lanes, a region each | 1.43b / 1.44b | 1.41b / 1.70 | 1.53b / 1.92 |

<!-- end -->

- **128 rows with the old loader is slower than the base on the hybrid model: 252.0 tokens/s against 305.6.** The audit's figure, to the digit. Experts take 38 ms, not 20.
- **More arrays with the old ports gain nothing on the dense models.** With eleven arrays on eight regions of SRAM they lose a quarter under AccelForge, because an array reaches one region only. One region an array removes the loss, not the ceiling.
- **More local SRAM with the old arrays gains nothing** until its ports are used.

## Which split for which work

| Work | Split | Against the base, AccelForge | Why |
|---|---|---:|---|
| Qwen4-35B-A3B, 1 to 64 users, and prompts | 8 of 64x64, all ports, 16 rows, lanes x2.5 | 1.29, 1.61, 1.74; prompt 1.39 | Every term binds somewhere: sums, experts, recurrent state |
| The same, 64 users only | 8 of 128x32, 32 rows, 4 MiB with all ports, lanes x2.5 | 1.88 | Attention is 3.3 ms shorter from the wider ports, and the mixing of the residual streams 3.9 ms from the height. 8% over the row above, kept in 89, 72 and 61 of 100 scenarios; tied with it at one user |
| Qwen3-8B | 8 of 64x64, all ports, 16 rows, lanes as they were | 1.47, 1.50, 1.54 | Lanes add 1 to 2%. This chip is 677 mm2 |
| Muse Glimmer, 16 and 64 users | 10 of 128x32, 16 rows, 4 MiB with all ports | 1.76, 1.88 | Nearly all dense products: more multipliers, fed. 13 and 15% over the first row, kept in 94, 82 and 68 of 100 scenarios and in 95, 85 and 71; 20% behind it at one user |

If one chip has to serve all three in decode, the first row is within 9% of the best split tried at every point but Muse Glimmer at 16 users and more (AccelForge).

<!-- table:users -->

| Split | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 16 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 113.7 / 113.5 | 305.6 / 300.5 | 374.9 / 367.0 | 64.3 / 72.5 | 261.0 / 225.9 | 269.4 / 226.3 | 20.8 / 22.8 | 102.8 / 83.0 | 103.4 / 83.1 |
| ports | 1.02= / 1.02= | 1.20a / 1.21a | 1.26a / 1.27a | 1.02= / 1.00 same | 1.28a / 1.54b | 1.32a / 1.54b | 1.00= / 1.00 same | 1.52b / 1.84 | 1.58b / 1.84 |
| loader | 1.20= / 1.20= | 1.10= / 1.10= | 1.06= / 1.06= | 1.45a / 1.33= | 1.04= / 1.05= | 1.01= / 1.05= | 1.38= / 1.28= | 1.00= / 1.00= | 1.00= / 1.00= |
| tall, old loader | 0.65b / 0.68b | 0.82a / 0.84a | 0.95= / 0.95= | 0.50 / 0.55 | 0.96= / 1.14= | 1.01= / 1.14= | 0.53 / 0.55 | 1.37b / 1.70 | 1.49b / 1.70 |
| tall | 1.00= / 1.04= | 1.15= / 1.16a | 1.21a / 1.21a | 0.85a / 1.01= | 1.25a / 1.46b | 1.32a / 1.46b | 0.91= / 1.00= | 1.39b / 1.70 | 1.50b / 1.70 |
| tall + ports | 1.01= / 1.06= | 1.21a / 1.25a | 1.30a / 1.34b | 0.85a / 1.01= | 1.25a / 1.61b | 1.32a / 1.62b | 0.91= / 1.00= | 1.45b / 2.01 | 1.56b / 2.03 |
| five tall + ports + 1.5 lanes | 1.09= / 1.19= | 1.51b / 1.56b | 1.65b / 1.70b | 1.02= / 1.20= | 1.51b / 2.01 | 1.61b / 2.03 | 1.09= / 1.21= | 1.73 / 2.54 | 1.87 / 2.56 |
| 1 ports | 1.02= / 1.02= | 1.20a / 1.21a | 1.26a / 1.27a | 1.02= / 1.00 same | 1.28a / 1.54b | 1.32a / 1.54b | 1.00= / 1.00 same | 1.52b / 1.84 | 1.58b / 1.84 |
| 2 shared SRAM to 2 MiB | 1.02= / 1.02= | 1.20a / 1.21a | 1.26a / 1.27a | 1.03= / 1.00= | 1.28a / 1.54b | 1.32a / 1.54b | 1.00= / 1.00= | 1.52b / 1.84 | 1.58b / 1.84 |
| 3 loader, 16 rows | 1.23= / 1.23= | 1.34a / 1.35b | 1.36b / 1.37b | 1.47a / 1.31= | 1.50b / 1.66b | 1.54b / 1.66b | 1.38= / 1.28= | 1.52b / 1.84 | 1.58b / 1.84 |
| 4 lanes x2.5 | 1.29a / 1.30a | 1.61b / 1.62b | 1.74 / 1.74 | 1.47a / 1.31= | 1.52b / 1.81 | 1.57b / 1.81 | 1.38= / 1.29= | 1.56b / 1.96 | 1.64b / 1.96 |
| 5 local SRAM to 4 MiB | 1.29a / 1.30a | 1.61b / 1.62b | 1.74 / 1.74 | 1.47a / 1.31= | 1.60b / 1.81 | 1.64b / 1.81 | 1.38= / 1.29= | 1.59b / 1.96 | 1.65b / 1.96 |
| 6 its ports too | 1.30a / 1.30a | 1.65b / 1.68b | 1.80 / 1.84 | 1.49a / 1.31= | 1.63b / 1.93 | 1.68b / 1.93 | 1.39= / 1.29= | 1.64b / 2.15 | 1.70 / 2.16 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.26= / 1.30a | 1.68b / 1.73b | 1.88 / 1.94 | 1.28a / 1.31= | 1.56b / 1.93 | 1.66b / 1.93 | 1.30= / 1.29= | 1.57b / 2.15 | 1.68 / 2.17 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.23= / 1.27a | 1.54b / 1.58b | 1.66b / 1.71 | 1.27a / 1.31= | 1.55b / 1.84 | 1.65b / 1.85 | 1.30= / 1.28= | 1.55b / 2.09 | 1.65b / 2.10 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.17= / 1.24= | 1.27a / 1.31a | 1.30a / 1.33a | 1.26= / 1.33= | 1.60b / 1.84 | 1.71b / 1.85 | 1.38= / 1.29= | 1.68b / 2.31 | 1.82 / 2.35 |
| 10 of 128x32, 16 rows | 1.03= / 1.10= | 1.39b / 1.43b | 1.48b / 1.53b | 1.07= / 1.16= | 1.47b / 1.90 | 1.51b / 1.92 | 1.10= / 1.20= | 1.76 / 2.43 | 1.88 / 2.45 |

<!-- end -->

**Against the 128x64 chip:**

<!-- table:against_tall -->

| Split | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 16 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tall | 113.5 / 118.6 | 351.2 / 348.6 | 453.9 / 445.4 | 54.5 / 73.3 | 326.7 / 329.0 | 355.6 / 330.3 | 18.9 / 22.9 | 143.3 / 141.0 | 155.2 / 141.5 |
| ports | 1.02= / 0.97= | 1.04= / 1.04= | 1.04= / 1.05= | 1.21a / 0.99= | 1.02= / 1.06= | 1.00= / 1.05= | 1.11= / 1.00= | 1.09= / 1.08= | 1.05= / 1.08= |
| tall + ports | 1.01= / 1.01= | 1.06= / 1.08= | 1.07= / 1.11= | 1.00 same / 1.00 same | 1.00 same / 1.11= | 1.00 same / 1.11= | 1.01= / 1.00 same | 1.04= / 1.19= | 1.04= / 1.19= |
| 3 loader, 16 rows | 1.23= / 1.18= | 1.17= / 1.16= | 1.12= / 1.13= | 1.73b / 1.30= | 1.20= / 1.14= | 1.17= / 1.13= | 1.52= / 1.28= | 1.09= / 1.08= | 1.06= / 1.08= |
| 4 lanes x2.5 | 1.30= / 1.24= | 1.40a / 1.39a | 1.43b / 1.44b | 1.73b / 1.30= | 1.21a / 1.25a | 1.19= / 1.24a | 1.52= / 1.29= | 1.12= / 1.15= | 1.09= / 1.15= |

<!-- end -->

- At one user the loader is the change that counts. A tile then serves one token and waits $R/r$ clocks.
- At one user the mappers disagree about the tall array on the dense models. AccelForge's own plan is slower there than the analytic one, so that row is a statement about its plans as much as about the chip.

**One forward pass**, a prompt of 4,096 tokens (a training pass of two of the three models does not fit in two stacks). The dense models were run with the analytic mapper only.

<!-- table:forward -->

| Split | Qwen4-35B-A3B, prefill | Qwen3-8B, prefill | Muse Glimmer, prefill |
|---|---:|---:|---:|
| base | 987.2 / 650.3 | - / 297.4 | - / 89.9 |
| ports | 1.13a / 1.51b | - / 1.78 | - / 1.88 |
| loader | 0.72b / 1.00= | - / 1.00= | - / 1.00= |
| tall, old loader | 1.12= / 1.54b | - / 1.65b | - / 1.73 |
| tall | 1.13= / 1.54b | - / 1.65b | - / 1.73 |
| tall + ports | 1.13= / 1.67b | - / 1.92 | - / 2.09 |
| more lanes | 1.15a / 1.09= | - / 1.04= | - / 1.02= |
| less shared | 1.00= / 1.00= | - / 1.00= | - / 1.00 same |
| five tall + ports + 1.5 lanes | 1.46b / 2.10 | - / 2.41 | - / 2.61 |
| 2 shared SRAM to 2 MiB | 1.13a / 1.51b | - / 1.78 | - / 1.88 |
| 3 loader, 16 rows | 1.13= / 1.51b | - / 1.78 | - / 1.88 |
| 4 lanes x2.5 | 1.39b / 1.80 | - / 1.93 | - / 1.97 |
| 5 local SRAM to 4 MiB | 1.39b / 1.80 | - / 1.93 | - / 1.97 |
| 6 its ports too | 1.39b / 1.88 | - / 2.10 | - / 2.18 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.38b / 2.03 | - / 2.10 | - / 2.20 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.26a / 1.86 | - / 2.02 | - / 2.15 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.15= / 1.68b | - / 2.16 | - / 2.44 |
| 10 of 128x32, 16 rows | 1.29b / 1.87 | - / 2.28 | - / 2.52 |

<!-- end -->

- Ports are worth less to the hybrid model with AccelForge, which keeps the sums of a long prompt in the shared SRAM. The loader is worth nothing.
- **The 0.72 in the loader's row is the engine's planning, not the loader.** The planner fills the shared SRAM with recurrent state before it looks for room for sums. At 15 MiB that leaves 496 bytes and the sums go to the local SRAM, at half the ports; at 16, 14, 8 and 2 MiB there is room. AccelForge, Qwen4-35B-A3B, one prompt:

<!-- table:odd -->

| Shared SRAM | 16 MiB | 15 | 15, 16 rows | 14, 16 rows | 8, 16 rows | 2 |
|---|---:|---:|---:|---:|---:|---:|
| tokens/s | 987 | 707 | 707 | 987 | 987 | 987 |

<!-- end -->

The chip proposed in [one_corner.md](one_corner.md) has 15 MiB. Its decode figures are not touched by this; a prompt on it would be.

## Operation by operation

<!-- table:ledger -->

| ms of a step | experts | attention | mixing of residual streams | recurrent state, on lanes | dense products | the rest, on lanes | step | tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 20.14 | 6.37 | 3.11 | 6.95 | 12.26 | 3.52 | 52.35 | 305.6 |
| ports | 20.14 | 3.75 | 2.68 | 6.95 | 6.72 | 3.52 | 43.77 | 365.6 |
| tall | 20.20 | 6.02 | 1.88 | 6.95 | 6.99 | 3.52 | 45.56 | 351.2 |
| tall, old loader | 37.95 | 6.14 | 1.88 | 6.95 | 7.05 | 3.52 | 63.49 | 252.0 |
| 3 loader, 16 rows | 15.46 | 3.70 | 2.68 | 6.95 | 6.72 | 3.51 | 39.02 | 410.1 |
| 4 lanes x2.5 | 15.46 | 3.12 | 2.68 | 2.79 | 6.63 | 1.88 | 32.56 | 491.3 |
| 5 local SRAM to 4 MiB | 15.46 | 3.12 | 2.68 | 2.79 | 6.63 | 1.88 | 32.56 | 491.3 |
| 6 its ports too | 15.46 | 2.27 | 2.68 | 2.79 | 6.61 | 1.88 | 31.69 | 504.9 |
| 8 of 128x32, 32 rows, lanes x2.5 | 15.46 | 2.33 | 1.83 | 2.79 | 6.81 | 1.88 | 31.11 | 514.3 |
| 8 of 128x32, 32 rows, lanes x1.5 | 15.46 | 2.58 | 1.83 | 4.64 | 6.85 | 2.61 | 33.98 | 470.9 |
| 5 of 128x64, 32 rows, lanes x0.75 | 15.46 | 3.92 | 1.79 | 9.26 | 6.03 | 4.63 | 41.08 | 389.5 |
| 10 of 128x32, 16 rows | 16.54 | 2.77 | 1.74 | 6.95 | 5.98 | 3.66 | 37.63 | 425.2 |

<!-- end -->

## Energy

AccelForge. First a chip that is never idle, then both chips doing the same work at the same times ([two energies](../COMPARE.md#two-energies)). The first row is mJ a token.

<!-- table:energy -->

| mJ a token: busy, same traffic | Qwen4-35B-A3B, 16 | Qwen3-8B, 16 | Muse Glimmer, 16 |
|---|---:|---:|---:|
| base | 186.8 | 241.2 | 541.4 |
| ports | 0.910=, 1.001= | 0.892=, 1.006= | 0.823a, 1.022= |
| loader | 0.898=, 0.946= | 0.942=, 0.962= | 1.012=, 1.013= |
| tall, old loader | 1.223a, 1.096= | 1.095=, 1.073= | 0.866=, 1.023= |
| tall | 0.929=, 1.000= | 0.923=, 1.027= | 0.868=, 1.033= |
| less shared | 0.981=, 0.981= | 0.979=, 0.980= | 0.976=, 0.976= |
| more arrays + ports, a region each | 0.870=, 1.006= | 0.853=, 1.009= | 0.817a, 1.014= |
| 2 shared SRAM to 2 MiB | 0.894=, 0.982= | 0.878=, 0.988= | 0.809a, 1.002= |
| 3 loader, 16 rows | 0.795a, 0.928= | 0.802a, 0.970= | 0.835=, 1.031= |
| 4 lanes x2.5 | 0.753a, 0.961= | 0.815a, 0.993= | 0.846=, 1.058= |
| 5 local SRAM to 4 MiB | 0.756a, 0.965= | 0.788a, 0.983= | 0.815a, 1.035= |
| 6 its ports too | 0.746a, 0.965= | 0.774a, 0.976= | 0.801a, 1.033= |
| 8 of 128x32, 32 rows, lanes x2.5 | 0.733a, 0.957= | 0.813=, 1.001= | 0.812a, 1.028= |
| 8 of 128x32, 32 rows, lanes x1.5 | 0.748a, 0.937= | 0.804a, 0.985= | 0.813a, 1.020= |
| 5 of 128x64, 32 rows, lanes x0.75 | 0.820=, 0.932= | 0.832=, 1.027= | 0.817a, 1.055= |
| 10 of 128x32, 16 rows | 0.834=, 0.987= | 0.839=, 1.002= | 0.768a, 1.019= |

<!-- end -->

At the same traffic no split keeps its order in 95 of 100 scenarios, at any size. Closest is a loss: the tall array with the old loader on the hybrid model, 87, 72 and 61. The splits with the faster loader and up to 1.5 times the lanes save 5 to 7% there, in at most 82. On Muse Glimmer 2.5 times the lanes cost 6%, in at most 78.

## Are the ports real?

**In RTL, yes, for INT8 products.** The best split's own array, 16 rows loaded and two accesses, gives 65,536 sums with none wrong. The runs of the table have the old loader. The array of [array_rtl.md](array_rtl.md) with two accesses to a column of sums a clock, which had not been run on 64 rows. 524,288 sums checked over all runs, none wrong, and no read and write met at a macro. Predicted 8,500 clocks for the new row.

<!-- table:rtl -->

| RTL, clocks for one array's share | Dense, 2,048 x 8,192, 16 tokens | Expert products |
|---|---:|---:|
| 64x64, one access a column of sums (base) | 16,700 | 84,765 |
| 64x64, two accesses (ports) | 8,460 | 84,765 |
| 128x64, two accesses, half as many arrays (tall) | 8,604 | 85,134 |

<!-- end -->

**In area, the engine charges nothing for them.** It takes the wires to run over the macros. By hand, one track a wire at metal 6's 0.28 um over the engine's own wire length:

<!-- table:wires -->

| Local SRAM | Ports added | Wires added | Length, mm | Tracks, mm2 | Tracks of one metal layer over the SRAM, all ports |
|---|---:|---:|---:|---:|---:|
| 2 MiB, 512 ports | 256 | 20,224 | 1.75 | 10 | 81% |
| 4 MiB, 1024 ports | 768 | 61,440 | 2.48 | 43 | 116% |

<!-- end -->

So 512 ports fill most of one layer over the SRAM, and if they had to have their own area they would still fit. 1,024 ports would not. That is why row 4 is the recommendation and rows 5 and 6 are not, for the 3% they add.

**In layout, yes, for a slice:** 8 columns, INT8, at the top of this page. **Not covered:** BF16 sums at these ports, attention's keys and values sharing them, and 64 columns.

**How many sums a block needs,** tokens/s at 16 users:

<!-- table:sums -->

| Sums a block | Qwen4-35B-A3B: base | Qwen4-35B-A3B: ports | Qwen4-35B-A3B: tall | Qwen3-8B: base | Qwen3-8B: ports | Qwen3-8B: tall |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 258.8 | 297.7 | 290.1 | 193.2 | 221.8 | 147.3 |
| 2 | 286.7 | 338.3 | 323.8 | 260.3 | 332.8 | 240.0 |
| as many as pay, up to 8 | 305.6 | 365.6 | 351.2 | 261.0 | 334.3 | 326.7 |

<!-- end -->

## Where the recommendation turns round

**If the added ports cannot all be used.** Tokens/s with a part of them:

<!-- table:limits -->

| Local ports, bytes a clock | Qwen4-35B-A3B, 16 | Qwen3-8B, 16 |
|---|---:|---:|
| 2,048 | 305.6 | 261.0 |
| 2,560 | 327.8 | 294.4 |
| 3,072 | 344.4 | 310.7 |
| 3,584 | 357.0 | 323.5 |
| 4,096 | 365.6 | 334.3 |
| 2,048 (128x64) | 351.2 | 326.7 |

<!-- end -->

<!-- table:breakeven -->

The ports design is as fast as the 128x64 chip with **63% of the added ports on Qwen4-35B-A3B and 82% on Qwen3-8B**, straight between the rows.

<!-- end -->

**If on-die times are longer than modelled.** The audit's stress test, on the paired draws. The second-named design is the reference and stays as modelled.

<!-- table:stress -->

| Of 100 scenarios, how many keep the order in speed, at x1.04 / x1.10 / x1.22 | 0% longer | 5% | 10% | 15% | 20% |
|---|---:|---:|---:|---:|---:|
| tall over base, accelforge | 94 / 80 / 67 | 85 / 71 / 61 | 68 / 60 / 55 | 48 / 48 / 49 | 29 / 37 / 43 |
| ports over base, accelforge | 99 / 88 / 72 | 97 / 80 / 66 | 88 / 71 / 60 | 70 / 60 / 55 | 47 / 48 / 49 |
| ports over tall, accelforge | 67 / 59 / 55 | 44 / 46 / 48 | 24 / 33 / 41 | 10 / 24 / 35 | 3 / 16 / 30 |
| 4 lanes x2.5 over base, accelforge | 99 / 99 / 92 | 99 / 98 / 89 | 99 / 96 / 87 | 98 / 94 / 84 | 97 / 92 / 81 |
| 4 lanes x2.5 over tall, accelforge | 98 / 94 / 83 | 96 / 91 / 80 | 93 / 87 / 76 | 88 / 82 / 72 | 82 / 77 / 68 |

<!-- end -->

The audit's own two rows were reproduced before each side had an error of its own: 99, 95, 83, 58 and 30% here for the tall array with the analytic mapper, 99, 95, 83, 58 and 29% there. The rows above cannot be set beside them any more.

**If the corner is the library's.** 6.8 ns, dot-product tiles, every cost of [one_corner.md](one_corner.md) paid:

<!-- table:corner -->

| Split | Qwen4-35B-A3B, 16 |
|---|---:|
| library corner: base | 273.9 / 268.9 |
| library corner: ports | 1.20a / 1.21a |
| library corner: tall | 1.16a / 1.17a |

<!-- end -->

**If the work is dense.** Every split against the recommended one:

<!-- table:against_best -->

| Split | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 16 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 lanes x2.5 | 147.1 / 147.0 | 491.3 / 485.7 | 651.3 / 639.5 | 94.4 / 95.2 | 395.8 / 409.8 | 424.0 / 410.5 | 28.8 / 29.4 | 160.4 / 162.3 | 169.2 / 162.8 |
| 3 loader, 16 rows | 0.95= / 0.95= | 0.83a / 0.84a | 0.78a / 0.79a | 1.00= / 1.00= | 0.99= / 0.91a | 0.98= / 0.91a | 1.00= / 0.99= | 0.98= / 0.94= | 0.97= / 0.94= |
| 6 its ports too | 1.00= / 1.00= | 1.03= / 1.04= | 1.04= / 1.06= | 1.02= / 1.00 same | 1.08= / 1.06= | 1.07= / 1.07= | 1.00= / 1.00= | 1.05= / 1.10= | 1.04= / 1.10= |
| 8 of 128x32, 32 rows, lanes x2.5 | 0.97= / 1.01= | 1.05= / 1.07= | 1.08= / 1.11= | 0.87= / 1.00= | 1.03= / 1.06= | 1.06= / 1.07= | 0.94= / 1.00= | 1.01= / 1.10= | 1.03= / 1.11= |
| 8 of 128x32, 32 rows, lanes x1.5 | 0.95= / 0.98= | 0.96= / 0.98= | 0.95= / 0.98= | 0.87= / 1.00= | 1.02= / 1.02= | 1.05= / 1.02= | 0.94= / 1.00= | 0.99= / 1.07= | 1.01= / 1.07= |
| 5 of 128x64, 32 rows, lanes x0.75 | 0.90= / 0.96= | 0.79= / 0.81= | 0.75a / 0.77= | 0.86= / 1.01= | 1.05= / 1.01= | 1.09= / 1.02= | 1.00= / 1.00= | 1.08= / 1.18= | 1.12= / 1.20= |
| 10 of 128x32, 16 rows | 0.79a / 0.85= | 0.87= / 0.88= | 0.85= / 0.88= | 0.73= / 0.88= | 0.97= / 1.05= | 0.96= / 1.06= | 0.80= / 0.93= | 1.13= / 1.24a | 1.15a / 1.25a |
| five tall + ports + 1.5 lanes | 0.84= / 0.92= | 0.94= / 0.96= | 0.95= / 0.98= | 0.70a / 0.91= | 0.99= / 1.11= | 1.02= / 1.12= | 0.79= / 0.94= | 1.11= / 1.30a | 1.15a / 1.31a |
| more arrays + ports, a region each | - / - | 0.83a / 0.83a | - / - | - / - | 0.95= / 0.91= | - / - | - / - | 0.98= / 0.95= | - / - |

<!-- end -->

**If prompts dominate.** The loader is worth nothing there.

## The A100 rescoring

The audit's `score.py` reproduces to every digit, because it reads stored files: 35 of 60 published changes answered, off by a factor of 1.30, against 1.34 for the plain rule. It says nothing about this chip.

## Predictions against results

Predicted, then found; bold where they are more than 5% apart. AccelForge, 16 users:

<!-- table:misses16 -->

| Predicted, found | Qwen4-35B-A3B, 16 | Qwen3-8B, 16 | Muse Glimmer, 16 |
|---|---:|---:|---:|
| ports | 1.17, 1.20 | 1.25, 1.28 | 1.51, 1.52 |
| loader | 1.10, 1.10 | 1.00, 1.04 | 1.00, 1.00 |
| tall, old loader | 0.79, 0.82 | 0.89, **0.96** | 1.43, 1.37 |
| tall | 1.11, 1.15 | 1.24, 1.25 | 1.43, 1.39 |
| tall + ports | 1.18, 1.21 | 1.26, 1.25 | 1.57, **1.45** |
| less shared | 1.00, 1.00 | 1.00, 1.00 | 1.00, 1.00 |
| more local | 1.00, 1.00 | 1.00, 1.01 | 1.00, 1.00 |
| more local + its ports | 1.20, 1.22 | 1.25, **1.41** | 1.54, 1.59 |
| more arrays | 1.11, 1.09 | 1.00, **0.77** | 1.00, **0.77** |
| more arrays + ports | 1.38, 1.34 | 1.45, **1.19** | 1.57, **1.28** |
| more lanes | 1.11, 1.11 | 1.01, 1.01 | 1.01, 1.01 |
| five tall | 1.27, 1.25 | 1.35, **1.43** | 1.58, 1.60 |
| ports + lanes | 1.32, 1.36 | 1.26, 1.29 | 1.54, 1.55 |
| ports + 10 arrays + 1.5 lanes | 1.47, 1.43 | 1.41, **1.12** | 1.58, **1.21** |
| five tall + ports + 1.5 lanes | 1.49, 1.51 | 1.56, 1.51 | 1.92, **1.73** |
| 1 ports | 1.17, 1.20 | 1.25, 1.28 | 1.51, 1.52 |
| 2 shared SRAM to 2 MiB | 1.17, 1.20 | 1.25, 1.28 | 1.51, 1.52 |
| 3 loader, 16 rows | 1.31, 1.34 | 1.52, 1.50 | 1.51, 1.52 |
| 4 lanes x2.5 | 1.55, 1.61 | 1.54, 1.52 | 1.55, 1.56 |
| 5 local SRAM to 4 MiB | 1.55, 1.61 | 1.54, 1.60 | 1.55, 1.59 |
| 6 its ports too | 1.62, 1.65 | 1.57, 1.63 | 1.64, 1.64 |
| full, old ports | 1.27, 1.27 | 1.01, 1.03 | 1.02, 1.02 |
| full, old loader | 1.41, 1.44 | 1.26, **1.42** | 1.58, 1.64 |
| full, old lanes | 1.36, 1.37 | 1.56, 1.61 | 1.60, 1.59 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.62, 1.68 | 1.59, 1.56 | 1.69, **1.57** |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.49, 1.54 | 1.59, 1.55 | 1.67, **1.55** |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.27, 1.27 | 1.79, **1.60** | 1.86, **1.68** |
| 10 of 128x32, 16 rows | 1.40, 1.39 | 1.55, **1.47** | 1.94, **1.76** |
| more arrays, a region each | 1.11, 1.08 | 1.00, 0.99 | 1.00, 0.97 |
| more arrays + ports, a region each | 1.38, 1.33 | 1.45, 1.44 | 1.57, 1.53 |
| ports + 10 arrays + 1.5 lanes, a region each | 1.47, 1.43 | 1.41, 1.41 | 1.58, 1.53 |

Within 5% in 75 of 93; median 2.6% off, worst 31%.

<!-- end -->

The largest misses are eleven arrays on eight SRAM regions, which the rule treats as one pool, and tall arrays on the dense models, where it leaves out filling and draining.

One and 64 users:

<!-- table:misses1_64 -->

| Predicted, found | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|
| ports | 1.02, 1.02 | 1.24, 1.26 | 1.02, 1.02 | 1.28, 1.32 | 1.01, 1.00 | 1.55, 1.58 |
| loader | 1.32, **1.20** | 1.06, 1.06 | 1.36, **1.45** | 1.00, 1.01 | 1.36, 1.38 | 1.00, 1.00 |
| tall, old loader | 0.58, **0.65** | 0.91, 0.95 | 0.54, **0.50** | 0.91, **1.01** | 0.53, 0.53 | 1.48, 1.49 |
| tall | 1.00, 1.00 | 1.17, 1.21 | 1.01, **0.85** | 1.30, 1.32 | 1.00, **0.91** | 1.48, 1.50 |
| tall + ports | 1.02, 1.01 | 1.25, 1.30 | 1.02, **0.85** | 1.32, 1.32 | 1.01, **0.91** | 1.64, 1.56 |
| five tall + ports + 1.5 lanes | 1.29, **1.09** | 1.60, 1.65 | 1.25, **1.02** | 1.64, 1.61 | 1.24, **1.09** | 2.00, **1.87** |
| 1 ports | 1.02, 1.02 | 1.24, 1.26 | 1.02, 1.02 | 1.28, 1.32 | 1.01, 1.00 | 1.55, 1.58 |
| 2 shared SRAM to 2 MiB | 1.02, 1.02 | 1.24, 1.26 | 1.02, 1.03 | 1.28, 1.32 | 1.01, 1.00 | 1.55, 1.58 |
| 3 loader, 16 rows | 1.35, **1.23** | 1.34, 1.36 | 1.45, 1.47 | 1.59, 1.54 | 1.39, 1.38 | 1.55, 1.58 |
| 4 lanes x2.5 | 1.57, **1.29** | 1.67, 1.74 | 1.46, 1.47 | 1.61, 1.57 | 1.40, 1.38 | 1.59, 1.64 |
| 5 local SRAM to 4 MiB | 1.57, **1.29** | 1.67, 1.74 | 1.46, 1.47 | 1.61, 1.64 | 1.40, 1.38 | 1.59, 1.65 |
| 6 its ports too | 1.60, **1.30** | 1.76, 1.80 | 1.46, 1.49 | 1.65, 1.68 | 1.40, 1.39 | 1.69, 1.70 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.60, **1.26** | 1.77, **1.88** | 1.46, **1.28** | 1.70, 1.66 | 1.40, **1.30** | 1.77, **1.68** |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.49, **1.23** | 1.59, 1.66 | 1.46, **1.27** | 1.69, 1.65 | 1.40, **1.30** | 1.75, **1.65** |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.26, **1.17** | 1.29, 1.30 | 1.45, **1.26** | 1.92, **1.71** | 1.38, 1.38 | 1.94, **1.82** |
| 10 of 128x32, 16 rows | 1.21, **1.03** | 1.47, 1.48 | 1.25, **1.07** | 1.63, **1.51** | 1.23, **1.10** | 2.03, **1.88** |

Within 5% in 61 of 96; median 2.4% off, worst 27%.

<!-- end -->

At one user the rule promised the hybrid model 1.57 and the engine gives 1.29. The rule leaves out the wait for a sum and the time to fill an array, and at one user both show.

Forward pass, analytic mapper:

<!-- table:misses_forward -->

| Predicted, found | Qwen4-35B-A3B, prefill | Qwen3-8B, prefill | Muse Glimmer, prefill |
|---|---:|---:|---:|
| ports | 1.53, 1.51 | 1.86, 1.78 | 1.92, 1.88 |
| loader | 1.00, 1.00 | 1.00, 1.00 | 1.00, 1.00 |
| tall, old loader | 1.51, 1.54 | 1.76, **1.65** | 1.87, **1.73** |
| tall | 1.51, 1.54 | 1.76, **1.65** | 1.87, **1.73** |
| tall + ports | 1.59, **1.67** | 2.02, **1.92** | 2.12, 2.09 |
| more lanes | 1.09, 1.09 | 1.01, 1.04 | 1.01, 1.02 |
| five tall + ports + 1.5 lanes | 2.06, 2.10 | 2.50, 2.41 | 2.64, 2.61 |

Within 5% in 15 of 21; median 2.3% off, worst 8%.

<!-- end -->

## Reproduce

```bash
export OMP_NUM_THREADS=1
R="python repro/fixed_area/run.py --workers 4"                  # resumes; about 40 minutes in all on 4 cores
for s in designs path others; do $R --set $s; done
$R --set regions --phase decode --batch 16
$R --set limits --phase decode --batch 16 --mapper accelforge --models qwen4_35b_a3b qwen3_8b
$R --set corner --phase decode --batch 16 --models qwen4_35b_a3b
$R --set odd --phase prefill --mapper accelforge --models qwen4_35b_a3b
python repro/fixed_area/ports_rtl.py             # 30 seconds; verilator 5
python repro/fixed_area/report.py --write        # every table on this page
python repro/fixed_area/export.py                # keeps the priced points as numbers
```

Every point on this page was priced again on a second machine on 27 December 2026 (UTC) and every printed number came out the same: [points.json](../../repro/fixed_area/points.json), 683 points. [The page check](../BUNDLES.md#pages-against-bundles) holds the tables stored there against that file.

# How to split 840 mm2 between multipliers, SRAM ports, loader and lanes (Dec 26, 2026)

**Every figure here is a simulation by this repository's engine, except the RTL clocks and one hand estimate of wires, both marked.** No such chip exists and none of these splits has been laid out.
The predictions were committed first: [fixed_area.md](../predictions/fixed_area.md). What is fixed: one 840 mm2 die at 45 nm, two HBM4 stacks, the corrections of `nw45_vlsr_realistic`, 4,096 tokens of context, 25 C.

**Can it be wired? Global routing says yes, detailed routing is not finished (Dec 26, 4:35 PM).** Slices of the 64x64 INT8 array, 8 columns, 60% cell use, slow-corner period before routing:

| Slice | Tracks over | Period |
|---|---:|---:|
| Today's ports, 8 rows loaded (routed in full: 6.32 ns with extracted wires) | 0 | 6.24 ns |
| Twice the ports, macros in one stack | **316** | 6.26 ns |
| Twice the ports, channel 60 um wider and multiplexers at the macros' foot | 0 | 6.23 ns |
| Twice the ports, macros on two sides | 0 | 6.27 ns |
| **Twice the ports and 16 rows loaded**, macros facing each other, 130 um wider | 0 | 6.22 ns |

Two other shapes of the last one were not clean or not finished at the stop. No period with extracted wires exists for any slice with twice the ports, no slice was made in BF16, and none is 64 columns wide. Until then read every gain below that uses all 512 ports as a hypothesis. Pages: [array_layout.md](array_layout.md).
The layout also showed registers that the engine leaves out: they add 8 mm2 to the base and to the best split, 829 and 788 mm2, and change no speed.
**Its refresh buffer is too small.** The best split needs 640 to 768 KiB where it has 256; that is 28 to 38 mm2 more, an estimate, and still fits: [hbm_replay.md](hbm_replay.md).

## The answer

The headline was: eight 64x64 arrays loaded 8 rows a clock become four 128x64 arrays loaded 16, and Qwen4-35B-A3B at 16 users runs 1.149 times as fast.

**1. The number reproduces. Its reason was wrong.** The gain belongs to the ports of the local SRAM, not to the height of the array. The 2 MiB of local SRAM are 512 macros of 4 KiB, and the chip reads or writes 256 of them a clock.
Use all 512 and keep the 64x64 arrays and the old loader, and the same model gains 1.20. The same holds on the two dense models, with both mappers.

**2. Ports against the tall array is a tie at 16 users, not a win** (74% of assumed scenarios keep the order). The case for ports is that they need no new array, and that they need fewer separate sums for each block: with two, the tall array loses 27% on Qwen3-8B and the ports design under 1%. On the hybrid model both lose 7 to 8%.

**3. The best split keeps the eight old arrays.** All 512 ports in use, 16 rows loaded a clock, 2.5 times the vector lanes, and 2 MiB of shared SRAM where there were 16: **491 tokens/s against 305.6, 1.61 times, in 780 mm2.** The two mappers agree within 1.2%. On Qwen3-8B the same chip gains 1.52 and on Muse Glimmer 1.56, nearly all of it from the ports and the loader.

**4. At the same traffic no split is a clear saving of energy.** The best split takes 25% less a token when it is never idle and 4% less, tied, when both chips serve the same traffic. Most of the 25% is standby spread over more tokens. Changes that add the faster loader reach 5 to 7% on the hybrid model, likely and not clear.

**5. It turns round** in favour of the tall array if fewer than 63% of the added ports can be used (82% for Qwen3-8B). The ports alone stop being a clear gain over the base once on-die times are 15% longer than modelled; the whole split is still clear at 20%. And Muse Glimmer at 16 users and more wants the lanes' area for arrays, 128 rows high. See [the conditions](#where-the-recommendation-turns-round).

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

Times as fast as the base, AccelForge / analytic mapper. The marks give the fraction of assumed scenarios that keep the order, not a confidence: no mark, 95% or more ("clear"); `?`, 80% or more ("likely"); `=`, fewer ("tied").

<!-- table:path -->

| Split | Qwen4-35B-A3B, 16 | Qwen3-8B, 16 | Muse Glimmer, 16 |
|---|---:|---:|---:|
| base | 305.6 / 300.5 | 261.0 / 225.9 | 102.8 / 83.0 |
| 1 ports | 1.20 / 1.21 | 1.28 / 1.54 | 1.52 / 1.84 |
| 2 shared SRAM to 2 MiB | 1.20 / 1.21 | 1.28 / 1.54 | 1.52 / 1.84 |
| 3 loader, 16 rows | 1.34 / 1.35 | 1.50 / 1.66 | 1.52 / 1.84 |
| 4 lanes x2.5 | 1.61 / 1.62 | 1.52 / 1.81 | 1.56 / 1.96 |
| 5 local SRAM to 4 MiB | 1.61 / 1.62 | 1.60 / 1.81 | 1.59 / 1.96 |
| 6 its ports too | 1.65 / 1.68 | 1.63 / 1.93 | 1.64 / 2.15 |
| full, old ports | 1.27 / 1.27 | 1.03= / 1.11? | 1.02= / 1.03= |
| full, old loader | 1.44 / 1.46 | 1.42 / 1.76 | 1.64 / 2.15 |
| full, old lanes | 1.37 / 1.40 | 1.61 / 1.75 | 1.59 / 2.01 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.68 / 1.73 | 1.56 / 1.93 | 1.57 / 2.15 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.54 / 1.58 | 1.55 / 1.84 | 1.55 / 2.09 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.27 / 1.31 | 1.60 / 1.84 | 1.68 / 2.31 |
| 10 of 128x32, 16 rows | 1.39 / 1.43 | 1.47 / 1.90 | 1.76 / 2.43 |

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
| ports | 1.20 / 1.21 | 1.28 / 1.54 | 1.52 / 1.84 |
| loader | 1.10? / 1.10? | 1.04 / 1.05= | 1.00= / 1.00= |
| tall, old loader | 0.82 / 0.84 | 0.96= / 1.14 | 1.37 / 1.70 |
| tall | 1.15 / 1.16 | 1.25 / 1.46 | 1.39 / 1.70 |
| tall + ports | 1.21 / 1.25 | 1.25 / 1.61 | 1.45 / 2.01 |
| less shared | 1.00 / 1.00 | 1.00= / 1.00 | 1.00= / 1.00 |
| more local | 1.00= / 1.00= | 1.01= / 1.00= | 1.00= / 1.00= |
| more local + its ports | 1.22 / 1.24 | 1.41 / 1.62 | 1.59 / 2.01 |
| more arrays | 1.09? / 1.09? | 0.77 / 1.05? | 0.77 / 1.00= |
| more arrays + ports | 1.34 / 1.35 | 1.19 / 1.65 | 1.28 / 1.87 |
| more lanes | 1.11 / 1.11 | 1.01= / 1.04 | 1.01? / 1.03 |
| five tall | 1.25 / 1.26 | 1.43 / 1.53 | 1.60 / 1.70 |
| ports + lanes | 1.36 / 1.37 | 1.29 / 1.64 | 1.55 / 1.94 |
| ports + 10 arrays + 1.5 lanes | 1.43 / 1.44 | 1.12 / 1.71 | 1.21 / 1.93 |
| five tall + ports + 1.5 lanes | 1.51 / 1.56 | 1.51 / 2.01 | 1.73 / 2.54 |
| more arrays, a region each | 1.08= / 1.09= | 0.99= / 1.04= | 0.97= / 0.99= |
| more arrays + ports, a region each | 1.33 / 1.34 | 1.44 / 1.64 | 1.53 / 1.85 |
| ports + 10 arrays + 1.5 lanes, a region each | 1.43 / 1.44 | 1.41 / 1.70 | 1.53 / 1.92 |

<!-- end -->

- **128 rows with the old loader is slower than the base on the hybrid model: 252.0 tokens/s against 305.6.** The audit's figure, to the digit. Experts take 38 ms, not 20.
- **More arrays with the old ports gain nothing on the dense models.** With eleven arrays on eight regions of SRAM they lose a quarter under AccelForge, because an array reaches one region only. One region an array removes the loss, not the ceiling.
- **More local SRAM with the old arrays gains nothing** until its ports are used.

## Which split for which work

| Work | Split | Against the base, AccelForge | Why |
|---|---|---:|---|
| Qwen4-35B-A3B, 1 to 64 users, and prompts | 8 of 64x64, all ports, 16 rows, lanes x2.5 | 1.29, 1.61, 1.74; prompt 1.39 | Every term binds somewhere: sums, experts, recurrent state |
| The same, 64 users only | 8 of 128x32, 32 rows, 4 MiB with all ports, lanes x2.5 | 1.88 | Attention is 3.3 ms shorter from the wider ports, and the mixing of the residual streams 3.9 ms from the height. 8% over the row above, clear; tied with it at one user |
| Qwen3-8B | 8 of 64x64, all ports, 16 rows, lanes as they were | 1.47, 1.50, 1.54 | Lanes add 1 to 2%. This chip is 677 mm2 |
| Muse Glimmer, 16 and 64 users | 10 of 128x32, 16 rows, 4 MiB with all ports | 1.76, 1.88 | Nearly all dense products: more multipliers, fed. 13% over the first row, clear, and 20% behind it at one user |

If one chip has to serve all three in decode, the first row is within 9% of the best split tried at every point but Muse Glimmer at 16 users and more (AccelForge).

<!-- table:users -->

| Split | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 16 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 113.7 / 113.5 | 305.6 / 300.5 | 374.9 / 367.0 | 64.3 / 72.5 | 261.0 / 225.9 | 269.4 / 226.3 | 20.8 / 22.8 | 102.8 / 83.0 | 103.4 / 83.1 |
| ports | 1.02 / 1.02 | 1.20 / 1.21 | 1.26 / 1.27 | 1.02 / 1.00= | 1.28 / 1.54 | 1.32 / 1.54 | 1.00? / 1.00= | 1.52 / 1.84 | 1.58 / 1.84 |
| loader | 1.20? / 1.20 | 1.10? / 1.10? | 1.06? / 1.06? | 1.45 / 1.33 | 1.04 / 1.05= | 1.01? / 1.05= | 1.38 / 1.28? | 1.00= / 1.00= | 1.00= / 1.00= |
| tall, old loader | 0.65 / 0.68 | 0.82 / 0.84 | 0.95= / 0.95= | 0.50 / 0.55 | 0.96= / 1.14 | 1.01= / 1.14 | 0.53 / 0.55 | 1.37 / 1.70 | 1.49 / 1.70 |
| tall | 1.00= / 1.04= | 1.15 / 1.16 | 1.21 / 1.21 | 0.85 / 1.01= | 1.25 / 1.46 | 1.32 / 1.46 | 0.91? / 1.00= | 1.39 / 1.70 | 1.50 / 1.70 |
| tall + ports | 1.01= / 1.06? | 1.21 / 1.25 | 1.30 / 1.34 | 0.85 / 1.01= | 1.25 / 1.61 | 1.32 / 1.62 | 0.91? / 1.00= | 1.45 / 2.01 | 1.56 / 2.03 |
| five tall + ports + 1.5 lanes | 1.09= / 1.19 | 1.51 / 1.56 | 1.65 / 1.70 | 1.02= / 1.20? | 1.51 / 2.01 | 1.61 / 2.03 | 1.09? / 1.21? | 1.73 / 2.54 | 1.87 / 2.56 |
| 1 ports | 1.02 / 1.02 | 1.20 / 1.21 | 1.26 / 1.27 | 1.02 / 1.00= | 1.28 / 1.54 | 1.32 / 1.54 | 1.00? / 1.00= | 1.52 / 1.84 | 1.58 / 1.84 |
| 2 shared SRAM to 2 MiB | 1.02 / 1.02 | 1.20 / 1.21 | 1.26 / 1.27 | 1.03 / 1.00 | 1.28 / 1.54 | 1.32 / 1.54 | 1.00? / 1.00= | 1.52 / 1.84 | 1.58 / 1.84 |
| 3 loader, 16 rows | 1.23 / 1.23 | 1.34 / 1.35 | 1.36 / 1.37 | 1.47 / 1.31 | 1.50 / 1.66 | 1.54 / 1.66 | 1.38 / 1.28= | 1.52 / 1.84 | 1.58 / 1.84 |
| 4 lanes x2.5 | 1.29 / 1.30 | 1.61 / 1.62 | 1.74 / 1.74 | 1.47 / 1.31 | 1.52 / 1.81 | 1.57 / 1.81 | 1.38 / 1.29? | 1.56 / 1.96 | 1.64 / 1.96 |
| 5 local SRAM to 4 MiB | 1.29 / 1.30 | 1.61 / 1.62 | 1.74 / 1.74 | 1.47 / 1.31 | 1.60 / 1.81 | 1.64 / 1.81 | 1.38 / 1.29? | 1.59 / 1.96 | 1.65 / 1.96 |
| 6 its ports too | 1.30 / 1.30 | 1.65 / 1.68 | 1.80 / 1.84 | 1.49 / 1.31 | 1.63 / 1.93 | 1.68 / 1.93 | 1.39 / 1.29? | 1.64 / 2.15 | 1.70 / 2.16 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.26 / 1.30 | 1.68 / 1.73 | 1.88 / 1.94 | 1.28 / 1.31 | 1.56 / 1.93 | 1.66 / 1.93 | 1.30 / 1.29? | 1.57 / 2.15 | 1.68 / 2.17 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.23 / 1.27 | 1.54 / 1.58 | 1.66 / 1.71 | 1.27 / 1.31 | 1.55 / 1.84 | 1.65 / 1.85 | 1.30 / 1.28? | 1.55 / 2.09 | 1.65 / 2.10 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.17? / 1.24? | 1.27 / 1.31 | 1.30 / 1.33 | 1.26? / 1.33? | 1.60 / 1.84 | 1.71 / 1.85 | 1.38? / 1.29? | 1.68 / 2.31 | 1.82 / 2.35 |
| 10 of 128x32, 16 rows | 1.03= / 1.10= | 1.39 / 1.43 | 1.48 / 1.53 | 1.07= / 1.16? | 1.47 / 1.90 | 1.51 / 1.92 | 1.10? / 1.20? | 1.76 / 2.43 | 1.88 / 2.45 |

<!-- end -->

**Against the 128x64 chip:**

<!-- table:against_tall -->

| Split | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 16 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tall | 113.5 / 118.6 | 351.2 / 348.6 | 453.9 / 445.4 | 54.5 / 73.3 | 326.7 / 329.0 | 355.6 / 330.3 | 18.9 / 22.9 | 143.3 / 141.0 | 155.2 / 141.5 |
| ports | 1.02= / 0.97= | 1.04= / 1.04= | 1.04= / 1.05= | 1.21 / 0.99= | 1.02= / 1.06? | 1.00= / 1.05? | 1.11? / 1.00= | 1.09? / 1.08? | 1.05= / 1.08? |
| tall + ports | 1.01 / 1.01 | 1.06 / 1.08 | 1.07 / 1.11 | 1.00= / 1.00= | 1.00= / 1.11? | 1.00= / 1.11 | 1.01 / 1.00= | 1.04 / 1.19 | 1.04 / 1.19 |
| 3 loader, 16 rows | 1.23? / 1.18? | 1.17? / 1.16? | 1.12? / 1.13? | 1.73 / 1.30? | 1.20 / 1.14? | 1.17? / 1.13? | 1.52? / 1.28? | 1.09? / 1.08? | 1.06= / 1.08? |
| 4 lanes x2.5 | 1.30? / 1.24? | 1.40 / 1.39 | 1.43 / 1.44 | 1.73 / 1.30? | 1.21 / 1.25 | 1.19 / 1.24 | 1.52? / 1.29? | 1.12? / 1.15 | 1.09? / 1.15 |

<!-- end -->

- At one user the loader is the change that counts. A tile then serves one token and waits $R/r$ clocks.
- At one user the mappers disagree about the tall array on the dense models. AccelForge's own plan is slower there than the analytic one, so that row is a statement about its plans as much as about the chip.

**One forward pass**, a prompt of 4,096 tokens (a training pass of two of the three models does not fit in two stacks). The dense models were run with the analytic mapper only.

<!-- table:forward -->

| Split | Qwen4-35B-A3B, prefill | Qwen3-8B, prefill | Muse Glimmer, prefill |
|---|---:|---:|---:|
| base | 987.2 / 650.3 | - / 297.4 | - / 89.9 |
| ports | 1.13 / 1.51 | - / 1.78 | - / 1.88 |
| loader | 0.72 / 1.00= | - / 1.00 | - / 1.00= |
| tall, old loader | 1.12? / 1.54 | - / 1.65 | - / 1.73 |
| tall | 1.13? / 1.54 | - / 1.65 | - / 1.73 |
| tall + ports | 1.13 / 1.67 | - / 1.92 | - / 2.09 |
| more lanes | 1.15 / 1.09 | - / 1.04 | - / 1.02 |
| less shared | 1.00= / 1.00? | - / 1.00 | - / 1.00 |
| five tall + ports + 1.5 lanes | 1.46 / 2.10 | - / 2.41 | - / 2.61 |
| 2 shared SRAM to 2 MiB | 1.13 / 1.51 | - / 1.78 | - / 1.88 |
| 3 loader, 16 rows | 1.13 / 1.51 | - / 1.78 | - / 1.88 |
| 4 lanes x2.5 | 1.39 / 1.80 | - / 1.93 | - / 1.97 |
| 5 local SRAM to 4 MiB | 1.39 / 1.80 | - / 1.93 | - / 1.97 |
| 6 its ports too | 1.39 / 1.88 | - / 2.10 | - / 2.18 |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.38 / 2.03 | - / 2.10 | - / 2.20 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.26 / 1.86 | - / 2.02 | - / 2.15 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.15? / 1.68 | - / 2.16 | - / 2.44 |
| 10 of 128x32, 16 rows | 1.29 / 1.87 | - / 2.28 | - / 2.52 |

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
| ports | 0.910, 1.001= | 0.892, 1.006= | 0.823, 1.022= |
| loader | 0.898?, 0.946? | 0.942?, 0.962= | 1.012=, 1.013= |
| tall, old loader | 1.223, 1.096 | 1.095?, 1.073? | 0.866?, 1.023= |
| tall | 0.929?, 1.000= | 0.923?, 1.027= | 0.868?, 1.033= |
| less shared | 0.981=, 0.981= | 0.979=, 0.980= | 0.976=, 0.976= |
| more arrays + ports, a region each | 0.870?, 1.006= | 0.853, 1.009= | 0.817, 1.014= |
| 2 shared SRAM to 2 MiB | 0.894, 0.982= | 0.878, 0.988= | 0.809, 1.002= |
| 3 loader, 16 rows | 0.795, 0.928? | 0.802, 0.970= | 0.835, 1.031= |
| 4 lanes x2.5 | 0.753, 0.961= | 0.815, 0.993= | 0.846, 1.058? |
| 5 local SRAM to 4 MiB | 0.756, 0.965= | 0.788, 0.983= | 0.815, 1.035= |
| 6 its ports too | 0.746, 0.965= | 0.774, 0.976= | 0.801, 1.033= |
| 8 of 128x32, 32 rows, lanes x2.5 | 0.733, 0.957= | 0.813, 1.001= | 0.812, 1.028= |
| 8 of 128x32, 32 rows, lanes x1.5 | 0.748, 0.937? | 0.804, 0.985= | 0.813, 1.020= |
| 5 of 128x64, 32 rows, lanes x0.75 | 0.820, 0.932? | 0.832, 1.027= | 0.817, 1.055? |
| 10 of 128x32, 16 rows | 0.834, 0.987= | 0.839, 1.002= | 0.768, 1.019= |

<!-- end -->

At the same traffic one split is clear, and it is a loss: the tall array with the old loader, on the hybrid model. The splits with the faster loader and up to 1.5 times the lanes are likely savings there. On Muse Glimmer the lanes likely cost energy.

## Are the ports real?

**In RTL, yes, for INT8 products.** The array of [array_rtl.md](array_rtl.md) with two accesses to a column of sums a clock, which had not been run on 64 rows. 524,288 sums checked over all runs, none wrong, and no read and write met at a macro. Predicted 8,500 clocks for the new row.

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

**Not covered:** BF16 sums at these ports, attention's keys and values sharing them, and the routing itself.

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

| Speed keeps its order in, % of assumed scenarios | 0% longer | 5% | 10% | 15% | 20% |
|---|---:|---:|---:|---:|---:|
| tall over base, accelforge | 98 | 92 | 76 | 49 | 23 |
| ports over base, accelforge | 100 | 100 | 99 | 85 | 45 |
| ports over tall, accelforge | 74 | 43 | 17 | 5 | 1 |
| 4 lanes x2.5 over base, accelforge | 100 | 100 | 100 | 100 | 99 |
| 4 lanes x2.5 over tall, accelforge | 99 | 97 | 94 | 90 | 84 |

<!-- end -->

The audit's own two rows reproduce: 99, 95, 83, 58 and 30% here for the tall array with the analytic mapper, 99, 95, 83, 58 and 29% there.

**If the corner is the library's.** 6.8 ns, dot-product tiles, every cost of [one_corner.md](one_corner.md) paid:

<!-- table:corner -->

| Split | Qwen4-35B-A3B, 16 |
|---|---:|
| library corner: base | 273.9 / 268.9 |
| library corner: ports | 1.20 / 1.21 |
| library corner: tall | 1.16 / 1.17 |

<!-- end -->

**If the work is dense.** Every split against the recommended one:

<!-- table:against_best -->

| Split | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Muse Glimmer, 1 | Muse Glimmer, 16 | Muse Glimmer, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 lanes x2.5 | 147.1 / 147.0 | 491.3 / 485.7 | 651.3 / 639.5 | 94.4 / 95.2 | 395.8 / 409.8 | 424.0 / 410.5 | 28.8 / 29.4 | 160.4 / 162.3 | 169.2 / 162.8 |
| 3 loader, 16 rows | 0.95 / 0.95 | 0.83 / 0.84 | 0.78 / 0.79 | 1.00? / 1.00? | 0.99 / 0.91 | 0.98 / 0.91 | 1.00 / 0.99 | 0.98 / 0.94 | 0.97 / 0.94 |
| 6 its ports too | 1.00= / 1.00= | 1.03 / 1.04 | 1.04 / 1.06 | 1.02 / 1.00= | 1.08 / 1.06? | 1.07? / 1.07? | 1.00 / 1.00 | 1.05 / 1.10? | 1.04 / 1.10? |
| 8 of 128x32, 32 rows, lanes x2.5 | 0.97= / 1.01= | 1.05 / 1.07 | 1.08 / 1.11 | 0.87? / 1.00= | 1.03= / 1.06? | 1.06? / 1.07? | 0.94= / 1.00= | 1.01= / 1.10? | 1.03= / 1.11? |
| 8 of 128x32, 32 rows, lanes x1.5 | 0.95? / 0.98= | 0.96= / 0.98= | 0.95= / 0.98= | 0.87? / 1.00= | 1.02= / 1.02= | 1.05= / 1.02= | 0.94= / 1.00? | 0.99= / 1.07= | 1.01= / 1.07= |
| 5 of 128x64, 32 rows, lanes x0.75 | 0.90? / 0.96= | 0.79 / 0.81? | 0.75 / 0.77 | 0.86? / 1.01= | 1.05? / 1.01= | 1.09? / 1.02= | 1.00= / 1.00= | 1.08? / 1.18? | 1.12 / 1.20? |
| 10 of 128x32, 16 rows | 0.79 / 0.85? | 0.87? / 0.88? | 0.85? / 0.88? | 0.73? / 0.88? | 0.97= / 1.05= | 0.96= / 1.06= | 0.80? / 0.93= | 1.13 / 1.24 | 1.15 / 1.25 |
| five tall + ports + 1.5 lanes | 0.84 / 0.92? | 0.94= / 0.96= | 0.95= / 0.98= | 0.70 / 0.91= | 0.99= / 1.11? | 1.02= / 1.12? | 0.79? / 0.94= | 1.11 / 1.30 | 1.15 / 1.31 |
| more arrays + ports, a region each | - / - | 0.83 / 0.83 | - / - | - / - | 0.95= / 0.91 | - / - | - / - | 0.98= / 0.95? | - / - |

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

The steps from the base to the last split, and the splits beside them, were priced again on a second machine on 27 December 2026, at 16 users with AccelForge: [points.json](../../repro/fixed_area/points.json). [The page check](../BUNDLES.md#pages-against-bundles) holds the tables it completes against that file; the others rest on runs that were not kept.

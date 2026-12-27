# The best split as one complete chip, and the bus behind it (Dec 27, 2026, UTC)

**Every speed is a simulation, every area an analytical estimate, every energy a simulation unless marked "from layout".** No such chip exists. Predictions, committed first: [the_chip.md](../predictions/the_chip.md), [the_chip_energy.md](../predictions/the_chip_energy.md), [the_chip_requests.md](../predictions/the_chip_requests.md).
A is `nw45_vlsr_realistic`; D is the best split of [fixed_area.md](fixed_area.md), now one file: [`nw45_vlsr3.yaml`](../../examples/chips/nw45_vlsr3.yaml). Work: 4,096 tokens of context, or a prompt of 4,096. Weights are in INT8; in BF16 the gain is 1.33 and not 1.61 at 16 users ([array_layout_bf16.md](array_layout_bf16.md)).

**With AccelForge the baseline here is held back by our planner: with its partial sums placed before recurrent state it runs at 346 tokens/s and not 312, and D's 1.63 is 1.48** (the analytic mapper's 1.64 does not move; [fixed_area.md](fixed_area.md)).

**At the area our slices need, the arrays of both chips are half as large as the engine draws them, and then another split is ahead of D at 16 users and more: [array_area.md](array_area.md).** This page is at the engine's area.

**The chip file states a buffer of 512 KiB, and D needs 640 to 768.** 512 is the largest size the engine has a switch for. The file by itself is therefore 9 to 19 mm2 too small and, by the engine, 0.4% slow. Every "D" below has 768 KiB unless it says otherwise.

**1. The 1.61 holds. With both chips complete it is 1.63** (AccelForge; 1.64 with the analytic mapper): Qwen4-35B-A3B, 16 users, 312 against 510 tokens/s, at the engine's clock of 6.02 ns. At the period our own library gives today's pipelines ([one_corner.md](one_corner.md)) they are about 175 and 282, and the ratio stays. The baseline is our earlier chip, whose 16 MiB of shared SRAM decode hardly uses: against the same die with that area spent on two more arrays, D gains 1.2 on this model and nothing on Qwen3-8B ([split_by_scale.md](split_by_scale.md)). "Complete" is the buffer each needs to ride out HBM's refresh and the registers that skew the activations.

**How far to trust the order.** Beside the errors both share, each chip may be wrong by itself, and no size for that is known: neither was built. At 16 users on the hybrid model D stays faster in 95 of 100 assumed scenarios or more **if that error is x1.04 or x1.10 a side; at x1.22 in 92**.
At one user it holds at x1.04 only, at 64 users at all three. No energy at the same traffic keeps its order at any size, nor does any gain from the wider bus on the hybrid model. How: [COMPARE.md](../COMPARE.md).

**2. The energy saving does not hold.**

<!-- table:energy_answer -->

Energy at the same traffic, hybrid model, D against A: the engine says 2.6 to 3.4% under at 16 users. With the energies of the laid-out arrays in its place (estimate from layout) it is **2.9 to 3.1% over at 16 users**, 3.0 to 3.3% over with every glitch counted, and 2.5 to 3.8% over at 1, 16 and 64 users. The sign turns. At most 71 of 100 scenarios keep that order even at x1.04 a side, so neither chip is shown to take less.

The same without glitches for the rest: dense models at one user 2.7 to 5.7% under; Muse Glimmer at 16 and 64 users 5.5 to 8.5% over; Qwen3-8B there 0.2 to 1.1% over.

<!-- end -->

D's case is speed.

**3. The complete baseline does not fit as it was.** With 512 KiB of buffer and its skew registers it needs 848 of 840 mm2. It gives up 2 of its 16 MiB of shared SRAM here, which costs it nothing in these runs. D with 768 KiB takes 826.

**4. The next limit is the bus from the HBM controllers, up to 1.5 times today's width.** There Qwen4-35B-A3B gains another 1.17 at 16 users, an order kept in 84, 75 and 66 of 100 scenarios at x1.04, x1.10 and x1.22, so not settled. Wider brings nothing.
**More than half of that 1.17 is an unchecked assumption about read requests. With small requests today's bus gives D 1.09, and 1.07 is left for the wider one.** Settle the requests first: they cost no wires.
The wider bus's silicon is under 1 mm2 in the engine and about 2 by hand; the 1 MiB buffer it needs is what costs area. With it D is over the die, 844.5 mm2, until a lane bank an array or 1 MiB of shared SRAM goes. Then it fits, at 832 to 836.

**5. That bus depends on two things the engine does not check.** The banks must be hashed: with the engine's own address map the experts lose 11% to bank conflicts, and no buffer up to 1.25 MiB helps. And more wires do not fit past the die's side, so today's wires must run at three times the core clock. Nothing of that bus is laid out.

**What still hangs over D.** Its 8-column INT8 slice is clean now: 0 route, load, slew and hold violations at the slow and typical libraries, routed gates exact, and so is A's by the same flow ([array_layout_d.md](array_layout_d.md), [array_layout.md](array_layout.md)). At the fast library 22 paths miss hold in D, by 26 ps at worst, and 2 in A.
At 16 columns D is 1.1% slower than A with 11 hold misses left, and the signal that starts its loader would miss the clock from about 26 columns ([array_width.md](array_width.md)). What is left: that signal, BF16, the full 64 columns, and the SRAM macros' pins, which are assumed.

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## Both chips complete

The mark is the largest error of its own each side may have while 95 of 100 assumed scenarios keep the order: none, x1.22; `b`, x1.10; `a`, x1.04; `=`, not even that. Energy is D over A, by the engine.

<!-- table:main -->

| AccelForge / analytic mapper | A, tokens/s | D, tokens/s | D over A | Energy a token, busy | the same, same traffic |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, 1 user | 117.1 / 116.9 | 153.7 / 153.6 | **1.31a / 1.31a** | 0.83= / 0.82= | 0.96= / 0.95= |
| Qwen4-35B-A3B, 16 users | 312.4 / 307.0 | 510.3 / 504.3 | **1.63b / 1.64b** | 0.75a / 0.76a | 0.97= / 0.97= |
| Qwen4-35B-A3B, 64 users | 380.5 / 372.3 | 669.4 / 657.0 | **1.76 / 1.76** | 0.73a / 0.73a | 0.99= / 0.99= |
| Qwen4-35B-A3B, prompt | 987.2 / 650.3 | 1,369.2 / 1,172.4 | **1.39b / 1.80** | 0.84= / 0.73a | 1.00= / 1.05= |
| Qwen3-8B, 1 user | 66.7 / 76.2 | 101.7 / 102.2 | **1.52a / 1.34=** | 0.78= / 0.80= | 0.94= / 0.91= |
| Qwen3-8B, 16 users | 261.0 / 227.5 | 404.1 / 419.5 | **1.55b / 1.84** | 0.81a / 0.75a | 1.00= / 1.01= |
| Qwen3-8B, 64 users | 269.4 / 227.9 | 434.0 / 420.2 | **1.61b / 1.84** | 0.80a / 0.73a | 1.01= / 1.01= |
| Qwen3-8B, prompt | 330.5 / 297.4 | 478.5 / 574.2 | **1.45b / 1.93** | 0.84= / 0.70b | 1.04= / 1.06= |
| Muse Glimmer, 1 user | 21.8 / 24.1 | 31.0 / 31.8 | **1.42= / 1.32=** | 0.78= / 0.80= | 0.91= / 0.90= |
| Muse Glimmer, 16 users | 102.8 / 83.0 | 161.6 / 162.3 | **1.57b / 1.96** | 0.85= / 0.73a | 1.07= / 1.06= |
| Muse Glimmer, 64 users | 103.4 / 83.1 | 169.5 / 162.8 | **1.64b / 1.96** | 0.83= / 0.70b | 1.09= / 1.06= |
| Muse Glimmer, prompt | 92.9 / 89.9 | 172.0 / 177.5 | **1.85 / 1.97** | 0.74a / 0.69b | 1.07= / 1.06= |

<!-- end -->

- **The mappers disagree about A, not about D.** Dense products on A wait for the sums' ports, and AccelForge finds schedules around part of it. Take the lower ratio.
- **Same traffic, by the engine:** no order is kept at any size. The next section takes the hybrid model's gain away. Muse Glimmer at 16 and 64 users leans the wrong way, 6 to 9% more energy, in 76 to 86 of 100 scenarios at x1.04: D has 2.5 times the lanes and dense work does not use them.
- Never idle, D takes less energy on the hybrid model at 16 users in 98, 91 and 76 of 100. Most of that is standby spread over more tokens.
- With 256 KiB each the page's 305.6 and 491.3 come back, so nothing else moved.

<!-- table:verdicts -->

| Of 100 assumed scenarios, how many keep the order | B / A | x1.04 a side | x1.10 | x1.22 |
|---|---:|---:|---:|---:|
| D over A: tokens/s, Qwen4-35B-A3B, 1 user | 1.312 | 96 | 90 | 78 |
| D over A: tokens/s, Qwen4-35B-A3B, 16 users | 1.634 | 100 | 99 | 92 |
| D over A: tokens/s, Qwen4-35B-A3B, 64 users | 1.759 | 100 | 99 | 95 |
| D over A: tokens/s, Qwen4-35B-A3B, prompt | 1.387 | 99 | 97 | 85 |
| D over A: tokens/s, Qwen3-8B, 16 users | 1.549 | 99 | 99 | 91 |
| D over A: tokens/s, Muse Glimmer, 16 users | 1.571 | 99 | 99 | 91 |
| D over A: joules, same traffic, Qwen4-35B-A3B, 1 user | 0.960 | 66 | 58 | 53 |
| D over A: joules, same traffic, Qwen4-35B-A3B, 16 users | 0.966 | 64 | 57 | 53 |
| D over A: joules, same traffic, Qwen4-35B-A3B, 64 users | 0.995 | 50 | 49 | 48 |
| D over A: joules, same traffic, Qwen4-35B-A3B, prompt | 1.005 | 54 | 52 | 52 |
| D over A: joules, same traffic, Qwen3-8B, 16 users | 1.001 | 53 | 52 | 52 |
| D over A: joules, same traffic, Muse Glimmer, 16 users | 1.067 | 81 | 69 | 60 |
| D + bus over D: tokens/s, Qwen4-35B-A3B, 1 user | 1.156 | 90 | 79 | 68 |
| D + bus over D: tokens/s, Qwen4-35B-A3B, 16 users | 1.166 | 84 | 75 | 66 |
| D + bus over D: tokens/s, Qwen4-35B-A3B, 64 users | 1.110 | 80 | 70 | 62 |
| D + bus over D: joules, same traffic, Qwen4-35B-A3B, 1 user | 0.993 | 51 | 50 | 49 |
| D + bus over D: joules, same traffic, Qwen4-35B-A3B, 16 users | 1.007 | 57 | 54 | 53 |
| D + bus over D: joules, same traffic, Qwen4-35B-A3B, 64 users | 1.005 | 55 | 52 | 52 |

<!-- end -->

AccelForge. "D + bus" is the bus at 1.5 times, below.

## The energy, with the arrays as laid out

From 8-column INT8 slices, typical library, routed gates simulated (layout). Both chips' slices are the wide shape, repaired by the same flow, clean at slow and typical. The figures are in [slices.json](../../repro/the_chip/slices.json).

<!-- table:slices -->

| 8 columns | A, narrow | **A** | **D** | What the engine charges A and D for the same |
|---|---:|---:|---:|---|
| Clock alone, pJ a clock | 188 | 178 | 242 | 430 for the INT8 mesh, **the same for both**; 1,362 with the BF16 mesh beside it |
| A multiply-add, 16 vectors a tile, pJ: no glitches, all | 2.51, 3.25 | 2.41, 3.11 | 2.28, 3.03 | 2.34 and 2.36, no glitches |
| A multiply-add, 2 vectors a tile, pJ: no glitches, all | 4.22, 5.13 | 3.94, 4.79 | 4.66, 5.60 | 6.96 and 5.50, no glitches |
| Period at the slow library, ns | 6.33 | 6.32 | 6.28 | 6.02, typical times 1.92 |

Source: `a_wide30.json`, `d_flat8r30.json` and, for the narrow A, `a_stacked30.json` in physical/openroad/array_slice/results.

D's clock takes 64 pJ a slice a clock more than A's, 0.68 W on 64 slices, and the engine charges it to nobody. With 1 token a tile, outside what was measured, the straight line in 1/vectors gives 5.7 pJ a multiply-add in A and 7.4 in D.

**What the shape alone changed:** A through the same flow in one stack of macros, 130 um narrower, takes more: the wide block saves 10 pJ a clock, 4% a multiply-add at 16 vectors and 7% at 2. Against the narrow A, D would be at 1.025 on the hybrid model at 16 users; against the wide one it is at 1.029 (AccelForge, no glitches). D was laid out wide only, so the wide A is the fair one.

<!-- end -->

- **The clock tree is in the engine's figure. The loader's skew registers are charged only for each weight that moves:** 4.80 pJ a weight in A, 5.23 in D. Their clock, and that of D's extra port registers, is charged to nobody: **D does not pay for its dearer clock.**
- **The engine also gives D a credit the layout does not confirm.** It runs the arrays' clock only while they work, both meshes at once, and D's loader halves the clocks of an expert's tile. That takes 138 mJ off the 424 mJ a step of A's array clock (analytic mapper). The slices' figures at 2 vectors have both the clock saved and the wider loader in them.
- The last column is the INT8 mesh alone, without glitches, over the clocks in which the engine says the array works.

D over A at the same traffic, an **estimate from layout** on the engine's steps:

<!-- table:layout_energy -->

| D over A, energy at the same traffic, AccelForge / analytic mapper | Engine | D's extra clock added, arrays at work | the same, at all times | **INT8 products as laid out, both chips**, no glitches | the same, all glitches |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, 1 user | 0.960= / 0.949= | 0.966= / 0.954= | 0.971= / 0.960= | 1.028= / 1.025= | 1.029= / 1.026= |
| Qwen4-35B-A3B, 16 users | 0.966= / 0.974= | 0.971= / 0.978= | 0.978= / 0.986= | 1.029= / 1.031= | 1.030= / 1.033= |
| Qwen4-35B-A3B, 64 users | 0.995= / 0.994= | 0.999= / 0.999= | 1.008= / 1.007= | 1.038= / 1.033= | 1.039= / 1.035= |
| Qwen4-35B-A3B, prompt | 1.005= / 1.055= | 1.012= / 1.062= | 1.017= / 1.070= | 1.016= / 1.043= | 1.018= / 1.045= |
| Qwen3-8B, 1 user | 0.942= / 0.912= | 0.947= / 0.917= | 0.952= / 0.921= | 0.973= / 0.957= | 0.973= / 0.957= |
| Qwen3-8B, 16 users | 1.001= / 1.013= | 1.007= / 1.018= | 1.012= / 1.025= | 1.002= / 1.011= | 1.002= / 1.011= |
| Qwen3-8B, 64 users | 1.009= / 1.012= | 1.016= / 1.018= | 1.020= / 1.025= | 1.006= / 1.009= | 1.007= / 1.010= |
| Qwen3-8B, prompt | - / 1.059= | - / 1.066= | - / 1.075= | - / 1.056= | - / 1.057= |
| Muse Glimmer, 1 user | 0.915= / 0.904= | 0.920= / 0.909= | 0.924= / 0.914= | 0.952= / 0.943= | 0.952= / 0.944= |
| Muse Glimmer, 16 users | 1.067= / 1.056= | 1.074= / 1.062= | 1.079= / 1.070= | 1.069= / 1.055= | 1.069= / 1.056= |
| Muse Glimmer, 64 users | 1.086= / 1.060= | 1.094= / 1.067= | 1.099= / 1.075= | 1.085= / 1.057= | 1.086= / 1.058= |
| Muse Glimmer, prompt | - / 1.062= | - / 1.069= | - / 1.078= | - / 1.059= | - / 1.060= |

<!-- end -->

- **Middle columns:** the difference in clock energy added to D while its arrays work, then at every clock of the period, the wait for the next batch included. In the second, the rest of both chips' array clocks would not stop either; that is not counted.
- **Last two columns:** the engine's energy of every INT8 product, with its clock and weight load, replaced by the slice's on both chips. BF16 products stay the engine's, and the BF16 mesh is taken as gated while INT8 runs. D's clocks waiting for the bus are charged. Without the slice's glitches the engine's own stay on both chips, 0.59 pJ a product; with all of the slice's, they come out. The answer is the same to 0.2 points.
- **Its weak spot:** many experts serve 1 token a tile, outside what was measured, and the line through two points carries them.

## What each needs

<!-- table:areas -->

| mm2, analytical estimate | Arrays, loader, skew, buffer | of which buffer | Lanes | Local SRAM | Shared SRAM | HBM controllers and bus | Used of 840 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, 512 KiB | 517 | 38 | 68 | 25 | 172 | 42 | 823 |
| D, the file as it is, 512 KiB | 545 | 38 | 171 | 25 | 25 | 42 | 807 |
| D, 640 KiB, 640 KiB | 554 | 47 | 171 | 25 | 25 | 42 | 816 |
| D, 768 KiB | 564 | 56 | 171 | 25 | 25 | 42 | 826 |
| D + bus, 1,024 KiB | 583 | 75 | 162 | 25 | 25 | 42 | 836 |
| D + bus, 1 MiB shared, 1,024 KiB | 583 | 75 | 171 | 25 | 12 | 42 | 832 |

<!-- end -->

The buffer is priced in flip-flops at the routed arrays' density, 18.8 mm2 for 256 KiB. Latches would take about half; neither is laid out. The skew registers are 8 mm2 on both chips, from laid-out INT8 slices, extended to BF16.

The engine's switch for the buffer, `accuracy.hbm_refresh_gap`, has two sizes, 256 and 512 KiB. [hbm_replay.md](hbm_replay.md) asks for 640 with hashed banks and 768 with the engine's map. The script sets the engine's constant to price those: an experiment in one process, not a new switch.

<!-- table:variants -->

| Qwen4-35B-A3B, 16 users | Used, mm2 | tokens/s, AccelForge / analytic | Waiting for refresh, ms a step |
|---|---:|---:|---:|
| A | 823 | 312.4 / 307.0 | 0.00 / 0.00 |
| D | 826 | 510.3 / 504.3 | 0.00 / 0.00 |
| D, 640 KiB | 816 | 510.3 / 504.3 | 0.00 / 0.00 |
| D, the file as it is | 807 | 508.1 / 502.1 | 0.14 / 0.14 |
| A, 256 KiB | 805 | 305.6 / 300.5 | 1.13 / 1.14 |
| D, 256 KiB | 788 | 491.3 / 485.7 | 1.21 / 1.21 |
| D + bus | 836 | 595.1 / 587.1 | 0.00 / 0.00 |
| D + bus, 1 MiB shared | 832 | 599.1 / 591.5 | 0.00 / 0.00 |
| D + bus, 768 KiB | 826 | 598.2 / 590.1 | 0.08 / 0.08 |

<!-- end -->

## Does the engine's time follow the buffer?

Yes, by a formula, $\max(0,\ 490 - (\text{buffer}/\text{rate} - 130))/3{,}900$, times in ns. Against the replay:

<!-- table:buffer -->

| Extra clocks of the experts, % | 256 KiB | 512 | 640 | 768 |
|---|---:|---:|---:|---:|
| A, engine | 6.0 | 0.0 | 0.0 | 0.0 |
| A, replay, hashed banks | 9.0 | 0.4 |  | 0.4 |
| A, replay, the engine's map | 9.4 | 0.4 |  | 0.4 |
| D, engine | 8.4 | 1.0 | 0.0 | 0.0 |
| D, replay, hashed banks | 11.0 | 3.7 | 0.5 | 0.5 |
| D, replay, the engine's map | 15.2 | 7.1 | 3.5 | 0.8 |

<!-- end -->

It is right where the buffer is large enough and **too kind below that**: by 3 to 7 points at 256 KiB, by 3 to 6 for D at 512. It knows no bank conflicts, and it takes the buffer as full whenever a refresh starts.

What the replay's stalls make of the tokens/s, each chip with its own buffer:

<!-- table:stalls -->

| Qwen4-35B-A3B, 16 users, tokens/s, AccelForge / analytic | A, 512 KiB | D, 768 KiB | D over A | D with 1.5 times the bus, 1 MiB | over D |
|---|---:|---:|---:|---:|---:|
| engine | 312.4 / 307.0 | 510.3 / 504.3 | **1.63 / 1.64** | 595.1 / 587.1 | 1.17 / 1.16 |
| refresh together, hashed banks | 311.9 / 306.6 | 509.2 / 503.1 | **1.63 / 1.64** | 593.4 / 585.5 | 1.17 / 1.16 |
| refresh together, the engine's map | 311.9 / 306.6 | 508.5 / 502.5 | **1.63 / 1.64** | 572.4 / 565.0 | 1.13 / 1.12 |
| each channel on its own, hashed banks | 310.4 / 305.1 | 505.0 / 499.0 | **1.63 / 1.64** | 587.6 / 579.8 | 1.16 / 1.16 |

<!-- end -->

The ratio of the complete chips survives each case, since enough buffer covers either kind of refresh. The wider bus does not: the address map decides a quarter of its gain.
If the arrays start their experts in step, A's experts lose 6.5% at 512 KiB; D was not replayed that way at 768.

## The bus

Each of eight arrays takes 64 x 64 bytes for an expert's tile, and cannot start a tile sooner than $66/16 = 4.1$ clocks after the last, when the sum it adds to is back. So a bus stops binding at

$$\frac{8 \times 4{,}096}{66/16} = 7{,}944\ \text{bytes a clock},$$

1.46 times the 5,431 of today. The engine agrees. Every row has 19 lane banks and 1 MiB of buffer, so only the width differs:

<!-- table:sweep -->

| Lanes | Bytes a clock for weights | Times today's | Silicon, mm2 | Share of M8 and M10 at the die's side | Qwen4-35B-A3B, 1 user | Qwen4-35B-A3B, 16 users | Qwen3-8B, 1 user | Qwen3-8B, 16 users | Step bound by the bus, hybrid, 16 users |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12,288 | 2,458 | 0.45 | 0.18 | 23% | 90.7 / 92.6 | 307.1 / 305.4 | 47.9 / 48.5 | 313.7 / 312.1 | 74% / 70% |
| 16,384 | 3,277 | 0.60 | 0.24 | 30% | 113.4 / 113.5 | 377.4 / 373.9 | 63.3 / 63.9 | 358.7 / 352.9 | 65% / 64% |
| 21,760 | 4,352 | 0.80 | 0.31 | 40% | 136.4 / 136.2 | 452.8 / 447.8 | 83.1 / 83.6 | 401.3 / 390.8 | 59% / 58% |
| 27,168 | 5,434 | 1.00 | 0.39 | 50% | 153.4 / 153.3 | 506.7 / 500.8 | 101.6 / 102.2 | 403.9 / 418.0 | 45% / 45% |
| 32,768 | 6,554 | 1.21 | 0.47 | 60% | 167.0 / 166.8 | 549.1 / 542.3 | 112.1 / 120.2 | 405.4 / 439.0 | 41% / 40% |
| 36,864 | 7,373 | 1.36 | 0.53 | 68% | 175.0 / 174.6 | 575.1 / 567.6 | 116.8 / 131.5 | 406.1 / 451.2 | 38% / 37% |
| 40,960 | 8,192 | 1.51 | 0.59 | 75% | 177.8 / 177.3 | 595.1 / 587.1 | 118.8 / 139.2 | 406.6 / 460.2 | 0% / 0% |
| 49,152 | 9,830 | 1.81 | 0.71 | 90% | 177.8 / 177.3 | 595.1 / 587.2 | 118.9 / 139.2 | 406.6 / 460.2 | 0% / 0% |

<!-- end -->

"For weights" is 0.8 of what the lanes could carry, which is what the engine's transfers reach.

**Wires or clock.** The engine lets the bus use half of metal 8 and 10 along one side of the die. 1.5 times the wires is 75% of both, and metal 10 also carries power. Three times the core clock, 0.50 GHz, on today's 27,168 wires carries the same bytes and gives the same tokens/s to 0.1%.
The engine has a switch for that (`floorplan.bus_clock_ratio: 3`), and this table uses it:

<!-- table:bus -->

| D with the bus at 1.5 times, AccelForge / analytic | tokens/s | over D | over A | Energy a token over D, busy | the same, same traffic |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, 1 user | 177.7 / 177.2 | **1.16= / 1.15=** | 1.52b / 1.52b | 0.93= / 0.94= | 0.99= / 1.01= |
| Qwen4-35B-A3B, 16 users | 595.1 / 587.1 | **1.17= / 1.16=** | 1.90 / 1.91 | 0.94= / 0.94= | 1.01= / 1.01= |
| Qwen4-35B-A3B, 64 users | 742.8 / 728.6 | **1.11= / 1.11=** | 1.95 / 1.96 | 0.96= / 0.96= | 1.00= / 1.00= |
| Qwen4-35B-A3B, prompt | 1,359.3 / 1,165.1 | **0.99= / 0.99=** | 1.38b / 1.79 | 1.00= / 1.00= | 1.00= / 1.00= |
| Qwen3-8B, 1 user | 118.8 / 139.2 | **1.17a / 1.36=** | 1.78 / 1.83b | 0.93= / 0.90= | 0.99= / 1.01= |
| Qwen3-8B, 16 users | 406.6 / 460.2 | **1.01= / 1.10=** | 1.56b / 2.02 | 1.00= / 0.97= | 1.00= / 1.00= |
| Qwen3-8B, 64 users | 434.4 / 461.9 | **1.00= / 1.10=** | 1.61b / 2.03 | 1.00= / 0.96= | 1.00= / 1.01= |
| Qwen3-8B, prompt | 478.5 / 572.5 | **1.00= / 1.00=** | 1.45b / 1.93 | 1.00= / 1.00= | 1.00= / 1.00= |
| Muse Glimmer, 1 user | 39.6 / 45.7 | **1.28= / 1.44=** | 1.82 / 1.90 | 0.92= / 0.89= | 1.01= / 1.02= |
| Muse Glimmer, 16 users | 161.9 / 162.0 | **1.00= / 1.00=** | 1.57b / 1.95 | 1.00= / 1.00= | 1.00= / 1.00= |
| Muse Glimmer, 64 users | 169.4 / 162.5 | **1.00= / 1.00=** | 1.64b / 1.95 | 1.00= / 1.00= | 1.00= / 1.00= |
| Muse Glimmer, prompt | 172.0 / 177.2 | **1.00= / 1.00=** | 1.85 / 1.97 | 1.00= / 1.00= | 1.00= / 1.00= |

<!-- end -->

- **Energy:** the bus takes 5.07 mJ a token where it took 4.99, of 131. When never idle the chip takes 6% less a token, at the same traffic 1% more. Neither order is kept at any size.
- **At one user every product waits for this bus**, dense ones too: a tile there serves one token. Those gains rest on the engine's formula; only experts were replayed.
- Qwen3-8B at 16 and 64 users gains nothing with AccelForge and 1.10 with the analytic mapper. Not resolved.
- On a prompt it brings nothing; the lane bank given up costs up to 1%.

**The buffer it needs.** Extra clocks of the experts in the replay, %:

<!-- table:bus_replay -->

| Bus, times today's | Banks | Refresh | 256 KiB | 640 KiB | 768 KiB | 1,024 KiB | 1,280 KiB |
|---|---|---|---:|---:|---:|---:|---:|
| 1.25 | xor | together |  | 4.0 | 1.2 | 0.7 |  |
| 1.25 | page | together |  | 12.5 | 9.0 | 2.8 |  |
| 1.5 | xor | together | 14.7 | 6.9 | 3.7 | 0.8 | 0.8 |
| 1.5 | page | together | 58.3 | 19.1 | 14.7 | 11.1 | 11.1 |
| 1.0 | xor | apart |  | 2.3 | 2.3 |  |  |
| 1.0 | page | apart |  |  | 2.7 |  |  |
| 1.5 | xor | apart |  |  |  | 3.6 |  |
| 1.5 | page | apart |  |  |  | 21.7 | 14.5 |

<!-- end -->

"Xor" is hashed banks, "page" the engine's map. It takes 1 MiB, with hashed banks. Left at 256 KiB the wider bus would give 565 tokens/s with hashed banks and 493 with the engine's map, not 595. The last is less than D reaches with its own buffer and today's bus.

**How sure is the bus's area?** Not very, and for silicon it hardly matters. The engine counts 14.4 um2 a lane: weak repeaters, a receiver and two flip-flops, 0.39 mm2 in all, and the same at any clock ratio.
By hand (analytical estimate): repeaters of size 6, which the slow corner needs with neighbours switching, about 7 um2; two flip-flops, 10; three bits held at each end to run at three times the clock, about 19. At 60% cell use that is 60 um2 a lane, or **1.6 mm2**. The clock tree of the bus and the crossing from 64 channels to 8 arrays are in neither figure.
D has 4 mm2 to spare. What could sink it is wiring: 158 mm2 of metal-8 track that no layout has shown to be free.

**Is it worth it?** Not before the requests are settled. If they stay as the engine has them, on paper 10 mm2 buys 1.17 on the hybrid model, where the 103 mm2 of lanes gave 1.20. If they are small it buys 1.07. The comparison settles neither. For dense models at 16 users, no.

### Read requests: how much of the gain is an assumption

The engine sends an 8-byte request for each 32 bytes read from HBM, over the same wires as the data. That is the 0.8 above: a fifth of the bus. Nobody has checked it ([what_vlsr_adds.md](what_vlsr_adds.md)). One request for each 256-byte stripe leaves 0.97 for weights:

<!-- table:requests -->

| tokens/s, AccelForge / analytic | D, 32 bytes a request | D, 256 | with 1.5 times the bus, 32 | the same, 256 | the bus's gain, 32 | **what is left, 256** |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, 1 user | 153.7 / 153.6 | 167.7 / 167.5 | 177.7 / 177.2 | 177.8 / 177.2 | 1.16= / 1.15= | **1.06= / 1.06=** |
| Qwen4-35B-A3B, 16 users | 510.3 / 504.3 | 554.5 / 547.5 | 595.1 / 587.1 | 595.1 / 587.1 | 1.17= / 1.16= | **1.07= / 1.07=** |
| Qwen4-35B-A3B, 64 users | 669.4 / 657.0 | 710.0 / 696.5 | 742.8 / 728.6 | 743.7 / 729.5 | 1.11= / 1.11= | **1.05= / 1.05=** |
| Qwen3-8B, 1 user | 101.7 / 102.2 | 112.4 / 120.7 | 118.8 / 139.2 | 118.9 / 139.2 | 1.17a / 1.36= | **1.06= / 1.15=** |
| Qwen3-8B, 16 users | 404.1 / 419.5 | 405.6 / 441.2 | 406.6 / 460.2 | 406.6 / 460.2 | 1.01= / 1.10= | **1.00= / 1.04=** |
| Qwen3-8B, 64 users | 434.0 / 420.2 | 434.3 / 442.0 | 434.4 / 461.9 | 434.4 / 462.1 | 1.00= / 1.10= | **1.00= / 1.05=** |

<!-- end -->

- **On the hybrid model at 16 users 1.17 becomes 1.07.** Small requests alone take D from 510 to 555 tokens/s with today's bus; with the wider bus they add nothing, since the wait for a sum binds already.
- A does not move. So with small requests D is 1.78 times A, not 1.63.
- D's experts then take 1.21 times the weights a second. The nearest replay, 1.25 times, wants 768 KiB with hashed banks (1.2% lost) and 1 MiB with the engine's map (2.8%).
- What the wider bus still costs is as before, 10 mm2 and three times the clock. For 1.07 that is a poor second to a change of the controller's requests.

## Against the predictions

- **Right:** 1.63 to 1.64; 312 and 510 tokens/s; one user 1.31, 64 users 1.76; the engine's energies; the bus's width; 595 against about 590; 844.5 mm2.
- **Right, from layout, with the first figures of the slices (A narrow and unrepaired):** half a percent and one percent for the added clock; 1.025 and 1.028 at 16 users in "1.00 to 1.03"; 1.02 at one user in "1.00 to 1.05"; dense models at 16 users moved by under a point.
- **Wrong:** "dense ratios within 0.02". Qwen3-8B moved from 1.52 to 1.55 at 16 users and from 1.47 to 1.52 at one: it streams from HBM fast enough to empty D's 256 KiB. "At one user A gains more from its buffer than D": D does.
- **Wrong, and named beforehand as what would show the prediction wrong:** a dense model at 16 users gains over 5% from the bus, 1.10 on Qwen3-8B, with the analytic mapper only.
- **Wrong:** the hybrid model gains 1.16 from the bus at one user, not 1.2 or more.
- **Missed:** that the address map takes 11% of the experts' time behind a wider bus at any buffer replayed.

**The requests and the final slices** ([the_chip_requests.md](../predictions/the_chip_requests.md)):

- **Right:** D at 555 with small requests (about 553 predicted), the wider bus unmoved at 595, 1.07 left of its gain (about 1.08), A unmoved; glitches change nothing.
- **Slightly off:** 1.06 left at one user, not 1.08. D's energy 1.029 and 1.031, where 1.03 to 1.035 was predicted.

**The marks** follow the rule of 26 December 2026: until then this page called the 1.63 "clear", the bus "likely" and the energy "tied within 9%", from errors both chips share.

## Not covered

- Results written and keys read while weights stream; per-bank refresh; one seed of expert picks; dense products behind the wider bus in the replay.
- From layout: 64 columns, BF16, and real pins of the SRAM macros.
- Leakage at 25 C only. The corner is the engine's 1.92, not the library's.
- The controllers' queues, and hashing in them, cost nothing here.

## Reproduce

```bash
OMP_NUM_THREADS=1 python repro/the_chip/complete_chip.py run      # about 15 minutes on 16 cores; needs AccelForge
sh physical/ramulator/install.sh                                  # once
python repro/the_chip/bus_replay.py run 4                         # four minutes on 4 cores
OMP_NUM_THREADS=1 python repro/the_chip/layout_energy.py run      # under a minute
OMP_NUM_THREADS=1 python repro/the_chip/complete_chip.py requests # small read requests, under a minute
R=physical/openroad/array_slice/results                           # new figures of the slices, and this page with them:
python repro/the_chip/layout_energy.py slices --A $R/a_wide30.json --D $R/d_flat8r30.json --narrow $R/a_stacked30.json
python repro/the_chip/complete_chip.py judge                      # the marks again, after a change of vlsr/compare.py
python repro/the_chip/chip_tables.py --write                      # the tables of this page
pytest tests/test_complete_chip_vlsr3.py
vlsr run qwen4_35b_a3b nw45_vlsr3 --exact --batch 16 --context 4096   # the chip file on its own; without --exact it interpolates between five points
```

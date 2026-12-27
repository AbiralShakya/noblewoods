# Why 840 mm2? (Dec 27, 2026)

**Because a scanner prints at most 26 x 33 mm, 858 mm2, and the large accelerators sit just under it. The repository took the round number and never gave the reason.** It hides three things. A square die of 840 mm2 cannot be printed. With two memory stacks the rebalanced chip starts to wait for its edge near 590 mm2, and as a square of 840 it gives 19% less for each mm2 than at 500. And for each wafer, four dies of 210 give more tokens than one of 840 at nearly any defect density, while for each dollar of package one large die wins.

**Corrected the same day.** The first run counted bus wires along the whole side of the die. They start under the memory stacks, 12.8 mm wide each, and the chips the count touches were priced again with it ([edge_wires.md](edge_wires.md), `accuracy.bus_edge: stacks`). Up to 681 mm2 two stacks stand on two sides and bring in up to twice the wires, so the rebalanced chip is up to 11% faster at 400 to 600 mm2; one stack on a large die brings in 0.60 of them, so Qwen3-8B's rebalanced chip is 15% slower at 840. The edge took over at 331 to 355 mm2 by the first count.

Decode, 16 users, 4,096 tokens, INT8 weights, 45 nm, 25 C, the engine's published clock of 6.02 ns. Speeds and energies are **simulations** by this engine; yields and prices are **estimates**; no chip exists. Predictions, written first, in two parts: [die_size.md](../predictions/die_size.md).
`python repro/die_size/run.py one`, `four.py`, `python repro/edge_wires/run.py sizes`, then `report.py`: about a quarter of an hour with two workers, and it resumes.

![Tokens a second for each mm2 against die size](die_size.svg)

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## 1. The reason

| | mm2 | Source |
|---|---:|---|
| The scanner's field, 26 x 33 mm | 858 | [the maker's page](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d): "max exposure field size of 26 mm x 33 mm" |
| A100, H100 | 826, 814 | [NVIDIA](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) |
| Graphcore IPU | 832 | [TPU v4 paper](https://arxiv.org/abs/2304.01433), its table of rivals |
| TPU v3, TPU v4 | under 700, under 600 | the same paper |

So 840 is the size of the largest class of accelerator, not of all of them.

**In this repository** the number is in the first commit (Dec 10), in `fabric_hbm.yaml`, as "square 45 nm die area budget". No reason is given. The engine refuses more than 850, which its catalog calls a round number. The 29.0 mm side is the square root of 840 and nothing more.

**A square of 29.0 mm does not fit a field 26 mm wide.** The largest square is 26 x 26, 676 mm2. A real die of 840 is about 26 x 32.3 mm. Its bus has 1.06 times the wires of the square with both stacks on a side of 32.3 mm, and 1.19 times with one on each side of 26.0.

**What the choice assumes:** one die, no chiplets, every die works, and silicon costs nothing.

## 2. What it hides: the edge

**Two ways to fill a die.** *Plain*: as many 64x64 arrays as fit, each with 32 sum ports, an 8-row loader and its 128 lanes. *Rebalanced*: 64 ports, a 16-row loader and 1.5 to 2.5 times the lanes for each array, the fastest counted. Each array brings 256 KiB beside it and 256 KiB of shared SRAM. Recurrent state and caches are held in HBM. HBM4 stacks: two for Qwen4-35B-A3B, whose 58 GB do not fit one of 48 GiB, one for Qwen3-8B.

**The smallest chip.** The engine lets no stack overhang the die, so a side of at least 14.2 mm, **202 mm2**. At 100 mm2 there is no chip: the stack is wider than the die, and one array with its controllers needs 104 mm2. At 200 it misses by 0.06 mm, so 210 is shown. A stack allowed to overhang would lift the first limit and not the second.

<!-- table:sizes -->
| Die, mm2 | Qwen4-35B-A3B plain: tokens/s, a mm2 | rebalanced | ratio | Qwen3-8B plain | rebalanced | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 80.3, 0.38 | 79.9, 0.38 | 1.00 | 68.4, 0.33 | 105.8, 0.50 | 1.55 |
| 300 | 119.5, 0.40 | 158.0, 0.53 | 1.32 | 100.5, 0.34 | 153.9, 0.51 | 1.53 |
| 400 | 158.8, 0.40 | 281.7, 0.70 | 1.77 | 162.3, 0.41 | 204.1, 0.51 | 1.26 |
| 500 | 196.4, 0.39 | 364.3, 0.73 | 1.85 | 191.8, 0.38 | 245.7, 0.49 | 1.28 |
| 600 | 266.2, 0.44 | 424.9, 0.71 | 1.60 | 217.1, 0.36 | 300.8, 0.50 | 1.39 |
| 720 | 305.7, 0.42 | 437.8, 0.61 | 1.43 | 268.0, 0.37 | 334.2, 0.46 | 1.25 |
| 840 | 370.4, 0.44 | 492.9, 0.59 | 1.33 | 296.2, 0.35 | 334.5, 0.40 | 1.13 |
<!-- end -->

**The equation.** An expert's weights wait for the loader or for the bus, and all of the bus starts under the stacks. Its results leave by the same bus, a quarter as many bytes again. With $n$ arrays that load $r$ rows a clock, a die of $A$ mm2, $E$ mm of edge where wires start and 234 bytes a clock through each mm of it (half of metals 8 and 10), the bus is the slower one when

$$1.25 \times 64\,r\,n > 234\,E, \qquad n = \frac{A - F}{a}$$

where $F$ = 60 mm2 for two stacks' controllers and buffers and $a$ is an array with its share of everything, 74 mm2 plain and 81 to 86 rebalanced. $E$ is 17.3 mm a stack, its own 12.8 and the two ends of its controllers, and never more than the side it stands on. Two stacks give 34.6 mm on two sides, and 26.1 to 29.0 on one side of a square from 681 mm2 on. **Logic grows with the die and the edge with the stacks.**

| By hand, two stacks | The edge takes over at |
|---|---:|
| Plain, 8 rows | 843 mm2, all but the scanner's field itself |
| Rebalanced, 16 rows | **575 to 602 mm2** |

The engine agrees at every size run. The rebalanced chip waits for its edge in none of its step up to 600 mm2, 45% at 720 and 48% at 840; the plain chip never does. Qwen3-8B, with one stack, meets its edge as well: the rebalanced chip from 600 mm2 on, for 42 to 48% of its step.

- **Rebalanced, Qwen4-35B-A3B: best at 500 mm2**, 0.73 tokens a second for each mm2, within 4% from 400 to 600, and 19% less at 840.
- **Plain: no best size.** It gains a little up to 840, as two stacks' 60 mm2 are shared by more arrays.
- **Qwen3-8B, rebalanced: flat within 5% up to 600 mm2**, then 22% less at 840, for want of wires. A second stack brings them: 415.0 tokens a second at 840 and not 334.5.

**It turns round with the outline.** The square is the worst shape near 840: both stacks just fit on one side. A die 26.0 mm wide has one on each of two sides.

| Rebalanced, Qwen4-35B-A3B | Square | 32.3 wide x 26.0 | 26.0 wide |
|---|---:|---:|---:|
| 720 mm2 | 437.8 | - | 484.0 |
| 840 mm2 | 492.9 | 504.5 | 531.2 |

At 26.0 wide the loss from 500 to 840 mm2 is 13% and not 19%. **840 is not the best size for each mm2 either way.**

**Energy, mJ a token.** "Same traffic" gives every fleet the same silicon and 0.38 (Qwen4-35B-A3B) or 0.33 tokens a second for each mm2, with idle power charged.

| Die, mm2 | Qwen4-35B-A3B, never idle: plain, rebalanced | same traffic | Qwen3-8B, never idle | same traffic |
|---:|---:|---:|---:|---:|
| 210 | 422, 411 | 423, 411 | 326, 252 | 326, 328 |
| 400 | 260, 175 | 268, 261 | 216, 193 | 240, 239 |
| 600 | 195, 146 | 214, 207 | 197, 173 | 206, 205 |
| 840 | 170, 141 | 183, 175 | 181, 174 | 186, 187 |

A large die saves energy because fewer stacks stand by. At the same traffic the two ways of filling are within 5%.

**7 nm:** [split_by_node.md](split_by_node.md) has the runs. An array with its parts is 7 to 8 mm2 there and each mm of edge carries 1.7 times the wires, so the edge takes over at far smaller dies.

## 3. Yield and cost

Negative binomial, $Y = (1 + AD/\alpha)^{-\alpha}$, with $\alpha$ = 2. **The defect density $D$ is an assumption.** Published points: about 0.09 for a 7 nm process in volume and 0.10 for 5 nm ([sources](../../vlsr/presets/fabric/dollar_model.yaml)); none was found for 45 nm. A 300 mm wafer with 3 mm of edge lost: 58 dies of 840 mm2, or 278 of 210.

| Defects a cm2 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---:|---:|---:|---:|---:|
| Good dies of 840 mm2 (share) | 40 (0.68) | 29 (0.50) | 17 (0.30) | 11 (0.20) | 6 (0.10) |
| Good dies of 210 mm2 (share) | 251 (0.90) | 228 (0.82) | 190 (0.68) | 161 (0.58) | 120 (0.43) |
| Thousand tokens/s a wafer, rebalanced, Qwen4-35B-A3B, dies of 400 | 31.9 | 26.8 | 19.7 | 15.1 | 9.6 |
| Thousand tokens/s a wafer, rebalanced, Qwen4-35B-A3B, dies of 600 | 27.6 | 21.6 | 14.3 | 10.1 | 5.8 |
| Thousand tokens/s a wafer, rebalanced, Qwen4-35B-A3B, dies of 840 | 19.5 | 14.2 | 8.4 | 5.6 | 3.0 |
| The same, four of 210 sharing a step | 24.3 | 22.0 | 18.4 | 15.6 | 11.6 |

With $\alpha$ of 1 and 5 an 840 mm2 die yields 0.54 and 0.46 at 0.1, so $D$ matters more than the clusters.

**Four dies of 210 that share each step** hold eight arrays and four stacks, in a ring, and were priced by `vlsr/chiplets.py`.

| 16 users | One of 840 | Four of 210, one step | Four of 210, each with its own 16 users |
|---|---:|---:|---:|
| Qwen4-35B-A3B, plain | 370.4 | 223.0 (-40%) | 321 |
| Qwen4-35B-A3B, rebalanced | 492.9 | 387.1 (-21%) | 320 |
| Qwen3-8B, plain | 296.2 | 254.0 (-14%) | 274 |
| Qwen3-8B, rebalanced | 334.5 | 391.4 (+17%) | 423 |

- **Four dies bring four stacks' edge.** That is why they beat one die with one stack on Qwen3-8B. With two stacks the 840 mm2 die gives 415.0.
- **What the split costs is work done four times and two arrays fewer, not the links.** The links take 14 to 24 uJ a token of 236 to 351 mJ. At the measured 0.29 pJ a bit of a [published die-to-die link](https://doi.org/10.1109/jssc.2026.3651425), about twice the engine's, they stay at 0.02% or less. Each port's 256 GB/s needs 0.2 to 1.6 mm of edge at the [published 165 to 1,317 GB/s a mm](https://www.uciexpress.org/_files/ugd/0c1418_dc86d84bd42446dcb864480002db8f05.pdf). The silicon of the ports is not charged; 10% of a die is a common assumption, and these dies have 2 to 10% left.
- **For each wafer the four small dies win** from 0.01 defects a cm2 up for the rebalanced chip and from 0.06 for the plain one; on Qwen3-8B always. At 0.1 they give 22.0 thousand tokens a second against 14.2.
- **Spare arrays take most of that away.** If one array in nine may be dead and every die is sold with eight, 0.1 defects give the 840 mm2 die 19.9 thousand. Real large dies do this: the H100 is sold with 132 of its 144 processor blocks on, by the same NVIDIA page.
- **For each dollar of package one large die wins**, at every density here. HBM is $429 a stack and a good 840 mm2 die $79 (at 0.1, 45 nm wafer prices). One package costs $1,369, or $2.78 for each token a second; four dies with four stacks $2,399, or $6.20; with two stacks shared among them, a route nobody has shown here, still $3.62 at the same speed.
- **Small dies alone are slower for each user:** 6.6 tokens a second on Qwen3-8B against 20.9.

## What to do with it

1. Keep 840 as the size for a comparison at the scanner's limit, and give the reason. Draw it 26 x 32.3 mm.
2. The engine now takes both, when asked: `accuracy: {use: corrected, bus_edge: stacks}` and `floorplan: {outline_mm: [26.0, 32.3]}`, at 7 nm too.
3. Do not quote the rebalanced chip's gain at one size only: 1.85 times plain at 500 mm2, 1.33 at 840.

## Against the predictions

As first run, on the old count of wires. The predictions for the new count are in [edge_wires.md](edge_wires.md).

| | Predicted | Found |
|---|---|---|
| Edge takes over, rebalanced | first 440 to 480 mm2, then 370 | between 300 and 400; 331 to 355 by hand. **First a miss:** I forgot the results on the bus |
| Edge takes over, plain | first 1,190, then 850 | not up to 840; 842 by hand |
| Rebalanced at 300, 500 and 720; plain | free, waits, waits; never waits | true |
| Tokens a mm2, plain, from the best small size to 840 | loses 5 to 20% | **miss:** it gains 11% from 400 |
| The same, rebalanced | loses 15 to 30% | **14%**, just outside |
| Rebalanced over plain, 400 and 840 | 1.6, 1.4 | **1.73**, 1.33 |
| One stack against two | within 3% | **miss:** two are up to 5% faster on Qwen3-8B at the same arrays; Qwen4-35B-A3B needs two |
| Two sides: 840, 400, Qwen3-8B | 1.10 to 1.22, 1.02 to 1.06, under 1.05 | 1.22, 1.03, 1.01 |
| Energy falls from 200 to 840 | 15 to 40% | **60% plain and 66% rebalanced** on Qwen4-35B-A3B, **45%** and 34% on Qwen3-8B: miss in three of four |
| One step split over four dies | loses 20 to 35% | 40% plain, 21% rebalanced; 15% and 1% on Qwen3-8B: **miss** in three of four |
| Four small dies win a wafer | above 0.05 | above 0.06 plain, 0.01 rebalanced |

## Not shown

- The clock is the engine's. At the library's slow corner every speed falls ([closed_loop.md](closed_loop.md)); arrays and bus slow together, so the crossing stays.
- The engine's arrays are drawn about twice too large. At their real size more fit, and the edge takes over at a smaller die still.
- With nine arrays or more, each design was also run with arrays sharing eight regions of SRAM. That starves Qwen3-8B (226 against 300 tokens a second for ten plain arrays) and changes nothing on Qwen4-35B-A3B; the faster layout is shown, one region an array.
- The added sum ports have not been routed clean ([fixed_area.md](fixed_area.md)). Heat, power delivery, test and design cost are left out.

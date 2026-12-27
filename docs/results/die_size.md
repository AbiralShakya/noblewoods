# Why 840 mm2? (Dec 27, 2026)

**Because a scanner prints at most 26 x 33 mm, 858 mm2, and the large accelerators sit just under it. The repository took the round number and never gave the reason.** It hides three things. A square die of 840 mm2 cannot be printed. The rebalanced chip starts to wait for its edge at about 330 mm2, so its last 500 mm2 give less than its first. And for each wafer, four dies of 210 give more tokens than one of 840 at nearly any defect density, while for each dollar of package one large die wins.

**Corrected the same day ([two_sides.md](two_sides.md)).** The engine, and so this page, counts bus wires along the whole side of the die. They start under the memory stacks, 12.8 mm wide each. So two sides give an 840 mm2 die 1.20 times the wires and not 2, and the split 1.08 times the speed and not 1.22: **840 is not shown to be the best size again.** And two stacks do not fit one side of a die under 681 mm2, so smaller dies have two sides already and more wires than counted here: by hand the rebalanced chip starts to wait for its edge near **590 mm2, not at 331 to 355**. The plain chips and the yields are untouched.

Decode, 16 users, 4,096 tokens, INT8 weights, 45 nm, 25 C, the engine's published clock of 6.02 ns. Speeds and energies are **simulations** by this engine; yields and prices are **estimates**; no chip exists. Predictions, written first, in two parts: [die_size.md](../predictions/die_size.md).
`python repro/die_size/run.py one`, `run.py two`, `four.py`, then `report.py`: about ten minutes with two workers, and it resumes.

![Tokens a second for each mm2 against die size](die_size.svg)

## 1. The reason

| | mm2 | Source |
|---|---:|---|
| The scanner's field, 26 x 33 mm | 858 | [the maker's page](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d): "max exposure field size of 26 mm x 33 mm" |
| A100, H100 | 826, 814 | [NVIDIA](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) |
| Graphcore IPU | 832 | [TPU v4 paper](https://arxiv.org/abs/2304.01433), its table of rivals |
| TPU v3, TPU v4 | under 700, under 600 | the same paper |

So 840 is the size of the largest class of accelerator, not of all of them.

**In this repository** the number is in the first commit (Dec 10), in `fabric_hbm.yaml`, as "square 45 nm die area budget". No reason is given. The engine refuses more than 850, which its catalog calls a round number. The 29.0 mm side is the square root of 840 and nothing more.

**A square of 29.0 mm does not fit a field 26 mm wide.** The largest square is 26 x 26, 676 mm2. A real die of 840 is about 26 x 32.3 mm. Its HBM side would carry 0.90 times the wires we count, or 1.11 times, depending on which side it is (by hand).

**What the choice assumes:** one die, no chiplets, every die works, and silicon costs nothing.

## 2. What it hides: the edge

**Two ways to fill a die.** *Plain*: as many 64x64 arrays as fit, each with 32 sum ports, an 8-row loader and its 128 lanes. *Rebalanced*: 64 ports, a 16-row loader and 1.5 to 2.5 times the lanes for each array, the fastest counted. Each array brings 256 KiB beside it and 256 KiB of shared SRAM. Recurrent state and caches are held in HBM. HBM4 stacks: two for Qwen4-35B-A3B, whose 58 GB do not fit one of 48 GiB, one for Qwen3-8B.

**The smallest chip.** The engine lets no stack overhang the die, so a side of at least 14.2 mm, **202 mm2**. At 100 mm2 there is no chip: the stack is wider than the die, and one array with its controllers needs 104 mm2. At 200 it misses by 0.06 mm, so 210 is shown. A stack allowed to overhang would lift the first limit and not the second.

<!-- table:sizes -->
| Die, mm2 | Qwen4-35B-A3B plain: tokens/s, a mm2 | rebalanced | ratio | Qwen3-8B plain | rebalanced | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 80.3, 0.38 | 79.9, 0.38 | 1.00 | 68.4, 0.33 | 105.8, 0.50 | 1.55 |
| 300 | 119.5, 0.40 | 158.0, 0.53 | 1.32 | 100.5, 0.34 | 153.9, 0.51 | 1.53 |
| 400 | 158.8, 0.40 | 274.2, 0.69 | 1.73 | 162.3, 0.41 | 204.3, 0.51 | 1.26 |
| 500 | 196.4, 0.39 | 340.2, 0.68 | 1.73 | 191.9, 0.38 | 246.5, 0.49 | 1.28 |
| 600 | 266.2, 0.44 | 383.1, 0.64 | 1.44 | 217.6, 0.36 | 320.7, 0.53 | 1.47 |
| 720 | 305.7, 0.42 | 437.8, 0.61 | 1.43 | 270.3, 0.38 | 376.1, 0.52 | 1.39 |
| 840 | 370.4, 0.44 | 492.9, 0.59 | 1.33 | 300.0, 0.36 | 395.3, 0.47 | 1.32 |
<!-- end -->

**The equation.** An expert's weights wait for the loader or for the bus, and all of the bus crosses one side of the die. Its results leave by the same bus, a quarter as many bytes again. With $n$ arrays that load $r$ rows a clock, a side of $S$ mm and 234 bytes a clock through each mm of it (half of metals 8 and 10), the bus is the slower one when

$$1.25 \times 64\,r\,n > 234\,S, \qquad n = \frac{S^2 - F}{a}$$

where $F$ = 60 mm2 for two stacks' controllers and buffers and $a$ is an array with its share of everything, 74 mm2 plain and 81 to 86 rebalanced. Logic grows with $S^2$ and the edge with $S$.

| By hand | The edge takes over at |
|---|---:|
| Plain, 8 rows | 842 mm2, all but the scanner's field itself |
| Rebalanced, 16 rows | **331 to 355 mm2** |
| Rebalanced, HBM on two sides | 1,003 to 1,099 mm2: never, below the field |

The engine agrees at every size run. The rebalanced chip waits for its edge in 0% of its step at 300 mm2, 37% at 400 and 48% at 840; the plain chip never does. Qwen3-8B never does either: its products hold a tile for 16 clocks or more, and the bus needs fewer.

- **Rebalanced, Qwen4-35B-A3B: best at 400 to 500 mm2**, 0.69 tokens a second for each mm2, and 14% less at 840.
- **Plain: no best size.** It gains a little up to 840, as two stacks' 60 mm2 are shared by more arrays.
- **Qwen3-8B: flat within 12%** for the rebalanced chip. Whole arrays leave gaps, so differences of 5% between neighbours are rounding.

**It turns round if the HBM sits on two sides.** The engine sends the whole bus through one side even where its own rules place the two stacks on two. With twice the wires the 840 mm2 rebalanced chip gives 601.7 tokens a second and not 492.9, 1.22 times, and 0.72 for each mm2, a little more than at 400 (0.70). Then 840 is the best size again. It adds no logic; the second side's wires are not laid out.

**Energy, mJ a token.** "Same traffic" gives every fleet the same silicon and 0.38 (Qwen4-35B-A3B) or 0.33 tokens a second for each mm2, with idle power charged.

| Die, mm2 | Qwen4-35B-A3B, never idle: plain, rebalanced | same traffic | Qwen3-8B, never idle | same traffic |
|---:|---:|---:|---:|---:|
| 210 | 422, 411 | 423, 411 | 326, 252 | 326, 328 |
| 400 | 260, 177 | 268, 261 | 216, 193 | 240, 239 |
| 600 | 195, 153 | 214, 206 | 197, 170 | 206, 206 |
| 840 | 170, 141 | 183, 175 | 181, 167 | 187, 189 |

A large die saves energy because fewer stacks stand by. At the same traffic the two ways of filling are within 5%.

**7 nm: by hand only.** The engine takes a 45 nm outline of at most 850 mm2 and shrinks it, so it cannot fill a large 7 nm die; that needs a change in `vlsr/fabric.py`. There an array with its parts is 7 to 8 mm2 and the engine's bus carries 3.4 times the bytes a clock through each mm. The same equation then puts the edge at about 85 mm2 plain and 30 rebalanced, under the 202 mm2 that the stacks ask for. **At 7 nm every die that can hold its HBM waits for its edge**, if filled with arrays of this kind and used for experts.

## 3. Yield and cost

Negative binomial, $Y = (1 + AD/\alpha)^{-\alpha}$, with $\alpha$ = 2. **The defect density $D$ is an assumption.** Published points: about 0.09 for a 7 nm process in volume and 0.10 for 5 nm ([sources](../../vlsr/presets/fabric/dollar_model.yaml)); none was found for 45 nm. A 300 mm wafer with 3 mm of edge lost: 58 dies of 840 mm2, or 278 of 210.

| Defects a cm2 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---:|---:|---:|---:|---:|
| Good dies of 840 mm2 (share) | 40 (0.68) | 29 (0.50) | 17 (0.30) | 11 (0.20) | 6 (0.10) |
| Good dies of 210 mm2 (share) | 251 (0.90) | 228 (0.82) | 190 (0.68) | 161 (0.58) | 120 (0.43) |
| Thousand tokens/s a wafer, rebalanced, Qwen4-35B-A3B, dies of 400 | 31.0 | 26.1 | 19.2 | 14.7 | 9.4 |
| Thousand tokens/s a wafer, rebalanced, Qwen4-35B-A3B, dies of 600 | 24.9 | 19.5 | 12.9 | 9.1 | 5.3 |
| Thousand tokens/s a wafer, rebalanced, Qwen4-35B-A3B, dies of 840 | 19.5 | 14.2 | 8.4 | 5.6 | 3.0 |
| The same, four of 210 sharing a step | 24.3 | 22.0 | 18.4 | 15.6 | 11.6 |

With $\alpha$ of 1 and 5 an 840 mm2 die yields 0.54 and 0.46 at 0.1, so $D$ matters more than the clusters.

**Four dies of 210 that share each step** hold eight arrays and four stacks, in a ring, and were priced by `vlsr/chiplets.py`.

| 16 users | One of 840 | Four of 210, one step | Four of 210, each with its own 16 users |
|---|---:|---:|---:|
| Qwen4-35B-A3B, plain | 370.4 | 223.0 (-40%) | 321 |
| Qwen4-35B-A3B, rebalanced | 492.9 | 387.1 (-21%) | 320 |
| Qwen3-8B, plain | 300.0 | 254.0 (-15%) | 274 |
| Qwen3-8B, rebalanced | 395.3 | 391.4 (-1%) | 423 |

- **What the split costs is work done four times and two arrays fewer, not the links.** The links take 14 to 24 uJ a token of 236 to 351 mJ. At the measured 0.29 pJ a bit of a [published die-to-die link](https://doi.org/10.1109/jssc.2026.3651425), about twice the engine's, they stay at 0.02% or less. Each port's 256 GB/s needs 0.2 to 1.6 mm of edge at the [published 165 to 1,317 GB/s a mm](https://www.uciexpress.org/_files/ugd/0c1418_dc86d84bd42446dcb864480002db8f05.pdf). The silicon of the ports is not charged; 10% of a die is a common assumption, and these dies have 2 to 10% left.
- **For each wafer the four small dies win** from 0.01 defects a cm2 up for the rebalanced chip and from 0.06 for the plain one; on Qwen3-8B always. At 0.1 they give 22.0 thousand tokens a second against 14.2.
- **Spare arrays take most of that away.** If one array in nine may be dead and every die is sold with eight, 0.1 defects give the 840 mm2 die 19.9 thousand. Real large dies do this: the H100 is sold with 132 of its 144 processor blocks on, by the same NVIDIA page.
- **For each dollar of package one large die wins**, at every density here. HBM is $429 a stack and a good 840 mm2 die $79 (at 0.1, 45 nm wafer prices). One package costs $1,369, or $2.78 for each token a second; four dies with four stacks $2,399, or $6.20; with two stacks shared among them, a route nobody has shown here, still $3.62 at the same speed.
- **Small dies alone are slower for each user:** 6.6 tokens a second on Qwen3-8B against 24.7.

## What to do with it

1. Keep 840 as the size for a comparison at the scanner's limit, and give the reason. Draw it 26 x 32.3 mm.
2. Proposed, not made, since it voids stored results: let `controller_route` take the sides the stacks sit on and the die's true outline, and let the 7 nm path take an outline of its own.
3. Do not quote the rebalanced chip's gain at one size only: 1.73 times plain at 400 mm2, 1.33 at 840.

## Against the predictions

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

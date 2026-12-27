# Die size: predictions (Dec 27, 2026, before the runs)

The question: what does the choice of 840 mm2 hide? 45 nm, decode, 16 users, 4,096 tokens, partial sums in the SRAM beside each array, recurrent state and caches in HBM. Areas below are the engine's, from compiles only; no step had been priced at any size but 840 when this was written.

**Two ways to fill a die.** Plain: 64x64 arrays, each with 32 sum ports, an 8-row loader and its 128 lanes, as many as fit. Rebalanced: fewer arrays, each with 64 ports, a 16-row loader and 1.5 to 2.5 times the lanes. Each array brings 256 KiB beside it and 256 KiB of shared SRAM. One or two HBM4 stacks, whichever is faster.

**What fits (compiles).** A stack takes 30 mm2 of controllers and stream buffer; a plain array 74, a rebalanced one 86 to 90. A stack needs a side of 13.0 mm in the engine, because its body does not overhang the die: 169 mm2. **At 100 mm2 there is no chip:** the stack is wider than the die, and one array with its controllers needs 104 mm2.

**The equation.** An expert's tile of 64x64 weights waits for the loader, 64/r clocks, or for its share of the bus, 4096 n / B. All of the bus crosses one side S, on metals 8 and 10: B = 234 S bytes a clock with S in mm. The bus takes over when

    64 r n > 234 S,   with n = (S^2 - 30) / a

- Plain, r = 8, a = 74: S = 34.5 mm, **1,190 mm2. Above the scanner's field: a plain chip never meets its edge.**
- Rebalanced, r = 16, a = 86 to 90: S = 21 to 22 mm, **440 to 480 mm2.**
- HBM itself never binds: one stack's 2.05 TB/s would need a side of 53 mm to be carried in.
- Dense products at 16 tokens hold a tile for 16 clocks or more, so Qwen3-8B meets the edge only where it reads its keys and values.

**Tokens a second for each mm2 of die, 16 users**

| Die, mm2 | Qwen4-35B-A3B plain | rebalanced | Qwen3-8B plain | rebalanced |
|---|---:|---:|---:|---:|
| 100 | none | none | none | none |
| 200 | 0.40 to 0.53 | 0.70 to 0.90 | 0.32 to 0.40 | 0.45 to 0.58 |
| 400 | 0.45 to 0.55 | 0.70 to 0.82 | 0.36 to 0.44 | 0.48 to 0.58 |
| 600 | 0.42 to 0.50 | 0.64 to 0.75 | 0.34 to 0.40 | 0.46 to 0.55 |
| 840 | 0.41 to 0.44 | 0.57 to 0.63 | 0.34 to 0.38 | 0.45 to 0.52 |

1. The best size for each mm2 is 200 to 400 mm2 and not 840. From there to 840 the rebalanced chip loses 15 to 30% a mm2 on Qwen4-35B-A3B, the plain chip 5 to 20%.
2. Rebalanced over plain falls as the die grows past the crossing: about 1.6 at 400, 1.4 at 840, on Qwen4-35B-A3B.
3. One stack is as fast as two at every size, within 3%, since the bus and not the stack is the limit.
4. Joules a token when never idle are lowest at 840, because the stack's standby is shared by more tokens; from 200 to 840 they fall by 15 to 40%.

**Yield and cost.** Negative binomial, cluster parameter 2, 0.1 defects/cm2: an 840 mm2 die yields 0.50, a 210 mm2 die 0.82 (by hand). At that density four dies of 210 give at least 1.5 times the good silicon of one of 840. One step split over four such dies loses 20 to 35% of its rate, mostly to work that every die repeats and little to the links (this repository found 25% for another chip). So on silicon alone four small dies win above about 0.05 defects/cm2; with memory and package counted they do not at 45 nm, because the good die is a small part of the price.

## Second prediction (Dec 27, after the Qwen4-35B-A3B rows at 400 to 840 mm2, before any row below)

**The first equation missed.** The rebalanced chip of 400 mm2 already waits for its edge. I had forgotten that an expert's results leave over the same bus its weights arrive on: 0.25 bytes for each byte of weights. And Qwen4-35B-A3B needs 58 GB, more than one 48 GiB stack, so its chips carry two stacks and 60 mm2 of controllers and buffers; prediction 3 cannot be tested on it. The equation becomes

    1.25 x 64 r n > 234 S,   with n = (S^2 - 60) / a

It sorts the eight priced chips correctly, which is no test, since they suggested it. New predictions:

1. Edge takes over at S = 19 mm, about **370 mm2**, for the rebalanced chip, and at 29 mm, about **850 mm2, the scanner's field itself**, for the plain one.
2. New sizes, Qwen4-35B-A3B: at 300 mm2 the rebalanced chip (2 or 3 arrays) does not wait for its edge in any expert; at 500 (4 or 5 arrays) and 720 (7 arrays) it does in all. The plain chip does at none of them.
3. **Below 676 mm2 two stacks cannot sit on one side, 13 mm each, so the bus has two sides to cross.** The engine gives it one. With two, B doubles and the rebalanced chip's crossing moves to S = 34 mm, 1,150 mm2: no expert waits for the edge at any size here. At 840 mm2 that gives 1.10 to 1.22 times the tokens on Qwen4-35B-A3B, at 400 mm2 1.02 to 1.06, on Qwen3-8B under 1.05.

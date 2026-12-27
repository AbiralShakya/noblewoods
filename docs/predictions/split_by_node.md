# Does the split change at 7 and at 5 nm? Predictions (Dec 27, 2026, before the runs)

ASAP7 and ASAP5 are open predictive kits, not a foundry's process. 16 users, decode, 4,096 tokens, INT8 weights, two HBM4 stacks throughout.

**Read before predicting.** The engine's 7 nm chip runs at 5.29 ns, only 12% faster than the 45 nm one (6.02): the routed BF16 cell gained 12%, not the 3 times a new process might suggest. Its bus was sized on
the 840 mm2 outline and the die shrunk to 201.6 mm2 afterwards, so it has the wires of a 29 mm edge on a 14.2 mm die. Here the bus is sized on the die it is on.

## By hand

Clocks an array spends on one 64 x 64 tile of weights, with A arrays, r rows loaded a clock, M tokens sharing the tile, p sum ports of 8 bytes for each array:

t = max(M, 64/r, 512 M / (8 p), 4,096 A / bus, 4,096 A / HBM)

Bus: half the tracks of one die side at 0.32 um, two bits a clock each, 80% used. HBM: 2.78 TB/s, 14,700 bytes a clock.

| Die, mm2 | Bus, bytes a clock | An expert (M = 1 or 2): bus takes over at, 8 rows | 16 rows | Dense (M = 16): bus takes over at, 32 ports | 64 ports |
|---|---:|---:|---:|---:|---:|
| 201.6 | 4,440 | 9 arrays | 4 | 35 | 17 |
| 400 | 6,250 | 12 | 6 | 49 | 24 |
| 840 | 9,060 | 18 | 9 | 71 | 35 |
| HBM, any die | 14,700 | 29 | 14 | 115 | 57 |

An array with its share of lanes and SRAM takes about 1.5 mm2, so more than 100 fit on the smallest die: **the bus stops the chip long before the area does.**

## Predicted

1. The bus sized on its own die costs the published 7 nm chip (8 arrays, 346.8 tokens/s) 0 to 5%: 4,096 x 8 / 4,440 is 7.4 clocks, just under the loader's 8.
2. What binds at the best count: the bus on every die for all three models, HBM on none, because the bus carries less than HBM gives even at 840 mm2.
3. The best rebalanced chip (64 ports, 16 rows, twice the lanes for each array) over the best plain one on the same die: 1.00 to 1.15 for each model and die, against 1.2 to 1.6 at 45 nm. Area is no longer scarce, so a plain chip buys with more arrays what
the split bought with ports. The split then needs about half as many arrays for the same speed, which is an energy and area gain and not a speed.
4. The plain chip's best count: 16 to 32 arrays for Qwen4-35B-A3B, 32 to 64 for the dense models.
5. The best chip at 840 mm2 over the best at 201.6: 1.3 to 1.9, from the bus alone.
6. A bus clocked at 3 times the arrays' clock and not 2 (it closes at 0.637 GHz, this would be 0.568) gives the 201.6 mm2 die 1.2 to 1.45.

## 5 nm

ASAP5 has no cell library: four cell layouts (inverter, NAND2, NOR2, flip-flop), transistor models and a paper. No Liberty file, so no direct synthesis. Plan: map the same multiply-adds to those four kinds of cell in all three
processes, with ASAP5's areas from its layouts and its delays simulated from its transistor models if a compiler for them can be had here; and to the full libraries at 45 and 7 nm, which shows what four cells cost.

7. ASAP7 to ASAP5, logic area: 0.45 to 0.55, so a density gain of 1.8 to 2.2 where the engine has 1.84 (published for a foundry's 7 to 5 nm).
8. ASAP7 to ASAP5, delay of the same netlist: 0.80 to 1.00. The engine keeps the 45 nm clock at 5 nm, so it is slower than it should be.
9. The engine's default route to 5 nm (by rule from 45 nm) puts logic area at 0.030 of 45 nm; I expect the synthesized ratio nearer to 0.05, the value of its `node_chain` option.
10. SRAM: 0.021 against 0.027 um2 a bit cell is 0.78, where logic is 0.54. The same chip's SRAM share of the die goes up by about 1.4 times. The split does not change with it, because at 201.6 mm2 neither is scarce.

## Second round, written after the first 7 nm runs and before these

The first runs show the bus binding and the best chips leaving a third to two thirds of the die empty. So: what is worth putting there?

11. The bus from two sides of the die, not one (one HBM4 stack stands at each of two edges): 1.25 to 1.5 times on 201.6 mm2 for Qwen4-35B-A3B. On 840 mm2 the wires then carry more than HBM gives (3.4 against 2.8 TB/s), and HBM takes over.
12. The spare area filled with shared SRAM (0.32 mm2 a MiB): 1.00 to 1.10 for Qwen4-35B-A3B, whose recurrent state it can hold; under 1.03 for the dense models, whose caches of some 10 GB do not fit.
13. 5 nm with ASAP5's synthesized area (0.37 of ASAP7's) and a clock 1.5 times ASAP7's: 1.2 to 1.5 times the 7 nm chip on the same die, because the bus is clocked with the arrays. Against a 7 nm chip whose bus runs at that same speed: within 10%.
Rebalanced over plain stays at 1.15 or less.
14. 45 nm, 840 mm2, Muse Glimmer, the split of fixed_area.md over ten plain arrays: 1.2 to 1.6.

## Third round, one question, before its runs

The SRAM that filled the spare area gave 0.94 to 1.00: it kept 512 ports, and the recurrent state waited there and not at the bus. With 8 times the ports (4,096, still under one in ten of its macros):

15. Qwen4-35B-A3B: 1.00 to 1.03 on 202 mm2 (207 MiB hold a fifth of the state), 1.08 to 1.18 on 840 mm2, where all of the 1 GB of state fits. Dense models: 0.98 to 1.02.

## Fourth round, before its runs: with the bus from two sides, does the split pay again?

16. Rebalanced over plain, both with two sides of wires, each at the faster of two counts: 1.15 to 1.35, back towards 45 nm's 1.33 to 1.36, except on 202 mm2 where area holds both.

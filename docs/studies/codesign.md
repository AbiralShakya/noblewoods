# The machine and the model together

26 December 2026. What is the best accelerator if language models stop using dense attention, what is the best model if bandwidth costs a tenth, and what becomes of both on 64 chips?
Speeds are **simulations** by the engine with two mappers, or **analytical estimates** where it says "equation". No chip here exists; array areas are estimates from slices ([array_area.md](../results/array_area.md)). **Quality is not modelled: nothing here says how well a model would learn.** Predictions, committed first: [codesign.md](../predictions/codesign.md).

- **(a) The best accelerator hardly changes.** One chip is best or level for grouped attention at 4k, for the hybrid and for recurrence, and 8 to 10% behind for either attention at 32k. A chip built for grouped attention is the safe mistake; one built for recurrence or for latent keys is not. *I had predicted the opposite.*
- **(b) The best model does not change.** On this die ten times cheaper bandwidth makes every family 1.09 to 1.23 times as fast, and the recurrent stays the fastest. *Not expected.* Bandwidth would choose between the two kinds of attention on a die 8 to 16 times as fast.
- **(c) On 64 chips the model matters more and the two drift apart.** Grouped attention takes 1.5 times the recurrent step at 4k and 5.6 times at 32k, against 1.2 and 3.4 on one chip. *Expected.* A slow network hides it at 4k.

## The families

Qwen4-35B-A3B with one part changed; whole models and active parameters within 2.1%, mixers within 4%.

| | Mixer of the 40 layers | Exists as a trained model? |
|---|---|---|
| grouped | reads every key; 20 query heads on 2 key heads | the kind does (Llama, Qwen3), not this one |
| latent | reads every key as 576 numbers; 30 heads | the kind does (DeepSeek V2, V3), not this one |
| hybrid | 30 Gated DeltaNet, 10 that read 2,048 keys an index picks | **yes, this is Qwen4-35B-A3B** |
| recurrent | 40 Gated DeltaNet | none of this size that we know of |

*Experts*: 8 of 256 and a shared one. *Thin*: dense with the experts' active parameters. A dense model cannot also match the total; with the total, 33.7 billion, a step takes 1.2 to 6 times as long as with experts (equation).

## (a) If dense attention goes

840 mm2 at the slices' array area, complete chips, two HBM4 stacks. The equation ranked 4,262 splits at each corner; the engine priced its first choices, their neighbours and the best splits so far, D and E.

<!-- table:machines -->

| Machine | Arrays | Rows loaded | Ports, bytes a clock | Lanes | Bus | mm2 |
|---|---|---:|---:|---:|---:|---:|
| D | 8 of 64x64 | 16 | 4,096 | x2.5 | x1 | 559 |
| E | 8 of 128x64 | 16 | 8,192 | x3 | x1 | 829 |
| ports | 16 of 64x64 | 8 | 16,384 | x2.5 | x1.5 | 839 |
| balanced | 16 of 128x32 | 16 | 8,192 | x2.5 | x1.5 | 828 |
| balanced, wide arrays | 8 of 128x64 | 16 | 8,192 | x2.5 | x1.5 | 813 |
| lanes | 11 of 128x32 | 32 | 5,632 | x4 | x1.5 | 816 |
| multipliers | 10 of 128x64 | 16 | 5,120 | x1.5 | x1.5 | 839 |
| multipliers, 64 rows | 19 of 64x64 | 8 | 9,728 | x2 | x1 | 829 |
| prompt | 8 of 128x64 | 8 | 8,192 | x3.5 | x1.5 | 817 |

<!-- end -->

<!-- table:corners -->

| 16 users, experts | Best machine | tokens/s, AccelForge / analytic | What binds (analytic) | Runner-up, behind | D, behind |
|---|---|---:|---|---|---:|
| grouped, 4k | balanced, wide arrays | 627 / 680 | multipliers 91%, lanes 9% | balanced, 2% | 61% |
| latent, 4k | multipliers | 464 / 463 | multipliers 58%, bus 28% | balanced, wide arrays, 5% | 72% |
| hybrid, 4k | balanced, wide arrays | 748 / 750 | multipliers 70%, lanes 23% | balanced, 3% | 48% |
| recurrent, 4k | lanes | 773 / 786 | bus 47%, multipliers 32% | balanced, wide arrays, 0% | 43% |
| grouped, 32k | ports | 222 / 232 | multipliers 96%, lanes 4% | balanced, wide arrays, 8% | 89% |
| latent, 32k | multipliers, 64 rows | 105 / 105 | multipliers 88%, bus 9% | multipliers, 0% | 93% |
| hybrid, 32k | balanced, wide arrays | 733 / 734 | multipliers 69%, lanes 23% | balanced, 3% | 48% |
| recurrent, 32k | lanes | 773 / 786 | bus 47%, multipliers 32% | balanced, wide arrays, 0% | 43% |

<!-- end -->

At 128k the order is the same and the best machines are those of 32k. There the grouped and latent models need 228 and 153 GB where the chip has 103, and were priced as if they fit.

**Time lost on a machine made for another model:**

<!-- table:matrix -->

| Time lost by this model | on its own best | on the machine for grouped | for latent | for hybrid | for recurrent |
|---|---|---:|---:|---:|---:|
| grouped, 4k | balanced, wide arrays | 0 | 9% | 0% | 17% |
| latent, 4k | multipliers | 5% | 0 | 5% | 28% |
| hybrid, 4k | balanced, wide arrays | 0% | 15% | 0 | 4% |
| recurrent, 4k | lanes | 0% | 14% | 0% | 0 |
| grouped, 32k | ports | 0 | 28% | 8% | 42% |
| latent, 32k | multipliers, 64 rows | 6% | 0 | 10% | 47% |
| hybrid, 32k | balanced, wide arrays | 6% | 36% | 0 | 4% |
| recurrent, 32k | lanes | 8% | 37% | 0% | 0 |

<!-- end -->

**Why so little.** A 2,048-byte key serves 10 query heads: 5 products a byte, near what the chip does for each byte of its bus. The experts load the bus alike under every mixer. What is left to specialize is ports, which cached keys pass, and lanes, which update the recurrent state.
**Where it breaks.** The 42% is 24% with one mapper and 67% with the other: AccelForge passes every key through local SRAM twice, the analytic mapper once. No RTL here decides that.
**At today's array area** the answer is the same: eight 64x64 arrays, 16 rows loaded, 8,192 bytes of ports, lanes x2 and the fast bus (835 mm2) are the equation's first for all but long latent attention, and in the engine 12 to 18% faster than D except for latent keys (0 to 7%).
**Prompts of 32k:** eight 128x64 arrays, 8 rows loaded, lanes x3.5 serve three families; latent loses 6% there. **One user:** the same chip leads, but only chips chosen at 16 users were priced.

## (b) If bandwidth costs a tenth

The price covers HBM controllers, bus, refresh buffer, standby and energy a byte. Die 840 mm2, power 90 W (equation; it binds only for attention from 32k on at today's price). The die's edge is taken as no limit. Up to four times today's bus, the most our interposer has room for.

<!-- table:price -->

| ms a step, 16 users, experts | bandwidth at today's price | 3 times cheaper | 10 times cheaper | faster by |
|---|---:|---:|---:|---:|
| grouped, 4k | 24.5 | 20.9 | 20.9 | **1.17** |
| latent, 4k | 36.0 | 31.3 | 30.8 | **1.17** |
| hybrid, 4k | 20.2 | 17.2 | 16.5 | **1.22** |
| recurrent, 4k | 18.6 | 16.0 | 15.6 | **1.19** |
| grouped, 32k | 75.0 | 69.1 | 69.1 | **1.09** |
| latent, 32k | 158.0 | 136.4 | 136.4 | **1.16** |
| hybrid, 32k | 20.6 | 17.6 | 16.7 | **1.23** |
| recurrent, 32k | 18.6 | 16.0 | 15.6 | **1.19** |

<!-- end -->

**Why.** Three times cheaper buys nearly all of it. Then multipliers, ports and lanes bind. At 45 nm this die does a few products for each byte, so bandwidth is not what it lacks.

**When would it matter?** Give the die the speed of a newer node, all on it $y$ times as fast. Grouped keys need 5 products a byte and latent keys 28, so by hand latent wins from about 16 products a byte on. The equation, best machine each time, fastest attention in bold:

<!-- table:balance -->

| Step over the recurrent model's: grouped, latent (equation) | 4k, bandwidth x1 cheaper | 4k, bandwidth x10 cheaper | 32k, bandwidth x1 cheaper | 32k, bandwidth x10 cheaper |
|---|---:|---:|---:|---:|
| die x1 | **1.38**, 2.02 | **1.34**, 2.06 | **4.87**, 9.71 | **4.62**, 9.75 |
| die x4 | **1.22**, 1.40 | **1.31**, 2.03 | **4.00**, 5.36 | **4.40**, 9.23 |
| die x16 | 1.18, **1.11** | **1.34**, 1.85 | 3.35, **2.97** | **4.60**, 8.23 |
| die x32 | 1.16, **1.07** | **1.29**, 1.55 | 3.34, **2.57** | **4.25**, 5.81 |

<!-- end -->

**Cheap bandwidth undoes the case for latent keys, and a faster die makes it.** Recurrence stays ahead in every cell. The hybrid is within 12% of it up to 32k.

## (c) 64 chips, the experts spread

16 users a chip. The network adds to these times and is an estimate, twice: a latency fitted on A100s and one published for a GB200 rack.

<!-- table:scale -->

| 64 chips, 16 users each | Best machine | ms, AccelForge / analytic | What binds (analytic) | Runner-up, behind | Its best on one chip, ms | Network, ms: two estimates |
|---|---|---:|---|---|---:|---:|
| grouped, 4k | balanced, wide arrays | 17.5 / 15.5 | multipliers 86%, lanes 14% | E, 1% | 24.5 | 28.2, 0.5 |
| latent, 4k | multipliers, 64 rows | 27.1 / 27.0 | multipliers 85%, lanes 12% | prompt, 0% | 34.6 | 28.2, 0.5 |
| hybrid, 4k | prompt | 12.5 / 12.5 | multipliers 55%, lanes 31% | E, 4% | 21.4 | 28.2, 0.5 |
| recurrent, 4k | prompt | 11.2 / 11.2 | multipliers 60%, lanes 40% | E, 7% | 20.5 | 28.2, 0.5 |
| grouped, 32k | ports | 64.0 / 61.0 | multipliers 95%, lanes 5% | balanced, wide arrays, 9% | 70.5 | 28.2, 0.5 |
| latent, 32k | multipliers, 64 rows | 139.4 / 139.3 | multipliers 97% | ports, 10% | 152.1 | 28.2, 0.5 |
| hybrid, 32k | prompt | 13.4 / 13.3 | multipliers 58%, lanes 29% | E, 3% | 21.8 | 28.2, 0.5 |
| recurrent, 32k | prompt | 11.2 / 11.2 | multipliers 60%, lanes 40% | E, 7% | 20.5 | 28.2, 0.5 |

<!-- end -->

**Why.** An expert serves 32 tokens and not 1.3, so experts leave the bus and nearly the loader ([split_by_scale.md](../results/split_by_scale.md)). What stays is the mixer.
**The machine:** hybrid and recurrent want 8 rows loaded and lanes x3.5, attention still wants ports. The recurrent model on its best one-chip machine loses 19% here, and grouped attention 43% at 32k on the recurrent one's.
**With the slower network,** 28 ms a step, grouped takes 1.1 times the recurrent's step at 4k and 2.3 at 32k: the choice of model stops mattering at 4k until the network is fast.

## How far to trust it

- **The equation against the engine,** at 16 and 64 users: 0.8 to 1.2 in most points, up to 1.8 for attention on chips with few ports. At one user it is too fast, by up to 40%. One term, keys through local SRAM, was added after the first engine run had shown it missing.
- **The planner.** AccelForge can put recurrent state into shared SRAM before partial sums. All chips here have 2 MiB of it. Every 16-user corner of (a) and (c) was priced again with state and caches held in HBM, and the faster plan counts: it moved none of 180 points by more than 0.5%.
- Differences under 5% are not findings, and no error of each side by itself is included ([COMPARE.md](../COMPARE.md)).
- **Predictions that failed:** the bus as the limit of long attention (multipliers and ports); the recurrent chip as the safe one; grouped attention gaining most from cheap bandwidth; lanes x4 to x5 for recurrence as a large gain (1%).
- **Open:** skew between experts, one 64-chip layout only, training, the busiest chip, energy of (a) and (c).

```bash
P="python repro/codesign/codesign_study.py"; export OMP_NUM_THREADS=1        # needs AccelForge; 14 to 16 cores
$P screen; $P bandwidth; $P scale                       # the equation, two minutes
$P engine; $P scale_engine; $P bandwidth_engine         # about 25 minutes
$P --write                                              # this page's tables; without --write also those with no room here
```
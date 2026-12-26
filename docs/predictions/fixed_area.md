# Prediction: how to split 840 mm2 between multipliers, local SRAM ports and weight loading

Written on 26 December 2026, 2:04 PM Pacific, before any of the changed designs below was priced by me.

**What I had seen.** The whole ledger of the published 64x64 chip (`nw45_vlsr_realistic`) at every point, with both mappers. From an outside audit and from this repository's own pages: the 128x64 chip (351.2 tokens/s on Qwen4-35B-A3B at 16 users, 326.7 on Qwen3-8B), the same with the old loader (252.0), the five-array chip (435.3), and 2 MiB of shared SRAM with 64x64 arrays under the analytic mapper (no change in speed). So "tall", "tall, old loader" and part of "less shared" are checks, not predictions. Everything else is a prediction.

**What is fixed.** One 840 mm2 die at 45 nm, two HBM4 stacks, 6.02 ns, 4,096 tokens of context, 25 C, INT8 with a BF16 cache, the corrections of `accuracy: corrected`.

## The rule

A tile of $R$ rows and $C$ columns that serves $M$ tokens holds one of $A$ arrays for

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8\,C M A}{P}\right)\ \text{clocks},$$

with $r$ rows of weights loaded a clock and $P$ bytes a clock from the local SRAM. The last term is $128 M/R$ for 32,768 multipliers and 2,048 bytes a clock. `repro/fixed_area/predict.py` applies it to each operation of the priced baseline and to nothing else.

## What it says before any run

1. **The tall array is not needed for the gain. Ports are.** The local SRAM has 512 macros of 4 KiB and uses 256 a clock. Using all 512 gives a 64-row array the same third term, $64M/R = M$, as 128 rows. In this engine that costs no area. At 16 users of Qwen4-35B-A3B: ports alone 1.17, the tall array with its faster loader 1.12 by the rule (1.149 is known). **I expect ports alone to match or beat the published headline on Qwen4-35B-A3B at 16 and 64 users.**
2. The two together add almost nothing over either: both remove the same term.
3. The old loader on 128 rows loses at every user count on Qwen4-35B-A3B and at one user everywhere, because experts and single users wait $R/r = 16$ clocks where they waited 8.
4. A faster loader on the old arrays (16 rows, paid for with 1 MiB of shared SRAM) gains about 1.3 at one user and 1.10 at 16 on Qwen4-35B-A3B. That is the expert term. It should gain nothing on Qwen3-8B above one user.
5. More arrays with the old ports gain nothing on the dense models at 16 and 64 users. More SRAM capacity with the old arrays gains nothing anywhere.
6. The best split of those listed is ten to eleven 64-row arrays or five 128-row ones, all ports in use, and half as many vector lanes again, with 2 MiB of shared SRAM: about 1.47 to 1.49 at 16 users of Qwen4-35B-A3B.
7. Energy at the same traffic moves by less than 3% for ports, loader and shape. More arrays cost up to 3%, from their leakage. Less shared SRAM saves about 2% (1.3 W of leakage out of about 57).

## Every design, times as fast as the baseline (first row: tokens/s, a known simulation)

| Name | Arrays | Rows loaded a clock | Local ports, bytes a clock | Local, shared SRAM, MiB | Vector lanes |
|---|---|---:|---:|---|---:|
| base | 8 of 64x64 | 8 | 2,048 | 2, 16 | 1 |
| ports | 8 of 64x64 | 8 | **4,096** | 2, 16 | 1 |
| loader | 8 of 64x64 | **16** | 2,048 | 2, **15** (to fit) | 1 |
| tall, old loader | **4 of 128x64** | 8 | 2,048 | 2, 16 | 1 |
| tall | 4 of 128x64 | **16** | 2,048 | 2, 16 | 1 |
| tall + ports | 4 of 128x64 | 16 | **4,096** | 2, 16 | 1 |
| less shared | 8 of 64x64 | 8 | 2,048 | 2, **2** | 1 |
| more local | 8 of 64x64 | 8 | 2,048 | **4**, **14** (to fit) | 1 |
| more local + its ports | 8 of 64x64 | 8 | **8,192** | 4, 14 | 1 |
| more arrays | **11 of 64x64** | 8 | 2,048 | 2, 2 | 1 |
| more arrays + ports | 11 of 64x64 | 8 | **4,096** | 2, 2 | 1 |
| more lanes | 8 of 64x64 | 8 | 2,048 | 2, 2 | **2** |
| five tall | **5 of 128x64** | 16 | 2,040 | 2, 2 | 1 |
| ports + lanes | 8 of 64x64 | 8 | 4,096 | 2, 2 | 2 |
| ports + 10 arrays + 1.5 lanes | 10 of 64x64 | 8 | 4,096 | 2, 2 | 1.5 |
| five tall + ports + 1.5 lanes | 5 of 128x64 | 16 | 4,080 | 2, 2 | 1.5 |

### Mapper: accelforge

| Design | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Muse, 1 | Muse, 16 | Muse, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 64.3 tok/s | 261.0 tok/s | 269.4 tok/s | 113.7 tok/s | 305.6 tok/s | 374.9 tok/s | 20.8 tok/s | 102.8 tok/s | 103.4 tok/s |
| ports | 1.023 | 1.248 | 1.284 | 1.019 | 1.169 | 1.242 | 1.007 | 1.515 | 1.554 |
| loader | 1.360 | 1.000 | 1.000 | 1.315 | 1.101 | 1.062 | 1.363 | 1.000 | 1.000 |
| tall, old loader | 0.539 | 0.887 | 0.907 | 0.579 | 0.791 | 0.908 | 0.526 | 1.431 | 1.482 |
| tall | 1.009 | 1.245 | 1.302 | 1.004 | 1.115 | 1.168 | 1.003 | 1.431 | 1.482 |
| tall + ports | 1.023 | 1.260 | 1.319 | 1.021 | 1.175 | 1.252 | 1.007 | 1.574 | 1.639 |
| less shared | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| more local | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| more local + its ports | 1.023 | 1.248 | 1.284 | 1.027 | 1.205 | 1.293 | 1.007 | 1.540 | 1.581 |
| more arrays | 1.273 | 1.000 | 1.000 | 1.241 | 1.111 | 1.070 | 1.306 | 1.001 | 1.000 |
| more arrays + ports | 1.344 | 1.450 | 1.471 | 1.271 | 1.378 | 1.395 | 1.328 | 1.565 | 1.570 |
| more lanes | 1.002 | 1.007 | 1.007 | 1.093 | 1.110 | 1.137 | 1.003 | 1.012 | 1.012 |
| five tall | 1.205 | 1.349 | 1.382 | 1.174 | 1.267 | 1.275 | 1.220 | 1.577 | 1.597 |
| ports + lanes | 1.025 | 1.258 | 1.295 | 1.116 | 1.322 | 1.460 | 1.010 | 1.544 | 1.585 |
| ports + 10 arrays + 1.5 lanes | 1.249 | 1.409 | 1.427 | 1.286 | 1.468 | 1.531 | 1.236 | 1.584 | 1.589 |
| five tall + ports + 1.5 lanes | 1.249 | 1.557 | 1.645 | 1.289 | 1.487 | 1.597 | 1.236 | 1.924 | 2.004 |

### Mapper: analytic

| Design | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Muse, 1 | Muse, 16 | Muse, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 72.5 tok/s | 225.9 tok/s | 226.3 tok/s | 113.5 tok/s | 300.5 tok/s | 367.0 tok/s | 22.8 tok/s | 83.0 tok/s | 83.1 tok/s |
| ports | 1.000 | 1.538 | 1.539 | 1.019 | 1.208 | 1.272 | 1.000 | 1.861 | 1.866 |
| loader | 1.307 | 1.053 | 1.052 | 1.323 | 1.099 | 1.059 | 1.301 | 1.000 | 1.000 |
| tall, old loader | 0.529 | 1.173 | 1.175 | 0.581 | 0.814 | 0.930 | 0.521 | 1.750 | 1.756 |
| tall | 1.000 | 1.538 | 1.539 | 1.004 | 1.152 | 1.196 | 1.000 | 1.830 | 1.833 |
| tall + ports | 1.000 | 1.620 | 1.627 | 1.021 | 1.227 | 1.300 | 1.000 | 2.036 | 2.045 |
| less shared | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| more local | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| more local + its ports | 1.000 | 1.620 | 1.627 | 1.027 | 1.258 | 1.344 | 1.000 | 2.036 | 2.045 |
| more arrays | 1.295 | 1.053 | 1.052 | 1.239 | 1.107 | 1.068 | 1.295 | 1.000 | 1.000 |
| more arrays + ports | 1.295 | 1.668 | 1.667 | 1.269 | 1.386 | 1.407 | 1.295 | 1.899 | 1.903 |
| more lanes | 1.003 | 1.006 | 1.005 | 1.093 | 1.108 | 1.134 | 1.003 | 1.010 | 1.010 |
| five tall | 1.217 | 1.640 | 1.641 | 1.173 | 1.276 | 1.291 | 1.223 | 1.834 | 1.837 |
| ports + lanes | 1.003 | 1.551 | 1.552 | 1.116 | 1.370 | 1.496 | 1.003 | 1.896 | 1.900 |
| ports + 10 arrays + 1.5 lanes | 1.219 | 1.650 | 1.651 | 1.285 | 1.475 | 1.547 | 1.228 | 1.913 | 1.917 |
| five tall + ports + 1.5 lanes | 1.219 | 1.962 | 1.969 | 1.288 | 1.552 | 1.659 | 1.228 | 2.525 | 2.537 |

## The audit's two scripts

- Stress (array, SRAM, lane and bus times of the tall chip made longer): speed keeps its order in 99, 95, 83, 58 and 29% of draws at 0, 5, 10, 15 and 20%, within one point of the audit's. The energy shares will not reproduce, because the comparison now shares the errors of parts both chips have.
- A100 rescoring: the same to every digit, since it reads stored files.

## Where the rule is weakest

- Attention. Only 18.5% of its local SRAM traffic is taken to be partial sums, a share read off the known 128x64 ledger of one model at one user count.
- It knows nothing of capacity. More sums or more arrays can stop two waves from overlapping in the local SRAM; the engine will show that, the rule will not.
- Eleven arrays share eight regions of SRAM. The rule treats the ports as one pool.
- Using all 512 macros leaves none idle to absorb two requests for the same macro. Neither the rule nor the engine charges that.

---

# Added before the RTL run (the engine's decode results at 16 users were known by then)

`repro/architecture_review/rtl` holds one array with its loader, feeder and sums, and takes the accesses a column of sums makes a clock as a parameter: 1 on the 64x64 chip, 2 on the 128x64 one. **64 rows, 8 rows loaded a clock and 2 accesses has not been run before.** It is the "ports" design.

| Clocks for one of eight arrays, 16 users, refresh together | 64x64, 1 access (known) | 64x64, 2 accesses, predicted | 128x64, 2 accesses, one of four (known) |
|---|---:|---:|---:|
| Dense product, 2,048 x 8,192, 16 tokens | 16,700 | 8,500, between 8,350 and 8,700 | 8,604 |
| Expert products together | 84,765 | the same within 0.5% | 85,134 |

- No wrong sum, and no clash of a read and a write at one macro: tiles start 16 clocks apart, five blocks take turns, and each column's two macros serve one read and one write a clock.
- If a clash shows, the ports design needs more macros than are installed, and the finding falls.

---

# Added at 2:13 PM Pacific, before any of these was priced (the first table's 16-user results were known)

Known by then, at 16 users: ports alone beats the tall array on all three models with both mappers; eleven 64x64 arrays on eight regions of SRAM lose to eight on Qwen3-8B with AccelForge (202 against 261), which the rule did not see; the RTL agrees with "ports".

`repro/fixed_area/grid.py` ranks about 2,000 splits that fit the die by the rule alone. Three sets follow from it: a path of single changes from the published chip to the best split with 64x64 arrays, the rule's first choices for other mixes of work, and the limits of the ports.

**Path.** Each row adds one change to the row above; "full" is the last, and the three rows after it take one change back.

| Design | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Muse, 1 | Muse, 16 | Muse, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 64.3 tok/s | 261.0 tok/s | 269.4 tok/s | 113.7 tok/s | 305.6 tok/s | 374.9 tok/s | 20.8 tok/s | 102.8 tok/s | 103.4 tok/s |
| 1 ports | 1.023 | 1.248 | 1.284 | 1.019 | 1.169 | 1.242 | 1.007 | 1.515 | 1.554 |
| 2 shared SRAM to 2 MiB | 1.023 | 1.248 | 1.284 | 1.019 | 1.169 | 1.242 | 1.007 | 1.515 | 1.554 |
| 3 loader, 16 rows | 1.450 | 1.522 | 1.588 | 1.349 | 1.309 | 1.343 | 1.389 | 1.515 | 1.554 |
| 4 lanes x2.5 | 1.456 | 1.540 | 1.608 | 1.574 | 1.551 | 1.667 | 1.395 | 1.550 | 1.591 |
| 5 local SRAM to 4 MiB | 1.456 | 1.540 | 1.608 | 1.574 | 1.551 | 1.667 | 1.395 | 1.550 | 1.591 |
| 6 its ports too | 1.465 | 1.574 | 1.647 | 1.598 | 1.616 | 1.760 | 1.400 | 1.642 | 1.690 |
| full, old ports | 1.365 | 1.008 | 1.008 | 1.529 | 1.268 | 1.254 | 1.369 | 1.015 | 1.015 |
| full, old loader | 1.026 | 1.260 | 1.297 | 1.146 | 1.407 | 1.590 | 1.010 | 1.576 | 1.619 |
| full, old lanes | 1.459 | 1.555 | 1.626 | 1.365 | 1.355 | 1.403 | 1.394 | 1.603 | 1.649 |

### Mapper: analytic

| Design | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Muse, 1 | Muse, 16 | Muse, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 72.5 tok/s | 225.9 tok/s | 226.3 tok/s | 113.5 tok/s | 300.5 tok/s | 367.0 tok/s | 22.8 tok/s | 83.0 tok/s | 83.1 tok/s |
| 1 ports | 1.000 | 1.538 | 1.539 | 1.019 | 1.208 | 1.272 | 1.000 | 1.861 | 1.866 |
| 2 shared SRAM to 2 MiB | 1.000 | 1.538 | 1.539 | 1.019 | 1.208 | 1.272 | 1.000 | 1.861 | 1.866 |
| 3 loader, 16 rows | 1.307 | 1.668 | 1.667 | 1.357 | 1.356 | 1.374 | 1.301 | 1.897 | 1.900 |
| 4 lanes x2.5 | 1.312 | 1.687 | 1.686 | 1.584 | 1.611 | 1.705 | 1.317 | 1.941 | 1.944 |
| 5 local SRAM to 4 MiB | 1.312 | 1.687 | 1.686 | 1.584 | 1.611 | 1.705 | 1.317 | 1.941 | 1.944 |
| 6 its ports too | 1.312 | 1.786 | 1.791 | 1.608 | 1.701 | 1.836 | 1.317 | 2.163 | 2.172 |
| full, old ports | 1.312 | 1.061 | 1.060 | 1.538 | 1.261 | 1.245 | 1.307 | 1.012 | 1.012 |
| full, old loader | 1.003 | 1.638 | 1.644 | 1.146 | 1.475 | 1.659 | 1.004 | 2.086 | 2.095 |
| full, old lanes | 1.307 | 1.765 | 1.770 | 1.373 | 1.419 | 1.458 | 1.301 | 2.081 | 2.088 |

**Other splits.**

| Design | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Muse, 1 | Muse, 16 | Muse, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 64.3 tok/s | 261.0 tok/s | 269.4 tok/s | 113.7 tok/s | 305.6 tok/s | 374.9 tok/s | 20.8 tok/s | 102.8 tok/s | 103.4 tok/s |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.465 | 1.594 | 1.704 | 1.600 | 1.622 | 1.769 | 1.400 | 1.694 | 1.768 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.462 | 1.585 | 1.694 | 1.488 | 1.494 | 1.588 | 1.398 | 1.675 | 1.748 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.454 | 1.788 | 1.916 | 1.265 | 1.270 | 1.290 | 1.385 | 1.865 | 1.940 |
| 10 of 128x32, 16 rows | 1.247 | 1.546 | 1.633 | 1.208 | 1.397 | 1.474 | 1.233 | 1.944 | 2.026 |

### Mapper: analytic

| Design | Qwen3-8B, 1 | Qwen3-8B, 16 | Qwen3-8B, 64 | Qwen4-35B-A3B, 1 | Qwen4-35B-A3B, 16 | Qwen4-35B-A3B, 64 | Muse, 1 | Muse, 16 | Muse, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 72.5 tok/s | 225.9 tok/s | 226.3 tok/s | 113.5 tok/s | 300.5 tok/s | 367.0 tok/s | 22.8 tok/s | 83.0 tok/s | 83.1 tok/s |
| 8 of 128x32, 32 rows, lanes x2.5 | 1.312 | 1.786 | 1.791 | 1.610 | 1.708 | 1.846 | 1.317 | 2.163 | 2.172 |
| 8 of 128x32, 32 rows, lanes x1.5 | 1.310 | 1.777 | 1.782 | 1.497 | 1.569 | 1.654 | 1.312 | 2.139 | 2.147 |
| 5 of 128x64, 32 rows, lanes x0.75 | 1.280 | 1.973 | 1.978 | 1.285 | 1.320 | 1.334 | 1.291 | 2.420 | 2.430 |
| 10 of 128x32, 16 rows | 1.217 | 1.947 | 1.955 | 1.207 | 1.456 | 1.530 | 1.223 | 2.483 | 2.495 |

**How many of the ports must work.** 16 users only.
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 64.3 tok/s | 261.0 tok/s | 269.4 tok/s | 113.7 tok/s | 305.6 tok/s | 374.9 tok/s | 20.8 tok/s | 102.8 tok/s | 103.4 tok/s |
| ports, a quarter | 1.019 | 1.129 | 1.134 | 1.008 | 1.073 | 1.091 | 1.006 | 1.168 | 1.169 |
| ports, half | 1.023 | 1.192 | 1.199 | 1.013 | 1.128 | 1.159 | 1.007 | 1.315 | 1.317 |
| ports, three quarters | 1.023 | 1.241 | 1.251 | 1.016 | 1.157 | 1.211 | 1.007 | 1.445 | 1.448 |
| base, 1 sum | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| base, 2 sums | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ports, 1 sum | 1.023 | 1.248 | 1.284 | 1.019 | 1.169 | 1.242 | 1.007 | 1.515 | 1.554 |

- Break-even with the tall array (1.149 on Qwen4-35B-A3B, 16 users): at about 60% of the added ports.
- **Sums a block.** The rule ignores the wait for a sum, so this is by hand from D = 3R + 2. With one sum the ports are worth little on Qwen3-8B, since a BF16 fold waits 194 clocks: about 200 tokens/s, against 147 for the tall array. With two sums ports reach 98% of their best and the tall array 75%. So the 64-row array needs half as many sums.
- The three single removals from "full": the ports cost most on the dense models, the lanes on the hybrid one, the loader at one user.

---

# Added at 2:14 PM Pacific: the forward pass, and one region of SRAM an array

**The forward pass** is prefill of one 4,096-token prompt. A training forward pass of Qwen4-35B-A3B and of Muse Glimmer does not fit in two stacks (137 and 105 GB of 103). With AccelForge the dense models take minutes and gigabytes a point there, so only Qwen4-35B-A3B is run with both mappers. Every tile serves thousands of tokens, so the loader is worth nothing and the ports are worth less with AccelForge, which keeps most sums in the shared SRAM.

### Mapper: accelforge

| Design | Qwen4-35B-A3B, prefill |
|---|---:|
| base | 987.2 tok/s |
| ports | 1.054 |
| loader | 1.000 |
| tall, old loader | 1.039 |
| tall | 1.039 |
| tall + ports | 1.056 |
| less shared | 1.000 |
| more local | 1.000 |
| more local + its ports | 1.056 |
| more arrays | 1.098 |
| more arrays + ports | 1.188 |
| more lanes | 1.137 |
| five tall | 1.192 |
| ports + lanes | 1.208 |
| ports + 10 arrays + 1.5 lanes | 1.282 |
| five tall + ports + 1.5 lanes | 1.372 |

### Mapper: analytic

| Design | Qwen3-8B, prefill | Qwen4-35B-A3B, prefill | Muse, prefill |
|---|---:|---:|---:|
| base | 297.4 tok/s | 650.3 tok/s | 89.9 tok/s |
| ports | 1.862 | 1.530 | 1.925 |
| loader | 1.000 | 1.000 | 1.000 |
| tall, old loader | 1.762 | 1.509 | 1.873 |
| tall | 1.762 | 1.509 | 1.873 |
| tall + ports | 2.023 | 1.585 | 2.123 |
| less shared | 1.000 | 1.000 | 1.000 |
| more local | 1.000 | 1.000 | 1.000 |
| more local + its ports | 2.023 | 1.585 | 2.123 |
| more arrays | 1.000 | 1.018 | 1.000 |
| more arrays + ports | 1.908 | 1.639 | 1.941 |
| more lanes | 1.007 | 1.086 | 1.006 |
| five tall | 1.762 | 1.571 | 1.877 |
| ports + lanes | 1.886 | 1.742 | 1.946 |

The path:

### Mapper: accelforge

| Design | Qwen4-35B-A3B, prefill |
|---|---:|
| base | 987.2 tok/s |
| 1 ports | 1.054 |
| 2 shared SRAM to 2 MiB | 1.054 |
| 3 loader, 16 rows | 1.054 |
| 4 lanes x2.5 | 1.244 |
| 5 local SRAM to 4 MiB | 1.244 |
| 6 its ports too | 1.246 |
| full, old ports | 1.169 |
| full, old loader | 1.246 |
| full, old lanes | 1.056 |

### Mapper: analytic

| Design | Qwen3-8B, prefill | Qwen4-35B-A3B, prefill | Muse, prefill |
|---|---:|---:|---:|
| base | 297.4 tok/s | 650.3 tok/s | 89.9 tok/s |
| 1 ports | 1.862 | 1.530 | 1.925 |
| 2 shared SRAM to 2 MiB | 1.862 | 1.530 | 1.925 |
| 3 loader, 16 rows | 1.862 | 1.530 | 1.925 |
| 4 lanes x2.5 | 1.891 | 1.791 | 1.951 |
| 5 local SRAM to 4 MiB | 1.891 | 1.791 | 1.951 |
| 6 its ports too | 2.057 | 1.867 | 2.155 |
| full, old ports | 1.008 | 1.105 | 1.007 |
| full, old loader | 2.057 | 1.867 | 2.155 |
| full, old lanes | 2.023 | 1.585 | 2.123 |

**One region an array.** Eleven 64x64 arrays on eight regions lost to eight arrays on the dense models with AccelForge (0.77 at 16 users). An array reaches one region's ports, so with eleven arrays some share. I expect that cutting the SRAM into as many regions as arrays removes the loss: at least 0.98 with the old ports, and with all the ports at least 1.35 on Qwen3-8B at 16 users.

---

# Added before its run: another process corner

The three chips once more with `corner: library_deeper`, dot-product tiles, the wide SRAM cell, the HBM interface and per-channel standby ([one_corner.md](../results/one_corner.md)), 15 MiB of shared SRAM so that they fit. Qwen4-35B-A3B, 16 users.

- The clock is 6.8 ns for all three, so the ratios move little. Ports over the base: 1.17 to 1.22. Tall over the base: 1.12 to 1.17. Ports stay ahead of tall.
- If the order turned round here, the finding would rest on one choice of corner.

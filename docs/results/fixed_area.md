# How to split 840 mm2 between multipliers, SRAM ports, loader and lanes (Dec 26, 2026)

**Every figure here is a simulation by this repository's engine, except the RTL clocks and one hand estimate of wires, both marked.** No such chip exists and none of these splits has been laid out.
The predictions were committed first: [fixed_area.md](../predictions/fixed_area.md). What is fixed: one 840 mm2 die at 45 nm, two HBM4 stacks, the corrections of `nw45_vlsr_realistic`, 4,096 tokens of context, 25 C.

## The answer

The headline was: eight 64x64 arrays loaded 8 rows a clock become four 128x64 arrays loaded 16, and Qwen4-35B-A3B at 16 users runs 1.149 times as fast.

**1. The number reproduces. Its reason was wrong.** The gain belongs to the ports of the local SRAM, not to the height of the array. The 2 MiB of local SRAM are 512 macros of 4 KiB, and the chip reads or writes 256 of them a clock.
Use all 512 and keep the 64x64 arrays and the old loader, and the same model gains 1.20. The same holds on the two dense models, with both mappers.

**2. Ports against the tall array is a tie at 16 users, not a win** (74% of draws). The case for ports is that they need no new array, and that two separate sums a block are enough: with two, the tall array loses 27% on Qwen3-8B and the ports design under 1%.

**3. The best split keeps the eight old arrays.** All 512 ports in use, 16 rows loaded a clock, 2.5 times the vector lanes, and 2 MiB of shared SRAM where there were 16: **491 tokens/s against 305.6, 1.61 times, in 780 mm2.** The two mappers agree within 1.2%. For the dense models the lanes are wasted, and the ports and the loader do the work.

**4. No split saves energy at the same traffic that this comparison can tell from zero.** A busy chip shows 9 to 25% less for each token; that is standby spread over more tokens.

**5. It turns round** in favour of the tall array if fewer than 63% of the added ports can be used (82% for Qwen3-8B). The ports alone stop being a clear gain over the base once on-die times are 15% longer than modelled; the whole split is still clear at 20%. And a dense model at many users wants the lanes' area for arrays. See [the conditions](#where-the-recommendation-turns-round).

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

<!-- end -->

"Of which loader" is the write path and its delay registers, an analytical estimate, inside the arrays' figure.

## One change at a time

Times as fast as the base, AccelForge / analytic mapper. No mark: the paired comparison calls the order clear (95% of draws or more). `?`: likely (80%). `=`: tied.

<!-- table:path -->

<!-- end -->

"Full" is row 6. The three rows after it take one change back. Without the ports almost nothing is left on the dense models.

**What each change took off the step, Qwen4-35B-A3B, 16 users:**

<!-- table:steps -->

<!-- end -->

- **Ports** remove the wait for partial sums: `lm_head` and the recurrent projections, and most of attention, whose keys, values and scores pass the same ports.
- **The loader** shortens experts only. They go from 8 clocks a tile to the bus's 6, not to 4: the controller bus binds next.
- **Lanes** shorten the recurrent state and the norms.
- **Local capacity** does nothing here, and **shared SRAM** did nothing to begin with: 14 of its 16 MiB are 171 mm2 that decode does not use.

**The same for Qwen3-8B:**

<!-- table:steps_dense -->

<!-- end -->

## The negative controls

<!-- table:controls -->

<!-- end -->

- **128 rows with the old loader is slower than the base on the hybrid model: 252.0 tokens/s against 305.6.** The audit's figure, to the digit. Experts take 38 ms, not 20.
- **More arrays with the old ports gain nothing on the dense models.** With eleven arrays on eight regions of SRAM they lose a quarter under AccelForge, because an array reaches one region only. One region an array removes the loss, not the ceiling.
- **More local SRAM with the old arrays gains nothing** until its ports are used.

## Which split for which work

<!-- table:users -->

<!-- end -->

**Against the 128x64 chip:**

<!-- table:against_tall -->

<!-- end -->

- At one user the loader is the change that counts. A tile then serves one token and waits $R/r$ clocks.
- At one user the mappers disagree about the tall array on the dense models. AccelForge's own plan is slower there than the analytic one, so that row is a statement about its plans as much as about the chip.

**One forward pass**, a prompt of 4,096 tokens (a training pass of two of the three models does not fit in two stacks). The dense models were run with the analytic mapper only.

<!-- table:forward -->

<!-- end -->

## Operation by operation

<!-- table:ledger -->

<!-- end -->

## Energy

AccelForge. First a chip that is never idle, then both chips doing the same work at the same times ([two energies](../COMPARE.md#two-energies)). The first row is mJ a token.

<!-- table:energy -->

<!-- end -->

At the same traffic every split but one is tied with the base. The exception is the tall array with the old loader, which costs more.

## Are the ports real?

**In RTL, yes, for INT8 products.** The array of [array_rtl.md](array_rtl.md) with two accesses to a column of sums a clock, which had not been run on 64 rows. 524,288 sums checked over all runs, none wrong, and no read and write met at a macro. Predicted 8,500 clocks for the new row.

<!-- table:rtl -->

<!-- end -->

**In area, the engine charges nothing for them.** It takes the wires to run over the macros. By hand, one track a wire at metal 6's 0.28 um over the engine's own wire length:

<!-- table:wires -->

<!-- end -->

So 512 ports fill most of one layer over the SRAM, and if they had to have their own area they would still fit. 1,024 ports would not. That is why row 4 is the recommendation and rows 5 and 6 are not, for the 3% they add.

**Not covered:** BF16 sums at these ports, attention's keys and values sharing them, and the routing itself.

**How many sums a block needs,** tokens/s at 16 users:

<!-- table:sums -->

<!-- end -->

## Where the recommendation turns round

**If the added ports cannot all be used.** Tokens/s with a part of them:

<!-- table:limits -->

<!-- end -->

<!-- table:breakeven -->

<!-- end -->

**If on-die times are longer than modelled.** The audit's stress test, on the paired draws. The second-named design is the reference and stays as modelled.

<!-- table:stress -->

<!-- end -->

The audit's own two rows reproduce: 99, 95, 83, 58 and 30% here for the tall array with the analytic mapper, 99, 95, 83, 58 and 29% there.

**If the corner is the library's.** 6.8 ns, dot-product tiles, every cost of [one_corner.md](one_corner.md) paid:

<!-- table:corner -->

<!-- end -->

**If the work is dense.** At 16 users and more Qwen3-8B and Muse Glimmer gain nothing from lanes. Give that area to arrays, with a region of SRAM and full ports for each.

**If prompts dominate.** The loader is worth nothing there.

## The A100 rescoring

The audit's `score.py` reproduces to every digit, because it reads stored files: 35 of 60 published changes answered, off by a factor of 1.30, against 1.34 for the plain rule. It says nothing about this chip.

## Predictions against results

Predicted, then found; bold where they are more than 5% apart. AccelForge, 16 users:

<!-- table:misses16 -->

<!-- end -->

One and 64 users:

<!-- table:misses1_64 -->

<!-- end -->

Forward pass, analytic mapper:

<!-- table:misses_forward -->

<!-- end -->

## Reproduce

```bash
export OMP_NUM_THREADS=1
for s in designs path others regions; do python repro/fixed_area/run.py --workers 4 --set $s; done      # about 40 minutes on 4 cores; resumes
python repro/fixed_area/run.py --set limits --batch 16 --phase decode --mapper accelforge; python repro/fixed_area/run.py --set corner --batch 16 --phase decode
python repro/fixed_area/ports_rtl.py             # 30 seconds; verilator 5
python repro/fixed_area/report.py --write        # every table on this page
```

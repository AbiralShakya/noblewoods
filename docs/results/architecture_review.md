# Four questions to the realistic chip

<!-- bundles: dated, a record of December 2026 -->
*A record, kept as it was: these results come from the chip file named below. Today's: [bundles](../../bundles/README.md).*

Dec 22 2026. Follow-up to a review of the engine. The realistic chip here is the file as it stood at 0b36ee4, before overlapped attention folds and fused stages in series; with those, Qwen3-8B at 16 users is 263.0 tok/s, with one HBM stack or two. All chip results are modelled; `nw45_vlsr_realistic` has not been built. Companion pages: [one array in RTL](array_rtl.md), [attention's read-back in RTL](attention_rtl.md), [comparing designs](../COMPARE.md),
[eight accelerators against MLPerf](blind_ranking.md). Predictions, committed before each run: [PREDICTIONS.md](../../repro/architecture_review/PREDICTIONS.md).

## 1. What are the 16 MiB of shared SRAM worth?

**Fourteen of them buy nothing here.** They take 172 mm2, a fifth of the die, and cost 2 to 3% of the energy in leakage.

| | Shared SRAM | tok/s | mJ a token | HBM traffic a step |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B, 1 user | 16 MiB | 115.4 | 509.7 | 3.47 GB |
| | 2 MiB | 115.4 | 497.1 (-2.5%) | 3.50 |
| 16 users | 16 MiB | 302.8 | 183.5 | 18.25 |
| | 2 MiB | 302.8 | 178.4 (-2.8%) | 18.25 |
| 64 users | 16 MiB | 367.3 | 139.0 | 42.89 |
| | 2 MiB | 365.2 (-0.5%) | 136.2 (-2.0%) | 44.68 |
| Qwen3-8B, 16 users | 16 MiB | 230.7 | 287.2 | 26.92 |
| | 2 MiB | 230.8 | 279.7 (-2.6%) | 26.94 |

At best 100 mm2 of it buys 0.3% of speed. The reason is size: the recurrent state is 63 MB for one user and 1 GiB for 16, and the weights pass through once a step. Neither fits in 16 MiB, so the SRAM holds activations, and those fit in 2.
All ports are kept in both cases; only the depth changes.

**The same area elsewhere.** With 2 MiB of shared SRAM:

| Spent on | Area | Qwen4, 16 users: tok/s | mJ | 1 / 64 users, tok/s |
|---|---:|---:|---:|---:|
| Twice the vector banks | 68 mm2 | 337.3 (**+11.4%**) | 172.3 (-6.1%) | +3.6 / +14.3% |
| Two more 64x64 arrays, with their lanes | 118 mm2 | 327.8 (+8.3%) | 172.6 (-6.0%) | not run |
| Twice the vector banks, on 128x64 arrays | 68 mm2 | 398.7 (+14.2% over 128x64) | 158.2 (-6.9%) | not run |

The first leaves 123 mm2 of the 840 empty. Qwen3-8B gains 0.6%, since it hardly uses the lanes. In `vlsr compare` 92, 77 and 64 of 100 assumed scenarios keep the order of the first one in speed, with an error of each side's own of x1.04, x1.10 and x1.22, and 71, 61 and 55 in energy: under 95 at every size, and before 26 December 2026 given as 100 and as 80 to 95.
With 16 MiB kept, twice the banks need 888 mm2 and do not fit.

**Prefill, one prompt of 4,096:** 931.5 tok/s becomes 1,065.8 (+14.4%) with 2 MiB and twice the banks, and 56.4 mJ a token becomes 51.5.

**Not tested:** training, contexts other than 4,096, and models whose state or cache for a few users would fit in 16 MiB. A small model at one user is the likely exception.

**Proposed edits to the realistic chip**, not made here:

```yaml
memory: {hbm: {...}}                                          # as it is
compute: {vector: {lanes: 128, banks_per_array: 16}}          # 32 with four 128x64 arrays
overrides: {hardware.tiers.sram.size: 2MiB}
accuracy: {..., hbm_refresh_gap: counted_512k}                # section 2
```

| Qwen4-35B-A3B, tok/s and mJ a token | 1 user | 16 | 64 | Area used, mm2 |
|---|---|---|---|---:|
| Realistic | 115.4, 510 | 302.8, 184 | 367.3, 139 | 820 |
| the same with 128x64 | 120.7, 500 | 349.2, 170 | 443.6, 124 | 822 |
| Proposed, 64x64 | 119.5, 501 | 337.3, 173 | 419.6, 129 | not read |
| **Proposed, 128x64** | **125.5, 490** | **398.7, 159** | **526.3, 114** | 738 |

The first two rows leave refresh gaps out, which flatters them by 2 to 3%. Qwen3-8B at 16 users goes from 230.7 tok/s to 331.1, almost all of it from the 128-row array (328.5 alone).
None of this is laid out: not the 128-row array, its loader, the buffer or the longer vector bus.

## 2. How much buffer does the HBM need?

$\text{buffer} \ge (t_{RFC} + t_{\text{refill}}) \times \text{rate the arrays use}$. The loaders take 0.68 TB/s, an all-bank refresh of this stack lasts 490 ns, and a requested byte is 130 ns away: 422 KB. In RTL,
**512 KiB removes the loss whether channels refresh together or apart**. The chip's 256 KiB loses 6.9% on expert products if together and 41% if apart ([table](array_rtl.md#where-the-clocks-go)). An earlier estimate of 2 MB used HBM's full rate,
which the loaders cannot take. A design with the faster dot-product tiles takes 0.90 TB/s and needs 560 KB.

`accuracy: {hbm_refresh_gap: counted}` puts the wait in the engine: 302.8 becomes 296.4 tok/s at 16 users, 115.4 becomes 112.2 at one.

## 3. One HBM stack for Qwen3-8B: it holds on this chip, for a reason worth stating

| tok/s, mJ | 1 user, two stacks | one | 16 users, two stacks | one |
|---|---|---|---|---|
| Realistic | 63.8, 1,030 | 63.8, 823 (**-20.2%**) | 230.7, 287 | 230.7, 230 (**-20.0%**) |
| Realistic, dot-product tiles | 90.8, 672 | 90.8, 527 (-21.6%) | 264.5, 248 | 264.5, 198 (-20.1%) |
| Published `nw45_vlsr` | 280.5, 455 | **192.2**, 436 | 722.6, 154 | **640.4**, 139 |

One stack delivers 1.39 TB/s. The bus carries 0.90 TB/s of weights and the loaders take 0.68. **The result says that the chip cannot use its HBM, not that the model does not need it.**

| Attack | One stack against two, 1 / 16 users |
|---|---|
| Controller queues 64 requests, not 128: 1.17 TB/s | no change |
| Half reads and half writes, 64 queued: 1.02 TB/s | no change |
| A stack on each of two die edges, so two stacks have twice the bus. Skewed loader | no change: the loader limits |
| The same with dot-product tiles | **two stacks 1.6 times faster at one user**, no change at 16 |
| Refresh. Two stacks can take turns, one cannot. 256 KiB of buffer | one stack up to 6% slower with the skewed loader, 8% with tiles; 0 and 1% with 512 KiB |
| Capacity | 71 users of 4,096 tokens in place of 157 |

- The energy claim leans on standby power, 13 W a stack with its controllers, scaled from HBM3. With half that, one stack saves about 10%.
- **Say it as:** "this chip's bus and loaders cannot use a second stack". Do not say it of Qwen3-8B or of HBM4.

## 4. A torus against switches: the headline does not hold

For Qwen4-35B-A3B on 64 realistic chips the repository gives 675 mJ a token with switches and 143 with a 4x4x4 torus, a ratio of 4.7. I reproduce both. Three choices make the ratio.

| mJ a token | Switched | Torus | Ratio |
|---|---:|---:|---:|
| As stated: 41 switches derived from an older part, full port | 675 | 143 | 4.7 |
| 18 switches, as the vendor states | 409 | 143 | 2.9 |
| and an eighth of the port | 172 | 121 | 1.4 |

The third choice matters most. **A switch is priced from a product, a torus router is not priced at all.** The switch's 374 W is half the wall power of an InfiniBand box with its fans and supplies. A torus chip must also pass other chips' traffic, and that router costs nothing in the model.
Use one kind of evidence for both:

| Same evidence on both sides, 18 switches | Switched | Torus | Ratio |
|---|---:|---:|---:|
| Circuits: a switch costs its lanes, at the figure our chips' lanes use. Full port | 170 | 143 | 1.19 |
| an eighth of the port | 126 | 121 | 1.04 |
| Products: a torus chip's router costs its share of a switch's core (0.56 at full port, 200 W). Full port | 409 | 650 | **0.63** |
| an eighth of the port (25 W) | 172 | 185 | **0.93** |

- **Neither row is right.** A switch core is not free, and a box's fans do not belong in a chip's router. They bracket the answer, and the bracket holds both signs. **We cannot say which rack uses less energy.**
- What stands: links sit idle over 99% of the time in this step, so installed lanes and switches cost more than moved bytes. A port an eighth as wide saves 58% with switches and 16% with the torus, for 0.7 to 1.2% of speed.
- Speed is a tie as modelled (25,258 against 25,202 tok/s). The torus model is faster than every measurement it was checked against, by 1.2 to 2.9 times on all-to-all ([engine fixes, section 10](engine_fixes.md)).
- **What would settle it:** the measured idle and loaded power of one NVLink switch tray, or of a TPU's interconnect router.

## Against the predictions

| Predicted | Found |
|---|---|
| Without most shared SRAM: under 3% slower, under 3% more energy | 0 to 0.5% slower; energy 2 to 3% **lower**: wrong sign |
| The area on vector lanes: +9 to 13% at 16 users, energy -5% | +11.4%, -6.1% |
| Proposed chip in prefill: no gain | +14.4%: **miss** |
| Proposed chip at 1, 16, 64 users: 119, 337, 420 and, on 128x64, 125, 399, 500 | the same, and 526 at 64 |
| Twice the vector banks take 28 mm2 | 68: **miss** |
| One stack breaks at 64 queued requests | does not: **miss**. The loader is slower than the bus I had blamed |
| One stack on the published chip 35 to 50% slower | 31% and 11%: **miss** |
| Torus ratio under 1.5 with 18 switches and an eighth of the port, sign kept | 1.4; the sign is **not** kept once the router is priced |

```bash
python repro/architecture_review/points.py 3        # stored already; a minute a point
python repro/architecture_review/sram_value.py; python repro/architecture_review/attacks.py
```

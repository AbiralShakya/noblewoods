# Waiting for a sum: a BF16 array needs more than one

<!-- bundles: dated, a record of December 2026 -->
*A record, kept as it was: these results were made when the wait was an option. It is now in the chip files, with as many sums as pay for themselves. Today's: [bundles](../../bundles/README.md).*

Run on 22 December 2026. Prediction, written first: [sum_readback.md](../predictions/sum_readback.md). Modelled, at 45 nm and 25 C; the rule comes from [RTL of one array](attention_rtl.md), nothing is built.

**With one sum for each output block, Qwen3-8B with 16 users runs at 193 tokens/s and not 263 on 64x64 arrays, and at 147 and not 329 on 128x64. Four sums bring both back to within 1%.**
Qwen4-35B-A3B with one user falls by 57 to 59% on all three chips, and four sums leave it 14 to 19% short: it needs eight. Every speed we have given for these chips assumed no wait.

## The limit

A weight-stationary array takes a product in folds of R rows. Each fold but the first adds to the sums of the fold before it, so it cannot start until those have left the array and been written:

$$D = hR + 2\ \text{clocks}, \qquad h = 1\ (\text{INT8}),\quad 3\ (\text{BF16: the adder has three stages}).$$

That is 194 clocks on 64 rows and 386 on 128 in BF16, 66 and 130 in INT8. Tiles of other output blocks fill the wait if there are enough of them. With B blocks in turn, P clocks a tile, F folds and S separate sums a block, the folds take

$$\max\Big(FBP,\ \big(\lceil F/S\rceil-1\big)D' + \big((F-1)\bmod S+1\big)BP\Big), \qquad D' = P\,\lceil D/P\rceil .$$

Attention's value product on this chip has B = 4 and P = 8: its sums come round after 32 clocks and need 194 or 386. The next head's scores fill part of the gap when both waves fit in local SRAM.

## The options

```yaml
accuracy: {sum_readback: counted}                 # off by default
compute: {arrays: {sums_per_block: 4}}            # 1 by default; 1 to 8, or best
```

- Counted for attention, for recurrent and dense products with weights, and for expert products, in BF16 and INT8.
- The stripes for blocks in turn and for the added sums are held in local SRAM and count against its capacity.
- Area: 2 KB an array for a second sum on 32 BF16 columns, 6 KB for a fourth, at the density of the local SRAM.
- The S - 1 additions for each output run on the vector lanes.

## Against the RTL

Clocks a wave of attention, BF16, 4,096 keys: the engine is within 3.6% of all 12 rows of the RTL table (`tests/test_sum_readback.py`). Whole steps, Qwen3-8B, 16 users, tokens/s; the RTL column puts the measured clocks in place of the engine's:

| | 64x64, RTL | Engine | | 128x64, RTL | Engine | |
|---|---:|---:|---:|---:|---:|---:|
| 1 sum | 200.3 | 193.2 | -3.6% | 142.5 | 147.3 | +3.3% |
| 2 | 263.0 | 260.3 | -1.0% | 232.1 | 240.0 | +3.4% |
| 4 | 263.0 | 261.0 | -0.8% | 328.5 | 328.5 | 0.0% |

At 128 rows the engine is faster because it finds a plan the RTL did not run: keys in blocks of 1,024, each block with fresh sums.

## Two models, three chips

Decode, 4,096 tokens, tokens/s (mJ a token), all with `attention_folds: overlapped` and `fused_stages: in_series`.

| Qwen3-8B | Users | No wait | 1 sum | 2 | 4 | 4 sums against no wait |
|---|---:|---:|---:|---:|---:|---:|
| `nw45_vlsr_realistic`, 8 of 64x64 | 1 | 66.8 (1,009) | 52.0 (1,216) | 61.2 (1,076) | 65.9 (1,020) | -1.4% |
|  | 16 | 263.0 (232) | 193.2 (303) | 260.3 (237) | 261.0 (237) | -0.8% |
|  | 64 | 270.4 (215) | 203.2 (280) | 268.9 (219) | 268.9 (219) | -0.6% |
| `nw45_vlsr_realistic_128`, 4 of 128x64 | 1 | 55.5 (1,166) | 40.0 (1,471) | 49.7 (1,257) | 55.4 (1,167) | -0.1% |
|  | 16 | 328.5 (218) | 147.3 (397) | 240.0 (271) | 328.5 (218) | 0.0% |
|  | 64 | 358.6 (194) | 156.6 (367) | 257.7 (247) | 358.6 (194) | 0.0% |
| `nw45_vlsr2`, 5 of 128x64 | 1 | 64.8 (1,087) | 43.9 (1,465) | 57.7 (1,177) | 64.7 (1,088) | -0.1% |
|  | 16 | 378.1 (204) | 179.4 (357) | 292.6 (247) | 378.1 (204) | 0.0% |
|  | 64 | 399.4 (184) | 190.2 (331) | 307.2 (227) | 399.4 (184) | 0.0% |

| Qwen4-35B-A3B | Users | No wait | 1 sum | 2 | 4 | 4 sums against no wait |
|---|---:|---:|---:|---:|---:|---:|
| `nw45_vlsr_realistic`, 8 of 64x64 | 1 | 118.9 (502) | 51.7 (1,033) | 78.2 (715) | 101.7 (572) | -14.4% |
|  | 16 | 313.5 (180) | 263.6 (210) | 292.7 (191) | 309.1 (182) | -1.4% |
|  | 64 | 382.6 (136) | 369.5 (141) | 380.5 (136) | 380.5 (136) | -0.6% |
| `nw45_vlsr_realistic_128`, 4 of 128x64 | 1 | 124.4 (492) | 53.5 (1,007) | 80.3 (707) | 102.1 (578) | -17.9% |
|  | 16 | 361.0 (167) | 296.2 (196) | 331.3 (179) | 350.5 (171) | -2.9% |
|  | 64 | 462.2 (122) | 433.3 (129) | 454.8 (123) | 462.0 (122) | 0.0% |
| `nw45_vlsr2`, 5 of 128x64 | 1 | 135.0 (485) | 54.9 (1,047) | 84.1 (720) | 109.0 (578) | -19.2% |
|  | 16 | 439.6 (151) | 350.3 (182) | 393.8 (165) | 421.4 (156) | -4.1% |
|  | 64 | 561.8 (110) | 519.6 (117) | 546.4 (112) | 557.0 (111) | -0.9% |

- With one sum the taller arrays lose their lead on Qwen3-8B: `nw45_vlsr2` gives 179 tokens/s at 16 users, `nw45_vlsr_realistic` 193. With four it gives 378 against 261.
- On 128 rows four sums are the number to build for Qwen3-8B. On 64 rows two do almost as well.
- Up to eight sums (`best`), tokens/s with the share of the no-wait speed:

| | Qwen3-8B, 16 users | Qwen4-35B-A3B, 1 user | 16 users |
|---|---:|---:|---:|
| `nw45_vlsr_realistic` | 261.0 (99%) | 117.1 (98%) | 312.4 (100%) |
| `nw45_vlsr_realistic_128` | 328.5 (100%) | 116.7 (94%) | 360.1 (100%) |
| `nw45_vlsr2` | 378.1 (100%) | 125.9 (93%) | 435.3 (99%) |

## Where Qwen4-35B-A3B loses it

Not in attention: at 16 users its attention does not slow down at all. **Four small products a layer, the ones that mix the four residual streams (hyper-connections), have one output block.** Nothing can take turns with it, so every fold waits. `nw45_vlsr_realistic`, one user, one sum, ms of a step:

| | Without the wait | One sum |
|---|---:|---:|
| Hyper-connection products (`mix_down`, `inject_w`), 160 | 1.1 | 8.9 |
| Recurrent projections (`out_proj`, `in_proj_ab`, `in_proj_z`), 90 | 0.9 | 1.7 |
| Router and gates, 80 | 0.3 | 1.3 |
| Attention, 10 | 0.4 | 0.7 |
| Expert products, 80 | 1.5 | 1.5 |
| Whole step | 8.4 | 19.4 |

These take the same time at 1 and at 16 users: the wait does not depend on the batch until a tile lasts 194 clocks. They have few outputs and many inputs, so a compiler could split them over the arrays by inputs, or give them to the vector lanes. The engine tries neither.

## Predictions, kept

| Qwen3-8B, tokens/s at 1, 2, 4 sums | Predicted | Found |
|---|---|---|
| 64x64, 16 users | 200, 263, 263 | 193, 260, 261 |
| 128x64, 16 users | 142, 232, 328 | 147, 240, 329 |
| 64x64, 1 user | 45, 60, 66 | 52, 61, 66 |
| 128x64, 1 user | 30, 42, 55 | 40, 50, 55 |
| Qwen4-35B-A3B, 64x64, 16 users | 290, 310, 313 | 264, 293, 309 |
| Qwen4-35B-A3B, 128x64, 16 users | 300, 340, 360 | 296, 331, 351 |

- Right: every row of the RTL table within 5%.
- Wrong: "weight products at 16 users lose nothing". I counted products with 16 or more output blocks and missed the hyper-connections, which have one. That is the miss on Qwen4-35B-A3B.
- Wrong, by 1%: "the extra sums never push a plan out of local SRAM". On 64x64 they push attention from its widest key block to the next.
- One user of Qwen3-8B loses less than predicted: smaller key blocks start fresh sums.

## Limits

- One RTL array, attention's value product, integers with BF16 timing. Dense and recurrent products use the same rule and have not been run in RTL.
- On the paths that do not go through AccelForge (experts and sparse attention) the stripes and the final additions are not charged to SRAM or lanes.
- `best` prices each kernel with 1 to 8 sums and keeps the fastest plan. It is charged the area of 8, whatever it uses. Products outside a joined kernel choose by their own time. An earlier `best` chose by the product alone and could cost attention its second wave: on one layer of Qwen3-8B on `nw45_vlsr2`, 616 us against 545 with four sums. It now gives 545.
- Prefill and training were not run with the option.

```bash
python -m pytest tests/test_sum_readback.py
```

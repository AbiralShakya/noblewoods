# Fewer arrays, more vector lanes: a trade that helps recurrent layers and not models (Dec 22 2026)

**Modelled only.** No such chip exists. Weight loading on this chip is being corrected elsewhere, and the correction will move every number here.

**Question.** Recurrent layers wait for the vector lanes of `nw45_vlsr` (45 nm, 8 arrays of 64 x 64, 64 vector banks). Should two arrays become 32 more banks? Eight arrays with 128 banks need 852 mm2, over the 840 mm2 limit. Six with 96 fit.

**Answer.** For a recurrent layer alone, yes: 1.3 times faster. For every whole model we priced, no.

| One layer's token mixer, us | 8 arrays, 64 banks | 6 arrays, 96 banks | |
|---|---:|---:|---:|
| Gated DeltaNet, 16 users | 73.1 | 57.4 | 1.27 times faster |
| Gated DeltaNet, 128 users | 561.5 | 435.8 | 1.29 |
| Mamba-2, 128 users | 596.9 | 456.6 | 1.31 |
| Grouped attention, 16 users | 138.1 | 172.1 | 1.25 times slower |

| Whole model, decode at 4,096 tokens, tokens/s | 8 arrays, 64 banks | 6 arrays, 96 banks | |
|---|---:|---:|---:|
| Every layer Gated DeltaNet, 128 users | 3,675 | 3,389 | -8% |
| Every layer Mamba-2, 128 users | 3,569 | 3,344 | -6% |
| Qwen3.5-2B as released, 16 users | 2,992 | 2,657 | -11% |
| Qwen3.5-2B as released, 128 users | 2,828 | 2,792 | -1% |
| Every layer grouped attention, 16 users | 2,670 | 2,093 | -22% |
| Llama-3.2-1B, 16 users | 3,363 | 2,502 | -26% |

## Why

The mixer is 39 to 40% of the step even when every layer is recurrent. The rest is mostly feed-forward layers and the output matrix, which run on the arrays. Let `phi` be the mixers' share of the step. If the
rest is limited by the arrays, it slows by 8/6, and the mixers take 1/1.29 of their time. The trade pays when

$$\frac{\phi}{1.29} + \frac{8}{6}(1 - \phi) < 1 \quad\Rightarrow\quad \phi > 0.6.$$

At `phi = 0.39` the formula gives 11 to 12% more time; the engine gives 8% for Gated DeltaNet, since part of the rest is not limited by the arrays. No model here reaches 0.6.

**Mistake corrected.** An earlier note of ours called this the clearest decision a two-line roofline gets wrong. It is wrong about the layer. About the model, it gives the right answer. I had predicted that Qwen3.5-2B would gain
5 to 15% ([prediction](../predictions/recurrent_prefill_depth.md)). It loses 1 to 11%.

**What would help instead.** Fewer vector operations at the same area. [ReplaySSM](../OPEN_MIXERS.md) with matrix products makes Mamba-2's state kernel 1.9 times faster here with no change to the chip. It does not help Gated DeltaNet.

## The weight-loading error

These runs start a tile about every 2 clocks. Broadcast loading needs 95. At 128 users a dense tile serves 128 tokens, more than the load, so the error should be small there. At 16 users it is not, and slower arrays would make the
trade look worse. Read the 16-user rows as provisional.

## Command

```bash
python repro/gpu_and_mixers/chip_levers.py out.json a6v96 gdn:128 mamba2:128            # layers; base for the chip as it is
python repro/gpu_and_mixers/trade_models.py out.json a6v96 qwen3_5_2b:16 qwen3_5_2b:128  # whole models
```

In a chip spec: `compute: {arrays: {count: 6}, vector: {banks_per_array: 16}}`. Stored runs: `repro/gpu_and_mixers/runs/levers_*.json`, `trade_*.json`. Dies at 25 C, no HotSpot.

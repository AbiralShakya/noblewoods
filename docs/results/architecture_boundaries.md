# One architecture change, two chips

Qwen4-35B-A3B with one setting changed at a time, decode, dies at 25 C, on this branch's engine (behaviour 6). It replaces the study made at behaviour 3, whose
chip was bound by its vector units in every cell. Cost only: no variant was trained. Modelled; neither chip is built.

Change in tokens per second at batch 1 / batch 16, against the released model on the same chip.

| change | nw45_final, 4k | nw45_final, 32k | nw45_vlsr, 4k | nw45_vlsr, 32k |
|---|---|---|---|---|
| released model, tok/s | 151 / 253 | 152 / 251 | 332 / 624 | 332 / 618 |
| 4 residual streams to 1 | +6.6% / +7.4% | +6.3% / +7.3% | +5.0% / +6.1% | +5.5% / +6.0% |
| every layer sparse attention | **+9.9% / +13.2%** | **+4.6% / +9.6%** | **-11.9% / -15.8%** | **-15.2% / -17.7%** |
| every layer Gated DeltaNet | -0.7% / -3.3% | -1.2% / -2.4% | +6.4% / +8.3% | +6.4% / +9.4% |
| 128 experts of 1,024, 4 used | +0.6% / +0.7% | +0.6% / +0.7% | +1.4% / +0.4% | +1.4% / +0.4% |
| 512 experts of 256, 16 used | -1.2% / -1.3% | -1.2% / -1.3% | -2.8% / -0.8% | -2.7% / -0.8% |
| vocabulary 248k to 152k | +7.4% / +2.2% | +6.9% / +2.2% | +2.1% / +1.6% | +1.7% / +1.5% |

Joules per token and the binding circuit of each cell: [tables](arch_models/tables.md), last section.

1. **The better mixer depends on the chip.** `nw45_final` is bound by its vector lanes, so replacing Gated DeltaNet, whose state update is vector work, helps. `nw45_vlsr` has
   more vector banks. The same change there loads 2,048 keys per layer into local SRAM and the arrays, and costs up to 18%. The old study's advice, more sparse
   attention, reverses on the newer chip.
2. **Hyper-connections cost 5 to 7% on both.** The old figure was 11 to 15%.
3. **Expert size barely matters** at fixed active parameters: within 3% everywhere, as before.

**Against the prediction** ([written first](../predictions/arch_models.md)): right for coarse and fine experts, and right or within 3 points for `nw45_final`'s mixers. The vocabulary
ranged wider than expected (2 to 7% against 3 to 4%). Wrong: one residual stream (8 to 15% expected on both), and
both mixers on `nw45_vlsr` (within 5% and 3% expected; -18% and +9% found).

Not regenerated: the four-chip rows, the gated-clock chip and the special-function sampler rows of the old study.

Runs: `docs/results/arch_models/runs/`. Configs: `docs/results/arch_models/make_variants.py`.

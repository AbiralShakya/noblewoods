# A blind test of whole training steps and Muon, Dec 22 2026

The raw runs and the scripts under `validation/` that this page names are not in the public repository.

One A100-SXM4-80GB, eager PyTorch 2.14, bf16 autocast, FlashAttention-2. The predictions were hashed and pushed before the job was
submitted (`validation/a100_train_muon/PREREG_muon.txt`, commit e3399dd). Llama-3.2-1B had never been measured; Qwen3-0.6B had, at other points. No constant
came from any training run of ours. Milliseconds of GPU kernels, measured then predicted. A pass is a factor of 1.15.

| Batch x tokens | Forward | Backward | AdamW | Muon, 5 iterations |
|---|---|---|---|---|
| Qwen3-0.6B, 1 x 2,048 | 42.8 / 42.1 (-2%) | 84.7 / 85.4 (+1%) | 9.9 / 9.5 (-4%) | 109.7 / 95.8 (-13%) |
| 1 x 8,192 | 179.6 / 165.4 (-8%) | 370.5 / 360.4 (-3%) | 9.9 / 9.5 (-4%) | 112.2 / 95.8 (-15%) |
| 2 x 4,096 | 158.4 / 146.1 (-8%) | 319.1 / 308.6 (-3%) | 9.9 / 9.5 (-4%) | 111.9 / 95.8 (-14%) |
| **Llama-3.2-1B**, 1 x 2,048 | 43.7 / 41.4 (-5%) | 84.5 / 81.9 (-3%) | 20.6 / 19.8 (-4%) | 275.4 / 238.9 (-13%) |
| 1 x 4,096 | 81.2 / 77.3 (-5%) | 159.7 / 158.0 (-1%) | 20.7 / 19.8 (-4%) | 275.6 / 238.9 (-13%) |
| 2 x 4,096 | 150.8 / 141.2 (-6%) | 294.0 / 289.0 (-2%) | 20.6 / 19.8 (-4%) | 275.3 / 238.9 (-13%) |

**Score: 19 of 24.** Forward, backward and AdamW passed 18 of 18, within 8%. Muon passed 1 of 6: 13 to 15% too fast, just outside the bar.

- **Whole steps are predicted,** small kernels included: those passed 12 of 12, within 8%. Before the eager rule the same kind of step came out 39 to 63% too fast.
- **Muon really is expensive.** Measured, 5 iterations cost 11 times AdamW on Qwen3-0.6B and 13 times on Llama-3.2-1B, and the cost does not grow with the batch.
  On Llama-3.2-1B at 1 x 4,096 tokens the Muon step (276 ms) is longer than the forward and backward passes together (241 ms).

## Limits

One GPU, one PyTorch version, two models of the plain RMSNorm, SiLU, full-attention kind. The time is GPU kernel time; gaps between kernel launches are
excluded. Muon's cause of error is not known yet: its products are shapes the tile rule had not been checked on, as the registration said.

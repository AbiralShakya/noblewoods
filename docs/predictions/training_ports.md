# Better plans: a product apart from its activation function (Dec 27, 2026)

**Seen before this was written.** On the pair of [fair_baseline.md](../results/fair_baseline.md) (eleven arrays, 32 or 64 sum ports, 16 users), with `choices: {epilogue: faster}`: 1.16 on Qwen4-35B-A3B, 1.30 on Qwen3-8B (published: 1.36), 1.44 on Muse Glimmer (published: 1.60). One layer of Qwen3-8B in training: 1.00 backward, 1.01 forward.

**Not seen:** which chips are best once every chip is planned so, the other models in training, other numbers of users.

| | Predicted |
|---|---|
| Best plain chip on all three models | eleven arrays still, but with 4 MiB of shared SRAM and not 2, since the sums now live there |
| The same chip with 64 ports, 16 users | Qwen4-35B-A3B 1.12 to 1.17; Qwen3-8B 1.20 to 1.30; Muse Glimmer 1.30 to 1.45 |
| Best chip for each model on both sides | the same within 0.05 |
| A forward or backward pass in BF16, any model that fits | 1.00 to 1.03 |
| A chip that gets slower | none: the fused form is always priced too |

**What would sink the finding:** under 1.10 on all three models at 16 users.

# Prediction: Qwen4-35B-A3B with every layer recurrent, or every layer attention

Written 26 December 2026, 7:40 PM Pacific, by hand from shapes, before either variant was built or priced. Result: [workload_file.md](../experiments/workload_file.md).

As released, 30 of 40 layers are Gated DeltaNet and 10 are sparse attention: it scores an index of the whole context and reads the best 2,048 keys. The variants change only which of the two each layer has. INT8 weights, FP32 state, BF16 cache, decode, $U$ users, $S$ tokens of context.

**Bytes a layer from HBM, in MB.** Gated DeltaNet: projections 33.6, state $2 \cdot 2.10\,U$, convolution $0.06\,U$. Attention: projections 28.6, keys and values $2{,}048 \min(S, 2{,}048)\,U$ bytes, index $64\,S\,U$ bytes.

**On an A100** both are limited by HBM, so the one with fewer bytes is faster. For $S > 2{,}048$ they are equal at

$$S^* = \frac{5.0\cdot 10^6 + 0.06\cdot 10^6\,U}{64\,U}: \quad 79{,}000 \text{ tokens for 1 user},\ 5{,}900 \text{ for } 16,\ 2{,}200 \text{ for } 64 .$$

Below $S^*$ attention is faster, above it recurrence.

**On D** the arrays, the ports and the lanes decide. At 16 users a recurrent layer takes 99 us of projections and 86 on the lanes; an attention layer 84 us of projections and $0.135\,S$ us for keys, scores and values up to 2,048 tokens. They are equal at about **750 tokens**; at one user about 1,300, at 64 about 800.

1. **The two machines disagree at 4,096 tokens and 16 users.** On D all layers recurrent is fastest and all attention slowest, by 5 to 15% and 15 to 35% of a step. On the A100 all attention is ahead, by under 2% of a step: a tie.
2. **Arithmetic says more.** Counted at peak, all recurrent has 2 to 6% less arithmetic than the released model.
3. **What stays resident a request:** 80 MiB of state at any context, against 2.6 KB a token a layer for attention.
4. **Below half of peak on D:** every expert product (1 or 2 tokens on a tile that takes 6 clocks), the residual streams' small products, and attention's.
5. **Under tensor parallelism over 8 chips** both variants wait for two all-reduces a layer; attention adds one all-gather a layer for its index.

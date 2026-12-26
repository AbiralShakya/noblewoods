# Copying from CXL memory to a GPU: prediction (Dec 26 2026)

Written before the figure was opened. It is what `vlsr memory --chip nvidia_h100_sxm` prints for its tiers.

**Source.** Tang et al., "Exploring CXL-based KV Cache Storage for LLM Serving", ML for Systems workshop at NeurIPS 2024, Figure 1(a): copies of 1 KB to 256 MB from a 256 GB CXL card with DDR5-4800 to an H100, and from the host's DDR5.
**Seen, and it takes most of the blindness away:** the abstract and the text say that the two are "on par", that the rate stops growing at 4 MB, and the first tokens of LLaMA-2-13B, 55 to 336 ms with its cache in CXL memory for 256 to 2,048 tokens.
**Not opened:** the figure, so no rate.

**Prediction.** From 4 MB up: 50 GB/s from the host, which is the measured PCIe 5.0 rate of another H100, and 46.8 GB/s from CXL memory, 90% of what a four-channel x16 expander was measured to give a CPU. So CXL is 6% slower. The paper does not say which card it has; if it has two channels, it is half of that and not on par.

**The first tokens cannot be compared.** One cache of 2,048 tokens is 1.7 GB, 36 ms at this rate, against 336 ms. But the paper gives 0.44 ms for a cache that is in the GPU already, less than the 8 ms the GPU needs to read the weights once. So its first token is not one pass of the model, and I do not know what it is.

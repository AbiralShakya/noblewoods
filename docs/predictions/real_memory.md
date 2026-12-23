# Prediction: memory counted the way these models are run

Written on Dec 22 2026 before any of its runs. Seen before: today's refusal (Qwen4-35B-A3B in BF16 needs 113.5 GB and an A100 has 85.9), and the sources below.

## 1. Lookup tables in host memory

**The table.** Qwen4-35B-A3B reads 16 rows of 128 values a token in layer 1; the table is 160,003,584 rows, 41.0 GB in BF16. DeepSeek-V4.1-Flash reads 24 rows of 256 in layers 1 and 14; its two tables
are 196.6 GB in FP8. Servers keep them in host memory by default ([vLLM](https://docs.vllm.ai/en/latest/features/engram/)).

**The read.** Row numbers depend only on the tokens, so every read starts with the step. A row goes in requests of 128 bytes with 18 bytes of header, at most 256 on their way at once, 1.0 to 1.6 us each
([EMOGI](https://arxiv.org/pdf/2006.06890), section 3.3). So

    time = one round trip + bytes with headers / min(link, 256 x 128 bytes / round trip)

At 1.3 us that is 25 GB/s, the same as a PCIe 4.0 link gives and 40% of a PCIe 5.0 one.

| | bytes a step | read | the layers before it | exposed |
|---|---|---|---|---|
| Qwen4, A100, decode 16 x 4,096 | 65.5 KB | 4 us | embedding and layer 0: about 200 us | nothing |
| Qwen4, A100, prefill 1 x 4,096 | 16.8 MB | 0.8 ms | layer 0: about 2 ms | nothing |
| DeepSeek-V4.1, 128 sessions on 4 GPUs, one table | 0.2 MB a GPU | 13 us | layer 1: 0.27 ms measured; layer 14: 9.35 ms measured | nothing |

**Against published measurements** ([arXiv 2611.13413](https://arxiv.org/abs/2611.13413), 4 x H200, 29.4 ms a step at 128 sessions):

| | measured | I expect the engine to say |
|---|---|---|
| host read of both tables, a step | 20 to 160 us from 8 to 256 sessions | 5 to 45 us: right order, low, because kernel launch and address translation are left out |
| layer 14's window as a share of the step | 0.318 | 0.33 (14 of 40 layers, a little less for the head) |
| layer 1's window as a share | 0.009 | 0.02: one layer is 1/40, and the paper finds less |
| both tables on one NVMe disk, no cache | +6.4% | +7%: layer 1 exposed by 2.34 - 0.27 = 2.07 ms, layer 14 not at all |

**Memory.** Qwen4 on an A100 in BF16: 113.5 - 41.0 = 72.5 GB. It fits, with 13 GB for more cache. **Speed:** the same as an A100 with enough memory, within 0.1%.

**Energy.** 168 pJ a bit measured for host to A100 over PCIe 4.0 ([Zhao et al., 2026](https://escholarship.org/uc/item/67z0d2wn), Table III; it holds about 50 W the GPU spends to be awake, so it is an upper value for a busy one).
65.5 KB is 0.09 mJ a step, against joules for the step: invisible.

**Our chips** have no host link. Qwen4 decode at 16 users would need 65.5 KB inside layer 0's 0.3 ms or so: 0.3 GB/s, less than one PCIe 3.0 lane. Prefill sets the need: 16.8 MB inside layer 0, some 10 GB/s.

## 4. The refusal

For Qwen4 in BF16 on an A100 it should list the experts first (62 GB), the lookup table second (41 GB), and say what fits: the table in host memory alone (72.5 GB), and the FP8 release alone (about 60 GB with the table still on the chip). BF16 activations and cache are under 1 GB and no option there helps.

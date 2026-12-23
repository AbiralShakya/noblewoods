# Sanity sweep: what we expect it to find

Written on 22 December 2026 at 8:00 PM Pacific, before the sweep was run on `ec39f1a3`. One point had been timed first
(Llama 3.1 8B decode on the B200 preset, 16 users: 6,371 tokens/s, 513 W), and one had been refused
(`nw45_vlsr` with no thermal solver installed), so those two are not predictions. Misses stay in
the results, which are still being collected.

| Check | Prediction |
|---|---|
| (a) weight bytes against the checkpoint | Within 1% for every text model with recorded checkpoint totals, once vision and draft (MTP) tensors are left out. |
| (b) twice the HBM bandwidth, twice the arrays, a clock 1.25 times as fast, half the context | None slower on the GPU and TPU presets. On the array chips, twice the arrays is slower for at least one small model, because the weights are split over more tiles. |
| (b) more users | Total tokens/s rises from 1 to 16 to 64 on every chip that fits them. In prefill it is flat to 5%, and may fall by a few percent from tile rounding. |
| (c) narrower native formats | Weights and activations both at 4 bits are faster than 8 bits, and those faster than BF16, on the B200. Weights alone at 4 bits are no faster than 8 bits when the prompt is long. |
| (d) kernels | At least 95% of kernel time within 1.15 times the slowest part. The exceptions are array products fused with their activation. No kernel is shorter than its slowest part. |
| (e) sums | Time and energy parts add to the step to 0.1% on every one-chip point. |
| (f) zeros and missing values | No NaN and no negative value. Energy missing on the chips whose vendors publish none (Trainium2, TPU v5p, v6e, WSE-3, Wormhole). |
| (g) refusals | 70B in BF16 on an 80 GB card and the trillion-parameter models on one card are refused, and should be. At least two refusals name an internal field and do not say what to do. |
| (h) utilization and power | No memory above its peak. No GPU above its power limit. At least one accelerator without a fitted power model reads under a quarter of its rating at full load. |
| (i) public benchmarks | Llama 3.1 8B on H100 and B200 within a factor of two of the vendor's published throughput, and on the fast side, because the simulator leaves out launch time, scheduling and sampling on the host. |

## Fix 1: lookups that refused whole chips (written 8:27 PM Pacific, before the code)

The H100 refuses any model whose embedding row is exactly 2,048 bytes, and TPU v4, v5p, v6e and Trainium2 refuse every
bundled model, because the vendor does not publish how fast a short random read is served. The fix prices such a read
from the memory's own organization, at the slow end, and states the range.

- Llama 3.1 8B decode, 16 users, 4,096 tokens, then runs on all five. The four Google and Amazon chips are limited by HBM.
- The lookup is under 0.1% of a decode step and under 3% of a prefill step, so the range hardly shows in tokens/s.
- What does show is the scratchpad's unpublished bandwidth: pricing it at 7 times HBM instead of 22 moves decode by
  under 5% and prefill by more.
- Every point that ran before is the same to the last bit, because the new path is entered only after a refusal.

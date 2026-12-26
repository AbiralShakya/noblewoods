# Where should the KV cache live?

```bash
vlsr memory                                  # Qwen3-8B on an A100, 16 users, 8k and 32k of context
vlsr memory --users 4 --context 40960
vlsr memory --tiers my_tiers.yaml            # your memories and host link, in the form of data/host/memory_tiers.yaml
```

Code: `vlsr/memory_tiers.py`. Every input and its source: `data/host/memory_tiers.yaml`. The chip's own step comes from the simulator, unchanged.

At 32k of context 16 users do not fit in the HBM of an A100: there is room for 14. Reading the rest from the server's memory for every token gives 32 tokens/s. Letting 13 users run while the next one's cache arrives gives 290, and each user pauses for 0.6 s.

## CXL memory under load, predicted first

[Prediction](../predictions/memory_tiers.md), committed before the curves were opened. Measured: Figure 3a of Liu et al., ASPLOS 2025. `python repro/cxl_loaded_latency.py`

| Device | Share of its peak | Measured, ns | Predicted, ns | Error |
|---|---:|---:|---:|---:|
| CXL-A | 51% | 237 | 239 | +1% |
| CXL-A | 66% | 249 | 259 | +4% |
| CXL-A | 91% | 349 | 460 | +32% |
| CXL-B, not scored | 56% | 235 | 290 | +23% |
| CXL-B, not scored | 71% | 248 | 309 | +24% |
| CXL-B, not scored | 99% | 345 | 2018 | +485% |
| CXL-C | 52% | 485 | 421 | -13% |
| CXL-C | 67% | 519 | 444 | -14% |
| CXL-C | 86% | 579 | 541 | -7% |
| CXL-D | 58% | 266 | 259 | -3% |
| CXL-D | 84% | 302 | 314 | +4% |
| CXL-D | 95% | 348 | 504 | +45% |

All points: 32 points, median error 1.7%, from -14% to +45%. From half the peak up: 9 points, median error 6.6%, from -14% to +45%.

- The model has two causes of waiting: other reads on the same channel, and the refresh of the DRAM standard. Nothing is fitted. The unloaded latency and the peak rate of each device are inputs, so they are not a test.
- I expected to be too low from half the peak up. That is right for CXL-C only. Near the peak I am too high, by 32 and 45%: the devices still answer quickly just below their peak, and random arrivals say otherwise.
- CXL-B is not scored: the figure draws it on top of CXL-A, from 215 ns, and the table of the same paper gives it 271. One of the two is wrong.
- The same paper finds tails of more than a microsecond at low load. The model has no cause for them, so its slowest one in a hundred is too short.
- None of this moves the answer above by 1%: a few hundred nanoseconds stand against 90 ms for a layer's cache on the link.

## What is not checked, and what is missing

- **No row with host or CXL memory has been compared with a served model.** They follow from bytes over the link's rate.
- The link's rate, 24.4 GB/s, is a PCIe 3.0 measurement (12.23 of 15.75 GB/s) scaled to PCIe 4.0.
- A copy may use 90% of a memory's peak rate. Assumed; it sets CXL's 21.6 GB/s.
- All 80 GiB of HBM count as usable. Serving software keeps some of it, so fewer users fit.
- The energy of the CXL controller and link has no source yet and is left out. The host link's 168 pJ a bit is an upper value.
- The bytes that arrive are also written to HBM, 1.2% of its rate. Not charged.
- The step differs from `vlsr roofline` by 0.4%, because only the distinct layers are simulated.
- Not here yet: the time to compute a new prompt, writing its cache out, flash, LPDDR, cost, 128k of context, our 45 nm chip (nobody states a link for it), weights and experts, and models that read part of their cache, such as Qwen4.

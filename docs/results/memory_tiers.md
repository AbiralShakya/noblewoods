# Where should the KV cache live?

```bash
vlsr memory                                  # Qwen3-8B on an A100, 16 users, 8k, 32k and 128k of context
vlsr memory --model qwen4_35b_a3b
vlsr memory --users 4 --context 65536
vlsr memory --tiers my_tiers.yaml            # your memories and host link, in the form of data/host/memory_tiers.yaml
```

Code: `vlsr/memory_tiers.py`. Every input and its source: `data/host/memory_tiers.yaml`. The chip's own step comes from the simulator, unchanged.

## What it says

```text
Where should the KV cache of qwen3_8b live? nvidia_a100_sxm4_80gb, 16 users generating at once
  host: the server's own DDR5, 512 GB; 24.8 GB/s to the chip, set by PCIe 4.0 x16
  cxl: a CXL 1.1 expander on x16 with four DDR5 channels (CXL-D), 768 GB; 24.8 GB/s to the chip, set by PCIe 4.0 x16

  8,192 tokens each: 1.2 GB a user, of which a token reads 1.2 GB; 19 GB in all, 70 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
  > HBM                           801       50.1          20 ms       0.34              57
    host                           21        1.3         780 ms       6.57             423
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +6%, or more: its controller is not counted
    Loading the cache of a user who comes back: 49 ms from host

  32,768 tokens each: 4.8 GB a user, of which a token reads 4.8 GB; 77 GB in all, 70 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
    HBM                       cannot: 16 caches need 77.3 GB and 69.5 GB are left beside the weights: room for 14
    host                            5        0.3          3.1 s      25.95             105
    HBM 84% + host 16%             33        2.0         488 ms       4.60             119
  > HBM in turns, host            290       18.1         584 ms       1.11             105
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +6%, or more: its controller is not counted
    Loading the cache of a user who comes back: 195 ms from host

  131,072 tokens each: 19.3 GB a user, of which a token reads 19.3 GB; 309 GB in all, 70 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
    HBM                       cannot: 16 caches need 309.2 GB and 69.5 GB are left beside the weights: room for 3
    host                            1        0.1         12.5 s     103.47              26
    HBM 17% + host 83%              2        0.1         10.4 s      86.33              29
  > HBM in turns, host             65        4.0         10.9 s       4.91              26
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +6%, or more: its controller is not counted
    Loading the cache of a user who comes back: 779 ms from host
```

- **A cache that is read whole must not be read from outside.** At 32k, 16 users do not fit in the HBM of an A100. Keeping 84% of every cache there and reading the rest from the host gives 33 tokens/s. Letting 13 users run while the next one's cache arrives gives 290.
- **The price is a pause**, 0.6 s at 32k and 11 s at 128k.
- **On an A100, CXL memory is as good as the host's own**, because PCIe 4.0 is slower than either. Its longer latency costs nothing here. It is a purchase decision, not a performance one.

## The turns by hand, Qwen3-8B at 32,768 tokens

| | |
|---|---|
| One cache | 32,768 tokens x 36 layers x 2 (keys, values) x 8 heads x 128 x 2 bytes = 4.832 GB |
| Room in HBM | 85.90 GB - 15.14 of weights - 1.24 of embeddings = 69.52 GB, or 14.4 caches: 14 places |
| Who runs | 13 users. The 14th place is being filled |
| Loading one cache | 4.832 GB / 24.8 GB/s = **194.8 ms** |
| A round | every 194.8 ms one user leaves and one enters, so all 16 pass in 16 x 194.8 = 3,117 ms |
| A user's turn | 13 x 194.8 = 2,533 ms. A step of 13 users takes 44.8 ms, so a turn is 56 tokens |
| A user's pause | 3,117 - 2,533 = 3 x 194.8 = **584 ms** |
| Speed | 13 tokens / 44.8 ms = 290 tokens/s, 18.1 for each of the 16 users on average |

The first version of this page had 593 ms: the same sum with a link of 24.4 GB/s, scaled from PCIe 3.0. The 24.8 is measured on eight A100-SXM4-80GB.

Leaving costs almost nothing, because a cache only grows at its end: the copy in host memory stays good and only 56 new rows go back, 8 MB. That matters. The same measurement gives 11.7 GB/s in when data goes out at full speed at the same time, and with whole caches going out the pause would double.
With the 20.5 GB/s that the served model below reached, loading takes 236 ms and the pause is 707.
Users can also change half as often. The pause doubles and the link's 34 W halve.

A test plays the round event by event and gets the same pause (`tests/test_memory_tiers.py`).

## Which attention makes the memory outside matter less

```text
Where should the KV cache of qwen4_35b_a3b live? nvidia_a100_sxm4_80gb, 16 users generating at once
  host: the server's own DDR5, 512 GB; 24.8 GB/s to the chip, set by PCIe 4.0 x16
  cxl: a CXL 1.1 expander on x16 with four DDR5 channels (CXL-D), 768 GB; 24.8 GB/s to the chip, set by PCIe 4.0 x16
  The model's n-gram tables are in host memory, as servers do: they do not fit beside the weights.

  131,072 tokens each: 2.8 GB a user, of which a token reads 126 MB; 45 GB in all, 16 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
    HBM                       cannot: 16 caches need 45.3 GB and 15.8 GB are left beside the weights: room for 5
    host, index in HBM            303       19.0          53 ms       0.61             105
  > HBM 31% + host 69%            371       23.2          43 ms       0.53             105
    HBM in turns, host            185       11.6          1.4 s       1.06             180
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +5%, or more: its controller is not counted
    Loading the cache of a user who comes back: 114 ms from host
```

| At 131,072 tokens, one user | Qwen3-8B, full attention | Qwen4-35B-A3B, 30 recurrent and 10 sparse layers |
|---|---:|---:|
| Kept for each token of context | 147,456 bytes | 21,120 bytes |
| Kept whatever the context | 0 | 65 MB of recurrent state |
| Kept in all | 19.3 GB | 2.8 GB |
| Read for a new token | all of it | 126 MB: 84 of index, 42 of keys and values |
| Best placement for 16 users | in turns: 65 tokens/s, pauses of 11 s | 31% in HBM, the rest read in place: 371 tokens/s, 43 ms |

Two different things help.

- **Fewer layers with a cache** make it 7 times smaller. More users fit and a cache loads 7 times sooner. That alone does not make the memory outside usable: a token that reads all 2.7 GB of it over the link takes 108 ms for each user.
- **Picking a fixed number of tokens** does. Ten layers read 2,048 tokens each, 42 MB, at any context. That is 2 ms on the link for each user. The index, one short key for every 4 tokens, is read whole and has to stay in HBM: 84 MB a user at 128k.

So with full attention, buy HBM or take turns. With sparse attention, the keys and values can live outside. The tokens a layer picks are known only once its index was read, so the layer waits for them; nothing hides that wait, and it is in the numbers.
The split assumes that old and new tokens are picked equally often. If the recent ones, kept in HBM, are picked more, it is faster than this.

Qwen3-8B's config stops at 40,960 tokens. Beyond that its positions are stretched (YaRN), which costs no extra byte or operation; only the limit is raised here.

## A model served from host memory, predicted first

[Prediction](../predictions/memory_tiers_serving.md), committed before the table was opened. Measured: HeadInfer, arXiv:2502.12574, Table 7. Llama-3-8B, one user, the whole cache in host memory, an RTX 4090 on PCIe 4.0 with 25.0 GB/s measured by the authors. `python repro/kv_in_host_memory.py`

| Cached tokens | Cache | In GPU memory, predicted | In host memory, predicted | Layer-offload, measured | Error | HeadInfer adaptive, measured | Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.13 GB | 15.0 ms | 0.015 s | 0.03 s | -50% | 0.03 s | -50% |
| 10K | 1.31 GB | 16.2 ms | 0.0535 s | 0.09 s | -41% | 0.09 s | -41% |
| 20K | 2.62 GB | 17.5 ms | 0.106 s | 0.17 s | -38% | 0.17 s | -38% |
| 40K | 5.24 GB | 20.1 ms | 0.211 s | 0.28 s | -25% | 0.28 s | -25% |
| 100K | 13.11 GB | 27.9 ms | 0.525 s | 0.66 s | -20% | 0.66 s | -20% |
| 200K | 26.21 GB | 40.9 ms | 1.05 s | 1.3 s | -19% | 1.73 s | -39% |
| 400K | 52.43 GB | 66.9 ms | 2.1 s | 2.58 s | -19% | 3.03 s | -31% |
| 1M | 131.07 GB | 144.9 ms | 5.24 s | - | - | 6.41 s | -18% |
| 2M | 262.14 GB | 275.0 ms | 10.5 s | - | - | 13.7 s | -23% |
| 4M | 524.29 GB | 535.0 ms | 21 s | - | - | 27.2 s | -23% |

- From 100K up a token of *layer-offload* takes 23 to 26% longer than predicted. I had expected 5 to 30%.
- At 10K and 20K it takes 60 to 68% longer, and at 40K 33%. I had expected 30% at most. A miss.
- At 1K it takes twice as long, as expected: the software's own start-up of kernels, not the memory.
- Its times are close to the GPU's own 30 ms plus the cache over 20.5 GB/s. So this software gets 82% of its link, and does not overlap loading with work, although it means to. The model here says what the link allows. I did not change it after this.
- The adaptive program copies a few heads at a time to save GPU memory. It is 22 to 30% slower than predicted from 1M up, and 44 to 64% at 200K and 400K, where it falls behind layer-offload.

This checks the rows in which every token reads its cache over the link. It is one user on another GPU, with host memory. The turns are not checked.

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

- In turns, a whole model on CXL memory, and every energy.
- A copy may use 90% of a memory's peak rate. Assumed. It sets nothing on an A100.
- Picked tokens are read in place, 128 bytes a request with 18 of header, from the same measurements as the lookup tables of `vlsr/lookup_tables.py`.
- All 80 GiB of HBM count as usable. Serving software keeps some of it, so fewer users fit.
- The energy of the CXL controller and link has no source yet and is left out. The host link's 168 pJ a bit is an upper value.
- The bytes that arrive are also written to HBM, 1.2% of its rate. Not charged.
- The step differs from `vlsr roofline` by 0.4%, because only the distinct layers are simulated.
- Not here yet: the time to compute a new prompt, writing its cache out, flash, LPDDR, cost, our 45 nm chip (nobody states a link for it), weights and experts.

# Where should the KV cache live?

```bash
vlsr memory                                  # Qwen3-8B on an A100, 16 users, 8k, 32k and 128k of context
vlsr memory --model qwen4_35b_a3b
vlsr memory --chip nvidia_h100_sxm --tiers examples/memory_tiers/h100_beside_grace.yaml      # LPDDR5X behind NVLink-C2C
vlsr memory --chip nw45_vlsr_realistic --tiers examples/memory_tiers/nw45_with_pcie4.yaml    # our 45 nm chip, given a port
vlsr memory --tiers my_tiers.yaml            # your memories and host link, in the form of data/host/memory_tiers.yaml
```

Code: `vlsr/memory_tiers.py`. Every input and its source: `data/host/memory_tiers.yaml`. The chip's own step comes from the simulator, unchanged.

## What it says

```text
Where should the KV cache of qwen3_8b live? nvidia_a100_sxm4_80gb, 16 users generating at once
  host: DDR5 of a Xeon server, eight channels a socket, 512 GB; $14,387 of DRAM; 24.8 GB/s to the chip, set by PCIe 4.0 x16
  cxl: a CXL 1.1 expander, x16, four DDR5 channels (CXL-D), 768 GB; $21,581 of DRAM; 24.8 GB/s to the chip, set by PCIe 4.0 x16
  flash: one PCIe 5.0 SSD, 7.68 TB (Micron 9550 PRO), 7,680 GB; 14.0 GB/s to the chip, set by the memory
  lpddr: cannot: it is soldered beside a Grace CPU, which reaches a GPU by NVLink-C2C; nvidia_a100_sxm4_80gb has PCIe 4.0 x16

  32,768 tokens each: 4.8 GB a user, of which a token reads 4.8 GB; 77 GB in all, 70 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
    HBM                       cannot: 16 caches need 77.3 GB and 69.5 GB are left beside the weights: room for 14
    host                            5        0.3          3.1 s      26.27             105
    HBM 84% + host 16%             33        2.0         488 ms       4.65             119
  > HBM in turns, host            286       17.9         584 ms       1.12             105
      if loads stop the work      145        9.1         974 ms       1.44
    flash                           3        0.2          5.5 s      39.76           1,589
    HBM 84% + flash 16%            18        1.1         870 ms       6.78           1,602
    HBM in turns, flash           288       18.0          1.0 s       1.05           1,589
      if loads stop the work      145        9.1          1.7 s       1.34
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +19%
    First token: 3.3 s for a new prompt, simulated; for a user who comes back, the time to load the cache: 195 ms from host, 345 ms from flash
    Wear: a chip that computes prompts without a break and keeps every cache writes 1.5 GB/s to flash, which lasts 1.3 years
```

- **A cache that is read whole must not be read from outside.** At 32k, 16 users do not fit in the HBM of an A100. Keeping 84% of every cache there and reading the rest from the host gives 33 tokens/s. Letting 13 users run while the next one's cache arrives gives 286, or 145 if a load stops the work.
- **The price is a pause**: 0.6 to 1 s at 32k, 11 to 21 s at 128k.
- **On an A100, CXL memory is as good as the host's own**, because PCIe 4.0 is slower than either. Its longer latency costs nothing here. It is a purchase decision, not a performance one.
- **One SSD is 1.8 times slower to load from**, and holds 15 times as many users. It suits those who come back later. Writing every new prompt's cache to it wears it out in a year or three.
- **Loading beats computing again** by 17 times at 32k and 43 times at 128k, from host memory.

## The turns by hand, Qwen3-8B at 32,768 tokens

| | |
|---|---|
| One cache | 32,768 tokens x 36 layers x 2 (keys, values) x 8 heads x 128 x 2 bytes = 4.832 GB |
| Room in HBM | 85.90 GB - 15.14 of weights - 1.24 of embeddings = 69.52 GB, or 14.4 caches: 14 places |
| Who runs | 13 users. The 14th place is being filled |
| Loading one cache | 4.832 GB / 24.8 GB/s = **194.8 ms** |
| A round | every 194.8 ms one user leaves and one enters, so all 16 pass in 16 x 194.8 = 3,117 ms |
| A user's turn | 13 x 194.8 = 2,533 ms. A step of 13 users takes 44.8 ms, and 1.4% longer while a cache is written to HBM, so a turn is 56 tokens |
| A user's pause | 3,117 - 2,533 = 3 x 194.8 = **584 ms** |
| Speed | 13 tokens / 44.8 ms, less 1.4%, = 286 tokens/s, 17.9 for each of the 16 users on average |

The first version of this page had 593 ms: the same sum with a link of 24.4 GB/s, scaled from PCIe 3.0. The 24.8 is measured on eight A100-SXM4-80GB.

**If a load stops the work**, nobody runs for 194.8 ms. Run as long as you load: half the time is work, so 13 / 44.8 ms / 2 = 145 tokens/s. A user then waits for two changes of 389.7 ms and one load more: 974 ms. Longer turns bring the speed back and lengthen the pause.

Leaving costs almost nothing, because a cache only grows at its end: the copy in host memory stays good and only 56 new rows go back, 8 MB. That matters. The same measurement gives 11.7 GB/s in when data goes out at full speed at the same time, and with whole caches going out the pause would double.
Users can also change half as often. The pause doubles and the link's 34 W halve.

A test plays the round event by event and gets the same pause (`tests/test_memory_tiers.py`).

## Which attention makes the memory outside matter less

```text
  131,072 tokens each: 19.3 GB a user, of which a token reads 19.3 GB; 309 GB in all, 70 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
    HBM                       cannot: 16 caches need 309.2 GB and 69.5 GB are left beside the weights: room for 3
    host                            1        0.1         12.5 s     104.73              26
    HBM 17% + host 83%              2        0.1         10.4 s      87.38              29
  > HBM in turns, host             64        4.0         10.9 s       4.96              26
      if loads stop the work       32        2.0         21.0 s       6.41
    flash                           1        0.0         22.1 s     158.61             397
    HBM 17% + flash 83%             1        0.1         18.4 s     132.14             400
    HBM in turns, flash            64        4.0         19.3 s       4.67             397
      if loads stop the work       32        2.0         37.3 s       5.94
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +19%
    First token: 33.8 s for a new prompt, simulated; for a user who comes back, the time to load the cache: 779 ms from host, 1.4 s from flash
    Wear: a chip that computes prompts without a break and keeps every cache writes 0.6 GB/s to flash, which lasts 3.2 years
```

That was Qwen3-8B. Qwen4-35B-A3B on the same A100:

```text
  131,072 tokens each: 2.8 GB a user, of which a token reads 126 MB; 45 GB in all, 16 GB of HBM left beside the weights
                             tokens/s  each user  longest pause  J a token  users it holds
    HBM                       cannot: 16 caches need 45.3 GB and 15.8 GB are left beside the weights: room for 5
    host, index in HBM            303       19.0          53 ms       0.61             105
  > HBM 31% + host 69%            371       23.2          43 ms       0.53             105
    HBM in turns, host            183       11.4          1.4 s       1.08             180
      if loads stop the work       93        5.8          2.6 s       1.58
    flash, index in HBM           205       12.8          78 ms       0.73             105
    HBM 31% + flash 69%           262       16.4          61 ms       0.61             105
    HBM in turns, flash           184       11.5          2.4 s       0.97           2,710
      if loads stop the work       93        5.8          4.7 s       1.42
    cxl                       as host, to 1% in speed and pause: PCIe 4.0 x16 sets both. Energy +13%
    First token: 7.3 s for a new prompt, simulated; for a user who comes back, the time to load the cache: 114 ms from host, 202 ms from flash
    Wear: a chip that computes prompts without a break and keeps every cache writes 0.4 GB/s to flash, which lasts 4.7 years
```

| At 131,072 tokens, one user | Qwen3-8B, full attention | Qwen4-35B-A3B, 30 recurrent and 10 sparse layers |
|---|---:|---:|
| Kept for each token of context | 147,456 bytes | 21,120 bytes |
| Kept whatever the context | 0 | 65 MB of recurrent state |
| Kept in all | 19.3 GB | 2.8 GB |
| Read for a new token | all of it | 126 MB: 84 of index, 42 of keys and values |
| Best placement for 16 users | in turns: 32 to 64 tokens/s, pauses of 11 to 21 s | 31% in HBM, the rest read in place: 371 tokens/s, 43 ms |

Two different things help.

- **Fewer layers with a cache** make it 7 times smaller. More users fit and a cache loads 7 times sooner. That alone does not make the memory outside usable: a token that reads all 2.7 GB of it over the link takes 108 ms for each user.
- **Picking a fixed number of tokens** does. Ten layers read 2,048 tokens each, 42 MB, at any context. That is 2 ms on the link for each user. The index, one short key for every 4 tokens, is read whole and has to stay in HBM: 84 MB a user at 128k.

So with full attention, buy HBM or take turns. With sparse attention, the keys and values can live outside. The tokens a layer picks are known only once its index was read, so the layer waits for them; nothing hides that wait, and it is in the numbers.
The split assumes that old and new tokens are picked equally often. If the recent ones, kept in HBM, are picked more, it is faster than this.

Qwen3-8B's config stops at 40,960 tokens. Beyond that its positions are stretched (YaRN), which costs no extra byte or operation; only the limit is raised here.

## A faster link turns the answer round

An A100 or H100 card has no way to reach LPDDR: the command refuses it and says why. An H100 beside a Grace CPU has NVLink-C2C, 375 GB/s measured. There, at 32k, keeping 84% in HBM and reading the rest gives 402 tokens/s with pauses of 40 ms, and turns give 378. The link's energy is published nowhere as a number, so that column is empty.

Our 45 nm chip has no port to the outside, and the command refuses it. Given the A100's link, 16 users of Qwen3-8B fit in its two HBM4 stacks up to 32k, and 16 of Qwen4 at every context, so there HBM is the answer. With Qwen3-8B at 128k it is as on the A100: turns, 8 to 16 tokens/s, pauses of 10 to 20 s. The port's area and standby power are in no number.

## Loading a cache under vLLM, predicted first

[Prediction](../predictions/memory_tiers_load.md), committed before the figures were opened. Measured: vLLM's blog, 8 January 2026, Llama-3.1-8B on one H100, the cache in host memory. The link's 50 GB/s is the authors' own and an input. `python repro/kv_loaded_from_host.py`

| Prompt | Cache | Load | One step | First token, predicted | Measured | Error |
|---|---:|---:|---:|---:|---:|---:|
| 1K | 0.13 GB | 2.7 ms | 5.6 ms | 8 ms | 14 ms | -41% |
| 10K | 1.34 GB | 26.8 ms | 6.1 ms | 33 ms | 42 ms | -22% |
| 20K | 2.68 GB | 53.7 ms | 6.6 ms | 60 ms | 70 ms | -14% |
| 30K | 4.03 GB | 80.5 ms | 7.1 ms | 88 ms | 99 ms | -11% |
| 40K | 5.37 GB | 107.4 ms | 7.6 ms | 115 ms | 127 ms | -9% |
| 50K | 6.71 GB | 134.2 ms | 8.2 ms | 142 ms | 155 ms | -8% |
| 60K | 8.05 GB | 161.1 ms | 8.7 ms | 170 ms | 192 ms | -12% |
| 70K | 9.40 GB | 187.9 ms | 9.2 ms | 197 ms | 221 ms | -11% |
| 80K | 10.74 GB | 214.7 ms | 9.8 ms | 225 ms | 249 ms | -10% |
| 90K | 12.08 GB | 241.6 ms | 10.3 ms | 252 ms | 277 ms | -9% |
| 100K | 13.42 GB | 268.4 ms | 10.8 ms | 279 ms | 315 ms | -11% |

Every prompt of 512 tokens found in host memory: 382,215 tokens/s predicted, 389,100 measured, -2%.

| Prompts found | Measured, tokens/s | If loading and computing took turns | If they ran at once |
|---:|---:|---:|---:|
| 0% | 42,100 | 42,100 | 42,100 |
| 10% | 46,200 | 46,222 | 46,778 |
| 20% | 51,500 | 51,239 | 52,625 |
| 30% | 56,300 | 57,478 | 60,143 |
| 40% | 64,100 | 65,446 | 70,167 |
| 50% | 73,800 | 75,979 | 84,200 |
| 60% | 89,200 | 90,553 | 105,250 |
| 70% | 116,300 | 112,046 | 140,333 |
| 80% | 158,500 | 146,916 | 210,500 |
| 90% | 217,700 | 213,296 | 421,000 |
| 100% | 389,100 | 389,100 | 389,100 |

- The first token took 9 to 27% longer than predicted from 10K up, 9 to 36 ms. I had expected 5 to 20 ms. The part that grows with the prompt means that vLLM's loads run at about 45 GB/s, not 50.
- Ten thousand loads in a row kept the link full: 2% faster than predicted. I had expected 40 to 90% of it, and was wrong.
- **The second table is not a prediction, and it changed the command.** With some prompts loaded and the others computed, the measured speed is the one of loading and computing in turn, within 7%, and not of both at once. So the row "if loads stop the work" was added. Whether a load also stops users who are generating is not measured there.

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

This checks the rows in which every token reads its cache over the link.

## Copying from CXL memory to a GPU, predicted first

[Prediction](../predictions/memory_tiers_cxl_copy.md), committed before the figure was opened, though the paper's words "on par" had been read. Measured: Tang et al., 2024, Figure 1(a), an H100 and a real CXL card.

| Copies of 4 MB and more | Predicted | Measured |
|---|---:|---:|
| From the host's DDR5 | 50 GB/s | 27 GB/s |
| From CXL memory | 46.8 GB/s | 27 GB/s |
| CXL over host | 0.94 | 1.00 |

The rates are 1.7 to 1.9 times too high. That H100 gets half of what the link of vLLM's H100 gives, and the paper does not say why. So measure your link and state it with `--tiers`: it decides every row. At 27 GB/s the command gives both memories the same rate, as measured. This is the case of the A100, where it says that CXL memory is as good as the host's.

## Memories under load, predicted first

[Prediction](../predictions/memory_tiers_mess.md), committed before the curves were opened. Measured: the Mess benchmark's published curves, read-only traffic. `python repro/loaded_latency_mess.py`

| System | Unloaded, given | Peak, given | 50% of peak | 70% of peak | 80% of peak | 90% of peak | 95% of peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA Grace, LPDDR5X | 170 ns | 483 GB/s | 183 ns | 200 ns | 222 ns | 288 ns | 419 ns |
| Xeon 8480+, DDR5-4800 | 117 ns | 241 GB/s | 130 ns | 148 ns | 170 ns | 236 ns | 368 ns |
| Xeon Max 9480, HBM2e | 154 ns | 606 GB/s | 174 ns | 202 ns | 237 ns | 342 ns | 552 ns |
| NVIDIA H100, HBM3 | 364 ns | 1571 GB/s | 384 ns | 412 ns | 447 ns | 551 ns | 759 ns |

| System | Points | Median error | Range | measured near 50% | measured near 70% | measured near 80% | measured near 90% | measured near 95% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA Grace, LPDDR5X | 16 | 2% | -3% to +34% | 187 ns, -2% | 207 ns, -2% | 222 ns, -1% | 248 ns, +19% | 257 ns, +34% |
| Xeon 8480+, DDR5-4800 | 20 | 10% | -1% to +78% | - | 145 ns, +1% | - | 174 ns, +26% | 198 ns, +78% |
| Xeon Max 9480, HBM2e | 1 | 93% | +93% to +93% | - | - | - | 168 ns, +93% | - |
| NVIDIA H100, HBM3 | 8 | 13% | -2% to +67% | - | - | - | 468 ns, +16% | 508 ns, +43% |

The same model on CXL memory, the first test:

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

Over all seven memories: 30 points from half the peak to 80% of it are within 15%, 23 of them within 3%. Above, the model is too high at almost every point, by up to 93%. The highest rate each curve reaches is not the rate at which its queue would grow without limit, and the model takes the two for the same. I left it so. Copies here use at most 90%.

## Sources of the rest

- **Flash**: one datasheet (Micron 9550 PRO, 7.68 TB) gives rate, latency, its 99% value, power and wear. For a busy drive it gives no latency; 512 reads on their way at 3.3 million a second make 155 us. A sparse layer waits for the slowest of thousands of reads, which nobody publishes, so the pauses of the flash rows of Qwen4 are lower limits.
- **CXL energy**: 27 W at 36 GB/s, a Micron CZ120 as a reseller lists it: 94 pJ a bit for controller, link and DRAM. An upper value, and another device than the one whose latency is used.
- **LPDDR energy**: 4.2 pJ a bit and 19 mW a GB, from the currents of a Micron LPDDR5 datasheet, without a controller.
- **Cost**: DRAM only, $1,800 for a 64 GB DDR5 RDIMM in December 2026. No dated price was found for HBM, LPDDR, an SSD or an expander.
- **The time of a new prompt** comes from the simulator, recorded in `data/host/memory_prompt_times.yaml`, since each takes minutes. This preset's prompts have not been compared with a measurement.

## What is not checked, and what is missing

- Turns as a whole, a model served from CXL memory or flash, and every energy.
- A copy may use 90% of a DRAM's peak rate. Assumed. It sets nothing on an A100.
- Picked tokens are read in place, 128 bytes a request with 18 of header, from the measurements that `vlsr/lookup_tables.py` uses.
- All 80 GiB of HBM count as usable. Serving software keeps some of it, so fewer users fit.
- PCIe's 168 pJ a bit is an upper value: it includes the power a GPU spends to be awake.
- The step differs from `vlsr roofline` by 0.4%, because only the distinct layers are simulated.
- Weights and experts outside HBM are not here yet. N-gram tables are, in host memory (`vlsr/lookup_tables.py`).

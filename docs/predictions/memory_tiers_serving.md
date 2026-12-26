# A model served with its KV cache in host memory: predictions (Dec 26 2026)

Written before the measured table was opened. Code: `vlsr.memory_tiers.streamed`, the function behind the rows of `vlsr memory` in which every cached byte crosses the link for every token. `python repro/kv_in_host_memory.py`

**Source.** HeadInfer, arXiv:2502.12574, Table 7: seconds for each generated token of Llama-3-8B, one user, 1K to 4M cached tokens, on an RTX 4090. Two of its programs keep the whole cache in host memory: *layer-offload*, and *HeadInfer adaptive*, which moves a few heads at a time.
**Seen and used:** BF16 weights and cache; the authors' own measurement of their PCIe 4.0 link, 25.0 GB/s each way; that transfers do not block the GPU.
**Seen and not used:** the integers of the neighbouring Table 6 (prompt times from 100K up) and which cells of Table 7 are empty. The decoding times were masked before I read the page. I do not remember them.
**Another candidate, dropped:** a repository that reports the same experiment on an A100 (kvprefetch) computes its numbers with a model like this one, so it proves nothing.

| Cached tokens | Cache | In GPU memory, predicted | In host memory, predicted | 
|---|---:|---:|---:|
| 1K | 0.13 GB | 15.0 ms | 0.015 s | 
| 10K | 1.31 GB | 16.2 ms | 0.0535 s | 
| 20K | 2.62 GB | 17.5 ms | 0.106 s | 
| 40K | 5.24 GB | 20.1 ms | 0.211 s | 
| 100K | 13.11 GB | 27.9 ms | 0.525 s | 
| 200K | 26.21 GB | 40.9 ms | 1.05 s | 
| 400K | 52.43 GB | 66.9 ms | 2.1 s | 
| 1M | 131.07 GB | 144.9 ms | 5.24 s | 
| 2M | 262.14 GB | 275.0 ms | 10.5 s | 
| 4M | 524.29 GB | 535.0 ms | 21 s | 

K is taken as 1,000. If it is 1,024, the measurement should be 2% longer.

**What I expect.**

- From 10K up the link sets the time, and the time is the cache over 25 GB/s. I expect the measurement to be longer than mine by 5 to 30%: the overlap is not perfect, and moving heads one by one starts many small copies.
- At 1K the GPU sets the time and this is eager PyTorch, which starts hundreds of small kernels that this estimate leaves out. I expect to be 1.5 to 3 times too fast there. That row tests nothing about the tier.
- If layers are fetched and then computed, one after the other, the GPU's time adds: 30% at 10K, 5% at 100K and 3% from 400K up. I say overlapped.

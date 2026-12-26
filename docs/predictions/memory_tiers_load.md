# Loading a cache from host memory under vLLM: predictions (Dec 26 2026)

Written before the figures were opened. `python repro/kv_loaded_from_host.py`: the load time of `vlsr memory` ("in turns" and "a user who comes back") plus one step of the simulator for the first token.

**Source.** vLLM blog, 8 January 2026, "Inside vLLM's New KV Offloading Connector", Figure 1 (time to first token of one request, Llama-3.1-8B, one H100, the cache in host memory) and Figure 2 (throughput of 10,000 prompts of 512 tokens, at the point where every prompt is found in host memory).
**Seen and used:** the benchmark's code, which gives the prompts (1K, then 10K to 100K in steps of 10K, K = 1,024) and the bytes of a token; the setup; and one measured input, their copy test's "up to about 50 GB/s" one way.
**Seen and not used:** the sentence that loading cuts the first token by 2 to 22 times against computing it. It gives no time by itself.
**Not opened:** the figures, and every other number of the text, masked before I read it. I have a vague memory of the post from before and none of the values below.

| Prompt | Cache | Load | One step | First token, predicted |
|---|---:|---:|---:|---:|
| 1K | 0.13 GB | 2.7 ms | 5.6 ms | 8 ms |
| 10K | 1.34 GB | 26.8 ms | 6.1 ms | 33 ms |
| 20K | 2.68 GB | 53.7 ms | 6.6 ms | 60 ms |
| 30K | 4.03 GB | 80.5 ms | 7.1 ms | 88 ms |
| 40K | 5.37 GB | 107.4 ms | 7.6 ms | 115 ms |
| 50K | 6.71 GB | 134.2 ms | 8.2 ms | 142 ms |
| 60K | 8.05 GB | 161.1 ms | 8.7 ms | 170 ms |
| 70K | 9.40 GB | 187.9 ms | 9.2 ms | 197 ms |
| 80K | 10.74 GB | 214.7 ms | 9.8 ms | 225 ms |
| 90K | 12.08 GB | 241.6 ms | 10.3 ms | 252 ms |
| 100K | 13.42 GB | 268.4 ms | 10.8 ms | 279 ms |

Every prompt of 512 tokens found in host memory: 382,215 tokens/s predicted.

**What I expect.**

- First token: the measurement 5 to 20 ms longer at every size, for vLLM's own work around a step, which is not here. So far too fast at 1K, and within 15% from 50K up.
- Throughput: 40 to 90% of the prediction. A prompt of 512 tokens is only 32 blocks, and vLLM has to look up, schedule and finish 750 prompts a second with 8 CPU cores.

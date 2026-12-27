# Five model families: hand counts

Written 26 December 2026, 19:21 Pacific, before any of them could be read. Sizes stated by the checkpoints come from the tensor headers of the files on Hugging Face.

One layer, a forward pass over a prompt of $T$ = 2,048 tokens, one sequence. A multiply-add is two operations; only matrix products are counted. A weight matrix of $P$ values costs $2TP$.
Attention of $h$ heads of width $w$ costs $4hw\sum_t k_t$ with $k_t$ the keys token $t$ sees: $\sum k_t = T(T+1)/2$ = 2,098,176, or 254,016 in a window of 128.
A state-space mixer (Mamba-2) in chunks of $L$ = 256, with $H$ heads of width $w$ and $N$ states: $2L^2N$ a chunk, and $2L^2w + 4LwN$ a chunk and head.

**Parameters.** Each sum equals the checkpoint to the last one.

| | Layer | Layers | Table, head, last norm | Sum | Checkpoint |
|---|---:|---:|---:|---:|---:|
| Phi-4 | 340,797,440 | 40 | 1,027,609,600 | 14,659,507,200 | 14,659,507,200 |
| OLMo-2-7B | 202,391,552 | 32 | 822,087,680 | 7,298,617,344 | 7,298,617,344 |
| gpt-oss-20b | 823,186,976 | 24 | 1,158,269,760 | 20,914,757,184 | 20,914,757,184 |
| Falcon-H1-7B | 154,241,608 | 44 | 799,024,128 | 7,585,654,880 | 7,585,654,880 |
| Granite-4.0-H-Small, 36 layers with a state, 4 with attention | 800,941,696; 740,597,760 | 40 | 411,045,888 | 32,207,337,984 | 32,207,337,984 |

**Operations and bytes of one layer.**

| | Weight matrices a token uses | Operations, 1e9 | Weights stored, bytes | Cache or state, bytes |
|---|---:|---:|---:|---:|
| Phi-4 | 340,787,200 | 1,438.835 | 681,594,880 | 10,485,760 |
| OLMo-2-7B, FP32 as stored | 202,375,168 | 863.305 | 809,566,208 | 67,108,864 |
| gpt-oss-20b, all keys | 126,167,040 | 551.157 | 476,863,552 | 4,194,304 |
| gpt-oss-20b, window of 128 | the same | 520.942 | the same | 262,144 |
| Falcon-H1-7B | 154,214,400 | 654.485 | 308,483,216 | 2,097,152 and 3,145,728 + 28,672 |
| Granite, state | 215,777,280 | 901.138 | 1,601,883,392 | 4,194,304 + 67,584 |
| Granite, attention | 155,484,160 | 671.240 | 1,481,195,520 | 8,388,608 |

gpt-oss stores its experts in MXFP4, 17 bytes for 32 values: 24 layers, the table and the head come to 13,761,264,768 bytes, and its files hold 13,761,353,259 with their headers.
The state is in FP32, the reference recurrence's; caches are in the checkpoint's own format.

**What each needs, by its config.json**

| | Only another name | An operation we have, in another place | Something new |
|---|---|---|---|
| Phi-4 (`phi3`) | one matrix for query, key and value, one for gate and up | none | none |
| OLMo-2 (`olmo2`) | | norms behind the attention and the MLP and none before; the query's and key's norm over all heads at once | none |
| gpt-oss (`gpt_oss`) | `num_local_experts`, `swiglu_limit` | windows and full attention in turn; routed experts with biases; MXFP4 weights | one learned number a head in the softmax's sum: counted, and a column of 1 beside 2,048 |
| Granite 4 (`granitemoehybrid`) | `mamba_d_head`, `mamba_expand`, `shared_intermediate_size` | Mamba-2 or attention in each layer, each followed by experts and a shared expert | none |
| Falcon-H1 (`falcon_h1`) | `mamba_d_ssm`, `mamba_n_heads` | Mamba-2 and attention on the same input, their outputs added | none |

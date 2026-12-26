# `vlsr traffic` against published runs of vLLM: predictions

Written 26 December 2026, 1:06 Pacific, before any measured number below was opened.

**How the numbers were kept closed.** GitHub issues that hold the output of vLLM's `benchmark_serving.py` were fetched by a script that wrote them to a file and printed them with the digits of every result replaced by `#`. The first mask kept one `#` a digit, so the predictor saw how many digits a number has before the point. For this run that says: mean and median first token 10 to 99 ms, 99% first token 100 to 999 ms, mean time per token 10 ms or more, median time per token under 10 ms. The predictor is a language model and may have met the page. The engine's number is taken as it comes and nothing is adjusted.

## v12298: Llama-3.2-1B, one A100, vLLM V1 of January 2025, ShareGPT at 60 requests a second

Setup, with the source's words: `repro/traffic/setups.json`. The 6,000 requests were rebuilt from the data set and the benchmark's own steps; their totals, 1,322,102 prompt and 1,205,048 answer tokens, are exactly the ones the source prints.

| | 50% first token | 99% first token | mean per token | 50% per token | 99% per token | answer tokens a second |
|---|---:|---:|---:|---:|---:|---:|
| **VLSR as shipped, host 0 ms** | 5.4 ms | 13.2 ms | 3.13 ms | 3.10 ms | 3.92 ms | 12,015 |
| With a host of 1 ms between steps | 7.3 ms | 15.7 ms | 4.36 ms | 4.34 ms | 5.23 ms | 11,947 |

The first row is the prediction. The 1 ms of the second is the part of a one-user step that our own A100 runs under vLLM 0.35 do not explain: 3.685 ms measured, 2.705 predicted (`data/validation/a100_vllm_graph.json`, one user, 4,096 tokens; the same difference at 32,768).

**What I expect.** Far too fast. A step of this model is 2.5 to 4 ms of GPU work, and vLLM before asynchronous scheduling lets the GPU wait while Python schedules, builds inputs and collects tokens; the web server and the splitting of text share the same machine. So first tokens should be low by several times and times per token by 2 or more. The rate should be served, so tokens a second should agree within a few percent: that agreement says nothing.

## v8918: Llama-2-7B in FP16, one 40 GB A100, vLLM 0.5.4, ShareGPT at one request a second

Setup: `repro/traffic/setups.json`. The 30 prompts were rebuilt and hold the 9,643 tokens the source prints. The answers may stop early there: 4,572 tokens came where the data set has 5,014; VLSR uses 5,014. The mask said two digits before the point for every latency.

Two things are set by hand, before the run is opened. Decode steps are 1.311 times those of the 80 GB A100, because they wait on memory and the 40 GB board has 1,555 GB/s of it against 2,039. And this vLLM reads prompts in steps of their own, before generating.

| | 50% first token | 99% first token | mean per token | 50% per token | 99% per token |
|---|---:|---:|---:|---:|---:|
| **VLSR as shipped, host 0 ms** | 26.8 ms | 62.1 ms | 14.5 ms | 14.4 ms | 15.7 ms |
| With a host of 8 ms between steps | 40.0 ms | 67.5 ms | 23.2 ms | 22.7 ms | 29.1 ms |

The 8 ms: vLLM's own profile before version 0.6.0 gives the GPU 38% of the time and the host the rest, for Llama 3 8B on an H100 at 13 ms a token (vLLM blog, 5 September 2024, "Performance Diagnosis" and the paragraph on the API server): 0.62 x 13 = 8.1 ms.

**What I expect.** The truth between the two rows for the time per token, nearer the first, since a 7B step on an A100 is long and the profile was taken under load; first tokens slower than the first row, because the web server and the splitting of text come before the engine sees a request.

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

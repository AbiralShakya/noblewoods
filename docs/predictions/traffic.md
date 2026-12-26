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

## Busy servers with an 8B model: vLLM of September and December 2026 on PCIe A100s

Written 26 December 2026, 1:47 Pacific, before any measured number was opened. Setups: `repro/traffic/busy.json`. Script: `repro/traffic/predict_busy.py`. All numbers: `repro/traffic/busy_predictions.json`.

**What the predictor had seen.** This time every number of a result was replaced by `<n>`, digit count included. The setups were read with their results masked. Two things got through: the peak number of requests at once (574, and 70 for the 64 users), and the source's own words that 8 requests a second "is above what one A100 sustains". The arm called `main` is scored; the other arm of that pull request changes an attention kernel and is shown beside it.

**Set by hand, from published figures.** The board is the PCIe one, with 1,935 GB/s of memory in place of 2,039 and 300 W in place of 400. VLSR's own power limit slows a step in proportion to the power it lacks, which is too much, because a chip gives up voltage along with its clock. So the prediction uses NVIDIA's own figure instead: the PCIe board delivers 90% of the SXM module (A100 datasheet, November 2020), applied to the reading of prompts. The row with VLSR's own limit is kept beside it. Host time between steps: none, the default for this vLLM.

| Run | Quantity | **Prediction** | With VLSR's own power limit |
|---|---|---:|---:|
| Qwen3-8B, 1,024 in, 512 out, 800 requests at 8 a second | requests a second | **6.04** | 4.14 |
| | first token, median | **4.74 s** | 26.8 s |
| | first token, 99% | **16.3 s** | 74.5 s |
| | per token, median | **73.9 ms** | 113.8 ms |
| | per token, 99% | **77.6 ms** | 116.4 ms |
| The same, 2,048 in, 256 out, 64 users at once | requests a second | **4.33** | 3.11 |
| | first token, median | **295 ms** | 423 ms |
| | first token, 99% | **8.40 s** | 11.9 s |
| | per token, median | **56.5 ms** | 78.8 ms |
| Llama-3.1-8B, 1,024 in, 256 out, 2 a second | per token, median | **14.9 ms** | 16.6 ms |
| | gap, 99% | **69 ms** | 100 ms |
| 4 a second | first token, median | **80 ms** | 118 ms |
| | per token, median | **18.6 ms** | 26.6 ms |
| | gap, 99% | **71 ms** | 155 ms |
| 6 a second | first token, median | **86 ms** | 223 ms |
| | per token, median | **24.5 ms** | 63.0 ms |
| | gap, 99% | **126 ms** | 199 ms |
| Llama-3.1-8B, 1,000 requests at once, 1,024 in, 256 out | all tokens a second | **12,899** | 8,509 |
| 4,096 in, 512 out | all tokens a second | **8,046** | 5,742 |
| Qwen3-8B, 1,024 in, 256 out | all tokens a second | **12,363** | 8,166 |

**The rule for the screen, fixed now.** The highest rate counts as supported if the requests a second of the first run and the three totals of the last are each within 20%. Otherwise the screen keeps saying that nothing measured stands behind it, or says by how much it was off.

**What I expect.** Too fast by 10 to 30%. `main` runs a step that both reads and generates as one attention call that wastes work on every generating request, which VLSR does not know; the pull request was written for that. Tails off by more than medians.

## The host's time between steps, and the 1B model

The 3 to 10 times miss above was blamed on the host. The time published for vLLM V1 at that date, 0.78 ms and 0.0184 ms a request (derived from two statements, `VLLM` in `vlsr/traffic.py`), was not taken from any run scored here. v12298 was already open when it was chosen, so its row below explains and predicts nothing. **v12287 is a prediction**: the same model and month, 400 users at once, 8,192 tokens a step ([source](https://github.com/vllm-project/vllm/pull/12287), the block headed Before). Its masked results had shown digit counts: first tokens in the hundreds of milliseconds, 99% in the thousands, tens of milliseconds a token. Its requests are those of v12298, 2% short of the tokens it prints.

| | First token, median | 99% | Per token, median | 99% | Tokens a second |
|---|---:|---:|---:|---:|---:|
| v12298, no host time | 5.4 ms | 13.2 ms | 3.10 ms | 3.92 ms | 12,015 |
| v12298, with it | 9.3 ms | 18.7 ms | 5.65 ms | 6.98 ms | 11,895 |
| v12287, no host time | 9.9 ms | 393 ms | 9.5 ms | 19.6 ms | 38,782 |
| **v12287, with it** | **18.1 ms** | **432 ms** | **17.7 ms** | **27.4 ms** | **21,399** |

## A third set, on the SXM board, with nothing set by hand

Written 26 December 2026, 2:00 Pacific, before its measured numbers were opened. Setups: `repro/traffic/later.json`. Script and numbers: `predict_later.py`, `later_predictions.json`.

**What changed in VLSR since the busy servers were opened**, from things outside the runs scored here:

- **Prompts side by side.** The time of several prompts in one step was the sum of what each adds to an empty pass, so each of them used the slack beside the reading of the weights, and 128-token prompts were read at three times the chip's peak arithmetic. Now the slack is used once a step. This was found on the first draft of the numbers below, before anything was opened.
- **A step that reads and generates** goes over the cache of each generating request once a query head and not once a group of heads, on an A100 under FlashAttention-2. The mechanism is in the pull request of the busy servers; its size was checked against the kernel timings there (3.9 times, 4 heads a group) and against step times another user measured on an SXM board (5.6 times, 7 heads a group). Neither is a serving result.

**What the predictor had seen.** For the first two sources, no number of a result. For `burst`, the digit counts of the first mask: a first token of 100 to 999 ms at the mean, 10 or more requests a second, 10 to 99 ms a token. Its lengths are not stated and are taken as the benchmark's defaults of that month.

| Run, one A100-SXM4-80GB | Quantity | Prediction |
|---|---|---:|
| Qwen3-8B, 1,024 prompts of 128 tokens, one token each, 128 users | prompt tokens a second | **18,423** |
| Qwen3-8B, 64 prompts of 128 tokens at once, 1,024 out | answer tokens a second | **3,795** |
| the same with 128 | answer tokens a second | **5,728** |
| Llama-3.1-8B, 32 prompts of 256 tokens, 512 out | seconds for all | **7.33** |
| the same with 64 | | **8.67** |
| the same with 128 | | **11.56** |
| Llama-3.1-8B, 200 requests at 20 a second, 1,024 in, 128 out | requests a second | **10.5** |
| | first token, mean | **2,388 ms** |
| | first token, 99% | **5,991 ms** |
| | per token, mean | **82.9 ms** |

**What I expect.** Reading 10% too fast, as our own long prompts were. Generating within 10%. The burst: far too slow at the first token if the digits were seen right, because 200 requests in ten seconds test the first seconds of a queue, or the lengths are not the defaults.

## One to 64 users of a 40 GB A100

Written 26 December 2026, 2:07 Pacific, before the source's table was opened. Setup: `repro/traffic/users.json`; script and numbers: `predict_users.py`, `users_predictions.json`. The code is the one of the third set. The board is taken as the SXM one, 1,555 GB/s and 400 W; the source says only "40GB".

**What the predictor had seen**: the source's summary, in a search result. One user gets about 75 tokens a second, 8 users 6.6 times that, and beyond 8 the time per token climbs. So the first four rows are not blind. Nothing was seen of 16 to 64 users.

| Users | Requests a second | Answer tokens a second | First token, median | 99% | Per token, median |
|---:|---:|---:|---:|---:|---:|
| 16 | **5.32** | **681** | **68 ms** | **828 ms** | **23.0 ms** |
| 32 | **7.57** | **969** | **128 ms** | **1,694 ms** | **31.8 ms** |
| 64 | **9.22** | **1,180** | **143 ms** | **3,407 ms** | **53.0 ms** |

**What I expect.** 10 to 25% too fast at 64 users, as on the PCIe board once both changes are in; first tokens too low by more, since the web server is not in VLSR.

## The highest rate itself: a 33B model in 4 bits, by the source's own search

Written 26 December 2026, 2:18 Pacific, before the measured numbers were opened. Setup: `repro/traffic/nanbeige.json`; script and numbers: `predict_nanbeige.py`, `nanbeige_predictions.json`.

This source measured what `vlsr traffic` answers: the highest Poisson rate at which 90% of requests get their first token within 2 s and the rest within 100 ms a token, Nanbeige4.3-33B on one A100 80 GB PCIe under vLLM 0.34, 1,024 tokens in and 512 out. VLSR walks the same rates in the same order.

**What the predictor had seen.** The table of trials was queried for its settings only. The names of some plans hold the capacities they start from: 1.13 a second for BF16 and 2.4 to 2.8 for an INT8 variant with tuned settings. Nothing of the 4-bit variant with default settings was seen. The 273,408 tokens its cache holds are what its server printed at the start.

**Since the last predictions**: a server that plans ahead takes a newcomer one step later (vLLM pull request 19970), and the repeated reading of caches is 3.9 times for 4 heads a group and 5.6 for 7, as measured, in place of 4 and 7.

**The board.** On the PCIe board 90% of the SXM module was 17 to 23% too fast and VLSR's own power limit 11 to 16% too slow. So the prediction is the range between them.

| | At 90% of the SXM module | With VLSR's power limit | **Prediction** |
|---|---:|---:|---:|
| Highest rate, requests a second | 1.38 | 0.85 | **0.85 to 1.38** |
| At 0.5 a second: first token, median | 387 ms | 558 ms | **387 to 558 ms** |
| At 0.5 a second: first token, 99% | 1,021 ms | 1,660 ms | **1,021 to 1,660 ms** |
| At 0.5 a second: per token, median | 26.2 ms | 46.0 ms | **26.2 to 46.0 ms** |
| At 0.5 a second: per token, 99% | 31.4 ms | 53.7 ms | **31.4 to 53.7 ms** |
| At 0.75 a second: first token, median | 398 ms | 602 ms | **398 to 602 ms** |
| At 0.75 a second: first token, 99% | 1,185 ms | 2,033 ms | **1,185 to 2,033 ms** |
| At 0.75 a second: per token, median | 31.0 ms | 64.2 ms | **31.0 to 64.2 ms** |
| At 0.75 a second: per token, 99% | 39.9 ms | 80.3 ms | **39.9 to 80.3 ms** |

**The rule, fixed now.** The highest rate is supported if the measured capacity lies in the range or within 10% of an end of it.

## The same model in BF16, where memory sets the limit

Written 26 December 2026, 2:21 Pacific, before this trial's numbers were opened. The first trial with the default settings and BF16 weights. Its cache holds 70,656 tokens, 46 requests of this size, so the queue is for memory.

**What the predictor had seen**: the capacity, 1.13 a second, from the name of a later plan. So only the times below are blind, not the highest rate. **One change**, from the 4-bit trial: its ledger gives the chip's mean clock under load, 1,202 MHz of 1,410 at the 300 W limit, so prompts are read at 0.85 of the SXM module's speed in place of 0.90, and VLSR's own power limit, which was far too slow there, is dropped.

| | **Prediction** |
|---|---:|
| Highest rate (seen: 1.13) | 1.07 a second |
| At 0.5 a second: first token, median and 99% | **383 and 874 ms** |
| per token, median and 99% | **58.1 and 61.8 ms** |
| At 0.75 a second: first token, median and 99% | **399 and 978 ms** |
| per token, median and 99% | **65.6 and 72.2 ms** |
| At 1.125 a second: first token, median and 99% | **519 and 9,704 ms** |
| per token, median and 99% | **83.1 and 96.0 ms** |

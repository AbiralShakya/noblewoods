# `vlsr traffic` against two published runs of vLLM

**With a 7B model on one A100 at a light load, VLSR's medians were 1% and 4% off and its 99% figures 12% and 21% too fast. With a 1B model at 60 requests a second it was 3 to 10 times too fast.** Both were predicted and [committed](../predictions/traffic.md) before the measured numbers were opened. `python repro/traffic/score.py` prints the table.

| | Measured | VLSR | Error |
|---|---:|---:|---:|
| **Llama-2-7B, 40 GB A100, vLLM 0.5.4, 1 request a second** ([source](https://github.com/vllm-project/vllm/issues/8918)) | | | |
| First token, median | 27.0 ms | 26.8 ms | -1% |
| First token, 99% | 78.9 ms | 62.1 ms | -21% |
| Per token, median | 13.8 ms | 14.4 ms | +4% |
| Per token, 99% | 17.9 ms | 15.7 ms | -12% |
| **Llama-3.2-1B, A100, vLLM V1 of January 2025, 60 a second** ([source](https://github.com/vllm-project/vllm/pull/12298)) | | | |
| First token, median | 47.9 ms | 5.4 ms | -89% |
| First token, 99% | 128.5 ms | 13.2 ms | -90% |
| Per token, median | 8.55 ms | 3.10 ms | -64% |
| Per token, 99% | 17.9 ms | 3.9 ms | -78% |

The host times tried beside the prediction did not help: 1 ms left the 1B model 2 to 8 times too fast, and 8 ms, taken from vLLM's own profile on an H100, made the 7B model 63% too slow per token. No default is changed by this.

## What it means

- **A 7B step is GPU work, a 1B step is not.** VLSR prices the 1B step at about 3 ms. The server took 8.6 ms a token. The rest is outside the GPU model, or in GPU work this older vLLM did without CUDA graphs. The source does not say which.
- **The 7B run is easy.** Thirty requests, two or three at a time, so there is no queue to get wrong, and its 99% is the slowest of thirty. Its decode steps were scaled by hand to the 40 GB board's memory, 1.311 times, before the run was opened.
- **A busy server with a large model is not checked yet.** That is where the highest rate comes from, so take that number as a calculation.

## The queue itself

One request served at a time, against the formula for the mean wait, in service times (`python repro/traffic/queues.py`):

| Queue | Load | Requests | VLSR | Formula | Error |
|---|---:|---:|---:|---:|---:|
| M/D/1 | 0.3 | 800,000 | 0.2150 | 0.2143 | +0.3% |
| M/M/1 | 0.3 | 800,000 | 0.4302 | 0.4286 | +0.4% |
| M/D/1 | 0.9 | 3,200,000 | 4.479 | 4.500 | -0.5% |
| M/M/1 | 0.9 | 3,200,000 | 8.981 | 9.000 | -0.2% |

`tests/test_traffic.py` checks the same in seconds: every wait of 20,000 requests equals Lindley's recursion to a microsecond, and that recursion over 40 million gives the formula, and the 99% of M/M/1, within 1%. These queues say nothing of batching, which has no such formula; there the test is that every second of every request is accounted for.

# `vlsr traffic` against published servers

Every run here is a published one, on one A100 under vLLM. VLSR's numbers were [committed](../predictions/traffic.md) before the measured ones were opened. Two columns: what was predicted, and what VLSR gives now, after the faults the earlier runs found were fixed. Only the first is a test. The scripts are in [`repro/traffic`](../../repro/traffic/README.md).

**The highest rate one A100 can take, by its owner's own search: 1.21 requests a second measured, 0.85 to 1.38 predicted. From 16 to 64 users of an 8B model, the tokens a second were within 6%, predicted. The first busy server was predicted 63% too high; two faults were fixed after it, and VLSR is still 17 to 24% too high on that board. A 1B model comes out several times too fast.**

## The most a server does

| Run | Quantity | Measured | Predicted | Error | Now |
|---|---|---:|---:|---:|---:|
| **Nanbeige4.3-33B in 4 bits, PCIe: the highest rate itself**, 90% within 2 s and 100 ms a token ([source](https://github.com/johnsonshi/a100-inference-hillclimb)) | requests a second | 1.21 | 0.85 to 1.38 | -30% to +14% | |
| the same in BF16; the answer, not the times, had been seen | requests a second | 1.13 | 1.07 | -5% | |
| Llama-3.1-8B, 40 GB, 16 users ([source](https://johnmusgrave.com/p/vllm-throughput-latency-sweep-on), read from its plots) | answer tokens a second | 694 | 681 | -2% | -2% |
| Llama-3.1-8B, 40 GB, 32 users | answer tokens a second | 929 | 969 | +4% | +4% |
| Llama-3.1-8B, 40 GB, 64 users | answer tokens a second | 1,118 | 1,180 | +6% | +6% |
| Qwen3-8B, SXM: only reading, 128 users ([source](https://github.com/vllm-project/vllm/pull/77712)) | prompt tokens a second | 16,274 | 18,423 | +13% | +13% |
| the same server: only generating, 64 users | answer tokens a second | 3,938 | 3,795 | -4% | -4% |
| with 128 users | answer tokens a second | 5,764 | 5,728 | -1% | -1% |
| Llama-3.1-8B, SXM: 200 requests at 20 a second, lengths not stated ([source](https://github.com/vllm-project/vllm/pull/34789)) | requests a second | 14.8 | 10.5 | -29% | -29% |
| **Qwen3-8B, PCIe: 8 a second offered** ([source](https://github.com/vllm-project/vllm/pull/58013#issuecomment-7558405584)) | requests a second | 3.7 | 6.04 | +63% | +20% |
| the same server, 64 users | requests a second | 3.19 | 4.33 | +36% | +17% |
| Llama-3.1-8B, PCIe: 1,000 at once, 1,024 in, 256 out ([source](https://github.com/vllm-project/vllm/pull/58013)) | all tokens a second | 9,005 | 12,899 | +43% | +24% |
| with 4,096 in, 512 out | all tokens a second | 7,376 | 8,046 | +9% | -4% |
| Qwen3-8B, 1,024 in, 256 out | all tokens a second | 8,882 | 12,363 | +39% | +20% |
| Llama-3.2-1B, 400 users, vLLM of January 2025, with its host time ([source](https://github.com/vllm-project/vllm/pull/12287)) | answer tokens a second | 12,850 | 21,399 | +67% | +55% |

## Times

| Run | Quantity | Measured | Predicted | Error | Now |
|---|---|---:|---:|---:|---:|
| Llama-2-7B, 40 GB, vLLM 0.5.4, 1 a second ([source](https://github.com/vllm-project/vllm/issues/8918)) | first token, median | 27 ms | 26.8 ms | -1% | -10% |
|  | first token, 99% | 78.9 ms | 62.1 ms | -21% | -27% |
|  | per token, median | 13.8 ms | 14.4 ms | +4% | +4% |
|  | per token, 99% | 17.9 ms | 15.7 ms | -12% | -12% |
| Nanbeige4.3-33B in BF16, 0.75 a second | first token, median | 452 ms | 399 ms | -12% |  |
|  | first token, 99% | 1,050 ms | 978 ms | -7% |  |
|  | per token, median | 63.3 ms | 65.6 ms | +4% |  |
|  | per token, 99% | 68.3 ms | 72.2 ms | +6% |  |
| at 1.125, its highest | first token, median | 580 ms | 519 ms | -11% |  |
|  | first token, 99% | 6,804 ms | 9,704 ms | +43% |  |
|  | per token, median | 83.9 ms | 83.1 ms | -1% |  |
|  | per token, 99% | 95 ms | 96 ms | +1% |  |
| in 4 bits at 1.125, at 90% of the SXM module | first token, median | 552 ms | 441 ms | -20% |  |
|  | first token, 99% | 1,813 ms | 1,453 ms | -20% |  |
|  | per token, median | 46 ms | 45.4 ms | -1% |  |
|  | per token, 99% | 69.6 ms | 61 ms | -12% |  |
| Llama-3.1-8B, 40 GB, 16 users | first token, median | 237 ms | 68.4 ms | -71% | -43% |
|  | first token, 99% | 1,055 ms | 828 ms | -22% | -22% |
|  | per token, median | 21.4 ms | 23 ms | +7% | +4% |
|  | per token, 99% | 22.5 ms | 23.1 ms | +3% | +2% |
| Llama-3.1-8B, 40 GB, 64 users | first token, median | 453 ms | 142 ms | -69% | -38% |
|  | first token, 99% | 3,750 ms | 3,407 ms | -9% | -9% |
|  | per token, median | 53.8 ms | 53 ms | -1% | -4% |
|  | per token, 99% | 56.7 ms | 54.3 ms | -4% | -6% |
| Qwen3-8B, PCIe, 64 users | first token, median | 905 ms | 295 ms | -67% | -39% |
|  | first token, 99% | 10,590 ms | 8,398 ms | -21% | -12% |
|  | per token, median | 76.1 ms | 56.5 ms | -26% | -14% |
|  | per token, 99% | 77.9 ms | 57 ms | -27% | -15% |
| Llama-3.1-8B, PCIe, 4 a second | first token, median | 148 ms | 80.1 ms | -46% | -33% |
|  | per token, median | 22.2 ms | 18.6 ms | -16% | -14% |
| at 6 a second | first token, median | 281 ms | 86.1 ms | -69% | -50% |
|  | per token, median | 49.6 ms | 24.5 ms | -51% | -43% |
| Llama-3.2-1B, 60 a second, no host time ([source](https://github.com/vllm-project/vllm/pull/12298)) | first token, median | 47.9 ms | 5.43 ms | -89% | -89% |
|  | first token, 99% | 128 ms | 13.2 ms | -90% | -89% |
|  | per token, median | 8.55 ms | 3.1 ms | -64% | -64% |
|  | per token, 99% | 17.9 ms | 3.92 ms | -78% | -78% |
| Llama-3.2-1B, 400 users, with its host time | first token, median | 158 ms | 18.1 ms | -89% | -87% |
|  | first token, 99% | 1,051 ms | 432 ms | -59% | -32% |
|  | per token, median | 29.6 ms | 17.7 ms | -40% | -36% |
|  | per token, 99% | 68.9 ms | 27.4 ms | -60% | -44% |

## What the misses were

- **The PCIe board: 63% too high.** The first prediction of a busy server failed the rule written down with it. Three things were wrong. VLSR did not know that vLLM's attention kernel on an A100 goes over each cache once a query head, and not once a group of heads, in a step that also reads prompts. It let every prompt in a step use the slack beside the reading of the weights, where there is one such slack a step. And the board's 300 W were taken at NVIDIA's own 90% of the SXM module; VLSR's own power limit, which slows a step in proportion, errs to the other side. The first two are fixed. The third is not: with 90% the rates are now 17 to 24% too high (one long-prompt run 4% too low), with VLSR's limit 12 to 31% too low. A later source gives the clock itself: 1,202 MHz of 1,410 under load at 300 W, or 85%.
- **The burst: the wrong way.** 200 requests in ten seconds were served faster than VLSR says a chip can read their prompts. The source does not state the lengths; they were taken as the benchmark's defaults. Either they were shorter or a cache held them. The miss stands.
- **The 1B model: the host.** Its step takes 3 ms on the GPU, and the server took 8.6 to 30 ms a token. The time published for that month's vLLM, 0.8 ms and 0.018 ms a request, closes about half of the gap; at 400 users the tokens a second are still 1.7 times too high. The rest is unexplained. Do not use this where a step takes a few milliseconds.
- **One to 8 users of the 40 GB board: 14 to 16% too few tokens a second.** These were known in outline before. A lone user's token takes 13.0 ms there and VLSR says 15.1.
- **First tokens at the median are low**, by 40% on the busy servers even now. The web server and the splitting of text are not in VLSR, and a real client's requests come in clumps.

## The queue itself

One request served at a time, against the formula for the mean wait, in service times (`python repro/traffic/queues.py`):

| Queue | Load | Requests | VLSR | Formula | Error |
|---|---:|---:|---:|---:|---:|
| M/D/1 | 0.3 | 800,000 | 0.2150 | 0.2143 | +0.3% |
| M/M/1 | 0.3 | 800,000 | 0.4302 | 0.4286 | +0.4% |
| M/D/1 | 0.9 | 3,200,000 | 4.479 | 4.500 | -0.5% |
| M/M/1 | 0.9 | 3,200,000 | 8.981 | 9.000 | -0.2% |

A reading chip and a decoding chip that serve one at a time are two M/M/1 queues in a row, and each has the time in the system of its own (Jackson), within 5% over 30,000 requests. `tests/test_traffic.py` checks these in seconds, and that every second of every request has a cause.

## Separate chips

Azure's conversation lengths, Llama-3.1-8B on A100s, each case at the highest rate of the chips that do both. **With a loose limit and two chips, parting them loses**: one chip cannot read what the other could write, and has no spare time to share.

```text
$ vlsr traffic --chips 2 --split 1:1
                               first token         per token       gap      J a             busy   highest
                           median      99%   median      99%       99%    token                       rate
  2 that do both           167 ms   1.05 s    39 ms    98 ms    173 ms    0.283             100%      13.8
  1 read, 1 generate       1.05 s   4.56 s    17 ms    20 ms     20 ms     0.27     93% and 100%      11.5

  Highest rate: with 99% of requests getting their first token within 2.00 s and the rest within 100 ms a token.
  Parting them loses here: 11.5 requests a second (1 read, 1 generate) against 13.8 together.
    1 read, 1 generate: too few reading chips for this rate.
```

**With 30 ms a token it wins**, because nobody's prompt is read between two tokens:

```text
$ vlsr traffic --chips 4 --split 2:2 --per-token 0.03
                               first token         per token       gap      J a             busy   highest
                           median      99%   median      99%       99%    token                       rate
  4 that do both            89 ms   456 ms    18 ms    30 ms    130 ms    0.417              99%      16.8
  2 read, 2 generate        77 ms   707 ms    15 ms    17 ms     16 ms    0.361     58% and 100%      25.8

  Highest rate: with 99% of requests getting their first token within 2.00 s and the rest within 30 ms a token.
  Parting them wins here: 25.8 requests a second (2 read, 2 generate) against 16.8 together.
```

No published server with separate chips has been compared.

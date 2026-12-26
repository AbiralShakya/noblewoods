# What does a chip do for people who arrive at random?

`vlsr traffic` takes a model, a chip and a stream of requests with real prompt and answer lengths, and says how long people wait, how many a second one chip can take, and why the slow ones were slow. The default takes about twenty seconds and no Python. A model or chip priced for the first time takes minutes: its steps are priced once by the engine and kept.

## 1. One chip

```bash
vlsr traffic                                                     # Llama-3.1-8B on one A100 under vLLM, lengths of Azure's conversation trace
vlsr traffic qwen3_8b a100_vllm_graph --lengths mine.csv --rate 4 --first-token 1 --per-token 0.05
```

```text
llama3_1_8b on one a100_vllm_graph, 6.51 requests a second at random
  Lengths: azure-conv (Azure LLM inference trace 2023, CC BY 4.0, Patel et al., Splitwise, ISCA 2024); 4,000 requests, prompts of 1,140 tokens and answers of 212 at the mean

                                median       95%       99%
  Time to first token           174 ms    707 ms    1.21 s
  Time per token after it        32 ms     67 ms    100 ms
  Gap between two tokens         17 ms    142 ms    170 ms

  1,349 tokens a second and 0.292 J a token, idle time included. The chip is busy 100% of the time, with 47.7 requests in the batch.

  Highest rate with 99% of requests getting their first token within 2.00 s and the rest within 100 ms a token:
    6.51 requests a second (6.51 to 6.73 over two draws of the same traffic)
    4.86 if every step takes 1.25 times as long as we say, as on the worst busy A100 compared;
    at the rate above the 99% then become 122.49 s and 265 ms

  Host between two steps, the GPU waiting: 0 ms. vLLM 0.35 plans the next step while the GPU runs this one (default since pull request 27614, December 2025), and its
    measured steps at 8 and 32 requests leave no time over (data/validation/a100_vllm_graph.json).
    With the host of vLLM 0.7: 6.17 requests a second; at the rate above, 99% within 1.71 s and 124 ms a token.

  The slowest 1% to their first token: 1.46 s at the mean, of which
     63%  other prompts ahead of it
     17%  steps already running or planned when it arrived
     15%  other requests in the steps that read it
      6%  reading its own prompt
  The slowest 1% per token: 118 ms at the mean, of which
     61%  other requests' prompts read between its tokens
     29%  others generating in the same steps
     10%  what it would take alone
```

- **`--lengths`**: `azure-conv` or `azure-code` (production traces of November 2023, CC BY 4.0, fetched once), a CSV of yours with the columns `prompt` and `output`, or `512:128` for every request alike. Arrivals are at random (Poisson).
- **`--first-token`, `--per-token`, `--share`**: your limits. The highest rate is the most requests a second of which 99%, or your share, meet both.
- **`--slots`, `--step-tokens`, `--memory-share`**: the server's settings, vLLM's own by default. **`--vllm 0.7`** or `0.5` takes an older server's host time; `--host-ms` takes yours.
- **`--json`** gives everything as numbers.

## 2. Separate chips for reading and generating

```bash
vlsr traffic --chips 4 --split all                               # every way to part four chips, beside four that do both
vlsr traffic --chips 4 --split 2:2 --per-token 0.03
```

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

The cache moves over a link you state with `--link`, by default 24 GB a second, measured between A100 machines (derived from Splitwise, ISCA 2024, figure 14).

## 3. How far to trust it

- **On an A100 under vLLM, 8B to 33B models:** the most it can serve came out from 5% too low to 24% too high once two faults were fixed, and times per token at the median within about 20%, except near the highest rate of one board, where small errors in speed become large ones in waiting. One burst was missed by 29% the other way, its lengths not stated.
- **First tokens at the median are too low** on a busy server, by up to 50%.
- **Small models, steps of a few milliseconds:** do not use it. The host sets the pace, and a 1B model came out several times too fast.
- **Other chips, separate chips, mixtures of experts, hybrid models:** not compared with any server. The steps are the engine's and the queue is arithmetic.
- **Not in it:** the web server, splitting text into tokens, prompts that share a beginning, cancelled requests, speculative decoding.

[Every comparison](results/traffic.md). To test it on your own server, [`repro/traffic/own_run`](../repro/traffic/own_run/README.md) sends the same requests at the same moments to one vLLM server and scores the answer. We have not run it yet.

# How many tokens each expert gets, and what that does to a step

26 December 2026. Simulated steps of Qwen4-35B-A3B, decode, 4,096 tokens, on chips that do not exist. Prediction, committed first: [experts_and_schedule.md](../predictions/experts_and_schedule.md). The option: [EXPERT_ROUTING.md](../EXPERT_ROUTING.md).

**The lead of the 128-row arrays at 16 users holds: 1.149 with the average, 1.149 with the binomial number, 1.160 with measured routing. It grows with the number of users, and the average hid part of that: at 128 users 1.248 becomes 1.275, and 1.308 with measured routing.**

The reason is one line. An array needs 8 clocks to load a tile, whatever the tokens. 64 rows with one sum access a clock need $\max(8, 2M)$ for $M$ tokens, 128 rows with two accesses $\max(8, M)$. Up to 4 tokens an expert, both wait for weights and the shape does not matter. Past 4 the short array waits for its sums. At 16 users almost no expert gets that many.

## Whole steps

Tokens/s. The fills that the engine adds for each distinct token count are taken off again ([below](#limits)); with them the numbers are up to 1% lower.

| Users | Tokens an expert | 8 of 64x64 | 4 of 128x64 | Ratio | `nw45_vlsr2` |
|---:|---|---:|---:|---:|---:|
| 1 | average | 113.7 | 113.5 | 0.998 | 125.9 |
| | binomial | 113.7 | 113.5 | 0.998 | 125.9 |
| | measured | 113.7 | 113.8 | 1.000 | 127.2 |
| **16** | average | 305.6 | 351.2 | **1.149** | 434.9 |
| | binomial | 305.7 | 351.2 | **1.149** | 435.3 |
| | measured | 325.0 | 377.1 | **1.160** | 464.6 |
| 64 | average | 374.9 | 453.9 | 1.211 | 556.9 |
| | binomial | 372.9 | 454.0 | 1.218 | 556.6 |
| | measured | 389.2 | 490.3 | 1.260 | 594.6 |
| 128 | average | 423.9 | 529.2 | 1.248 | 641.9 |
| | binomial | 414.8 (-2.2%) | 528.7 (-0.1%) | 1.275 | 637.8 |
| | measured | 415.3 | 543.2 | 1.308 | 647.6 |

*Average*: every touched expert the rounded average, uniform routing. *Binomial*: independent tokens, uniform routing. *Measured*: independent tokens with each expert's measured share, layer by layer.

- **Measured routing makes every chip faster at 16 users, by 6 to 7%.** Popular experts are shared, so 86 experts are fetched a layer and not 102.
- **At 128 users it helps the tall arrays only.** Fewer experts get more tokens each, which the 64-row array pays for in sum accesses.

## By hand

64 users, uniform: an expert is chosen with $q = 8/256$, and $C(64, m)\, q^m (1-q)^{64-m}$ summed over 256 experts gives 222.4 touched. Expert products alone, $\sum \max(8, 2m)$ over $\sum \max(8, m)$:

| Users | Rounded average | Binomial | Whole experts, as the engine takes them |
|---:|---:|---:|---:|
| 16 | 1.000 | 1.000 | 1.000 |
| 64 | 1.000 | 1.020 | 1.020 |
| 128 | 1.016 | 1.191 | 1.190 |

The binomial column is the audit's, found again to five digits. The tests compare the number with every outcome of a small case (4 experts, 3 tokens, 216 outcomes).

## Measured routing

A public trace of this very model has the 8 experts chosen in each of 40 layers for 16,530 generated tokens. It was recorded with llama.cpp on a 3-bit file of the model, from 24 prompts in English and Italian.

> Data: Adrian Ciprian Iancu, *[An X-ray of Qwen4-35B-A3B: the experts that write your code](https://github.com/ArtyomITA/qwen4-expert-xray)*, commit 3c99d09, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: we added up the choices by layer and expert (`repro/expert_tokens/picks.json`) and computed the statistics on this page. The traces are not copied here.

Taller over 64 rows on expert products alone, all tokens in a batch from the named work:

| Prompts | Share of the busiest tenth | Experts touched, 16 users | 16 users | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| uniform | 10% | 102 | 1.000 | 1.020 | 1.191 |
| all four | 33% | 86 | 1.003 | 1.135 | 1.391 |
| code | 44% | 76 | 1.014 | 1.204 | 1.435 |
| chat | 50% | 70 | 1.019 | 1.291 | 1.545 |
| mathematics | 64% | 60 | 1.072 | 1.300 | 1.487 |

So uniform routing understates what the taller array gains on experts, and at 16 users the gain stays small for every kind of prompt.
A [larger set](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace) covers DeepSeek-R1, Kimi-K2, Llama 4 and Qwen3-235B. It was not used.

## The busiest chip

Experts dealt over 64 chips, 4 each, uniform routing. Every layer waits for the chip with the most tokens. The chip's part of the step, without the network:

| Users a chip | Average pairs a chip | Busiest | 64 rows | 128 rows |
|---:|---:|---:|---:|---:|
| 1 | 8 | 15.3 | +4.2% | +4.6% |
| 16 | 128 | 154.8 +- 0.4 | **+2.5%** | **+2.4%** |
| 64 | 512 | 564.9 +- 1.3 | +1.7% | +1.5% |

- The audit's sample gave 154.9 at 16 users.
- 21% more tokens cost 2.5% of a step, because experts are 16% of it on 64 rows and 12% on 128.
- With the network the whole step grows 1.5% on 64 rows (66.7 to 67.7 ms) and 1.2% on 128 (56.9 to 57.6 ms).
- **Dealing the experts out matters more than the busiest chip.** The taller array's lead on the chip's part goes from 1.149 to 1.34: 32 tokens an expert are past both loading limits.

```bash
vlsr rack qwen4_35b_a3b examples/chips/nw45_vlsr_realistic_128.yaml --strategy ep --gpus 64 --formats chip --topology nvl72 --expert-tokens busiest_rank
```

## Against the prediction

| | Predicted | Found |
|---|---|---|
| 16 users, both chips and ratio | 305.7, 351.2, 1.149 | 305.7, 351.2, 1.149 |
| 64 users | 372.8, 453.6, 1.217 | 372.9, 454.0, 1.218 |
| 128 users, 64 rows | 411.4 | 414.8: **near miss** |
| 128 users, ratio | 1.286 | 1.275 |
| Added fills | up to 0.3% | up to 0.4% with uniform routing, 1.0% with measured: **miss** |
| Experts touched at 16 users, measured | 85 to 97 | 86 |
| Gain from measured routing at 16 users | 1 to 4% | 6 to 7%: **miss** |
| Ratio, measured, 16 and 128 users | 1.14 to 1.16; about 1.30 | 1.160; 1.308 |
| Busiest of 64 chips, 16 users | 153 pairs; +3 to 4% on 64 rows, +2 to 3% on 128 | 154.8; +2.5%: **miss on 64 rows**; +2.4% |
| Lead with experts dealt out | about 1.35 | 1.34 |

The miss at 128 users has a cause. An expert's activations are read from the same local SRAM as its sums, so at 4 tokens a tile takes 8.7 clocks on 64 rows and not 8. The average was already slower than the hand rule says, and spreading the tokens adds less.

## Limits

- **Added fills.** The engine fills and drains the arrays once for each operation, and each token count is an operation. We take off 141 clocks (64 rows) or 205 (128) for each one beyond the usual. A real array would run them on.
- Tokens of a batch are independent. Users who send the same prompt, or one system prompt, are not.
- The trace has 24 prompts, one sampling setting and a 3-bit file of the model. The busiest chip was not run with measured routing, which would make it busier unless experts are placed by load.
- Except in the last study, one chip holds the whole model. 128 users were not checked against a latency target.
- INT8 products and the engine's own schedule.

```bash
git clone https://github.com/ArtyomITA/qwen4-expert-xray FOLDER && git -C FOLDER checkout 3c99d09
python repro/expert_tokens/traces.py FOLDER       # seconds
python repro/expert_tokens/steps.py               # about 8 minutes on 3 cores; then: steps.py table
```

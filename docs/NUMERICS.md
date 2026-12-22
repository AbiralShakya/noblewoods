# Numerics contract

`vlsr/numerics_contract.py` states, for each tensor class and arithmetic unit of a design, how well its number
format is backed. Rules: `vlsr/numerics_rules.py`. Tests: `tests/test_numerics_contract.py`.

## Interface

* `check(tensor_class, fmt, info) -> (ok, why)`: the call `levers_report.py` makes.
* `contract(design_or_run) -> dict`, per class:

| field | meaning |
|---|---|
| `status` | one of the four statuses below |
| `evidence` | what decided the status |
| `unspecified` | where the RTL or simulator leave something undefined |
| `model_quality` | where a static pass does not imply perplexity |
| `rule` | which rule, with its citations |

* `render(dict)`: text.

## The four statuses

| status | meaning |
|---|---|
| **verified** | A measured run covers the format: the B300 Qwen4-35B-A3B run (`data/qwen4_fwd/numerics.json`: prefill PPL, decode KL, top-1 per variant). For arithmetic units, the emulation is bit-exact to the unit's RTL. |
| **passes static rules** | A rule passes with a stated margin. |
| **fails static rules** | A rule fails, with the reason. |
| **unverified** | Neither decides. |

## What the static rules check (each derived and checked on captured Qwen4 tensors, report `numerics/RESULTS.md`)

* **Integer accumulators.** Exact width is $2(b-1) + \lceil\log_2 K\rceil + 1$ (27 bits at K = 4096). The data needs
  18-22 bits, so int32 has a 10-bit margin.
* **Float accumulation.** $\sqrt{K/3}\,2^{-(m+1)}$ error. A bf16 accumulator gives 22-33 dB and fails; fp32 gives
  121-127 dB.
* **Recurrent state per head.** Published thresholds:
  * RTN freezes the decay when $1-\alpha < 2^{-(m+1)}$ ("Lost in Rounding" arXiv 2611.12127; "Forgetting to
    Forget", ICLR 2027 submission);
  * SR noise gain $\sigma^2/(1-\alpha^2)$ (Khilar arXiv 2609.39185);
  * decay-ranked mixed precision (LoReS arXiv 2611.01864, DAMP arXiv 2608.27513).

  These use Qwen4 layer-0 per-head decays at the given context and a 40 dB state target.
* **Integer and MXFP8 quantization.** $6.02b + 4.77 - 20\log_{10}\text{crest}$ per tensor (within 0.6 dB on real
  tensors); MXFP8 about 30 dB.

## What it cannot know without a model-quality run

* **Perplexity and KL from a static pass.** The state rules bound state SNR, not NLL. Op SQNR differs from tensor SQNR
  by -1 to +18 dB and must be measured. Summed op noise orders decode KL (r = 0.80) but not perplexity on one text.
* **Stochastic or dithered state rounding.** It is unbiased, so its value is in NLL, which the SNR rule does not
  measure. It is reported **unverified until the reference hardware run** (`the reference numerics evaluation script`: 4 texts, 4k and 32k,
  7 state arms, the die's int8 datapath).
* **Other layers.** Only layer 0's decays are embedded. The all-layer capture (`reference_eval/capture_gdn_all_layers.py`, not part of this repository)
  must be supplied as `alphas` for other layers.

## Spec gaps (reported as "unspecified, assumed X")

| gap | assumed | reason |
|---|---|---|
| array accumulator overflow | saturate at ±(2^31 - 1) | a wrap turns a rare overflow into a sign flip; the data needs <= 22 bits, so it is never hit |
| vector-lane rounding and subnormals | fp32 RNE, flush subnormals | matches the routed cvt, fdiv and state tile, and FPnew's default |
| weight scale format and granularity | fp32 per output row, symmetric int8 ±127 | the recipe the B300 run measured; other groupings would void the verified KL |

## Cost in the tile of each state-storage scheme

Hand estimates from the routed per-lane-gated GDN tile (76.7 pJ/element, 14,609 µm²/lane) and HBM at 21.19 pJ/B.

| scheme | stored bits | lane ops per element | bytes per element (read + write) | tile pJ/element | total pJ/element | µm² per lane | state time |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 RTN (as built) | 16 | 4.00 | 4.00 | 76.7 | 161.5 | 14,609 (+0.0 %) | 1.00x |
| bf16 SR | 16 | 4.00 | 4.00 | 78.0 | 162.8 | 15,077 (+3.2 %) | 1.00x |
| bf16 Weyl dither | 16 | 4.00 | 4.00 | 78.8 | 163.6 | 14,959 (+2.4 %) | 1.00x |
| per-head fp32 (8 of 32 heads, layer 0 rule) | 16 / 32 | 4.25 | 5.00 | 81.5 | 187.5 | 16,570 (+13.4 %) | 1.06x |
| LoReS-style INT6 / INT4 (slowest half INT6) + SR | 6 / 4 (+ fp16 scale per 128) | 6.12 | 1.28 | 118.9 | 146.1 | 14,020 (-4.0 %) | 1.53x |

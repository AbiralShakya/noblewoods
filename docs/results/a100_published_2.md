# Thirty more published A100 changes, predicted blind

**VLSR answered 17 of 30, got the direction right on all 17, and was off by a factor of 1.25 at the median and 1.93 at worst. A plain roofline was off by 1.28 and 6.54, with one direction wrong.** Run on 25 December 2026, after the faults the [first test](a100_published.md) found were fixed.

| | VLSR | Plain roofline |
|---|---:|---:|
| Median error of a change | x 1.25 | x 1.28 |
| Worst | x 1.93 | x 6.54 |
| Within 1.25 | 9 of 17 | 8 of 17 |
| Right direction | 17 of 17 | 16 of 17 |
| Closer to the published number | 9 of 17 | 8 of 17 |

**The better score is mostly an easier set.** The plain roofline did not change between the tests, and its median went from x 1.53 to x 1.28 by itself. Over both tests, 35 changes, VLSR is at x 1.30 and the roofline at x 1.34; VLSR is more than twice off on 3 of them and the roofline on 7.

## Where it helped and where it did not

- **Splitting a model over GPUs** (d10, d11): VLSR x 1.15 and x 1.25 off, the roofline x 1.74 and x 2.69. This is what was fixed, and these are new sources.
- **A short prompt or a small model, where start-up and small kernels count** (d04, d23): x 1.15 and x 1.93 against x 1.91 and x 6.54.
- **An ordinary change of batch, prompt or model size on one GPU:** no better than the roofline (d01, d03, d05, d07, d12, d29), and worse on d02 and d06.
- **Off by more than 1.5:** a long prompt in vLLM (d06), a longer context in training (d20, as c05 in the first test), one pass over 16 prompts in place of one (d22), FP32 against BF16 (d23) and Muon on a very small model (d24). Muon was 13 to 15% too cheap in our own runs as well.

## How it was done

As the first test: 30 changes from 16 new sources, collected and sealed by a separate agent. The [rules](../../repro/a100_published_2/RULES.md) were committed before the setups were seen, and the [predictions](../../repro/a100_published_2/predictions.json) before the [answers](../../repro/a100_published_2/answers.json) were opened. The predictor was a language model that may have met some of the papers, so VLSR's number was taken as it came. `python repro/a100_published/judge.py second` prints the table.

| | Change | Published | VLSR | Off | Plain roofline | Off |
|---|---|---:|---:|---:|---:|---:|
| d01 | batch size | 0.0677 | 0.0659 | x 1.03 | 0.074 | x 1.09 |
| d02 | prompt length | 3.65 | 2.8 | x 1.30 | 3.33 | x 1.10 |
| d03 | model size | 1.63 | 1.81 | x 1.11 | 1.88 | x 1.15 |
| d04 | prompt length | 7.29 | 8.35 | x 1.15 | 13.9 | x 1.91 |
| d05 | model architecture | 1.07 | 1.06 | x 1.01 | 1.07 | x 1.00 |
| d06 | prompt length | 6.56 | 10.5 | x 1.60 | 8.8 | x 1.34 |
| d07 | batch size | 0.0466 | 0.0428 | x 1.09 | 0.0463 | x 1.01 |
| d08 | model architecture | 0.573 | | | | |
| d09 | number format | 0.645 | 0.899 | x 1.39 | 0.504 | x 1.28 |
| d10 | splitting one model over GPUs | 0.435 | 0.378 | x 1.15 | 0.25 | x 1.74 |
| d11 | splitting one model over GPUs | 0.336 | 0.27 | x 1.25 | 0.125 | x 2.69 |
| d12 | model size | 1.9 | 1.99 | x 1.05 | 1.99 | x 1.05 |
| d13 | splitting one model over GPUs | 0.972 | | | | |
| d14 | number format | 1.06 | | | | |
| d15 | splitting one model over GPUs | 1.08 | | | | |
| d16 | splitting one model over GPUs | 1.35 | | | | |
| d17 | splitting one model over GPUs | 1.83 | | | | |
| d18 | number format | 0.817 | | | | |
| d19 | number format | 0.937 | | | | |
| d20 | context length | 2.43 | 3.76 | x 1.55 | 4.74 | x 1.95 |
| d21 | number format | 0.912 | | | | |
| d22 | batch size | 12.5 | 8.19 | x 1.53 | 16 | x 1.28 |
| d23 | number format | 0.409 | 0.211 | x 1.93 | 0.0625 | x 6.54 |
| d24 | optimizer | 2.13 | 1.27 | x 1.68 | 1.15 | x 1.86 |
| d25 | training against forward only | 2.55 | | | | |
| d26 | model architecture | 0.978 | | | | |
| d27 | model architecture | 1.09 | | | | |
| d28 | model architecture | 1.97 | | | | |
| d29 | model size | 2.73 | 2.57 | x 1.06 | 2.85 | x 1.04 |
| d30 | A100 40GB PCIe against 80GB SXM | 0.817 | 0.551 | x 1.48 | 1 | x 1.22 |

Not answered: eager decoding (d13, d14, d17, d18, d19, d21), training split over GPUs (d15, d16, d25), Mamba-1 layers (d27, d28), a windowed attention the eager training style refuses (d26), and one whose number of requests is not stated (d08).

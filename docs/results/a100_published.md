# Thirty published A100 changes, predicted blind

**VLSR answered 18 of 30. Its typical error was a factor of 1.47, against 1.53 for a roofline of two limits that fits in twenty lines, and it got the direction wrong three times where the roofline got none wrong.** Run on 25 December 2026.

| | VLSR | Plain roofline |
|---|---:|---:|
| Median error of a change | x 1.47 | x 1.53 |
| Worst | x 6.83 | x 8.71 |
| Within 1.25 | 6 of 18 | 5 of 18 |
| Right direction | 15 of 18 | 18 of 18 |
| Closer to the published number | 12 of 18 | 6 of 18 |

On our own A100 runs, with files calibrated on that GPU, the same kind of change came within 2% ([a100_changes.md](a100_changes.md)). That does not carry over to other people's models, software and GPU counts.

## How it was done

A change is one edit with a published time before and after: a longer prompt, a larger batch, fewer KV heads, 8-bit weights, more GPUs. A separate agent collected 30 of them from 16 sources and sealed the answers. The rules for turning a setup into a run, the plain roofline and the scoring were written before the seal was opened, and the predictions were committed first ([rules](../../repro/a100_published/RULES.md), [commands](../../repro/a100_published/commands.json), [setups](../../repro/a100_published/setups.json), [answers](../../repro/a100_published/answers.json)).

The blind has a weakness. The predictor was a language model, which may have met some of these papers in training. So VLSR's number was taken as it came, with no adjustment by hand.

`python repro/a100_published/judge.py` prints the table. `python repro/a100_published/score_anywhere.py` works the predictions out again from the stored steps and checks them against the committed ones.

| | Change | Published | VLSR | Off | Plain roofline | Off |
|---|---|---:|---:|---:|---:|---:|
| c01 | batch size | 0.0157 | 0.0096 | x 1.64 | 0.00905 | x 1.73 |
| c02 | batch size | 7.88 | | | | |
| c03 | batch size | 9.89 | 7.84 | x 1.26 | 17.5 | x 1.77 |
| c04 | context or prompt length | 1.2 | 1.28 | x 1.07 | 1.26 | x 1.05 |
| c05 | context or prompt length | 4.3 | 2.34 | x 1.83 | 2.25 | x 1.91 |
| c06 | context or prompt length | 25.5 | 21 | x 1.21 | 23.4 | x 1.09 |
| c07 | context or prompt length | 5.38 | 5.5 | x 1.02 | 5.68 | x 1.06 |
| c08 | model size | 1.8 | 1.74 | x 1.03 | 1.94 | x 1.08 |
| c09 | model size | 1.9 | 5.73 | x 3.02 | 5.85 | x 3.08 |
| c10 | number of KV heads | 0.559 | 0.491 | x 1.14 | 0.354 | x 1.58 |
| c11 | number of KV heads | 0.757 | 0.476 | x 1.59 | 0.348 | x 2.18 |
| c12 | number of KV heads | 0.981 | | | | |
| c13 | attention window | 0.437 | | | | |
| c14 | attention window | 0.674 | | | | |
| c15 | mixture of experts | 0.274 | 0.348 | x 1.27 | 0.186 | x 1.48 |
| c16 | mixture of experts | 13.5 | 1.97 | x 6.83 | 1.55 | x 8.71 |
| c17 | recurrent or hybrid layers against attention | 0.178 | | | | |
| c18 | recurrent or hybrid layers against attention | 0.583 | | | | |
| c19 | number format | 0.674 | 1.16 | x 1.73 | 0.502 | x 1.34 |
| c20 | number format | 0.681 | 1.15 | x 1.68 | 0.534 | x 1.28 |
| c21 | number format | 0.693 | | | | |
| c22 | number format | 0.695 | 0.51 | x 1.36 | 0.5 | x 1.39 |
| c23 | optimizer | 1.05 | | | | |
| c24 | which weights are trained | 0.859 | | | | |
| c25 | training against forward only | 0.354 | | | | |
| c26 | splitting one model over GPUs | 0.319 | 1.14 | x 3.57 | 0.125 | x 2.56 |
| c27 | splitting one model over GPUs | 0.578 | 0.95 | x 1.65 | 0.5 | x 1.16 |
| c28 | splitting one model over GPUs | 0.565 | 0.483 | x 1.17 | 0.25 | x 2.26 |
| c29 | PCIe against SXM part | 0.953 | | | | |
| c30 | PCIe against SXM part | 0.919 | | | | |

An empty row was not answered: Transformer-XL's attention (c02, c21, c29), a hand-written windowed kernel (c13), frozen weights (c14, c24), a bare layer whose phase is not stated (c17), Jamba in INT8 (c18), the Sophia optimizer (c23), a loop that includes data loading (c25), training split over eight GPUs, which the eager style refuses (c12), and c30, which was left out by mistake.

## What went wrong

- **c26, eight GPUs came out slower than one.** The A100 preset charged 145 us for each all-reduce of a few kilobytes, a figure measured on large messages. Our own runs take 27 us on four GPUs. The preset now uses those, extrapolated to eight. c01, c15, c27 and c28 carry the same error.
- **c19 and c20, 8-bit weights came out slower than 16-bit.** Stated one role at a time, the weights are widened by kernels of their own, which no serving library does. VLSR prints a note saying so, and the script that ran the test did not show it. There was no recipe to use instead. There is one now, `--format int8-weights`.
- **c09, c11 and c16, eager PyTorch decoding one token at a time.** The processor that launches the kernels is the limit there, and for c16 a loop in Python over 60 experts. VLSR's eager style covers training only. Not fixed.
- **c05, 65,536 tokens in place of 1,024 in training.** Both VLSR and the plain roofline say 2.3 times as long and it took 4.3. Not understood.

With the first two changed, the same 18 give a median of x 1.25, 18 of 18 in the right direction, and VLSR is the closer on 15. **That is not a prediction: the answers were known.** It says the two faults were real. A [second blind test](a100_published_2.md) followed, on changes nobody here had seen.

## What to take from it

- VLSR adds little to a plain roofline when the question is a different batch, prompt or model on one GPU with somebody else's software.
- Do not use it for eager decoding in PyTorch.
- For training steps on one A100, c07 and c08 came within 3%, as our own runs did. c05 did not.

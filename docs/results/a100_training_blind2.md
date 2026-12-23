# A blind test on a model never measured, Dec 21 2026

The raw runs and the scripts under `validation/` that this page names are not in the public repository.

one A100-SXM4-80GB, eager PyTorch 2.14, FlashAttention-2. The predictions were hashed and pushed before the job was submitted
(`validation/a100_train_blind2/PREREG_blind2.txt`, commit 035e4aa, engine behaviour 10). SmolLM2-360M had not been measured, and no constant came from any run
of ours. Milliseconds of GPU kernels, measured then predicted. A pass is a factor of 1.15. Scores: `python validation/a100_train_blind2/score.py`.

| Batch x tokens | 1 x 1,024 | 1 x 3,072 | 1 x 6,144 | 6 x 1,536 | Passed |
|---|---|---|---|---|---|
| **Backward attention** | 2.79 / 2.72 (**-2%**) | 13.21 / 13.14 (**-1%**) | 42.29 / 41.84 (**-1%**) | 19.70 / 19.15 (**-3%**) | 4 of 4 |
| **Forward attention** | 1.23 / 1.08 (-12%) | 5.48 / 5.03 (-8%) | 16.64 / 16.32 (-2%) | 6.66 / 6.23 (-6%) | 4 of 4 |
| **AdamW** | 6.02 / 6.21 (+3%) | 6.02 / 6.21 (+3%) | 6.05 / 6.21 (+3%) | 6.02 / 6.21 (+3%) | 4 of 4 |
| Backward matrix products, the engine | 10.67 / 8.44 (-21%) | 23.17 / 19.45 (-16%) | 42.66 / 36.63 (-14%) | 63.21 / 53.17 (-16%) | 0 of 4 |
| Forward matrix products, the engine | 5.21 / 4.05 (-22%) | 11.91 / 9.67 (-19%) | 20.41 / 17.93 (-12%) | 30.24 / 26.12 (-14%) | 1 of 4 |

**The engine's score: 13 of 20.** Attention and AdamW passed 12 of 12. Matrix products passed 1 of 8, 12-22% fast, close to the 10-25% stated beforehand.

## The second tile rule

Two rules for the tile cuBLAS picks fit the published sweeps about equally, so both were registered, with the condition for changing: the second is kept only if
its error is the smaller one at all eight points. It was.

| Second rule | 1 x 1,024 | 1 x 3,072 | 1 x 6,144 | 6 x 1,536 | Passed |
|---|---|---|---|---|---|
| Backward matrix products | 10.00 (**-6%**) | 22.44 (**-3%**) | 41.39 (**-3%**) | 60.70 (**-4%**) | 4 of 4 |
| Forward matrix products | 4.75 (-9%) | 10.39 (-13%) | 18.58 (-9%) | 27.44 (-9%) | 4 of 4 |

The engine adopts it from behaviour 11 (`docs/results/gpu_tiles.md`, with what got worse). Its numbers here were predicted blind, but it was the second of two, so the engine's score stays 13 of 20.

## Still wrong

Whole phases are 41-59% too fast, as registered: eager PyTorch's small kernels (casts, norms, copies, activations) are not modelled.

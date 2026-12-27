# Training memory of a split step, counted at its peak: prediction

Written 26 December 2026, 18:56 Pacific, before the change ran.

`vlsr rack` refuses a backward pass whenever all saved activations and all gradients of activations together do not fit, as if none were freed. `vlsr.training_step.held`, which `vlsr roofline` prints
in the same refusal and which was checked byte for byte against a published run ([models.md](../studies/models.md)), counts what is alive at once.

Qwen3-8B, 4,096 tokens a sequence, NVIDIA B200 (193.3 GB), split by data. Today: 237.4 GB for 4 sequences backward, 806.2 for 16, 197.2 for a whole training step on one.
By hand from the 404.5 GB that `vlsr roofline` states for 16 sequences: 4 x 25.3 + 16.4 of weights + 32.8 of gradients = **150 GB, runs**; 16 sequences 454 GB, still refused; the training step on one 173 GB, runs.
Times and energies of answers that ran before do not move.

## The same count for one chip

Written 7:15 PM, before it ran. `vlsr roofline`, Qwen3-8B, 4,096 tokens, a B200: a backward pass of 4 sequences runs, at the time `vlsr rack` gives one chip, 330.2 ms; a training step of one sequence runs, 168.1 ms;
16 sequences backward are refused with one total, between 452 and 454 GB.

Found: 330.2 ms; 168.1 ms; one total, 453.6 GB. All as predicted.

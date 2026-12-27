# Twice the sum ports in every kind of work (Dec 27, 2026)

HEADLINE

The pair of [fair_baseline.md](fair_baseline.md): eleven 64x64 arrays, 2 MiB of shared SRAM, 835 mm2 on both sides, 45 nm, the engine's clock of 6.02 ns, INT8 weights. One has 32 partial-sum ports an array and one has 64. Nothing else differs.
Speeds and energies are **simulations** by this engine; the network is an **estimate**; energies of slices are an **estimate from layout**. No such chip exists. Predictions, written first: [headline_everywhere.md](../predictions/headline_everywhere.md).
`python repro/headline_everywhere/run.py energy`, then `work`, `scale` and `map`, each of which resumes; without a word it makes the tables and the figure.

## Where they pay: users and context

![Speed of the chip with 64 ports over the one with 32, by users and context, on three models, with the line the equation draws](headline_everywhere.svg)

MAP_TEXT

<!-- table:map -->
<!-- end -->

## Energy

ENERGY_TEXT

<!-- table:energy -->
<!-- end -->

## A prompt and a training step

WORK_TEXT

<!-- table:work -->
<!-- end -->

## From 1 to 64 chips

**The network's times are estimates, and no such rack exists.** One comes from a fit on A100s, one from figures published for GB200. The chip's own share is a simulation: each chip gets its own rows, heads and experts. 4,096 tokens; 16 users in all where tensors are cut, 16 a chip where experts are dealt out.

SCALE_TEXT

<!-- table:scale -->
<!-- end -->

## How sure

VERDICT_TEXT

<!-- table:verdict -->
<!-- end -->

## Against the predictions

PREDICTIONS

## Where `vlsr.study` made me leave it

LIBRARY

## Not shown

NOT_SHOWN

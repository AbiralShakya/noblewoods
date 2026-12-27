# Prediction: the best split of a fixed area, found by `study.best`

26 December 2026, 7:47 PM Pacific. Script: `examples/experiments/best_split.py`.

**Seen before writing.** The search with arrays at the area of our slices (`slices`), and everything in `docs/results/array_area.md`. So that run is a check of the search and no prediction: it found eight 128x64 arrays at 16 and 64 users, as the page did, and at one user a split the page does not have, four 64x64 arrays loaded 32 rows a clock.

**Not yet run, and predicted**

1. The engine's own array area (`ours`), 840 mm2, one, 16 and 64 users: at 16 users a split within 2% of D (510.3 tokens/s) and level with it. At one user again fewer arrays than eight, loaded 32 rows a clock, 2 to 5% over D's 154.
2. At most 65 W and our slices' area, 16 users: fewer lanes and arrays than at 840 mm2 and the speed of D or a little under, 480 to 510 tokens/s; the frontier is steep up to 60 W and flat after 75.
3. Why four arrays beat eight for one user: with one token a tile the bus sets the pace, and it is shared, so the number of arrays does not matter there. What is left are products with fewer blocks than arrays and the wait of a block for its own sums. I expect the gain in products of one block and in attention, and not in the experts.

## Added at 7:53 PM: is it the placement that makes 64 users slower than 16?

`docs/results/two_port_macro.md` says that Qwen3.5-2B is slower with 64 users than with 16 because the state of its convolution fills the shared SRAM and the partial sums lose their place. That was read off the ledger and not tested. The control: the same chip and model with every recurrent state in HBM (`state.in: HBM`).
If the reason is right, 64 users then run at 1,200 tokens/s or more and not at 1,032, and 16 users, where there was room for both, change by under 3%.

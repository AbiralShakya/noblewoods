# The slow blocks mended, in a whole chip: predictions (Dec 27, 2026, before the runs)

[closed_loop.md](../results/closed_loop.md) found the die's clock set by the vector lane, 10.77 ns at the library's slow corner, and put one more register in it and in the BF16 cell at about 1.58 times, with neither area nor delay counted. The engine can price both (`accuracy: {corner: library_deeper}`, blocks of [one_corner.md](../results/one_corner.md)).
Qwen4-35B-A3B, 16 users, INT8 weights. The baseline gets 2 MiB of shared SRAM in place of 16, which costs it no speed and leaves room for the larger cells.

1. The clock goes from 10.77 to 6.79 ns. Longer drains in BF16 attention and lanes take back 1 to 4%, so both chips gain 1.52 to 1.57 and not 1.58.
2. The split over the baseline stays between 1.55 and 1.65.
3. Area: the BF16 cell grows 13% and the lane 10%. On the engine's arrays that is 50 to 60 mm2, so the split, 788 today, is at the edge of 840 and may not fit.

# What is left of the wider bus when read requests are small, and the energy with the repaired slices: prediction

Written on 27 December 2026, 02:00 UTC, before either was run. Known: [what_vlsr_adds.md](../results/what_vlsr_adds.md) has D at 485.7 and 526.7 tokens/s with an 8-byte request for each 32 bytes and for each 256, today's bus, analytic mapper, 256 KiB of buffer; the figures of the final slices, and that A in the wide shape takes 4 to 7% less than in the narrow one.

**Requests.** A fifth of the bus's bytes are requests now, 3% then, so today's wires carry 1.21 times the weights: an expert's tile takes 5.0 clocks and not 6.0. The wait for a sum, 4.1 clocks, binds next either way. With 1.5 times the bus the tile is at that wait already, so small requests give it nothing.
Qwen4-35B-A3B, 16 users, each chip with its buffer: D 510 to about 553, D with 1.5 times the bus 595 to 597. **The bus's gain falls from 1.17 to about 1.08**, half of it was the assumption. At one user 1.16 to 1.08. A under 1%.

**Energy.** A got cheaper by 2 to 7% and D did not, so D over A at the same traffic, hybrid model at 16 users, goes from 1.025 up to **1.03 to 1.035** without glitches. With all glitches the same within half a point: D's glitches cost 0.05 pJ a product more at 16 vectors and 0.09 at 2.

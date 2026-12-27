# A two-port SRAM macro against a taller array

26 December 2026. Speeds and energies are simulations, areas and tiles estimates. The macro is invented: ours with a second port, 1.3 times the area, 1.6 ns. No chip exists.
Prediction, committed first: [two_port_macro.md](../predictions/two_port_macro.md). Again: `python examples/experiments/two_port_macro.py`.

**On the hybrid model the two are a tie by the engine's own error (4%), at any context from 2,048 tokens on. On the dense model and on Qwen3.5-2B the macro is 9 to 24% ahead with few users, and with 16 users away from 4,096 tokens on Qwen3-8B; at 64 users nothing is left of it.**

Times as fast as the base, `nw45_vlsr_realistic`; 828 mm2 for the macro, 824 for four 128x64 arrays loaded 16 rows a clock, of 840. AccelForge.

| Model | Users | Context | Base, tokens/s | Macro | Taller | Macro over taller |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 1 | 4,096 | 113.7 | 1.018 | 0.998 | 1.020 |
| | 4 | 4,096 | 245.2 | 1.042 | 1.006 | 1.036 |
| | 16 | 4,096 | 305.6 | 1.196 | 1.149 | 1.041 |
| | 64 | 4,096 | 374.9 | 1.259 | 1.211 | 1.040 |
| | 16 | 512 | 336.4 | 1.162 | 1.156 | 1.005 |
| | 16 | 16,384 | 303.2 | 1.194 | 1.148 | 1.040 |
| | 16 | 32,768 | 300.0 | 1.192 | 1.146 | 1.040 |
| Qwen3-8B | 1 | 4,096 | 64.3 | 1.023 | 0.847 | 1.207 |
| | 4 | 4,096 | 190.3 | 1.072 | 0.946 | 1.133 |
| | 16 | 4,096 | 261.0 | 1.281 | 1.252 | 1.023 |
| | 64 | 4,096 | 269.4 | 1.316 | 1.320 | 0.997 |
| | 16 | 512 | 403.0 | 1.372 | 1.117 | 1.228 |
| | 16 | 16,384 | 116.6 | 1.187 | 1.012 | 1.173 |
| | 16 | 32,768 | 67.1 | 1.158 | 0.979 | 1.183 |
| Qwen3.5-2B | 1 | 4,096 | 236.6 | 1.014 | 0.854 | 1.187 |
| | 4 | 4,096 | 838.2 | 1.011 | 0.816 | 1.239 |
| | 16 | 4,096 | 1,266.0 | 1.194 | 1.094 | 1.092 |
| | 64 | 4,096 | **1,031.7** | 1.544 | 1.529 | 1.010 |
| | 16 | 512 | 1,437.7 | 1.198 | 1.086 | 1.104 |
| | 16 | 16,384 | 885.3 | 1.175 | 1.040 | 1.130 |
| | 16 | 32,768 | 631.9 | 1.162 | 1.014 | 1.147 |

A gap under 14% between two of our own designs is not settled by the engine at its smallest assumed error ([COMPARE.md](../COMPARE.md)). So the rows that say something are those of 1.17 and above, and they all say that the taller array loses, not that the macro gains: it is behind or level with the base there.

**Why, Qwen4-35B-A3B at 16 users.** Dense products go from 12.3 to 6.7 ms and attention from 6.4 to 3.8, both off the SRAM's ports. Experts (20.1 ms, weight loader) and the recurrent state (6.9 ms, lanes) do not move. No tensor changes its memory. Against the taller array the macro wins attention (6.0 to 3.8 ms) and loses the mixing of the residual streams (1.9 to 2.7).

**Where it turns.** Macro over taller array, more than 3%: from 3 users on, and from about 1,560 tokens of context on. Both turns are shallow: the ratio stays between 1.00 and 1.05, so where exactly they lie means little. Energy at the same traffic: within 0.3%.

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## Found on the way: 64 users slower than 16

Qwen3.5-2B on the base chip makes 1,266 tokens/s with 16 users and 1,032 with 64. Four steps of 16 users would take 50.6 ms and one of 64 takes 62.0. At 64 users the state of the recurrent layers' convolution fills the shared SRAM (16.7 of 16.8 MB; 7.6 at 16 users), and the partial sums of the dense products, which AccelForge had kept there, fall back to the local SRAM with half the ports: `lm_head` takes 7.1 times as long for 4 times the users.
That is this engine's order of placement and not a law. With the state left in HBM the same 64 users run at 1,301 ([tested](best_split.md#the-placement-tested)). **The 1.54 of the macro at 64 users is inflated by it.**

## Against the prediction

- **Right:** the speed is that of 512 one-port accesses, to the digit. The hybrid's gain does not move with context. No turn in favour of the taller array. Energy tied. The taller array 12 to 19% behind the macro on the dense models at 1 and 4 users.
- **Miss:** under 5% at 4 users on every model. Qwen3-8B gains 7.2%.
- **Miss:** 0.97 to 1.06 at 16 users on all three. Qwen3.5-2B is at 1.09 and, away from 4,096 tokens, Qwen3-8B at 1.17 to 1.23. The estimate said a tie. It lets all heads of attention take turns at the sums, and AccelForge's plan does not on 128 rows ([what_vlsr_adds.md](what_vlsr_adds.md)); this explanation was not tested here.
- **Miss:** the turn in users: 18 by the estimate, 3 by the engine. The turn in context: none by the estimate, about 1,560 tokens by the engine.

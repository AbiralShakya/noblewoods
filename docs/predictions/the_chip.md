# The best split as one complete chip, and the bus behind it: prediction

Written on 27 December 2026 (01:15 UTC), after the areas below were compiled and before any complete chip was priced. Known: every table of [fixed_area.md](../results/fixed_area.md) and [hbm_replay.md](../results/hbm_replay.md).

**The chips.** Both have `array_feeding: laid_out` and the buffer their experts need.

| | Change from the page's version | Used of 840 mm2 (analytical estimate) |
|---|---|---:|
| A, complete | 512 KiB buffer, **shared SRAM 14 MiB, not 16** | about 823 |
| D, complete | 768 KiB buffer (640 with hashed banks: 816) | 826 |

A with 16 MiB needs 848 mm2 and does not fit. 15 MiB fits, but the page found that AccelForge maps prompts badly on it, so A gets 14.
The engine knows a buffer of 256 or 512 KiB (`hbm_refresh_gap: counted`, `counted_512k`) and no other size. The chip file states 512. The script sets the module's constant to price 640 to 1,024.

**1. Does the engine's time answer to the buffer?** Yes, by a formula: extra time = max(0, 490 - (buffer / rate - 130)) / 3,900. For D's experts at 0.90 TB/s: 8.4% at 256 KiB, 1.0% at 512, 0 at 640 and more. The replay has 11 to 15%, 4 to 7%, 0.5 to 3.5%, and 0.5 to 0.8% at 768. The engine is right at the ends and too kind between.

**2. Complete against complete, 16 users, Qwen4-35B-A3B.** The waits that go are 1.13 ms of A's step and 1.20 of D's. A 312 tokens/s, D 510 (AccelForge). **The 1.61 becomes 1.63 to 1.64.** One user 1.29 to 1.31, 64 users 1.74 to 1.76.
Qwen3-8B and Muse Glimmer at 16 and 64 users: ratios within 0.02 of the page's, since dense products at 16 users never emptied the buffer. At one user A gains more from its buffer than D, within 0.03.
Prompt of 4,096 tokens: 1.39 and 1.80 (two mappers), unchanged.
Energy: busy 0.75 to 0.77, same traffic 0.96 to 0.98, tied. D's buffer leaks 0.19 W more than A's.

**3. The bus.** Today 27,168 lanes at twice the core clock, 0.90 TB/s after the engine's 0.8. It stops binding the experts where a tile takes no longer than the wait for a sum, 66/16 = 4.1 clocks: **about 1.5 times today's width, 8,000 bytes a clock, 1.3 TB/s.** At 16 users the step then loses 4 to 4.5 ms: D goes from 510 to about 590 tokens/s, 1.15 times. Wider than that gives nothing at 16 users.
At one user the bus binds every product, dense too, so the gain is larger: 1.2 to 1.4 times on all three models. Dense models at 16 and 64 users: under 3%.
**4. Its cost.** Silicon: under 1 mm2 by the engine's own rule. Tracks: 1.5 times 27,168 lanes is 75% of M8 and M10 on one die side, over the 50% the engine allows, so more wires do not fit. The bus clock at three times the core clock (0.50 GHz) carries the same bytes on today's wires. The real cost is the buffer: 1 MiB, 9.4 mm2 over 768 KiB, and the chip needs 844.5 mm2. **It does not fit** until something gives: one of 20 lane banks an array (8.6 mm2) or 1 MiB of shared SRAM (12 mm2). I expect the shared SRAM to cost nothing in decode.
Energy: within 1% at the same traffic.
**5. Worth it?** Yes if the page's 0.5 TB/s of extra read rate is real: about 10 mm2 for 15% at 16 users on the hybrid model. With today's 256 KiB buffer about half of it would be lost.

**What would show me wrong:** a ratio under 1.58 or over 1.68 at 16 users; a bus that still binds at 1.6 times; a dense model at 16 users that gains over 5% from the bus.

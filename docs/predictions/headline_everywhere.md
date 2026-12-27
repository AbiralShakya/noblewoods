# Do twice the sum ports pay in every kind of work? Predictions (Dec 27, 2026, before the runs)

The pair of [fair_baseline.md](../results/fair_baseline.md): eleven 64x64 arrays, 2 MiB of shared SRAM, 835 mm2, 45 nm, 6.02 ns, INT8 weights; 32 or 64 partial-sum ports an array and nothing else apart.

**Seen before this was written:** decode speed at 1, 16 and 64 users, 4,096 tokens; the energy a token never idle at 16 users on all three models, and at the same traffic on Qwen4-35B-A3B (169.6 mJ on both); from another pair of chips, that ports gave 1.3 times on a forward pass and 1.00 to 1.5 on a backward one, by mapper ([split_by_scale.md](../results/split_by_scale.md)); the verdict on speed for Qwen4-35B-A3B at 16 users. These are not predictions below.

## The equation

A tile of weights holds an array for the longest of four waits, in clocks. M tokens share the tile, R = 64 rows, r = 8 rows loaded a clock, C columns, P bytes a clock of an array's ports:

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8 C M}{P},\ \text{bus}\right)$$

- **INT8**, C = 64: the sums take 2M with 32 ports and M with 64. The loader takes 8. So the ports pay from **M > 4**, and twice at M = 8 and more, whatever the model.
- **BF16**, C = 32: the sums take M with 32 ports. That is the multipliers' own time. **The ports pay nothing**, unless the activations come through them too (then 1.5M, at most 1.5 times).
- An expert has M = 1.26 tokens at 16 users on one chip, and its weights take 8.3 clocks on the bus. It gains only from M > 4.2.

A whole step also holds attention, which reads each user's own cache, and the lanes. Both grow with users, so they cap the gain and do not end it. For Qwen3-8B, with 172,800 dense tiles an array (1.04 ms for each clock of a tile) and 0.28 us of attention for each user and token of context, 5% is reached up to

$$X = \frac{1.04\,(2M-8)/0.0476 - 2.08\,M}{0.00028\,M}\ \text{tokens, for } 4 < M \le 8$$

which is 24,000 tokens at 5 users and 70,000 from 8 users on, more than its memory holds. The whole-step version (`vlsr/estimate.py`) for every point is in `repro/headline_everywhere/predictions.json`.

## What I expect

| | Predicted |
|---|---|
| 1. Energy never idle | lower where it is faster, by the standing power times the time saved: 6 to 20% at 16 and 64 users; within 2% at one user |
| 2. Energy at the same traffic | within 1% either way, everywhere. The ports do no less work, they only end sooner |
| 3. The layouts' energies in place of the engine's | move the ratio by under 1% of a token; the two-port slice draws 4% more clock power |
| 4. A prompt of 4,096 tokens, INT8 | Qwen3-8B 1.66, Muse Glimmer 1.79, Qwen4-35B-A3B 1.43 by the equation; the engine within 15% |
| 5. A forward pass, BF16 | equation 1.00 to 1.01. Engine 1.1 to 1.4, because activations use the ports |
| 6. A backward pass | 1.00 to 1.10 with the default mapper |
| 7. The optimizer's step | 1.00: lanes and HBM, no sums. Whole training step 1.00 to 1.15 |
| 8. Tensor parallel, 16 users a group | the ratio **shrinks**: Qwen3-8B 1.42, 1.31, 1.04 for the chips alone on 1, 8, 64; Muse Glimmer 1.73, 1.47, 1.12; Qwen4-35B-A3B 1.17, 1.14 to 16 chips. With the slower network under 1.05 from 32 chips for the dense models |
| 9. Tensor parallel, 16 users a chip | shrinks nearly as much: blocks of a product run out, not tokens |
| 10. Experts dealt out | the ratio **grows**: 1.17, 1.26, 1.38 on 1, 8, 64 chips, since an expert gets n/2 tokens each; from 16 chips on its tiles wait for sums. The slower network takes that back to 1.17 at 64 |
| 11. The map | the boundary of 5% lies between 4 and 5 users at every context and on every model, but on Qwen3-8B rises to 6 at 32,768 tokens. The engine is on the same side at 90% of the points, and every miss is next to the boundary |
| 12. `vlsr compare`, 16 users, own error x1.04, x1.10, x1.22 | Muse Glimmer clear, clear, likely; Qwen3-8B clear, clear, tied or likely. Energy never idle: settled at x1.04 at most. Same traffic: tied everywhere |

**What would make the headline wrong:** a context or a number of users of 8 or more where the engine finds under 5%; more energy at the same traffic by over 2%; or a slower chip anywhere.

All rack numbers will be estimates: the network's times come from an A100 fit and from published GB200 figures, and no such rack exists.

## A second prediction, after 38 points of the map (Dec 27, 2026, 9:54 AM Pacific)

The equation above was on the wrong side of 5% at 8 of the first 38 points, always too low, and always at 3 to 5 users on the two models that read their whole cache. What it left out: **attention passes its keys, values and scores through the same ports, at any number of users.** Read from the engine's runs at 3 users and 32,768 tokens, Qwen3-8B's attention takes 0.437 us for each user and token of context with 32 ports and 0.362 with 64; Muse Glimmer's global layers 0.158 and 0.122. And the dense products can keep their sums in the shared SRAM, which makes 1.43M clocks of a tile and not 2M, so they gain from 6 users on and not from 5.

So there are two ways to 5%: **enough users** (M of 6 or more), or **enough cached tokens over all users**, about 10,000 on Qwen3-8B and 50,000 on Muse Glimmer. Fitted to those points, so only points not yet run test it:

| Not yet run | First equation | Now predicted |
|---|---:|---:|
| Qwen3-8B, 1 user, 16,384; 32,768 | 1.00; 1.00 | 1.07; 1.11 |
| Qwen3-8B, 2 and 3 users, 4,096 | 1.00; 1.00 | 1.04; 1.06 |
| Muse Glimmer, 1 user, 32,768; 65,536 | 1.00; 1.00 | 1.03; 1.05 |
| Qwen4-35B-A3B, 1 user, 65,536: its attention reads selected tokens only | 1.02 | 1.01 to 1.02 |

If one user at 32,768 tokens on Qwen3-8B stays under 1.05, this is wrong.

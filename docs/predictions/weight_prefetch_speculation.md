# Weight prefetch with speculative gathers: semantics, hand derivation, prediction

Code: `noblewoods/weight_prefetch.py` (`options.weight_prefetch`: `speculate_gathers`, `hit_rate`, new `speculation`).

## 1. Physical accounting

With `speculate_gathers: true` and `hit_rate` h < 1, an idealized planner would choose the useful bytes p from the window's idle
source-path time (p <= rate x idle) and and charge wasted bytes p (1 - h) / h **only as energy**. The wasted
bytes would move over HBM in zero time: a window that could carry 1 MB would deliver 1 MB useful *plus* (1 - h)/h MB of waste.
The staging capacity would bound only the useful bytes. Every fetched byte, useful or not, uses
the idle source path and the staging capacity.

## 2. The two models and the hand derivation

Notation for one target kernel j: B source bytes, W of them prefetchable weights, source-path term t_h, largest other
term t_r, staging bandwidth b_s, source rate r = B / t_h, idle source time in its window T, hit rate h.
Useful bytes u (served from staging), fetched bytes f, wasted f - u.

* **overfetch** (default): fetch a superset so every row read is staged. u = h f, f <= W / h.
* **demand**: fetch a predicted set the size of the real one. u = h f, f <= W; the misses (W - u) are read by the
  kernel itself after the gating op, on its own source-path time (exposed).
* Both: f <= min(r T, staging capacity); u <= needed (the bytes that bring t_h down to max(t_r, staging read)).
  Target source terms scale by (1 - u / B). Non-speculative targets have h = 1 and are unchanged.

**Energy.** Prefetch hides latency; it does not reduce HBM energy. Each useful byte crosses HBM, controller and bus
once whether prefetched or not (earlier, that is all), plus one staging write and one staging read. Each wasted byte
adds one HBM read, the source's link path, and one staging write. So HBM-side energy with prefetch is >= without,
by exactly wasted x (HBM + link path pJ/byte). (Both the HBM device energy and source link-path energy are charged for wasted bytes.)

**Unit case, by hand** (tests/test_weight_prefetch.py): B = W = 1 MB, t_h = 10 us (r = 100 GB/s), t_r = 1 us,
b_s = 1 TB/s, h = 0.5. needed = min(B (1 - t_r/t_h), t_h / (t_h/B + 1/b_s)) = min(0.9, 0.909) = 0.9 MB.

| idle T | mode | f (MB) | u (MB) | wasted (MB) | target time (us) | zero-cost waste baseline |
|---:|---|---:|---:|---:|---:|---|
| 10 us | both | 1.0 (r T) | 0.5 | 0.5 | 10 (1 - 0.5) = 5 | u = 0.9, 1 us, 0.9 MB wasted moved for free |
| 30 us | overfetch | 1.8 (= 0.9 / h) | 0.9 | 0.9 | max(1, 10 x 0.1, 0.9) = 1 | same 1 us |
| 30 us | demand | 1.0 (= W) | 0.5 | 0.5 | 5 (misses exposed) | (no such mode) |
| 30 us, capacity 0.4 MB | overfetch | 0.4 | 0.2 | 0.2 | 8 | u = 0.4, 6 us |
| any, h = 1 | both | = baseline | = baseline | 0 | = baseline | |

## 3. Prediction for the one run (written before running)

Design: `examples/design/packaging/interposer_25d.yaml` (Qwen4-35B-A3B decode, batch 1, 4k; MoE expert gathers are
the speculative targets) with `options.weight_prefetch: {speculate_gathers: true, hit_rate: h}`. Evaluated across h = 1 and h = 0.7 for both overfetch and demand modes against the zero-cost-waste baseline.

* **P1** h = 1: both modes equal the non-speculative baseline exactly (tokens/s and prefetched bytes to 1e-9 relative).
* **P2** h = 0.7, overfetch: wasted / useful = 0.3 / 0.7 = 0.4286 in both models; useful bytes under physical accounting
  <= baseline; where a gather target was window-bound in the zero-cost-waste baseline, its useful bytes drop to 0.7 x baseline. Tokens/s on
  this branch <= baseline.
* **P3** h = 0.7, demand: useful bytes <= 0.7 x the speculative targets' weight bytes; tokens/s <= overfetch;
  wasted / useful = 0.3 / 0.7 too (u = h f, wasted = (1 - h) f).
* **P4** dynamic energy of `memory:hbm` with prefetch on >= with it off, by wasted bytes x the HBM pJ/byte.

## 4. Result

Run as predicted: the same design, `options.weight_prefetch: {source: hbm, staging: sram, speculate_gathers: true,
hit_rate: h}` (plus `speculation: demand` for the demand row), evaluated with `noblewoods.design.evaluate_config`
at the baseline (base) and under physical accounting. Prefetch figures are the evaluator's prefetch summary
(`noblewoods.weight_prefetch.LAST`). Step without prefetch: 125.633 ms, 7.959676 tokens/s, identical in both models.

| run | tokens/s | useful bytes u | fetched f | wasted | wasted / u | source time saved | prefetch energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| base, h = 1 | 7.961101 | 2,948,000 | 2,948,000 | 0 | 0 | 22.50 µs | 19.13 µJ |
| this branch, h = 1 | 7.961101 | 2,948,000 | 2,948,000 | 0 | 0 | 22.50 µs | 19.13 µJ |
| base, h = 0.7 | 7.961101 | 2,948,000 | (not moved) | 1,263,429 (energy only) | 0.4286 | 22.50 µs | 49.69 µJ |
| this branch, h = 0.7, overfetch | 7.960673 | 2,063,600 | 2,948,000 | 884,400 | 0.4286 | 15.75 µs | 45.49 µJ |
| this branch, h = 0.7, demand | 7.960673 | 2,063,600 | 2,948,000 | 884,400 | 0.4286 | 15.75 µs | 45.49 µJ |

The zero-cost-waste baseline's wasted bytes are not reported; 1,263,429 B is the waste its energy charge implies
(30.56 µJ over h = 1 at 24.19 pJ/B, the HBM read plus half a staging write) and equals 0.4286 x 2,948,000.

The planner finds 40 targets, none behind a gather gate. Every target fetches exactly 73,700 B, the staging
capacity per target (40 x 73,700 = 2,948,000), so on this design prefetch is **capacity-bound**, not window-bound:
neither the idle-time limit r T nor the weight-size limits (W / h for overfetch, W for demand) bind.

* **P1 holds.** At h = 1 tokens/s, useful bytes, time saved and prefetch energy are bit-identical in both models.
* **P2 holds.** Wasted / useful = 884,400 / 2,063,600 = 0.428571 under physical accounting (and 0.4286 implied for the base).
  Useful bytes drop to 0.7 x base (2,063,600 = 0.7 x 2,948,000): the wasted bytes now take staging space that the
  zero-cost-waste baseline gave to useful bytes for free. The bound that binds is capacity rather than the window, with the same 0.7
  factor. Tokens/s 7.960673 <= 7.961101.
* **P3 holds, with equality against overfetch.** Demand fetches f = 73,700 B <= W for every target, so
  u = 0.7 f <= 0.7 W; tokens/s and every byte count equal overfetch because both modes are capped by the same
  staging capacity before their own limits apply. Wasted / useful = 0.4286.
* **P4 holds.** On the evaluator's dynamic-energy ledger, measured just before and after the prefetch is applied
  (h = 0.7, overfetch), `memory:hbm` rises by 18.522 µJ = 884,400 B x 20.943 pJ/B (agreement better than 1e-12
  relative); the source path adds 1.766 µJ on `link:hbm_attachment` (1.997 pJ/B) and 8.941 µJ on
  `link:logic_controller_to_bank` (10.109 pJ/B); `memory:sram` gains 16.262 µJ = u x 6.490 + wasted x 3.245 pJ/B.
  The design report itself publishes no per-component dynamic energy for this configuration, because the HBM4
  stack's DRAM core read, write and standby energy are uncharacterized, so the ledger is read inside the evaluator.

**Size of the effect.** With 73.7 KB of staging per target, prefetch hides 22.5 µs of a 125.6 ms decode step
(0.018 %) at h = 1 and 15.7 µs at h = 0.7. On this design the hit rate changes the result by under 0.01 %
of tokens/s; a larger staging allocation is what would make speculative prefetch matter here.

# Which numbers have a source: before, after, and what the check caught

27 December 2026 (UTC). Prediction, committed first: [numbers_from_bundles.md](../predictions/numbers_from_bundles.md). How the check works: [BUNDLES.md](../BUNDLES.md#pages-against-bundles).

Numbers with a unit that agree with a bundle or a stored run. Both columns count the same way.

| Page | Before | After |
|---|---:|---:|
| `README.md` | 1 of 5 | 3 of 5 |
| `docs/OVERVIEW.md` | 0 of 2 | 2 of 2 |
| `docs/LEARN.md` | 0 of 11 | 9 of 11 |
| `docs/COMPARE.md` | 18 of 20 | 20 of 20 |
| `docs/FOLLOW.md` | 0 of 7 | 6 of 7 |
| `docs/results/headline_numbers.md` | 47 of 346 | 100 of 346 |
| `docs/results/fixed_area.md` | 0 of 83 | 58 of 83 |
| `docs/results/expert_tokens.md` | 0 of 2 | 0 of 2 |
| **The eight** | 66 of 476, 13.9% | **198 of 476, 41.6%** |
| All pages | 98 of 4821, 2.0% | 230 of 4900, 4.7% |

Beside them 709 numbers without a unit, such as ratios and areas in tables, are tied too. They were not counted before.

## Against the prediction

| | Predicted | Found |
|---|---|---|
| Share on the eight pages | 45 to 65% | 41.6%: **miss** |
| Share over all pages | 6 to 9% | 4.7%: **miss** |
| Wrong or stale numbers on the eight pages | 2 to 6 | none wrong by today's engine; 5 energies in `headline_numbers.md` are an older engine's, 0.03 to 0.06% off, as the page says. One sentence was wrong: it said the refresh buffer of `nw45_vlsr2` is gone, and its chip file has it. **Miss in place:** none was in README or LEARN |
| `fixed_area.md` on a second machine | the same to the printed digit | the same: 305.6, 365.6, 365.6, 410.1, 491.3, 491.3, 504.9 tokens/s |
| Numbers of the book that disagree with a source | more than 10, mostly speeds of our chips in its figures | 11 places, mostly rack energies: **miss on which**. [List](book_number_check.md) |

## What this does not show

- That a number is right. A tie shows that the page repeats what a script computed. No chip of ours exists, and the splits of `fixed_area.md` have no layout that routes.
- The rest of `headline_numbers.md`: runs of older engines that were not kept, and rows of Qwen4-35B-A3B on GPUs and of prompts that were not run again.
- About 4,424 numbers on the other pages. Nothing here says anything about them.

# The clock of a die over its limit

23 December 2026. Engine behaviour 9. Code: `select_operating_point`, `_refined` and `_clock_at_limit` in `vlsr/thermal.py`. The old rule stays as `accuracy: {clock_search: halving}`.

**Before.** A die over its power or junction limit was tried at half its clock, then a quarter. A design 1% over its limit lost half its speed, and a faster circuit could make a chip slower.

**Now.** The halvings find a clock that passes. Between it and the last one that failed, the search aims where the limit is just met, by interpolation between the points it has assessed, tests just under that, and then one step above:

$$f_{\text{aim}} = \sum_i f_i \prod_{j \ne i} \frac{e_j}{e_j - e_i}, \qquad e = P - P_{\text{limit}} \ \text{ or } \ T_j - T_{j,\max}.$$

- The clock returned was itself assessed and passed. It lies within 1/128 of the rated clock under the fastest that would.
- Three more assessments as a rule, six at most. Where a point carries neither a power nor a margin, the gap is halved.
- The result carries the slowest clock that failed (`slowest_failed_factor`), so a reader sees how close the search came.
- HotSpot is charged for each. The search goes on only while the solver's budget covers one more trial like those before and as much again for what follows, and otherwise keeps the halving it verified. So no design is verified less than before.
- Each faster clock that was rejected is still priced again at its own temperatures ([HOTSPOT.md](../backends/HOTSPOT.md)). Slower ones that passed are not.

## What moves

Qwen3-0.6B, one sequence of 4,096, backward, on `nw45_vlsr_realistic` with low-swing buses and logic cells of a shorter period; limit 160 W (`repro/ideas_circuits/clock_sweep.py` builds these chips):

| Cells' period, times today's | 0.40 | 0.30 | 0.27 | 0.25 | 0.20 |
|---|---:|---:|---:|---:|---:|
| Tokens/s, halving | 2,287 | 2,674 | **1,861** | 1,965 | 2,281 |
| Tokens/s, now | 2,287 | 2,674 | **2,680** | 2,681 | 2,682 |
| mJ a token, halving | 50.3 | 47.9 | 53.1 | 52.2 | 49.9 |
| mJ a token, now | 50.3 | 47.9 | 47.8 | 47.8 | 47.8 |

At 0.25 the clocks tried are 1, 0.5, 0.878, **0.844** (159.8 W of 160) and 0.851 (160.5 W). With halving, cells 10% faster than 0.30 made the chip 30% slower. Now the limit is a ceiling.

## What does not

None of the headline numbers. Tokens/s; mJ a token, at 4,096 tokens, on engine behaviour 9 (`python repro/headline_numbers.py`). The published chips are in INT8 here, the default when this ran, and our chips are as their files were that
morning; both have moved since ([headline_numbers.md](headline_numbers.md)):

| Chip | Model | decode 1 | decode 16 | decode 64 | prefill 1 | forward 1 | backward 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| nw45_vlsr_realistic | Qwen3-8B | 66.8; 1,047 | 263; 237 | 270; 218 | not finished | 228; 291 | 144; 552 |
| nw45_vlsr_realistic | Qwen4-35B-A3B | 119; 518 | 314; 185 | 383; 139 | 1,026; 54 | does not fit | does not fit |
| nw45_vlsr2 | Qwen3-8B | 66; 1,120 | 378; 210 | 399; 188 | not finished | 323; 250 | 183; 513 |
| nw45_vlsr2 | Qwen4-35B-A3B | 126; 531 | 435; 158 | 557; 114 | not finished | does not fit | does not fit |
| A100 | Qwen3-8B | 132; 1,441 | 1,592; 170 | 2,396; 117 | 32,083; 10.6 | 16,560; 19.8 | does not fit |
| A100 | Qwen4-35B-A3B | 49.2; 1,955 | 763; 224 | 2,460; 105 | 21,975; 9.13 | does not fit | does not fit |
| H100 | Qwen3-8B | 314; 677 | 2,371; 97 | 3,527; 68 | 83,331; 7.54 | 42,723; 14.3 | does not fit |
| H100 | Qwen4-35B-A3B | 424; 368 | 1,169; 131 | 1,381; 110 | 93,640; 4.78 | does not fit | does not fit |
| B200 | Qwen3-8B | 810; 667 | 6,160; 93.6 | 9,190; 65 | 157,103; 6.37 | 90,233; 10.9 | 47,654; 20.8 |
| B200 | Qwen4-35B-A3B | 1,392; 339 | 3,413; 136 | 5,412; 91.7 | 187,894; 4.27 | 105,403; 7.63 | does not fit |
| MI300X | Qwen3-8B | 480; 802 | 3,599; 113 | 5,328; 78.4 | 107,089; 7 | 60,252; 12.4 | 16,195; 34.9 |
| MI300X | Qwen4-35B-A3B | 842; 389 | 2,884; 142 | 4,212; 97.9 | 171,297; 4.1 | 79,190; 8.2 | does not fit |

| | Points | How "the same as before" was established |
|---|---:|---|
| A100, H100, B200, MI300X | 48 | Run on behaviour 8 and on 9: step time, energy, power and refusals equal to the last digit. A preset with a board limit solves its clock by bisection and never came here |
| nw45_vlsr_realistic | 11 | The same, run on both |
| nw45_vlsr2 | 10 | Run on 9 only. Every point that fits passes at the rated clock on its first assessment, before either rule starts |
| Prefill of Qwen3-8B on both of our chips, and of Qwen4-35B-A3B on nw45_vlsr2 | 3 | **Not finished** |

Nine shipped 45 and 7 nm chip files, at 25 C with a 135M model, decoding and training, draw 37 to 105 W of their 160 (run on behaviour 6, before random HBM data added a few percent). So the rule matters for chips people change.

## Tests

`tests/test_study_architecture.py`: a die with leakage, a clock tree and memory that does not follow the clock, against its exact clock at seven power limits; a hot die; a point that says nothing of its power; a solver out of budget; a clock whose DRAM energy is unknown.
With HotSpot installed, the 142 tests of the thermal path pass. Four of them had the halvings written into them. One now asks for the old rule by name, because it tests how rejected clocks are priced again. The other three check the limit itself.

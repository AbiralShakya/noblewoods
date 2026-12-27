# An error of its own for each side of a comparison (Dec 26 2026)

**With it, the best split D stays ahead of the base in 99, 99 and 92 of 100 assumed scenarios, for an error a side of x1.04, x1.10 and x1.22. At x1.22 that is under the 95 this project calls clear; it used to say 100. Ports against the tall array stay tied at every size: 67, 59 and 55, where it said 74. The tall array over the base is under 95 at every size: 94, 80 and 67, where it said 98.**
These are simulations of chips nobody has built, 16 users of Qwen4-35B-A3B. No measurement says which size is right for them.

`vlsr compare` let the errors two designs share cancel to nothing, and only 10 of 35 held-out speed ratios fell in its 90% ranges ([range_coverage.md](range_coverage.md)). Each side now also has an error of its own that never cancels, whatever they share. It is added to the others, not multiplied into them. [Method](../COMPARE.md#method). Predictions, written first: [comparison_error.md](../predictions/comparison_error.md).

    python repro/comparison_error/side_error.py      its size and the held-out tests, 15 s; --points lists each point
    python repro/comparison_error/ring_times.py      the network's row against published ring times, 1 s

**Energies "at the same traffic" on this page are from before 27 December 2026 and charge the chip that waits up to 4% too much**, since they leave its arrays on ([what was wrong](../ERRORS.md#a-chip-that-waits-mended)). Speeds and "never idle" energies stand.

## Its size, on one held-out set and tested on the other

The points are published changes of a setup on A100s: batch, prompt, model, format, number of GPUs. Each was predicted before its answer was read. In brackets, the share inside and its 90% binomial interval.

| Error a side | Sized on | Set 1 inside, 18 points | Set 2 inside, 17 points | Both |
|---|---|---:|---:|---:|
| none, as before | | 4 (22%, 8 to 44%) | 6 (35%, 17 to 58%) | 10 (29%, 16 to 44%) |
| x1.04 | our own A100 changes | 6 (33%, 16 to 55%) | 10 (59%, 36 to 79%) | 16 (46%, 31 to 61%) |
| x1.10 | | 8 (44%, 24 to 66%) | 11 (65%, 42 to 83%) | 19 (54%, 39 to 69%) |
| x1.22 | eight accelerators | 13 (72%, 50 to 88%) | 15 (88%, 67 to 98%) | 28 (80%, 66 to 90%) |
| x1.23 | set 2 | **13 (72%, 50 to 88%)** | 16, by construction | 29 (83%, 69 to 92%) |
| **x1.29, taken** | both | 15 (83%, 62 to 95%) | 17 (100%, 84 to 100%) | 32, by construction |
| x1.61 | set 1 | 17, by construction | **17 (100%, 84 to 100%)** | 34 (97%, 87 to 100%) |

The two bold cells are the held-out tests. Neither half gives the other 90%: the second set's size is too small for the first, the first's too large for the second.

**Why x1.29.** Each half's number hangs on its one or two worst points. Set 1 has three that x1.29 does not hold: a loop in Python over 60 experts, measured at 6.8 times the predicted change; one model split over eight GPUs, off by 3.6; and a larger model launched kernel by kernel, off by 3.0. Two wait on the host's processor, which the engine leaves out there; the third was a wrong constant, mended before set 2 was predicted ([a100_published.md](a100_published.md)). These are faults, and no error should be widened to cover them. All 35 together is the most evidence there is, and the rule was fixed before the sizes were known. It has no held-out set left, so one source was left out at a time: 16 sources, sizes x1.23 to x1.29, and **31 of the 35 points inside when their source was out (89%, 76 to 96%)**.
Points of one source are not independent, so the intervals are too narrow. All 35 are ratios on one kind of GPU, for language models.

Two machines for sale get the larger of this error and the x1.22 that eight accelerators gave, not both, since both measure what a ratio misses.

**Our own chips.** The report gives the count at x1.04, x1.10 and x1.22 and one word only where all three agree. None of the three was measured on them.
**Energy** gets an error of the same size on each side's joules, beside the one on its seconds, which moves the standby. No change of energy was held out, so that is an assumption, for machines for sale too.
**The same number twice** gets no verdict: a chip against itself has a range of exactly 1, and where two designs differ but the engine gives both one number, the report says so.

## The network's row

It was x1.5, sized with a fitted latency that is an option. The default latency now has its own row, x2.4, the median miss on GB200 rings of 2 to 64 GPUs; x1.5 stays for chips that state `accuracy.nvlink5_latency`. The x2.4 was a fit, so it was tested on [published times](../../data/rack/ring_published.json) that set nothing here:

| Published ring times | Points | Measured over ours | Inside 90% range of x1.5 | of x2.4 | Typical error |
|---|---:|---:|---:|---:|---:|
| DGX A100, 2 to 8 GPUs, 128 bytes | 7 | 0.61 to 0.73 | 7 | 7 | x1.57 |
| The same, another protocol | 7 | 0.39 to 0.88 | 3 | 7 | x2.02 |
| H100, 2, 4 and 6 GPUs, 256 MiB to 8 GiB | 18 | 0.74 to 0.89 | 18 | 18 | x1.30 |
| H100, 4 GPUs, 1 KiB to 128 MiB, algorithm not stated | 18 | 0.80 to 0.98 | 18 | 18 | x1.16 |
| All | 50 | 0.39 to 0.98 | 46 | **50 (94 to 100%)** | x1.43 |

**x2.4 holds every one of them and is too wide for a single box.** Within one standard error there should be two points in three; there are 48 of 50. The error is no scatter: our time is too long at all 50 points, by more the more GPUs there are, 1.1 to 1.4 times on two and 1.6 to 2.6 on eight. A better default latency would remove most of it; an error row cannot.
Nothing published beyond 8 GPUs was found apart from the GB200 paper, so for racks x2.4 is still untested. It moves the sizes above by 0.04 at most, and no table of our single chips.

## What it does to our own chips

Qwen4-35B-A3B, 16 users, AccelForge, from [fixed_area.md](fixed_area.md). Scenarios of 100 that keep the order, rounded down:

| Of 100 assumed scenarios, how many keep the order | B / A | x1.04 a side | x1.10 | x1.22 |
|---|---:|---:|---:|---:|
| The best split over the base: tokens/s | 1.608 | 99 | 99 | 92 |
| The best split over the base: joules, never idle | 0.753 | 98 | 91 | 76 |
| The best split over the base: joules, same traffic | 0.961 | 67 | 58 | 53 |
| Ports over the base: tokens/s | 1.196 | 99 | 88 | 72 |
| Ports over the base: joules, never idle | 0.910 | 85 | 69 | 59 |
| Ports over the base: joules, same traffic | 1.001 | 52 | 51 | 51 |
| 128x64 over the base: tokens/s | 1.149 | 94 | 80 | 67 |
| 128x64 over the base: joules, never idle | 0.929 | 75 | 63 | 56 |
| 128x64 over the base: joules, same traffic | 1.000 | 48 | 49 | 48 |
| Ports over 128x64: tokens/s | 1.041 | 67 | 59 | 55 |
| Ports over 128x64: joules, never idle | 0.980 | 56 | 52 | 51 |
| Ports over 128x64: joules, same traffic | 1.000 | 51 | 51 | 50 |
| The best split over 128x64: tokens/s | 1.399 | 98 | 94 | 83 |
| The best split over 128x64: joules, never idle | 0.811 | 94 | 83 | 71 |
| The best split over 128x64: joules, same traffic | 0.958 | 68 | 59 | 55 |

Before the change the speeds read 100, 100, 98, 74 and 99.

- **D over the base** is the only gain in speed here that keeps 95 at two sizes. At 64 users it is 1.74 times and keeps 95 at all three; at one user 1.29 times, and 95 only at x1.04. At x1.22 it would need a gap of 68% and has 61%.
- **Ports over the base**, +20%, keep 95 at x1.04 only.
- **No energy at the same traffic** is kept in more than 68 of 100 here, nor in 95 for any split on the page. The 25% a token that D saves when it is never idle keeps 95 at x1.04 only.
- A gap under about 14% cannot reach 95 of 100 at the smallest size, for two chips that differ as these do.

This does not say D is worse than thought. The predicted speeds are the same. It says how large a modelling error of its own each chip may have before the order is open, and that error is not known.

## Sentences whose verdict changed

| Page | It said | Now, of 100 scenarios at x1.04, x1.10, x1.22 |
|---|---|---|
| [fixed_area.md](fixed_area.md), 2 | ports against the tall array: a tie, 74% | still a tie: 67, 59, 55 |
| [fixed_area.md](fixed_area.md), 4 | the best split at the same traffic: 4% less energy, tied | still tied: 67, 58, 53 |
| [fixed_area.md](fixed_area.md), 4 | the faster loader saves 5 to 7% at the same traffic: likely | under 80 at x1.10 and x1.22, at most 82 at x1.04 |
| [fixed_area.md](fixed_area.md), 5 | ports over the base: clear until on-die times are 15% longer | 95 only at x1.04, and there to between 5 and 10% longer |
| [fixed_area.md](fixed_area.md), 5 | the best split over the base: clear at 20% longer | at x1.04 only; to 10% longer at x1.10; at x1.22 not even as modelled |
| [fixed_area.md](fixed_area.md), which split | eight 128x32 over the best split, 64 users: 8%, clear | 89, 72, 61 |
| [fixed_area.md](fixed_area.md), which split | ten 128x32 over the best split on Muse Glimmer: 13%, clear | 94, 82, 68 at 16 users; 95, 85, 71 at 64 |
| [fixed_area.md](fixed_area.md), energy | one split clear at the same traffic, a loss: tall, old loader | 87, 72, 61: none reaches 95 |
| [fixed_area.md](fixed_area.md), energy | the lanes likely cost energy on Muse Glimmer | 78, 67, 59: tied |
| [COMPARE.md](../COMPARE.md) | 128x64 over 64x64: 16 users clear, 64 users clear | 94, 81, 67; and 98, 88, 73 |
| [COMPARE.md](../COMPARE.md) | its energy, never idle, 16 and 64 users: likely | 75, 64, 57; and 84, 71, 60 |
| [LEARN.md](../LEARN.md), 4 | 128x64 at 16 users: `clear` | 94, 81, 67: not clear at any size |
| [architecture_review.md](architecture_review.md) | 2 MiB and twice the banks: speed clear, energy likely | 92, 77, 64; and 71, 61, 55 |

The first two keep their word. The marks in the tables of fixed_area.md changed too: of the 561 speed ratios that had been called clear, 173 keep 95 of 100 at all three sizes, 172 up to x1.10, 115 at x1.04 only and 100 at none; one was a ratio of two equal numbers. Of the 34 energies called clear, 21 keep 95 at x1.04 only and 13 at none. No split's energy at the same traffic does. Every ratio, speed and energy on the page came out as it was printed; only the marks moved. Some cells stand in more than one table.

## Against the prediction

| | Expected | Found |
|---|---|---|
| Size from the second set | x1.25, 1.20 to 1.35 | x1.23 |
| That size on the first set | 14 of 18, 12 to 16 | 13 |
| One source left out at a time | 30 of 35, 28 to 32 | 31 |
| The wider network row moves either size by | 0.03 at most | 0.04 on set 1, 0 on set 2: **miss** |
| x2.4 on new ring times | all inside its 90% range; 90% within x2.4 | 50 of 50; 48 of 50 |
| x1.5 on the same | 85% | 92% |
| Tall over base, x1.04 / x1.10 / x1.22 | 96, 83, 69: clear, likely, tied | 94, 80, 67: likely, likely, tied: **miss** at x1.04 |
| Ports over base | clear, 90, 74 | 99, 88, 72 |
| D over base | clear, clear, 95 | 99, 99, 92 |
| D over tall | clear, 98, 88 | 98, 94, 83: **miss** at x1.10 |
| Ports against tall; D's energy at the same traffic | tied at all three | tied at all three |

I took the spread the comparison already had for narrower than it is.

## Limits

- The added error is one number for every change. A change of one part probably deserves less than a change of model or software; the 35 points are too few to say.
- For chips of our own the three sizes are a choice. The middle one stands on nothing but being between the others.
- The scenarios treat the errors as independent and log-normal. The two worst published changes would be very rare under any size here, so the tails are heavier than that.
- The stored bundles state the engine they were made with. Their numbers do not move with this change, which touches no price, but their engine hash is older.

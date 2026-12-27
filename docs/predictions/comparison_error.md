# An error of its own for each side of a comparison: predictions (Dec 26 2026)

Written before the change was made and before anything below was worked out. **Known already**, from [range_coverage.md](../results/range_coverage.md): the first held-out set asks for x1.66 a side, x1.66 then holds 17 of 17 of the second, both sets together ask for x1.29, and x1.22 a side holds 28 of 35.

**The change.** Each side of every comparison gets one more error, $\ln \epsilon = z \ln g$, drawn alone, whatever the two share. It is added to the other errors, not multiplied into their width.

**Rules, fixed now.**
- The size of a set is the smallest $g$, in steps of 0.01, at which 90% of its points are inside their 90% ranges.
- Each set sizes the error once and is tested by the other once. Binomial intervals are Clopper-Pearson, 90%.
- The value taken is the one of both sets together. Each half's number hangs on its second or third worst point. Because the value taken then has no held-out set left, it gets one more test: leave out one source at a time, size on the rest, count the points of that source inside.
- Two machines for sale that differ get the larger of this error and the machine's x1.22, not both: both measure what a ratio misses.
- Chips of our own get no value. The report shows the verdict at x1.04, x1.10 and x1.22.
- Energy gets an error of the same size on each side's joules. No held-out change of energy exists, so that size is an assumption.
- The network row becomes x2.4 unless the chip states `accuracy.nvlink5_latency`. Its new test is a published ring all-reduce on another machine, not GB200 and not our four A100s.

**What I expect.**

| | Expected |
|---|---|
| Size from the second set | x1.25, between 1.20 and 1.35 |
| That size on the first set | 14 of 18 inside (78%), between 12 and 16: under 90% |
| Leaving out one source at a time | 30 of 35 inside, between 28 and 32 |
| The wider network row | changes the size of either set by 0.03 at most |
| x2.4 on new ring times, 2 to 8 GPUs | every point inside the 90% range; 90% or more inside x2.4 itself, where one standard error should hold 68%: too wide for small boxes |
| x1.5 on the same | 85% inside the 90% range |

Verdicts for Qwen4-35B-A3B, 16 users, speed, by hand from the gaps and today's spreads:

| | x1.04 | x1.10 | x1.22 |
|---|---|---|---|
| tall (128x64) over base | clear, 96% | likely, 83% | tied, 69% |
| ports over base | clear | likely, 90% | tied, 74% |
| D over base | clear | clear | at the edge of clear and likely, 95% |
| D over tall | clear | clear, 98% | likely, 88% |
| ports against tall | tied | tied | tied |
| Energy at the same traffic, D and base | tied | tied | tied |

Seen before writing this: a search result that lists seven ring times of a DGX A100, 10 to 33.7 us for 2 to 8 GPUs and small messages. The engine's default gives more than that. I have not put a range beside them.

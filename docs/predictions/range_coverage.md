# Do the 90% ranges cover 90% of measurements? Predictions (Dec 26 2026)

Written before any range was put beside a measurement. **Not blind:** the errors of each point are in the repository and I had read them. What I had not computed is the range of any point.

**Rule, fixed now.**
- A point is *held out* if the repository shows that VLSR's number was fixed before the measurement was read, or that the point was left out of a stated fit. It must also not be a source of an error in `vlsr/presets/accuracy/boundary_errors.yaml`: a range tested on the points it was sized from proves nothing.
- The range is the one of `vlsr compare`: 5% to 95% of its draws, with today's error file. The predicted value is the frozen one; the range is taken around it.
- A ratio of two setups on one chip is judged as `vlsr compare` judges two designs: errors both share cancel.
- An absolute time or energy uses the spread the report calls "one design's own speed", with the whole-machine error, times 1.645.
- Coverage carries a 90% Clopper-Pearson interval. Points of one source are not independent, so coverage is also counted by source.
- The widening factor is the number that multiplies the width of every range, in logs, so that 90% of the points fall inside.

**What I expect.**

| Kind | Coverage of the 90% range | Widening to reach 90% |
|---|---:|---:|
| Speed ratio, the published A100 changes (35) | 45%, between 30 and 60 | 2 to 4 times |
| Absolute time | 85%, between 70 and 95 | 1 to 1.5 times |
| Energy or power | 90%, too few points to tell | 1 |

No prediction was stored with a 90% range, so every range here is today's.

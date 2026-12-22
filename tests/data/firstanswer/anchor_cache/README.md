Stored decode anchors for the first-answer tests, keyed by engine behaviour. The v5 (and later) folders are copies of the v3
results: behaviours 5 and 6 change backward passes and rack energy only. Checked by building decode, prefill, forward and optimizer
workloads of three models at two sizes before and after (24 of 24 operation lists identical).

The 1ab1d4ce2e293a9a and 8b627f63399b4368 folders are behaviour 6 runs (Dec 22 2026) of the shipped `examples/chips/nw45_final.yaml`,
with its pipelined dividers and port converters. 1ab1d4ce2e293a9a is the spec as written, solved with HotSpot, for each
contraction mapper; 8b627f63399b4368 holds the die at a fixed 25 C, also for each mapper. The 370270fac93c96ef folders are runs of the earlier
spec without those units, before the package rename changed the base file's bytes, so no current spec selects them.

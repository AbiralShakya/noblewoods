Stored decode anchors for the first-answer tests, keyed by engine behaviour. The v5 (and later) folders are copies of the v3
results: behaviours 5 and 6 change backward passes and rack energy only. Checked by building decode, prefill, forward and optimizer
workloads of three models at two sizes before and after (24 of 24 operation lists identical).

The 0c199a877e288d45 and c09b860465f8afa8 folders are engine behaviour 10 (Dec 23 2026) runs of the shipped `examples/chips/nw45_final.yaml`,
with its pipelined dividers and port converters. 0c199a877e288d45 is the spec as written, solved with HotSpot, for each
contraction mapper; c09b860465f8afa8 holds the die at a fixed 25 C, also for each mapper. Against the behaviour 6 runs they replace, every speed is the same to the last digit
and energy a token moved by -0.2 to +2.8%: random data in the HBM, less leakage in the SRAM below 50 C. `python repro/firstanswer_sweep.py` makes them and the stored
sweeps; the per-operation files it also writes are not kept.

The 370270fac93c96ef folders are runs of the earlier spec without those units, before the package rename changed the base file's bytes, so no current spec selects them.

The v11 names are those same behaviour 10 runs: behaviour 11 (Dec 25 2026) changes only the launch of quantized matrix kernels, and this chip charges no launches.

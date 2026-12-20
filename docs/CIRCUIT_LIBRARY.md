# Circuit library: what the bottom of the hourglass can offer

`noblewoods/circuit_library.json` holds every design option measured for the 45 nm die (ngspice on FreePDK45, routed
NanGate45 blocks, PDNSim), each with what it replaces, its cost, the conditions it is valid under, the hand and
simulated values, its source and its status. `noblewoods/circuit_options.py` answers, for a bottleneck the levers
report names, which options apply, what each costs and saves for your inputs, and what rules one out. Pure functions,
no simulator imports: `circuit_options.recommend("link_energy", bits_per_token=..., length_mm=...)`.

| bottleneck | options | when each wins |
|---|---|---|
| link energy (on die) | full-swing bus re-sized at the worst corner; shielded low-swing bus; mesh router | Low swing (305 fJ/bit over 14.5 mm, 2.6x below full swing) whenever the wire is longer than 1.4 mm and you can spend a shield track per signal; a router only when hops are several mm apart (one hop costs 4.3 mm of bus, 2.5 mm gated). Never size a long bus at typical with quiet neighbours: it misses the clock 2.5x at the slow corner. |
| link energy (package) | interposer: unterminated full swing, source-series, far-end parallel, low swing | Unterminated low swing (137 fJ/bit at 4 mm, 8 Gb/s) with 2 um spacing or more. Termination buys nothing: the driver already exceeds Z0. Beyond about 8-12 mm at 8 Gb/s, repeat or slow the link. |
| link bandwidth, vertical I/O count | hybrid bond 4.5 / 9 / 18 um; microbump 40 / 55 um | Bonds: 3.9 Tb/s/mm^2 at 9 um and the die clock, about 1 % of sites to power and ground (160 signals per P/G pair). Bumps: 0.17 / 0.08 Tb/s/mm^2 and 12-22 % of sites to power. Pitch buys density, not energy (ESD sets it). |
| two dies on one clock | shared clock with opposite-edge capture; delay buffers; forwarded strobe | Opposite-edge capture (one inverter, no energy) while half a period exceeds the cross-wafer skew (about 400 ps) plus the lane; a forwarded strobe only near a 1 ns clock. Delay buffers cost 3.7x the lane's energy. |
| state storage on a stacked die | 64 MiB bonded SRAM | A wash per token (within 0.3 %) with a realistic low-leakage cell; a loss with the 11.9 nW/bit research cell. |
| array clock energy | clock tree sized by slew (27 sinks per buffer), per-lane clock gates, per-PE gating | Size by slew and gate beside the flops (the tile lost 28 % of its energy). Per-PE gating is worth 3-4 % against a design that already gates idle arrays; the 16-22 % figure is against a never-gated clock. |
| idle leakage | power-gate header; VTG / VTH cells | Gate idle stretches longer than 104 cycles (327 ns); up to 42 arrays may wake together, the die has 8. VTG cuts leakage 6-8x for 21 % delay; VTH 130x for 2.3x delay. |
| supply noise | feed style; simultaneous wake | Bonds over the tile add 0.9 % to its period; edge feed 3.3 %; 150 um bumps 21 % unless a thick mesh ties the straps. |
| slow unit | GDN state tile variants; pipelined divider; format converters | The per-lane-gated tile (76.7 pJ per element). An extra pipeline stage loses when the loop has fewer independent chains than cycles. The pipelined divider fixes the divide bottleneck for 0.28 % of the die. |
| state precision | bf16 RTN, bf16 SR, Weyl dither, per-head fp32, INT6/INT4 | SR or dither (+1 % energy) where they recover accuracy; per-head fp32 costs +16 %; INT6/INT4 saves 10 % only when HBM, not the tile, bounds the state. |

Corners are named twice: "SPICE slow" is the slow-process card at 1.1 V and 100 C; "library slow" is NanGate45's slow
library at 0.95 V and 125 C. Tests: `tests/test_circuit_options.py` reproduces the report's tables for its own inputs.

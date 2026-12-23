# Circuits as parts

Write-up: `docs/results/ideas_circuits.md`. Predictions: `docs/predictions/ideas_circuits.md`. Raw results: `results/`. Everything runs offline except where a file is named; ngspice 42 was used.

| Script | What | Time on 4 cores |
|---|---|---|
| `against_silicon.py OUT` | the verbs against 12 published measurements, 90 to 12 nm | 10 s |
| `links_spice.py OUT` | solved wires against ngspice with real inverters, 20 cases; delay of the inverter at each corner and supply | 10 s |
| `supply_law.py OUT` | delay and leakage of our transistors from 0.3 to 1.1 V, and the law through them | 10 s |
| `comparator.py OUT` | a StrongARM latch: offset, energy, delay, how often it is wrong | 60 s |
| `sampling.py OUT` | importance sampling against plain counting | 2 min |
| `sram_read.py CARDS OUT` | read stability of the 6T cell to 4 in 10^13. Needs the general-purpose cards, as `repro/circuit_corner` does | 30 s |
| `flip_flop.py OUT TYPICAL.lib SLOW.lib` | flip-flops that share a clock pair. The two NanGate45 libraries are optional and as in `repro/circuit_corner` | 60 s |
| `steps.py MODEL PHASE BATCH OUT ideas` | twelve ideas in one step of a model | 80 to 110 s |
| `steps.py MODEL PHASE BATCH OUT ceilings` | what the best imaginable circuit in each place would bring | 40 to 100 s |
| `clock_sweep.py OUT` | what faster logic is worth, with our bus and with low-swing pairs | 3 min |
| `robust.py errors, hot, fast or die OUT` | our own errors, 85 C, a chip twice as fast, a smaller cell | 1 to 4 min |

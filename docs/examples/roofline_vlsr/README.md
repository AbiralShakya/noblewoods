# Roofline reports: nw45_vlsr and nw7_vlsr, Qwen4-35B-A3B decode, 4k, batch 1 and 16

Frozen engine (behaviour 3), vlsr-roofline bae54c2, AccelForge, fixed 25 C junction (fast mode), report code after the consistency audit (vector peak, fused-kernel FLOPs on the array, background by source, floor-limited / time-bound). Made by scratch/probe.py (chip.evaluate with keep_result, then vlsr.roofline.report_from_result).

## nw45_vlsr, batch 1

```
Qwen4-35B-A3B on nw45_vlsr: decode, batch 1, context 4096
1 chip: 331.9 tok/s, 0.2598 J/token, 86.2 W
floor-limited by: compute:vpu (0.880 ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)
time-bound by: compute:vpu (0.881 ms of the step's operations are bound there, 22 % ahead of the next)
step 3.013 ms, 259.77 mJ; gap to the floor 2.133 ms; energy floor 230.99 mJ

level         boundary                            GB/step    TB/s  pJ/bit t floor ms t busy ms E floor mJ E actual mJ  evidence
register      operands                                  -       -       -          -         -          -           -  assumption
local_sram    local                                 0.571    1.02   0.220      0.558     0.558       1.01        1.05  characterized
on_die_bus    sram                                  0.053    2.05   0.406      0.026     0.033       0.17        0.27  characterized
on_die_bus    logic_controller_to_bank              3.469    4.08   0.460      0.850     1.124      12.76       14.37  measured-validated
die_edge      memory_controller:hbm                 3.469       -       -          -         -          -       14.21  derived
die_edge      hbm_attachment                        3.469    4.10   0.250      0.847     0.843       6.93        6.27  measured-validated
hbm           hbm                                   3.469    4.10   2.618      0.847     1.394      72.66       83.41  published
scale_up      interconnect                         (none)  one chip: no scale-up traffic
scale_out     network_levels                       (none)  one chip: no scale-out traffic (N chips: roofline_report(chips=N), vlsr.rack)
rack          rack                                 (none)  one chip: no rack network (N chips: roofline_report(chips=N), vlsr.rack)

compute unit       GFLOP  TFLOP/s  pJ/FLOP t floor ms t busy ms E floor mJ E actual mJ  evidence
mxu                7.002    20.88    0.575      0.352     1.088       5.25        7.97  characterized
vpu                0.126     0.65   17.592      0.880     0.880       2.22        2.22  derived

background: 43.2 W x 3.013 ms = 130.00 mJ (derived)
  by source: static 30.783 W, clock:mxu 10.199 W, clock:vpu 1.935 W, static:grid_loss:logic 0.134 W, grid_loss:logic 0.101 W
energy not attributed to a row: -0.00 mJ
note: No energy per bit stated for: memory_controller:hbm (no energy floor for them).
note: actual_time_s of a row is its busy time: the sum over operations of the time that boundary or unit alone would take (the engine's per-operation term); operations overlap terms, so busy times do not add to the step.
```

## nw45_vlsr, batch 16

```
Qwen4-35B-A3B on nw45_vlsr: decode, batch 16, context 4096
1 chip: 624.0 tok/s, 0.1232 J/token, 76.9 W
floor-limited by: local (8.412 ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)
time-bound by: hbm (8.709 ms of the step's operations are bound there, 7 % ahead of the next)
step 25.639 ms, 1970.49 mJ; gap to the floor 17.228 ms; energy floor 1681.50 mJ

level         boundary                            GB/step    TB/s  pJ/bit t floor ms t busy ms E floor mJ E actual mJ  evidence
register      operands                                  -       -       -          -         -          -           -  assumption
local_sram    local                                 8.614    1.02   0.220      8.412     8.412      15.18       15.91  characterized
on_die_bus    sram                                  0.500    2.05   0.406      0.244     0.244       1.62        1.63  characterized
on_die_bus    logic_controller_to_bank             18.251    4.08   0.460      4.471     5.657      67.10       76.30  measured-validated
die_edge      memory_controller:hbm                18.251       -       -          -         -          -      176.59  derived
die_edge      hbm_attachment                       18.251    4.10   0.250      4.456     4.456      36.44       33.30  measured-validated
hbm           hbm                                  18.251    4.10   2.618      4.456    10.723     382.22      472.71  published
scale_up      interconnect                         (none)  one chip: no scale-up traffic
scale_out     network_levels                       (none)  one chip: no scale-out traffic (N chips: roofline_report(chips=N), vlsr.rack)
rack          rack                                 (none)  one chip: no rack network (N chips: roofline_report(chips=N), vlsr.rack)

compute unit       GFLOP  TFLOP/s  pJ/FLOP t floor ms t busy ms E floor mJ E actual mJ  evidence
mxu              112.040    20.88    0.575      5.639     8.279      84.07       99.19  characterized
vpu                2.017     0.65   17.537      5.755     5.755      35.37       35.37  derived

background: 41.3 W x 25.639 ms = 1059.49 mJ (derived)
  by source: static 30.384 W, clock:mxu 9.059 W, clock:vpu 1.627 W, static:grid_loss:logic 0.134 W, grid_loss:logic 0.118 W
energy not attributed to a row: 0.00 mJ
note: No energy per bit stated for: memory_controller:hbm (no energy floor for them).
note: actual_time_s of a row is its busy time: the sum over operations of the time that boundary or unit alone would take (the engine's per-operation term); operations overlap terms, so busy times do not add to the step.
```

## nw7_vlsr, batch 1

```
Qwen4-35B-A3B on nw7_vlsr: decode, batch 1, context 4096
1 chip: 363.7 tok/s, 0.1671 J/token, 60.8 W
floor-limited by: hbm_attachment (0.847 ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)
time-bound by: hbm (1.202 ms of the step's operations are bound there, 36 % ahead of the next)
step 2.749 ms, 167.06 mJ; gap to the floor 1.902 ms; energy floor 153.93 mJ

level         boundary                            GB/step    TB/s  pJ/bit t floor ms t busy ms E floor mJ E actual mJ  evidence
register      operands                                  -       -       -          -         -          -           -  assumption
local_sram    local                                 0.565    1.02   0.020      0.551     0.551       0.09        0.10  characterized
on_die_bus    sram                                  0.057    2.05   0.030      0.028     0.035       0.01        0.02  characterized
on_die_bus    logic_controller_to_bank              3.469    4.65   0.156      0.746     0.986       4.32        4.87  measured-validated
die_edge      memory_controller:hbm                 3.469       -       -          -         -          -        2.13  derived
die_edge      hbm_attachment                        3.469    4.10   0.250      0.847     0.843       6.93        6.27  measured-validated
hbm           hbm                                   3.469    4.10   2.618      0.847     1.394      72.66       83.41  published
scale_up      interconnect                         (none)  one chip: no scale-up traffic
scale_out     network_levels                       (none)  one chip: no scale-out traffic (N chips: roofline_report(chips=N), vlsr.rack)
rack          rack                                 (none)  one chip: no rack network (N chips: roofline_report(chips=N), vlsr.rack)

compute unit       GFLOP  TFLOP/s  pJ/FLOP t floor ms t busy ms E floor mJ E actual mJ  evidence
mxu                7.002    23.81    0.073      0.309     0.955       0.67        1.02  characterized
vpu                0.126     0.74    3.091      0.772     0.772       0.39        0.39  derived

background: 25.0 W x 2.749 ms = 68.86 mJ (derived)
  by source: static 22.286 W, clock:mxu 2.308 W, clock:vpu 0.443 W, grid_loss:logic 0.006 W, static:grid_loss:logic 0.005 W
energy not attributed to a row: -0.00 mJ
note: No energy per bit stated for: memory_controller:hbm (no energy floor for them).
note: actual_time_s of a row is its busy time: the sum over operations of the time that boundary or unit alone would take (the engine's per-operation term); operations overlap terms, so busy times do not add to the step.
```

## nw7_vlsr, batch 16

```
Qwen4-35B-A3B on nw7_vlsr: decode, batch 16, context 4096
1 chip: 655.8 tok/s, 0.07372 J/token, 48.3 W
floor-limited by: local (8.412 ms: the largest whole-step bytes/bandwidth or FLOPs/peak floor)
time-bound by: hbm (8.709 ms of the step's operations are bound there, 9 % ahead of the next)
step 24.398 ms, 1179.57 mJ; gap to the floor 15.986 ms; energy floor 1060.63 mJ

level         boundary                            GB/step    TB/s  pJ/bit t floor ms t busy ms E floor mJ E actual mJ  evidence
register      operands                                  -       -       -          -         -          -           -  assumption
local_sram    local                                 8.614    1.02   0.020      8.412     8.412       1.38        1.46  characterized
on_die_bus    sram                                  0.500    2.05   0.030      0.244     0.244       0.12        0.12  characterized
on_die_bus    logic_controller_to_bank             18.251    4.65   0.156      3.923     4.963      22.71       25.83  measured-validated
die_edge      memory_controller:hbm                18.251       -       -          -         -          -       26.45  derived
die_edge      hbm_attachment                       18.251    4.10   0.250      4.456     4.456      36.44       33.30  measured-validated
hbm           hbm                                  18.251    4.10   2.618      4.456    10.723     382.22      472.71  published
scale_up      interconnect                         (none)  one chip: no scale-up traffic
scale_out     network_levels                       (none)  one chip: no scale-out traffic (N chips: roofline_report(chips=N), vlsr.rack)
rack          rack                                 (none)  one chip: no rack network (N chips: roofline_report(chips=N), vlsr.rack)

compute unit       GFLOP  TFLOP/s  pJ/FLOP t floor ms t busy ms E floor mJ E actual mJ  evidence
mxu              112.040    23.81    0.073      4.947     7.263      10.74       12.67  characterized
vpu                2.017     0.74    3.081      5.048     5.048       6.22        6.22  derived

background: 24.6 W x 24.398 ms = 600.81 mJ (derived)
  by source: static 22.284 W, clock:mxu 1.967 W, clock:vpu 0.364 W, grid_loss:logic 0.005 W, static:grid_loss:logic 0.005 W
energy not attributed to a row: 0.00 mJ
note: No energy per bit stated for: memory_controller:hbm (no energy floor for them).
note: actual_time_s of a row is its busy time: the sum over operations of the time that boundary or unit alone would take (the engine's per-operation term); operations overlap terms, so busy times do not add to the step.
```


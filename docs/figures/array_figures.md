# Drawings of the array slices and of the split

Two sentences a figure: what is drawn, and what kind of evidence it rests on. Drawn by `bash repro/array_figures/draw_all.sh` from the data stored in `repro/array_figures/data/`; `extract_layouts.sh` and `trace_sum_ports.py` there make that data again from the layouts and the RTL. A, C and D are the designs of [array_layout.md](../results/array_layout.md) and [array_layout_d.md](../results/array_layout_d.md). Predictions, written first: [array_figures.md](../predictions/array_figures.md).

**A and D are drawn from the repaired layouts, `a_wide30` and `flat8r30`: both have 0 route, load, slew and hold violations at the slow and typical libraries.** At the fast library A misses hold on 2 paths and D on 22, by 2 and 26 ps at worst. C's two maps are of its first runs, which were not repaired.

![Slices A and D as routed, cells coloured by part](array_slices.png)

**array_slices.png.** Every standard cell and SRAM macro of an 8-column, 64-row INT8 slice of A and of D, at one scale, coloured by the part of the design it belongs to, both with the same width to within 11 µm (cores of 498 and 509 µm, each 130 µm wider than for square cells); fillers and well taps are left white. Layout: detailed routing with 0 rule violations in NanGate45 with open tools, the macros' outline and pins being our own.

![Wires of the partial sums in slices A and D](array_slices_sums.svg)

**array_slices_sums.svg.** The lower 1,150 µm of the same two slices, of the same width to within 11 µm, with the centre line of every wire longer than 5 µm that carries a partial sum, and the total routed length of each kind. Layout: the same two routed databases, with a wire named by the register, macro or cell that drives it through any repeaters.

![Two sum macros clock by clock, two schedules](sum_port_timing.svg)

**sum_port_timing.svg.** What the two single-port sum macros of columns 0 and 1 are asked to do in each clock when a sum is written back 66 clocks after it is read, and when one more register makes it 67. RTL simulation of a 64x64 INT8 array (Icarus Verilog; 5 blocks, 2 folds, 16 tokens), read from the macros' own enable pins ([sum_ports.md](../results/sum_ports.md)).

![Time of a decode step by group of operations as four changes are made](split_changes.svg)

**split_changes.svg.** Time of one decode step of Qwen4-35B-A3B for 16 users, by group of operations, for A and after each of the four changes that lead to D, every bar on one scale. Simulation by this repository's engine, corrected accuracy, AccelForge mapper ([fixed_area.md](../results/fixed_area.md)); no such chip exists.

![Tracks taken in three floorplans](array_congestion.png)

**array_congestion.png.** The part of the metal 4 and metal 6 tracks that is taken in each 2.85 µm cell of the global router's grid, for C's first floorplan, which fails, and for the floorplans of C and D that route, with every cell that holds more wires than tracks marked larger than it is. Layout after global routing, in which tracks blocked by power wires and macros and the quarter that the router is told to leave free count as taken; the failed one was routed again from its stored placement, since the failing run had kept no map.

## Against the predictions

Found on the first, unrepaired layouts, for which the predictions were made; the repaired pair in brackets. A's first block was 370 µm wide.

| | Predicted | Found |
|---|---|---|
| F1 | C's failed floorplan, routed again: 316 tracks over, by metal as before | the same: 8, 206 and 102. 297 of them lie on two rows of the grid, 6 µm high, at the foot of the top macro |
| F2 | C's routed floorplan: none over; the 100 µm above the top macro at least 20 points less full | none over; **miss** on the second: 71% against 79%. Beside the top macro, 85% against 94% |
| F3 | 70% or more of D's loader in the upper quarter of the mesh | 85% (84%); A's 83% (79%) |
| F4 | 80% or more of the sums' registers and gates within 300 µm of the upper macro's top edge | **miss**: 29% in A (39%), 53% in D (57%). They stand beside every macro |
| F5 | first clash in clock 82, then in every clock with a read and a write | yes |
| F6 | none with 67 clocks | yes |

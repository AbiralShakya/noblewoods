# What VLSR did not let us ask about a recurrent state

Found while working on [recurrent_state.md](recurrent_state.md), 26 December 2026. "Worked round" is in `repro/recurrent_state/recurrent_state_study.py`, not in the engine.

| | What happened | State |
|---|---|---|
| 1 | The planner fused the update only if a whole head fitted one region of local SRAM. 256 x 256 needs 264,192 bytes and a region has 262,144; it fell to six passes, 71 ms a step and not 24. The update needs one column, 3 KiB. A cliff like this should be named in the answer | mended |
| 2 | The H100 and TPU files do not name the fused kernel, so by default they run six launches: 22 and 23% fewer tokens/s at 256 x 256 and 16 users. The reason stands only in the list of assumptions, and the operation changes its name | worked round |
| 3 | Where the state lies cannot be stated. The A100's L2 keeps a layer's state, which a cache cannot promise; the H100's and the TPU's keep none, even at 1 GiB | open |
| 4 | The TPU file refuses the model: no rate for integers, no FP32 product. It has no energy | integers at the rate of its comparisons and FP32 products in BF16, both assumptions; energy open |
| 5 | A machine without a die, such as 1 GiB of SRAM or ten times the memory, is refused by the floorplan or needs four ceilings and the channel changed inside the loader | worked round |
| 6 | The arithmetic of a built-in update cannot be restated. A new mixer can, but has no prompt, no backward pass and no second chip. On the TPU a mixer's fused kernel comes out 1.4 times slower than the built-in one: only ratios between mixers are used | open |
| 7 | No floor is printed beside an operation, nor what lies above it and why | by hand, `floor` |
| 8 | The length where two layers cost the same has to be searched: 70 runs | by hand, `crossover` |
| 9 | The chip file's runner takes no optimizer, so our own chips have no training step here | open |
| 10 | A GPU's memory is filled from the first user on. Measured on an H100 the update reaches 9% of the rate with one user and 35% with 8; the engine says 30 and 71 | open |
| 11 | The split over chips was run on A100s only: the other files used here were not given a board | open |

**One call each would have done:** change fields of the model; change a machine without asking for a die; the floor of an operation and the gap above it; the value of one parameter at which two answers are equal.

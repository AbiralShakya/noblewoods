# What does your circuit do for a real model?

You designed one block of a chip. This says what a whole step of a language model gains from it, and the most that any circuit in its place could gain. No Python is needed. One circuit takes about half a minute on a laptop with 8 cores or more, and the first table one to two minutes. On 4 cores expect twice that.

## 1. See what each block is worth

```bash
vlsr circuit
```

Our 45 nm chip running Qwen3-8B, if a block used no energy at all and took no time at all:

| Block | Generating text, 16 users | Forward pass | Backward pass |
|---|---:|---:|---:|
| `mac:bf16`, a BF16 multiply-add cell | -31.3%, x 1.216 | -53.4%, x 1.224 | -55.6%, x 1.224 |
| `mac:int8`, an INT8 cell | -12.8% | -5.7% | -6.1% |
| `sram`, one bit of SRAM | -3.6% | -3.1% | -2.8% |
| `lane`, an FP32 vector lane | -2.4% | -2.3% | -1.9% |
| `bus`, a wire from the memory controllers to the SRAM | -2.1% | -0.5% | -0.9% |
| `hbm_phy`, a lane of the HBM interface | -0.9% | -0.2% | -0.4% |

Energy a token, then speed where it changes. A faster step also stands by for less, which is part of the first row. **No circuit can beat its row.** The rest of the energy is standby and leakage, the HBM itself and idle clocks.

## 2. Put yours in

```bash
vlsr circuit sram --energy x0.5
vlsr circuit mac:bf16 --energy -30% --period x0.8
vlsr circuit mac:bf16 --energy 7.1 --period 2.6 --error 0.15 --name "my cell" --source "my SPICE, run 12"
```

A value is a factor (`x0.5`), a change (`-30%`) or a number in the block's unit, which the first command prints. What you leave out stays ours. `--error` is how well you know your own numbers, and is carried to the answer. The second command prints:

```text
                                  speed    energy   the most this block could do
  Generating text, 16 users     x 1.216    -10.6%   energy -31.3%, speed x 1.216
  Forward pass                  x 1.224    -18.1%   energy -53.4%, speed x 1.224
  Backward pass                 x 1.224    -17.5%   energy -55.6%, speed x 1.224

  The clock is 6.025 ns, set by mac:bf16. With yours it is 4.923 ns, set by lane.
```

So this cell is worth having, and making it faster still is not: the vector lane sets the clock from there. Half the energy in the SRAM, to read and to write, saves 0.5 to 0.7% of a step.

The same is in the app, `vlsr ui`, under Circuits: pick a block and drag its energy and period, for the model and chip file on screen.

`--model` takes any model VLSR reads, `--step` one of the three steps, `--save FOLDER` keeps the answer as JSON, CSV and text with your source beside it.

## 3. Or give the Verilog

```bash
vlsr circuit mac:int8 --rtl my_mac.v --top my_mac
vlsr circuit mac:bf16 --rtl fma.sv round.sv --top fma --ports a=x,w=y,c=addend,y=result,clk=clock --tie rst=0,valid=1 --param LATENCY=3
```

The design is checked, laid out in our cell on NanGate45, simulated as gates, and its measured numbers go into the chip.

**What it must do.** One operation: `y = c + a * w`.

| Block | `a`, `w` | `c`, `y` | Result |
|---|---|---|---|
| `mac:int8` | signed 8 bits | signed 32 bits | exact, wrapping |
| `mac:bf16` | BF16, or FP32 ports whose upper half gets the BF16 | FP32, IEEE bits | rounded once, to nearest, ties to even |
| `lane` | FP32 | FP32 | the same: the multiply-add of a vector lane, and only that part of it |

Registers inside are allowed, up to eight, with a new operation every clock and `a`, `w` and `c` given in the same one. The command finds how many there are. A unit that adds to its own register does not fit: our arrays pass the sum from cell to cell. Memories and latches are refused.

**What happens.**

1. Yosys reads it, SystemVerilog through its slang reader. 65,536 operations are checked against exact results: every pair of INT8 values, every pair of BF16 significands at four alignments, or random FP32 ones. **One wrong result and it is refused**, with that result.
2. 16 INT8 cells, 4 BF16 cells or one lane's multiply-add, with your design inside, are synthesized, placed and routed for a clock of 3.138 ns, or the one `--clock` gives.
3. The routed gates run on Gaussian operands, with cell delays and without, and every sum is checked again.
4. The chip's numbers move by the ratio of your cell to ours, which went through the same scripts. In a lane the multiply-add is exchanged by difference, and the rest stays.

**What you need.** Docker and Icarus Verilog, about 1 GB of memory and 5 GB of disk. No other part of VLSR uses them. Without Docker but with Yosys (`brew install yosys`, `apt install yosys`) step 1 still runs, in seconds; energy, clock and area then have to come from your own tools, as in section 2.

```bash
docker pull openroad/orfs                 # Yosys, OpenROAD and the NanGate45 library; or set VLSR_ORFS_IMAGE to an image you have
sudo apt install iverilog                 # version 12 or newer; on a Mac: brew install icarus-verilog
sudo apt install ngspice                  # only for --spice
```

Tried with the image of 25 December 2026 (`openroad/orfs@sha256:4910de467a12...`, OpenROAD 26Q4-4490, Yosys 0.68) Icarus 12.0 and ngspice 42 on Linux. Not tried on a Mac or on Windows. On four cores an INT8 or lane design takes 3 to 6 minutes and a BF16 one 7 to 9, then 1 to 3 for the answer. One that is much slower than the clock takes up to 25, since the tool keeps trying to speed it up. The screen says how long it took and the memory it used; progress goes to stderr.

`--work FOLDER` keeps the netlist, the layout and the logs, and answers the same question again without a new layout, for another `--model` or `--chip` too. `--zeros 0.5` makes half of the INT8 activations zero, in your cell and in the chip.

**How far to trust it.**

- **Glitches.** Gate-level simulation counts pulses that never get to the supply as whole ones. The chip is charged 42% of ours, the share SPICE kept in our INT8 multiplier, and yours are charged the same until you ask. The answer always shows the energy with none and with all of them. Lanes are charged none.
- **`--spice` measures it on yours**: one routed cell as transistors, for 8 clocks, 2 to 15 minutes more, up to an hour for a design without registers. It kept 45% in our INT8 cell, 67% in our BF16 cell, 66% in CVFPU's and 26% in the FP32 multiply-add of a lane. Eight other clocks gave 36% and 64% for our two, so take it as within 5 points or so. Yours are then charged by how it compares with ours on the same operands. The 67% also means that the chip's own BF16 energy, at 42%, is probably low.
- **Scatter.** Our INT8 circuit written three ways came out up to 3% from the stored one. Read nothing into less.
- **Our own cells, given this way.** INT8: 2.368 pJ with all glitches and 0.925 with none, against 2.362 and 0.938 stored. BF16: within 3% of the stored block in that block's own flow, and 7 to 9% under it in this one, which sizes gates for the typical library only. So your BF16 cell is compared with ours as laid out here.
- **Size.** When cells grow, the die may no longer hold every array. The answer then takes the number that fits, and says so. The growth is taken as a ratio to our cell. Our BF16 cell is 5,491 um2 here and 10,185 in the chip, so 600 um2 more here counts as 1,110 there. The 10,185 is too large: the stored block was synthesized with a 24 x 24 bit multiplier where 8 x 8 bits are used ([array_area](results/array_area.md)). With it mended more arrays fit, ours and yours, so a loss that comes from arrays that no longer fit is overstated.
- In the small mesh the outer cells get their operands from the edge half a clock late, so they settle twice. Yours and ours alike, and it was not taken out.
- The operands are Gaussian, not a model's. Wires add no delay to the glitches. Leakage and energy are typical, 25 C.
- Predictions and misses: [rtl_to_token.md](predictions/rtl_to_token.md).

**Designs of others.** `bash repro/rtl_to_token/run.sh FOLDER` fetches these at fixed commits and runs them. Ratios to our own cell; energy with the 42%.

| Design | As | Energy | Clock | Area | Period | In the chip |
|---|---|---:|---:|---:|---:|---|
| logikbench `muladds`, no registers | `mac:int8` | 1.01 | 0.99 | 1.00 | 0.99 | no change |
| CVFPU `fpnew_fma_multi`, 2 | `mac:bf16` | 0.97 | 1.13 | 1.11 | 1.00 | 7 arrays fit, not 8. Forward pass 0.96 of the speed, 1.9% more energy |
| bfloat16-arithmetic `fp_fma`, 3 | `mac:bf16` | 0.92 | 1.32 | 1.30 | 1.00 | 6 arrays. 0.91 of the speed, 6.2% more |
| bf16-fp32-ops, 0 | `mac:bf16` | 2.61 | 0.45 | 1.19 | 3.02 | 7 arrays. 0.32 of the speed, 2.4 times the energy |
| logikbench `fmadd32`, 0 | `mac:bf16` | 1.48 | 0.48 | 1.54 | 1.91 | 5 arrays. 0.43 of the speed, 1.75 times the energy |
| bfloat16-arithmetic `fp_fma`, 4 | `lane` | 1.09 | 1.39 | 1.25 | 0.99 | 0.2% more energy |
| logikbench `fmadd32`, 0 | `lane` | 1.23 | 0.41 | 1.37 | 2.06 | 0.59 of the speed: the lane then sets the clock |
| *our BF16 cell with a third register, asked for 2.5 ns* | `mac:bf16` | 0.98 | 1.41 | 1.10 | 0.79 | 7 arrays. **1.18 times the speed, 2.9% less energy**; generating, 1.06 times and 3.5% more |

An operation that takes less does not make a better chip here: two of these take less, and the chip loses arrays to their area. A shorter clock does.

Refused: logikbench `muladd` (unsigned), logikbench `macs` (adds to itself), flex-fma (names a package its repository does not have).

## 4. How far to trust it

- **The chip is ours and has not been built.** It is `examples/chips/nw45_vlsr_realistic.yaml`: 45 nm, open cells, eight arrays, two HBM4 stacks. A block that matters little there can matter more on another chip. `--chip` takes your own.
- **The BF16 cell** is within 14% of four published chips at 22 to 7 nm, clock included, and 6 to 7 times above two at 65 nm, which we cannot explain ([page](results/bf16_and_hbm_standby.md)). It is probably low: with the glitches SPICE keeps in this very cell it takes 21% more, a token 1.2% more generating and about 7% more in training, and ours is 0 to 25% above the four chips. The FP32 lane is within 30% of two published units.
- **HBM standby** is 10.8 W a stack and stands for 34% of a token's energy. No HBM4 figure is published; an idle HBM3E stack measures 6.4 W. This moves energy a token between 12% less and 14% more, and speed not at all. Less standby makes every row above look larger.
- **SRAM.** An SRAM read, as this chip draws it, is 1.6 times the average of 18 published chips, and any one of them is off by a factor of two either way. So the `sram` row is an upper limit too.
- **A whole chip.** With our INT8 cell and SRAM in it, and assuming that half of its data was zero, which Google does not say, its first TPU comes out at 37 to 40 W where 40 were measured, but with a third too little idle power and at least half too much for the arithmetic. With no zeros it is 49 to 54 W ([page](results/tpu_v1_power.md)). Two NVIDIA chips also spend less on an INT8 multiply-add than ours does. Read the `mac:int8` row as an upper limit.
- **Wires set by their capacitance** are right to about 20%. **Interfaces are not:** what we draw is 6 to 13 times cheaper than whole published ones, so give `hbm_phy` a measured number.
- **HBM energy** is low by up to 38% for reads of random data, 44% for reads of zeros and 54% for writes. That makes every row above look a little larger than it is.
- The array was checked against its RTL: 2 to 8% too fast.

The comparisons are in [ideas_circuits.md](results/ideas_circuits.md) and [studies/circuits.md](studies/circuits.md). To start from a SPICE deck, a Liberty file, a Monte Carlo spread or a chip of your own, use the same functions in Python: `vlsr.ideas.circuits` and `vlsr.ideas.characterize`.

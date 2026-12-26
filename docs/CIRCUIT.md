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
vlsr circuit mac:int8 --rtl my_mac.v --top my_mac --ports a=x,w=coeff,c=acc_in,y=acc_out,clk=clock --tie reset=0
```

For now `mac:int8` only. The module must compute `y = c + a * w`, with `a` and `w` signed 8 bits and `c` and `y` signed 32. Registers inside are allowed, up to eight; the command finds how many. Memories and latches are refused.

1. Yosys reads it, and all 65,536 products are checked. A design that gets one wrong is refused, with an example.
2. It takes the place of our multiply-add in 16 of our cells, which are synthesized, placed and routed on NanGate45 at 3.138 ns.
3. The routed gates run on 392 sums of Gaussian operands, with cell delays and without. `--zeros 0.5` makes half of the activations zero, in your cell and in the chip you are compared with.
4. The measured numbers go into the chip as ratios to our own cell, which went through the same scripts, and the answer is the one above.

It takes six to nine minutes on four cores, and the answer a few more. It needs Docker with the image `openroad/orfs` (4 GB) and Icarus Verilog. `--work FOLDER` keeps the netlist, the layout and the logs.

Our own multiply-add, given this way, came back at 2.368 pJ with glitches and 0.925 without, against 2.362 and 0.938 stored ([predictions and misses](predictions/rtl_to_token.md)). The same circuit written another way comes out up to 3% from ours, so a difference below that says nothing.
What it does not know: how many of your glitches are real. SPICE kept 42% of them in our cell and the same share is taken for yours; the answer shows the range from none to all.

## 4. How far to trust it

- **The chip is ours and has not been built.** It is `examples/chips/nw45_vlsr_realistic.yaml`: 45 nm, open cells, eight arrays, two HBM4 stacks. A block that matters little there can matter more on another chip. `--chip` takes your own.
- **The BF16 cell** is within 14% of four published chips at 22 to 7 nm, clock included, and 6 to 7 times above two at 65 nm, which we cannot explain ([page](results/bf16_and_hbm_standby.md)). The FP32 lane is within 30% of two published units.
- **HBM standby** is 10.8 W a stack and stands for 34% of a token's energy. No HBM4 figure is published; an idle HBM3E stack measures 6.4 W. This moves energy a token between 12% less and 14% more, and speed not at all. Less standby makes every row above look larger.
- **SRAM.** An SRAM read, as this chip draws it, is 1.6 times the average of 18 published chips, and any one of them is off by a factor of two either way. So the `sram` row is an upper limit too.
- **A whole chip.** With our INT8 cell and SRAM in it, and assuming that half of its data was zero, which Google does not say, its first TPU comes out at 37 to 40 W where 40 were measured, but with a third too little idle power and at least half too much for the arithmetic. With no zeros it is 49 to 54 W ([page](results/tpu_v1_power.md)). Two NVIDIA chips also spend less on an INT8 multiply-add than ours does. Read the `mac:int8` row as an upper limit.
- **Wires set by their capacitance** are right to about 20%. **Interfaces are not:** what we draw is 6 to 13 times cheaper than whole published ones, so give `hbm_phy` a measured number.
- **HBM energy** is low by up to 38% for reads of random data, 44% for reads of zeros and 54% for writes. That makes every row above look a little larger than it is.
- The array was checked against its RTL: 2 to 8% too fast.

The comparisons are in [ideas_circuits.md](results/ideas_circuits.md) and [studies/circuits.md](studies/circuits.md). To start from a SPICE deck, a Liberty file, a Monte Carlo spread or a chip of your own, use the same functions in Python: `vlsr.ideas.circuits` and `vlsr.ideas.characterize`.

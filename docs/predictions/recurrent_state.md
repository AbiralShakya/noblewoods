# A recurrent state twice as wide: predictions (Dec 26, 2026, Pacific)

Written before each run it names. Analytical estimates by hand unless marked. `S_t = a_t S_(t-1) + b_t (v_t - a_t S_(t-1) k_t) k_t^T`, FP32.

## Part 1. Why the lanes gained 1.03 and the sum ports 1.61 with the 256 x 256 state

**Seen already** (simulation, 16 users, INT8, 4,096 tokens, analytic mapper): the eight points of base, ports, lanes and split at 128 and at 256, operation by operation.
At 128 the update is one operation, `state_fused`: 6.12 ms a step on the base, limited by the lanes. At 256 it is another one, `gdn_recurrent`: 71.1 ms, limited by the local SRAM's ports, with 23.9 ms on the lanes.

**Reason found by reading.** The builder fuses the update only if one whole head fits one region of the local SRAM (`recurrent_tile_capacity_bytes`, `workloads/builders.py`). A head of 256 x 256 FP32 with its q, k, v and output is
262,144 + 1,024 x 2 = 264,192 bytes. A region is 2 MiB / 8 = 262,144. It misses by 2,048 bytes, 0.8%, and falls back to six passes that each go through the ports: 6 x 128 MiB x 30 layers / 340 GB/s = 71 ms.
A value column never needs another column, so the update needs one column of 256 numbers and q and k at hand, 3 KiB, and not 256.

**Prediction, with the limit lifted and nothing else changed.** The update is then 4 times the 128 one: 24.5 ms on 1,024 lanes, 9.8 on 2,560; the bus takes 8.9. Taking 71.1 (or 35.5) off each step and putting that back:

| Tokens/s at 256 x 256 | base | ports | lanes, 2 MiB | split |
|---|---:|---:|---:|---:|
| Seen, six passes | 126.8 | 204.5 | 130.6 | 229.0 |
| **Predicted, fused** | **201** | **238** | **261** | **363** |
| Predicted, over its base | 1 | 1.18 | **1.30** | 1.80 |

So the order of ports and lanes turns round. Range: 5% each way.

## Part 2. Three ways to grow the state, on five machines

Qwen4-35B-A3B, 30 recurrent layers of 40, generating, INT8 weights, state FP32, 4,096 tokens, the update in one pass. **Seen already:** the released model at 16 users on the A100 (32.4 ms a step, its update 1.21 ms) and on the
base (53.3, 6.12), and on the H100 with six launches (28.7). Everything else below is by hand.

The owner's numbers check: 32 x 128 x 128 x 4 bytes = 2 MiB a user and layer, 960 MiB at 16 users, 1.875 GiB read and written a step; 8 MiB, 3.75 GiB and 7.5 GiB at 256 x 256. The released model has these states exactly. It differs in
its keys: 16 key heads, each shared by two states, so 33.7 M weights around a layer's state and not 42.1.

**The update.** One pass does 1 multiply and 3 multiply-adds a state cell on the vector lanes and moves 8 bytes a cell: `t = max(4 n / L, 8 n / B)`, `n` the cells of all users and layers, `L` lanes times clock, `B` the memory's rate.

| ms a step, 16 users: lanes / memory | 32 of 128 (released) | 32 of 256 | 16 of 256, or 64 of 128 |
|---|---:|---:|---:|
| A100, 9.7e12 and 1.75e12 B/s | 0.10 / **1.15** | 0.41 / **4.61** | 0.21 / **2.30** |
| H100, 33.5e12 and 2.98e12 | 0.03 / **0.68** | 0.12 / **2.70** | 0.06 / **1.35** |
| TPU v6e, 1.79e12 and 1.46e12 | 0.56 / **1.38** | 2.25 / **5.52** | 1.12 / **2.76** |
| Base, 0.170e12 and 0.90e12 (the bus from the controllers) | **5.92** / 2.24 | **23.7** / 8.95 | **11.8** / 4.47 |
| Split, 0.425e12 and 0.90e12 | **2.37** / 2.24 | **9.48** / 8.95 | **4.74** / 4.47 |

Add 0.09 ms for 30 launches on the GPUs. One and 64 users are 1/16 and 4 times this. I expect the engine within 10% of the longer one on every line, except at 1 user on the GPUs, where the launch (2.84 us) is as long as the bytes.

**The step**, 16 users, times the released model's tokens/s: the update's growth plus the four products around the state, twice as large with the same heads or twice the heads and unchanged at the same width.

| | 32 of 256 | 16 of 256 | 64 of 128 |
|---|---:|---:|---:|
| A100 | 0.85 | 0.97 | 0.91 |
| H100 | 0.89 | 0.98 | 0.93 |
| TPU v6e | 0.84 | 0.96 | 0.90 |
| Base | 0.67 | 0.90 | 0.79 |
| Split | 0.75 | 0.93 | 0.84 |

**So:** on GPUs and the TPU the lanes wait and the state is a memory cost; on the base it is a lane cost, 2.6 lanes' worth of time for one of memory; the split is balanced within 6% for any state, because both terms grow with the cells.

## Part 3. The length of context where grouped-query attention costs as much

16 heads of 256, 2 key-value heads: 2,048 bytes of cache a token of context, 27.3 M weights a layer. Where memory binds, `S* = (8 cells + (P_state - 27.3 M) / users) / 2,048`.

| Tokens | 32 of 128 | 32 of 256 | 16 of 256 | 64 of 128 |
|---|---:|---:|---:|---:|
| By bytes, many users | 2,048 | 8,192 | 4,096 | 4,096 |
| By bytes, 16 users | 2,250 | 9,400 | 4,300 | 5,300 |
| By bytes, 1 user | 5,200 | 27,700 | 7,200 | 23,700 |

On the base I expect about 800 tokens for the released state and on the split about 600, because there attention reads keys, values and scores 2.7 times through the ports of the local SRAM: a chip slow at both, slower at attention.

## Part 4. Machines that do not exist

- **Ten times the memory rate** (16 users, the update alone): TPU v6e 2.5 times faster, then its lanes bind. A100 and H100 1.4 to 2.2 times: the L2 binds, 7.2 and 7.9 TB/s. Base and split 1.0: the bus on the die and the lanes bind, not HBM.
- **The state in SRAM.** At 45 nm the engine charges 12.3 mm2 a MiB. One user's 60 MiB takes 735 mm2; 16 users' 960 MiB takes 11,800, fourteen dies. With 256 x 256, 2,940 mm2 for one user. It saves no time on the base. It can save the energy of 1.875 GiB a step.
- **Better software, the same machine.** The decay kept as one number beside the state takes a quarter of the lane work away. Reading the state at k and q together and writing it once in 16 steps takes the bytes from 8 to 4.7 a cell and
  leaves 3.2 operations: 1.65 times faster where memory binds, 1.24 on the base. No more is possible by software: the state has to be read once a token. A state half as wide at the same width saves 2.0 in both.

## Part 5. The prompt

Chunks of 64 tokens turn the update into matrix products, 3 multiply-adds a cell a token, and the state's bytes fall by 64. The state's part is then 8% of the layer's arithmetic, 13% at 256 x 256. One prompt of 4,096 tokens, times the released model's rate at 32 of 256:
base 0.87, split 0.80, GPUs and TPU 0.9 to 1.0. The A100's number is known to be too fast: its recurrence kernels are 42 to 56% under the measured time ([page](../results/recurrent_prefill_depth.md)).

## Part 6. The state in on-chip SRAM, simulated, and the state split over chips

Written after Parts 1 to 3 were scored and before any of these ran. 16 users, released state, 960 MiB; 1 GiB of SRAM at the rate the chip's SRAM has now. No such chip fits one die: at 45 nm it is fourteen.

| The update, ms a step | From HBM (seen) | From SRAM, predicted | Why |
|---|---:|---:|---|
| Base | 6.12 | 6.1 | the lanes |
| Split | 2.46 | **3.0, slower** | 512 ports of 8 bytes give 0.68 TB/s; the bus from HBM gives 0.90 |
| TPU v6e | 1.38 | 0.5 | the lanes |
| A100 | 1.21 | 0.6 | the L2's 7.2 TB/s, read and filled |

The whole step gains 0 to 3% on every machine. On our chips the energy of the update falls from 87 mJ to about 35 a step, 2% of what the step takes; the leakage of the larger SRAM is not counted in that.

**Split over N chips** by heads: the update falls as 1/N exactly, and one all-reduce a layer of 2,048 numbers a user is added. On A100s that all-reduce is measured in this repository at 6.94 + 6.76 us a peer before a byte moves.
At 2 chips the update of a layer saves half its time: 20 us for the released state at 16 users, 78 at 256 x 256, against 14 for the all-reduce, and 1.8 at one user. So the released state gains a little at 16 users, the larger one clearly, and at one user splitting loses.
At 8 chips the all-reduce takes 54 us and the released state's whole update 40: it loses.

## Part 7. Forward and backward

Before the run. One sequence of 4,096 tokens, BF16 weights, AdamW, A100 and H100 (the engine takes no training step of our own chips this way). Each product of a chunk has two factors with a gradient each, so the update takes 3 times its time in the prompt,
and so do the four products around the state. Without the optimizer the released model runs 0.82 to 0.86 times as fast with 32 states of 256 x 256, as in the prompt, and 0.98 to 1.02 with 16 of them: the cost of a larger state is the width that comes with it.

## Part 8. The better kernel, simulated

Before the run. The three ways to write the update as mixers of VLSR's own interface, in the 30 recurrent layers, released sizes, 16 users. The update alone, ms a step; `fused` is a control against the built-in layer. Pairs of the last inputs in FP32, window 16.

| | fused | decay beside the state | written once in 16, on the lanes | the write on the arrays |
|---|---:|---:|---:|---:|
| A100 | 1.2 | 1.2 | 0.73 | 0.73 |
| H100 | 0.76 | 0.76 | 0.46 | 0.46 |
| TPU v6e | 1.38 | 1.38 | 0.83 | 0.83 |
| Base | 6.1 | 4.5 | 4.9 | 3.4 to 3.8 |
| Split | 2.5 | 2.24 (the bus) | 2.0 | 1.35 to 1.5 |

The step gains 1 to 5% at most, for the update is 3 to 12% of it.

## Scored (Dec 26, 2026)

| | Said | Found |
|---|---|---|
| Part 1, fused, 16 users: base, ports, lanes, split | 201, 238, 261, 363 | 203, 241, 263, 365 |
| Part 2, the update at 16 users, equation against engine | within 10% | within 6%, but 13% on the H100 at 128 x 128 (the launch) |
| Part 2, tokens/s at 32 of 256: A100, H100, TPU, base, split | 0.85, 0.89, 0.84, 0.67, 0.75 | 0.86, 0.90, **0.90**, 0.68, 0.75 |
| Part 3, equal length at 16 users, 128 x 128: base, split | about 800, 600 | **3,400, 1,900**: missed, the products around the state were left out |
| Part 3, one user, 256 x 256, A100 | 27,700 | **60,000**: missed |
| Part 4, ten times the memory: TPU, A100, H100, ours | 2.5; 1.4 to 2.2; the same; 1.0 | 2.8; 1.9; 1.3; 1.0 |
| Part 5, a prompt at 32 of 256: base, split, GPUs and TPU | 0.87, 0.80, 0.9 to 1.0 | **0.75, 0.75, 0.82, 0.84, 0.67**: missed, the products take more of a prompt than said |
| Part 6, the update from SRAM: split, base, A100, TPU | 3.0, 6.1, 0.6, 0.5 ms | 2.97, 6.12, **0.37**, not answered: the TPU's file never keeps a state on the chip |
| Part 7, forward and backward at 32 of 256: A100, H100 | 0.82 to 0.86 | 0.83, 0.87 |
| Part 8, write on the arrays: base, split, A100, H100, TPU | 3.4 to 3.8, 1.35 to 1.5, 0.73, 0.46, 0.83 ms | **4.5, 2.1**, 0.82, 0.55, **1.24**. The mixer's convolution and norms, 0.5 ms on the base, are inside these; the arrays' write waits for the lanes |

Two counts were changed after Part 8 was first run: the rescaling at each write was added, 1/16 operation a cell, against us.

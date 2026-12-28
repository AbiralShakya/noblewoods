# A recurrent state twice as wide: what is intrinsic, and what belongs to the machine

26 December 2026. Qwen4-35B-A3B: 30 Gated DeltaNet layers and 10 of attention, INT8 weights, state in FP32. The two 45 nm chips are designs nobody built: Base is `nw45_vlsr_realistic`, Split the best of [fixed_area.md](../results/fixed_area.md).
**Times and energies are simulations with the analytic mapper unless marked.** Predictions were committed first: [recurrent_state.md](../predictions/recurrent_state.md). Nothing is said about how well a model learns.

$$S_t = a_t S_{t-1} + b_t\,(v_t - a_t S_{t-1} k_t)\,k_t^{\top}, \qquad t_{\text{update}} = \max\left(\frac{4\,n}{L},\ \frac{8\,n}{B}\right)$$

`n` is the cells of all users, heads and layers, `L` the vector lanes times their clock, `B` the memory's rate. Today's kernel does 4 lane operations a cell (decay, read at k, write, read at q) and moves 8 bytes.
For 16 users, 32 heads of 256 x 256 and 30 layers `n` is 1.007e9. On Base that is max(4.03e9 / 0.170e12, 8.05e9 / 0.90e12) = max(**23.7**, 8.9) ms; simulated, 24.1. On an A100 it is max(0.4, **4.6**); simulated, 4.7.

## Answer

**Intrinsic:** one read of 4 bytes for each cell and generated token, since the output depends on every cell, and 3 multiply-adds, the fewest of any form we know. The state is 2 MiB a user and layer at 128 x 128, 60 MiB a user; 8 and 240 at 256 x 256.
**The machine's or the kernel's:** the fourth operation, the 4 bytes written back, where the state lies, and which term binds. GPUs and the TPU wait for memory, our chips for lanes. **The turn is at half a lane operation a byte**: Base does 0.19, Split 0.47, TPU v6e 1.2, A100 5.6, H100 11.

![Cost of a state cell against the machine's balance](../figures/recurrent_state_balance.svg)

<!-- table:machines -->

| 16 users | The update waits for | Update, ms a step: equation | simulated | Its share of the step | Tokens/s, 32 of 256 | 16 of 256 | 64 of 128 | Better kernel at 256, tokens/s | Attention as dear at, tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A100 | memory | 1.15, 4.6 | 1.21, 4.7 | 4%, 13% | x 0.86 | x 0.97 | x 0.92 | x 1.06 | 2,493, 11,515 |
| H100 | memory | 0.68, 2.7 | 0.76, 2.8 | 3%, 11% | x 0.88 | x 0.97 | x 0.93 | x 1.05 | 1,892, 9,459 |
| TPU v6e | memory | 1.38, 5.5 | 1.38, 5.5 | 3%, 10% | x 0.90 | x 0.97 | x 0.95 | x 1.06 | 1,532, 6,761 |
| Base, 45 nm | lanes | 5.92, 23.7 | 6.12, 24.1 | 11%, 31% | x 0.68 | x 0.90 | x 0.80 | x 1.13 | 3,368, 14,028 |
| Split, 45 nm | lanes | 2.37, 9.5 | 2.46, 9.6 | 7%, 22% | x 0.75 | x 0.93 | x 0.84 | x 1.06 | 1,911, 8,223 |

<!-- end -->

Generating at 4,096 tokens of context; tokens/s against the released 32 heads of 128 x 128. The last column's attention has 16 heads of 256 and 2 key-value heads. Pairs are 128 x 128, then 256 x 256.
At 256 x 256 the update's share of the step runs from 2% (GPUs), 13% (Base) and 7% (Split) with one user to 15 to 24, 35 and 27% with 64. It takes 5 to 12% of the step's energy, and 1 to 4% at 128 x 128.

**The width costs, more than the state.** With the same heads the state is 4 times as large and the four products around it, on the matrix units, twice. With half the heads, at the same width, the state is twice as large and the products stay: 2 to 10% of the tokens/s and not 10 to 32%. (32 key heads where the model has 16 cost 1 to 4%.)
In a prompt or in training, chunks of 64 tokens turn the update into matrix products and the state is nearly free: at 256 x 256 a prompt runs at 0.67 to 0.84 of the rate with 32 heads and 0.98 to 1.01 with 16; forward and backward on the GPUs at 0.83 to 0.87, and 1.00.

## Kernel, model, machine

1. **One kernel, not six launches.** The launches cost 14 us a layer. The bytes cost more: once a layer's state outgrows the on-chip SRAM, each launch moves it again, 32 bytes a cell. On an H100 that is past 25 users at 128 x 128 and 6 at 256 x 256. One kernel then gives 1.28 times the tokens/s at 16 users and 1.46 at 64 (256 x 256).
2. **The algebra.** Keep the decays' product as one number beside the state: the fourth operation goes. Read at k and q together, keep the last 16 pairs, write once in 16 steps: 4.5 bytes a cell, and a write that is a matrix product of inner size 16. (Written each step it has inner size 1 and fills one of an array's 64 rows.)
   Deferring the write is [ReplaySSM](https://arxiv.org/abs/2610.13778), and vLLM has it. It rebuilds the state on the matrix units each step, which suits a GPU and [slows our chips](../OPEN_MIXERS.md); here the pairs are added to the two reads instead.
   The update gets 1.7 times faster on the GPUs and the TPU, 1.6 on Base, 1.3 on Split; "Better kernel" in the table is the whole step. The outputs agree, in FP32 too (tested); with the write's inputs in BF16, as the arrays take them, untested.
3. **The model.** Half the side at the same width halves cells, bytes and operations. **So a state smaller by more than 1.7 times where memory binds, or 1.6 on Base, is worth more than the best kernel.** From 32 to 16 heads of 256, Base gains 1.33 times and the kernel gives 1.13; on an A100 1.12 and 1.06.

**The machine that removes the term, and its price:**

- **Lanes, 45 nm.** Lanes that keep up with the bus take the update from 6.1 to about 2.5 ms, as Split's do. That is 2,700 lanes, 181 mm2 where Base has 68. With the decay kept apart it is 2,030 and 136: the algebra is worth 45 mm2 (estimates).
- **Ten times the memory rate.** The TPU's update gets 2.8 times faster, then its lanes bind. The A100's gets 2 and the H100's 1.3, then the L2 binds. Ours gain nothing.
- **The state in SRAM, 45 nm.** 12.3 mm2 a MiB (estimate): 735 mm2 for one user, 2,940 at 256 x 256, fourteen dies for 16 users. Base gains no time. **Split gets 1.2 times slower**: its SRAM's ports give 0.68 TB/s and the bus from HBM 0.90. The update's energy falls from 87 to 31 mJ of 2,257 a step, the larger SRAM's leakage not counted.
  Today's SRAM holds no user's state on Base or the GPUs, and two on the TPU.
- **N chips.** The update falls as 1/N and an all-reduce a layer is added: 14 us on two A100s, 28 on four. At 128 x 128 and 16 users two pay and four tie; with one user it never pays. Eight were not simulated.

**Against attention** with one user the products' weights decide the length: 5,400 tokens at 128 x 128 and 60,000 at 256 x 256 on an A100, 1,600 and 8,800 on Split.

## How far off this may be

- **Generating, many users.** [vLLM published](https://github.com/vllm-project/vllm/pull/62004) this layer (32 heads of 128 x 128, Qwen3.5-4B, H100), which we read after predicting and fitted to nothing. Writing once in 16 steps speeds the update 1.66 to 1.68 times at 128 to 512 users; the engine says 1.72 to 1.78. The whole step gains 1.21, 1.27, 1.30; the engine says 1.20, 1.27, 1.31. By bytes the best window is 16; of 8, 16 and 32 they measured 16 best.
- **Generating, few users: too fast.** The same kernel reaches 9% of the H100's memory rate with one user, 35% with 8 and 71% with 32; the engine says 30, 71 and 84. So the GPU's update at 128 x 128 takes about 3 times what is said here with one user and 1.2 to 2 times with 16, where it is 1 to 4% of the step. At 128 users the two are within 4%.
- Our own: 1.43 ms a step for Qwen3.5-2B's update on an A100 at 64 users, where the engine says 1.44; on a B300 at 32 and 128 users it is 32% and 13% too fast ([page](../results/b300_launch_run.md)). The equation shares the engine's rates, so their agreement proves nothing about silicon.
- **Prompts** on an A100 are 42 to 56% too fast in these kernels, whose chunks run one after another ([page](../results/recurrent_prefill_depth.md)). Take prompt and training ratios as directions. Nothing of 256 x 256, no TPU and no chip of ours was measured.
- **Our predictions missed** the attention lengths on our chips by 3 to 4 times, prompts by up to 0.25 and the TPU by 0.06 of the rate; the rest came within 0.03 ([scored](../predictions/recurrent_state.md)).

**The tool first called this idea 1.6 times slower than it is on Base**, and said it wanted SRAM ports where it wants lanes: a planner's limit, missed by 2,048 of 262,144 bytes. Mended. What else it did not let us ask: [recurrent_state_gaps.md](recurrent_state_gaps.md).

`python repro/recurrent_state/recurrent_state_study.py price main written` simulates, `tables` writes the table and the figure, `pytest tests/test_recurrent_state_study.py` checks them.

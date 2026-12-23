# GPU attention as a schedule of units (Dec 22 2026)

An option, off by default. It times attention over whole prompts, forward and backward, from the tile loop of the published kernels: which unit each step needs, what it waits for, and what may overlap.
Files: `examples/systems/calibrated/{a100,h100,b200}_flash_attention.yaml`. Code: `vlsr/gpu_attention_schedule.py`. Predictions: `docs/predictions/gpu_attention_schedule.md`.

```bash
python repro/gpu_and_mixers/schedule_score.py --fit        # every number below, in seconds
vlsr run --hw examples/systems/calibrated/h100_flash_attention.yaml --model llama3_1_8b --phase prefill --batch 1 --seq 8192 \
     --mapper analytic --build sampling_implementation=gumbel_max      # a minute; the report's notes give each unit's busy share
```

## Scores

Error is predicted time / measured time - 1. "Before" is the preset with the option off, on the causal points it was run on. "After" leaves out the three fitted points.

| | Before: median, worst | After: median, worst | Named limit, long prompts |
|---|---|---|---|
| A100, FlashAttention-2 forward | 12%, +49% (12 causal points) | 4%, +13% (24 points) | tensor cores, taking turns with exponentials |
| H100, FlashAttention-3 forward | 52%, +98% (18 causal) | 5%, **-28%** (32) | the same |
| B200, FlashAttention-4 forward | 132%, +220% (3 causal) | **22%, -31%** (12) | tensor cores 93 to 96% busy, exponentials 77 to 81% |
| B200, FlashAttention-4 backward, blind | not run | **36%, -58%** (12) | shared memory, as the paper says |

128-wide heads, causal, TFLOP/s:

| | Published | Before | After |
|---|---:|---:|---:|
| A100, 16,384 tokens | 197 | 185 | 223 |
| H100, 1,024 | 423 | 268 | 435 |
| H100, 16,384 | 616 | 385 | 590 |
| B200, 1,024 | 744 | 551 | 1,081 |
| B200, 32,768 | 1,576 | 492 | 2,020 |

The B200 was three times too slow and is now a fifth to a third too fast. That is the miss predicted in advance (20 to 25%). It is not fixed.

## The model

A block is 128 query rows by `N` keys. On one processor, with head width `d`, `P` dense multiply-adds a clock and measured efficiency `eta`:

$$t_{\text{tensor}} = \frac{2 \cdot 128\,N d}{\eta P}, \qquad t_{\exp} = \frac{128\,N}{16}, \qquad t_{\text{smem}} = \frac{\text{operand bytes read}}{128}.$$

- **A100 and H100.** The tensor cores accumulate in registers and block on writing them ([FlashAttention-4](https://arxiv.org/abs/2603.05451), section 2.2). We read that as: tensor cores and exponentials take turns, and single-precision
  work hides behind them. FlashAttention-3's ping-pong then costs `t_tensor + t_exp` a block.
- **B200.** Accumulators live in tensor memory, so all units overlap. Two query tiles alternate, and each runs `Q K^T`, load, maximum, exponentials, sum and store, `P V` in order.
- **Backward.** Five products and two element-wise steps in the order of the paper's Figure 2 and section 3.2.3.
- **Starting a block of rows** costs 3,440 cycles, the one fitted constant: H100, 128-wide heads, no mask, lengths 512, 2,048 and 8,192. The A100 and B200 use the same number.

**The H100 reading is an inference.** It was chosen after seeing that 1,408 + 704 cycles give 659 TFLOP/s where the ablation measured 661. FlashAttention-3 does overlap softmax with products. That the total equals the plain
sum may hide other costs of the same size. The other H100 curves and the A100 test the rule, not the reason.

## Where each constant comes from

| Constant | Value | Source |
|---|---|---|
| Tensor efficiency | H100 0.976, B200 0.990, A100 1.0 | [Shape microbenchmarks](https://icavan.github.io/random-notes/BLACKWELL_HOPPER_MMA_SHAPE_MICROBENCHMARKS/) on an H200 and a B200. None found for the A100 |
| Exponentials, shared memory | 16 a clock, 128 B a clock | FlashAttention-4, section 2.2 |
| Tensor memory | 1,024 B a clock | [arXiv:2612.19167](https://arxiv.org/abs/2612.19167): 256 B for each of four sub-partitions |
| Single precision, maximum | the presets | CUDA programming guide |
| Block sizes, warpgroups, steps for each score | by head width | [flash-attention](https://github.com/Dao-AILab/flash-attention) source |
| Exponentials done in software on the B200 | 18.75%, 12.5% causal | the same, `cute/config.py` and `softmax.py` |

Format conversion of `P` is not charged. The programming guide lists 16 results a clock, which equals the exponential time. Charged one after the other it would hold the B200 below 1,125 TFLOP/s, and 1,613 is measured.

## What is wrong or unknown

- **B200 forward, 22% too fast.** The schedule leaves the tensor cores 4 to 7% idle. The paper reports 71% of peak. Barriers, register pressure and clocks under load are not modelled, and we have no published number for them.
- **B200 backward, 31 to 58% too fast.** Worst for short prompts. Each block of keys also reduces gradients into global memory with atomics, and that is not modelled.
- **256-wide heads at 512 tokens on the H100, 19 to 28% too fast.** The start of a block probably grows with head width. Fitting that would need a second constant.
- **H100 ablation.** Without pipelining we say 628 and the paper 582; with it 638 against 661. The model does not separate the two kernels.
- **B200 power.** The preset's energies were derived with each unit alone drawing the whole budget. Overlapping units then exceed it, and the engine throttles 2,020 to 639 TFLOP/s. Use `exclude_terms: [power_limit]` for time. Do not use this file for energy.
- Heads of 64, 128 and 256 on the H100, 64 and 128 on the A100, and 128 on the B200 are covered. Other widths keep the default model, with a note in the report. Decode is not affected.

## A bug found on the way

The first version matched the B200 within 7%. It made both query tiles wait for each other after every block, which the kernels do not do. Removing that wait gave the 22% above. The better score was from a mistake.

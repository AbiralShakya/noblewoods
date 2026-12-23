# The depth of a recurrent prefill (Dec 22 2026)

VLSR prices a Gated DeltaNet prompt on the A100 with recurrence kernels about 56% faster than measured. One cause is now an option, off by default. It explains about a quarter of the gap.

```bash
vlsr run --hw examples/systems/calibrated/a100_recurrent_prefill.yaml --model qwen3_5_2b --phase prefill --batch 1 --seq 8192 \
     --launch-mode graph --build gdn_chunk_size=64 --build sampling_implementation=gumbel_max
```

## The term

A prompt is cut into chunks of 64 tokens. The state kernel that flash-linear-attention releases
([`chunk_gated_delta_rule_fwd_kernel_h`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py)) starts one program per user, head and slice of the value. Each program walks the
chunks **in order**, since a chunk needs the state the last one left. So for `S` tokens

$$t_{\text{loop}} \ge \lceil S / 64 \rceil \; t_{\text{chunk}},$$

however many processors are idle. With one user and 16 heads there are about 32 programs for 108 processors. The engine had only bytes and arithmetic, and no such bound.

`t_chunk` is 1.87 us, measured in our own profile at 8,192 tokens. It is not derived. At 16,384 tokens the same kernel gave 1.85. As a sense check, the two products of a chunk take 0.73 us at peak, and six memory round trips of 206 ns
one after another would add 1.23, for 1.96 in all.

## What changes

One recurrent layer of Qwen3.5-2B, in us:

| Prompts x tokens | State loop, before | State loop, after | All recurrence kernels, before | After |
|---|---:|---:|---:|---:|
| 1 x 8,192 | 33 | 239 | 631 | 837 |
| 1 x 16,384 | 61 | 479 | 1,229 | 1,647 |
| 4 x 8,192 | 116 | 239 | 2,425 | 2,549 |
| 64 x 2,048 | 454 | 454 | 9,836 | 9,836 |

The table counts the convolution, the norms and the chunk kernels. If the 56% refers to the same set, the measured layer takes about 1,430 us, and the error falls from **-56% to about -42%**.

## Still unexplained: about three quarters

- About 600 us a layer at 8,192 tokens. We do not know which kernels hold it. The run recorded each kernel's time, and that file is not in the repository. It would settle this first.
- Not the bytes, as far as we can count: the engine already moves about 5,100 B for each head and token through these kernels. We count about 4,400 from the released code.
- Candidates, none tested: the triangular inverse is built by three small-tile kernels, short chunks may not reach the stream rate, and PyTorch runs the short convolution as its own kernel.
- **The test that separates depth from the rest:** four prompts instead of one. If depth binds, the state kernel's time does not move. Without the term VLSR says it grows 3.5 times.
- Only the A100 with heads of 128 x 128 has a measured `t_chunk`. Mamba-2's state kernel has the same loop and no measurement here, so it has no term.

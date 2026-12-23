# Adding a token mixer

A **token mixer** is the part of a layer that carries information between tokens: attention, or a recurrence such as Mamba-2. VLSR has six built in. Any other is one Python function.

## One function, four verbs

```python
# my_mixers.py
from workloads.open_mixer import mixer

@mixer
def tiny_rnn(m, x, heads, width):
    v = m.linear("v", x, 2 * heads * width)                      # weights: d x (2 heads width)
    s = m.state("s", heads * width * width)                      # values kept for every user, read and written each step
    m.elements("update", (heads * width, width), reads=[v], state=[s], mul=heads * width**2, fma=2 * heads * width**2)
    m.out(v, heads * width)                                      # weights: (heads width) x d
```

```json
"vlsr_swap": {"mixer": {"type": "tiny_rnn", "heads": 16, "width": 128}}
```

```bash
vlsr run --mixers my_mixers.py --hw nvidia_h100_sxm --model my_config.json --phase decode --batch 128 --seq 4096 \
     --launch-mode graph --build sampling_implementation=gumbel_max
vlsr roofline my_config.json examples/chips/nw45_vlsr.yaml --mixers my_mixers.py --batch 16
```

**Every count is for one token of one user.** The function never sees the batch, the chip or the format.

| Verb | What it costs |
|---|---|
| `m.linear(name, x, cols, k=d)`, `m.out(x, k)` | A product with stored weights. Adds `k x cols` parameters. The weights are read once a step for all users |
| `m.product(name, m, n, k, count)` | A product of two activations, on the matrix units |
| `m.elements(name, (rows, row length), **ops)` | Element operations by kind: `fma add mul exp div rsqrt compare reduce convert rotate` |
| `m.state(name, elements, reads=1, writes=1)`, `m.cache(name, width, read=None)` | What each user keeps: a fixed state, or `width` values for each token of context |

`reads=` names activations and `state=` names kept tensors. Each kept tensor moves once a step, in the first operation that names it. `m.d` is the model width and `m.context` the tokens of context.

Check your counts by hand before pricing anything:

```python
from workloads.open_mixer import count
c = count("tiny_rnn", heads=16, width=128)
c.params, c.flops, c.element_ops, c.kept_bytes_moved
```

**Limits.** Decode only, one token a user, one chip, no backward pass; anything else is refused. All that lies between the projections is one fused kernel, so on a GPU the hardware file's fusion patterns should list `open_core`.
Products whose scores do not fit beside the arrays are priced too slowly on our chips, since only built-in attention has the overlapped plan. So do not price a new attention this way there.
`--mixers` runs the file as code. Load only files you trust.

## Shipped this way

`workloads/mixers.py`:

- **`mamba3`** (`heads, width, state, rank, products`), from the released decode kernel. One step uses this token's B and X and the last one's, so a state cell takes 1 multiply and `3 x rank` multiply-adds, on the
  single-precision units. `products: matrix` moves them to the matrix units.
- **`rwkv7`** (`heads, width, lora`), from the paper's equations. Token shift and group norm are left out.

## ReplaySSM

[ReplaySSM](https://arxiv.org/abs/2610.13778) stops recurrent layers writing their state back every step. A buffer keeps the last inputs, and the state is written once a window. Off by default:

```bash
vlsr run ... --build recurrent_replay_window=16 --build gdn_fused_decode=true        # GPUs
```

```yaml
choices: {recurrent_replay_window: 16, recurrent_replay_products: matrix}            # a chip spec; products default to vector
```

It covers Mamba-2, Gated DeltaNet and Kimi Delta Attention in decode. A step stands for the average of a window. The two families differ:

- **Mamba-2** reads its output from the old state and the buffer. The outer products move to the write.
- **Gated DeltaNet** needs the state at two vectors, so it rebuilds the state every step: about `window / 2` more multiply-adds a cell.

## What they give

State kernels, one layer 2,048 wide, 128 users, fp32 state, in us. `python repro/gpu_and_mixers/engine_mixers.py`. The `nw45_vlsr` column is modelled; no such chip exists.

| | H100 | nw45_vlsr | Published, H100 |
|---|---:|---:|---|
| Mamba-2 | 179 | 627 | |
| with ReplaySSM, window 16 | 100 (1.80 times faster) | 479; 325 with matrix products | kernels 1.43 to 1.84 times faster |
| Gated DeltaNet | 86 | 426 | |
| with ReplaySSM, window 16 | 49 (1.77 times faster) | **1,124, slower**; 759 with matrix products | the same range |
| Mamba-3, rank 1 | 184 | 879 | 0.399 ms, whole mixer |
| Mamba-3, rank 4 | 207 (+12%) | 2,842; 1,609 with matrix products | 0.431 ms (+8%) |
| RWKV-7 (state a quarter the size) | 43 | 270 | |

- **VLSR's H100 kernels are about half the published time** for Mamba-3 (202 us for the mixer against 399). The ratios hold better than the times.
- **ReplaySSM helps Gated DeltaNet on a GPU and hurts it on a chip with few vector lanes.** The GPU waits for bytes and has arithmetic to spare. `nw45_vlsr` waits for the lanes.
- **Mamba-3's rank is nearly free on the GPU and not on `nw45_vlsr`.** On its arrays rank 1 and rank 4 take the same time (1,235 us for the products), because an inner size of 8 or less fills a small part of 64 rows.
- Predictions and misses: `docs/predictions/open_mixers.md`. I expected Gated DeltaNet with matrix products to gain on `nw45_vlsr`. It loses 1.8 times. I expected rank 4 within 5% on the H100. It is 12%.

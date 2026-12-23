# The architecture view's data: a model on a chip, operation by operation

`vlsr/stack/point.py` answers it. Ask with `"architecture": true`; the answer keeps every field it had and gains `architecture`. Nothing changes without the key.

```bash
echo '{"chip": "nvidia_b200", "spec": "", "model": "kimi_k3_1_pro", "phase": "decode", "batch": 16, "context": 4096,
       "architecture": true, "formats": "native"}' | python -m vlsr.stack.point
```

| request key | meaning |
|---|---|
| `spec` or `chip` | a chip file's text, or a hardware preset's name (`nvidia_b200`, `nvidia_a100_sxm4_80gb`) |
| `phase` | `decode`, `prefill`, `train_fwd`, `train_bwd`, or `train`: forward, backward and optimizer in one answer. Ask for `train` to see what is kept for the backward pass: one pass alone cannot say |
| `formats` | absent: the chip's own (INT8 on our chips, BF16 for training). `released`: each tensor as the checkpoint stores it, narrow weights widened as the reference code does. `native`: the same storage, MXFP4 weights multiplied as they are, on chips that can |
| `optimizer` | with a training phase: `adamw` (default), `muon`, `sgdm`, `lion` |
| `recompute` | `layers`, with `train`: keep each layer's input only and run its forward operations again before its backward pass |
| `lookup` | `host` or `nvme`: n-gram lookup tables outside the chip, as servers keep them. The answer gains `lookup`: each read's bytes, when it arrives, when its layer needs it, and what was waited |
| `host_link` | `{"bytes_per_s": 31.5e9}` for a chip whose host link no preset states. Without one, `lookup` is refused there and the reason says what link the step needs |
| `chips`, `strategy`, `group`, `stages` | adds `split`: each chip's own share simulated, with its bytes and links. `ep`, `ep_tp`, `pp_ep_tp`, `tp`, `pp`, `dp` |

Our chips have no circuit that widens FP8 or MXFP4 to BF16. A `released` request there is refused, and the reason names the missing conversion; leave `formats` out to run the model in INT8.

## `architecture`

| field | what it holds |
|---|---|
| `layers` | one row a layer run, in order: `layer`, `pass` (a looped model runs a layer twice), `kind` |
| `layer_kinds` | one entry a distinct layer: `mixer` and `feed_forward` (label and `[name, value]` rows), `runs`, `operations` (indices into `operations`), `time_s`, `energy_j`, `waited_on_s`, `bytes_by_level`, `time_s_by_direction`. `family` groups kinds that differ only in how many earlier blocks they read |
| `outside_layers` | `before` (embedding), `after` (final norm, head, loss), `sampling` (totals only) |
| `operations` | the table below. Equal rows are stored once |
| `memory` | `needed_bytes`, `capacity_bytes`, `held_bytes` by class, `weights` by component and format, `fits`. When the model does not fit, `enlarged` is true and `note` says so. **Show the note**: the numbers are then those of the same chip with enough memory |
| `memory.by_component` | what fills the memory, biggest first: `name`, `component`, `class`, `format`, `bytes`, `place` (`chip` or `host`) |
| `memory.options` | choices that would shrink it, those that fit first: `what`, `ask` (the request keys), `needed_bytes`, `saves_bytes`, `fits`, `cost`, and its own `by_component`. `memory.advice` says it in words when the step does not fit |
| `lookup` | with `lookup` asked: `link`, `reads` (`window_s`, `arrives_s`, `waited_s`, `bytes`, `energy_j`), `waited_s`, `off_chip_bytes`. The wait is an operation of the layer, `ple.host_read` |
| `formats` | `choice`, one format a role, `stored` (share of weight bytes by format), `products` (share of FLOP by format) |
| `simulated_layers` | which layer runs the engine priced; the others are copies |
| `activations_kept_bytes`, `activations_peak` | training: all activations the backward pass reads, and the most alive at once (gradients of activations among them) with the operation where that is |

Times over the kernels of all layers and of `outside_layers` add to `step_time_s`. Energies add to the part that kernels own: leakage and clocks are the rest of `step_energy_j`.

## One operation

| field | meaning |
|---|---|
| `name`, `does` | the engine's name and one plain sentence |
| `direction`, `forward_op`, `part`, `formula` | `forward`, `backward` or `optimizer`; the forward operation behind a backward one; which gradient it is (`dx` input, `dw` weight, `d0` and `d1` the factors of a product of two activations, `recompute`, `accumulate`, `scatter`, `bwd` an elementwise derivative) |
| `m`, `k`, `n`, `copies` | the product is `copies` times (m x k) times (k x n). For element work: m rows of n. `element_ops` counts them by class |
| `inputs`, `outputs` | tensor, class, bytes, format, and `from` or `to`: another operation of this layer by name, of another layer as `L12.name`, or `weights`, `cache`, `state`, `the previous layer` |
| `weight_bytes`, `weight_format` | the weights it uses. Chosen experts are read by `experts.select`; the products name the same bytes and do not read them again |
| `activations_kept`, `activations_released` | what this forward operation leaves for the backward pass, how many bytes and `until` which operation; and what is free once this backward operation is done |
| `price` | null, or the kernel that ran it |

`price.kernels` names the kernel. Operations that run as one kernel share it: `shared_by` lists them and the numbers are the kernel's, so **add over kernels, not operations**.
`terms_s` is the time each boundary or unit would need alone and `waited_on` the slowest one. In `boundaries`, `seconds` is that same time;
`kernel_bytes`, `kernel_read_bytes` and `kernel_write_bytes` are what the kernel moved, tiling included; `read_bytes` and `write_bytes` are the least this operation must move.

## Example 1: Qwen3-8B on `nw45_vlsr`, decode, 16 sequences of 4,096 tokens

22.14 ms a step, 2.47 J, one kind of layer, 36 times. `q_proj`, numbers rounded, zero rows left out:

```json
{"name": "q_proj", "does": "makes the queries", "direction": "forward", "forward_op": null, "kind": "matmul",
 "m": 16, "k": 4096, "n": 4096, "copies": 1, "flops": 536.9e6, "format": "int8",
 "inputs": [{"tensor": "attn.q_proj", "class": "weight", "bytes": 16.78e6, "format": "int8", "from": "weights"},
            {"tensor": "buf.block_in", "class": "activation", "bytes": 65536, "format": "int8", "from": "input_norm"}],
 "outputs": [{"tensor": "buf.attn_q", "class": "activation", "bytes": 65536, "format": "int8", "to": ["qk_norm"]}],
 "weight_bytes": 16.78e6, "weight_format": "int8",
 "price": {"kernels": ["q_proj"], "shared_by": [], "units": ["mxu"], "time_s": 26.13e-6, "waited_on": "compute:mxu",
           "terms_s": {"compute:mxu": 26.10e-6, "memory:sram": 18.46e-6, "link:logic_controller_to_bank": 5.14e-6, "memory:hbm": 4.55e-6,
                       "link:hbm_attachment": 4.10e-6, "logic_ingress:mxu": 3.90e-6},
           "boundaries": {"memory:hbm": {"seconds": 4.55e-6, "kernel_bytes": 16.78e6, "read_bytes": 16.78e6}, "...": "one row a boundary"},
           "energy_j": 0.93e-3, "energy_by_component_j": {"memory:hbm": 0.38e-3, "compute:mxu": 0.32e-3, "memory:sram": 0.13e-3, "...": 0}},
 "activations_kept": [], "activations_released": []}
```

By hand: 4,096 x 4,096 weights at one byte are 16.78 MB; 2 x 16 x 4,096 x 4,096 is 536.9 MFLOP. The 16 rows fill a quarter of a 64-row array, so the arrays bind and not HBM.
`qk` in the same layer reads 134.2 MB of cache (16 sequences x 4,096 keys x 8 heads x 128 x 2 bytes) and shares the kernel `attention` with the cast, the softmax and `pv`: 227 us for the four.

## Example 2: Kimi-K3.1-Pro on a B200, decode, 16 sequences, `formats: native`

`memory`: 1,570.1 GB needed, 193.3 there, `enlarged: true`. 93 layers of 26 kinds in 3 families: Kimi Delta Attention with one dense layer or with experts, and sparse latent attention with experts.
The other kinds differ in how many saved blocks the layer reads. `formats.stored` is 93% MXFP4 and 7% BF16. One of an expert layer's operations:

```json
{"name": "experts.gate_up.rest", "does": "widens each token copy with its expert's matrix", "direction": "forward",
 "m": 1, "k": 3584, "n": 6144, "copies": 192, "flops": 8.456e9, "format": "mxfp8",
 "inputs": [{"tensor": "moe.experts.gate_up", "class": "weight", "bytes": 2.25e9, "format": "mxfp4", "from": "weights"},
            {"tensor": "buf.moe_permuted", "class": "activation", "bytes": 1.376e6, "format": "bf16", "from": "moe_permute"}],
 "outputs": [{"tensor": "buf.moe_up", "class": "activation", "bytes": 2.359e6, "format": "bf16", "to": ["experts.act"]}],
 "weight_bytes": 2.25e9, "weight_format": "mxfp4",
 "price": {"kernels": ["experts.gate_up.rest"], "units": ["sm_tensor"], "time_s": 247e-6, "waited_on": "compute:sm_tensor",
           "terms_s": {"compute:sm_tensor": 247e-6, "memory:hbm": 0.56e-6}, "energy_j": 1.64e-3}}
```

16 tokens choose 16 of 896 experts each: 256 copies land on 224 experts, 192 of them alone. The tensor core takes 128 rows at a time, so a product with `m` = 1 uses 1/128 of it. That is why the
arrays bind at 8 GFLOP. The 3.94 GB of weights cross HBM in `experts.select`, 589 us.

## Example 3: a backward pass, Qwen3-8B on `nw45_vlsr`, `phase: train`, one sequence of 1,024 tokens

7.22 s a step in BF16 with FP32 master weights. It needs 159.9 GB (`enlarged`). A layer takes 61 ms forward, 83 ms backward and 37 ms in AdamW. `q_proj` causes four operations:

| operation | m x k x n | reads | writes | time |
|---|---|---|---|---|
| `q_proj` | 1,024 x 4,096 x 4,096 | X 8.4 MB, W 33.6 MB | Y 8.4 MB | 3.29 ms |
| `q_proj.bwd_dx`: dX = dY W^T | 1,024 x 4,096 x 4,096 | dY 8.4 MB, W 33.6 MB | dX 8.4 MB | 3.29 ms |
| `q_proj.bwd_dw`: dW = X^T dY | 4,096 x 1,024 x 4,096 | X 8.4 MB, dY 8.4 MB | dW 67.1 MB (FP32) | 3.30 ms |
| `opt.attn.q_proj.adamw` | 4,096 rows of 4,096 | weight, two moments, gradient: 268 MB | 235 MB | 3.19 ms |

```json
{"name": "q_proj.bwd_dw", "does": "gradient of the weights of q_proj", "direction": "backward", "forward_op": "q_proj", "part": "dw", "formula": "dW = X^T dY",
 "m": 4096, "k": 1024, "n": 4096, "copies": 1, "flops": 34.36e9, "format": "bf16",
 "inputs": [{"tensor": "block_in", "class": "activation", "bytes": 8.389e6, "format": "bf16", "from": "input_norm"},
            {"tensor": "grad.L0.attn_q", "class": "activation", "bytes": 8.389e6, "format": "bf16", "from": "qk_norm.bwd"}],
 "outputs": [{"tensor": "attn.q_proj.grad", "class": "gradient", "bytes": 67.11e6, "format": "fp32", "to": ["opt.attn.q_proj.adamw"]}],
 "activations_released": [{"tensor": "block_in", "bytes": 8.389e6, "format": "bf16"}]}
```

`block_in` is the input of all three projections, so it is kept once, by `input_norm`, `until` the last of them has its weight gradient.

## Limits

- A copied layer's price is that of its simulated twin. Against every layer simulated, steps differ by less than 0.1% in time and 0.4% in energy (`tests/test_architecture_view.py`; predictions are in [big_models.md](../predictions/big_models.md)).
- `released` and `native` run on GPUs. Our chips run INT8, or BF16 when training.
- An elementwise backward operation without a derivation of its own is charged twice the forward's element work (`workloads/builders.py`, `_BWD_VECTOR_FACTOR`).

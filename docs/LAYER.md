# On which chips does your layer win?

`vlsr layer` reads a layer you wrote in PyTorch, counts its operations and the bytes of weights and state it moves, and says on which chips, contexts and numbers of users it beats another layer. It needs PyTorch, and neither
weights nor a GPU. It counts. It does not time, unless you ask.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
vlsr layer mla --against gqa                                 # four layers ship: gqa, mla, gdn and mamba2 (examples/layers)
vlsr layer my_layer.py:MyMixer --set heads=16 --users 16 --context 32768
```

## What the layer looks like

```python
class MyMixer(torch.nn.Module):
    def __init__(self, width): ...               # or d_model, dim, hidden_size; other arguments with --set
    def forward(self, x): ...                    # x is [batch, tokens, width], and so is what it returns
    def state(self, batch, context): ...         # what is kept for each user with `context` tokens, the new one included
    def step(self, x, state): ...                # one new token: write it into the state and return the output, or return (output, new state)
```

Without `state` and `step` you get the forward and backward pass only. The file is run as code, and may import what lies beside it.

## What is counted

The layer runs on tensors that have a shape and no contents, and every call that would start a kernel is recorded below autograd.

- **Operations.** A multiply-add is 2, and every other element operation 1, the softmax's five a score included. A view is 0. `scaled_dot_product_attention` with `is_causal=True` skips the masked half. Scores you compute and mask
  yourself are counted in full, because that is what the code does. A Fourier transform is 5 n log2 n, half for real values.
- **The backward pass of attention** makes the scores again and then four more products, as FlashAttention does: 2.5 times the forward's. Other backward passes are what autograd calls.
- **Bytes.** The weights, the state and the gradients of weights, each byte once a step however often the code reads it: the least any kernel could move. Weights, and work that depends on weights alone, are shared by the users.
- **A loop over tokens** is counted at 8, 16 and 24 tokens, checked at 32 and 64, and carried on to your length as a polynomial. If the check fails it says so and stops.
- **A call without a count** is named under NOT COUNTED with its line. Give it one with `--op NAME=N`, operations for each output element.

It also says when `step` never writes its state, when `forward` never uses a weight, and on which line of your file a mistake is.

## Who wins

A chip is two numbers, a peak rate and a memory rate. The time of a token is taken as the longer of operations over the one and bytes over the other. A layer with more operations and fewer bytes wins on chips with many operations
a byte. For each token of context MLA does 16 x (576 + 512) x 2 = 34,816 operations on 1,152 bytes and GQA 8,192 on 2,048. They are equal where 34,816 operations take as long as 2,048 bytes: 17 operations a byte.

| Chip | BF16 products | Memory | FLOP/B | From |
|---|---:|---:|---:|---|
| VLSR's 45 nm chip (a design) | 5.4 TFLOP/s | 1.13 TB/s | 4.8 | examples/chips/nw45_vlsr_realistic.yaml, as vlsr roofline prints it: the arrays' BF16 peak, half their INT8 one, over the on-die bus that every byte from HBM crosses. Its HBM alone brings 4.10 TB/s: 1.3 FLOP/B |
| NVIDIA A100 SXM 80 GB | 311.9 TFLOP/s | 2.04 TB/s | 153 | NVIDIA A100 datasheet: 312 TFLOPS BF16, 2,039 GB/s |
| Google TPU v5p | 459.0 TFLOP/s | 2.77 TB/s | 166 | Google Cloud TPU v5p documentation: 459 TFLOPs, 2,765 GB/s |
| AMD MI300X | 1,307.4 TFLOP/s | 5.32 TB/s | 246 | AMD Instinct MI300X data sheet: 1,307 TFLOPS BF16, 5.3 TB/s |
| NVIDIA B200 SXM | 2,250.0 TFLOP/s | 7.70 TB/s | 292 | NVIDIA HGX B200: 2.25 PFLOPS dense BF16 and 7.7 TB/s a GPU |
| NVIDIA H100 SXM | 989.4 TFLOP/s | 3.35 TB/s | 295 | NVIDIA H100 datasheet: 1,979 TFLOPS BF16 with sparsity, half of it dense, 3.35 TB/s |
| Google TPU v6e | 918.0 TFLOP/s | 1.64 TB/s | 560 | Google Cloud TPU v6e documentation: 918 TFLOPs, 1,638 GB/s |

## How far to trust it

- **It compares cost and says nothing about quality.** A layer that does almost nothing wins on every chip.
- **The counts are exact for what is counted.** GQA and MLA give the products, weights and state of our hand counts, and the same products as VLSR's own builder, which was written separately (`tests/test_layer.py`).
- **Gated DeltaNet and Mamba-2** give the weights and the state of VLSR's builder to the byte, and its operations for one token to 0.02% and 0.03%. The rest is accounted for, call by call: the code converts between
  BF16 and FP32 and adds an epsilon, which the builder leaves out, and the builder scales q and k of Gated DeltaNet twice. The builder also reads the oldest of the four rows of the short convolution, which the code drops unread.
- **Their forward pass is the loop of the equations**, 7 operations a cell of Gated DeltaNet's state and 5 of Mamba-2's. Kernels work in chunks and do more: 10 a cell with chunks of 64, and 6 with chunks of 128. That adds 1.8% and
  1.1% to the whole pass, because the projections are the most of it.
- **Who wins is a count too.** It leaves out the values passed between calls, caches, launches, and how much of its peak a chip reaches. For the forward and backward pass the values between calls are the larger part of the bytes, so
  only the operations decide there. A layer whose operations are not matrix products runs them on slower units than the peak in the table, and the screen says so.
- **Times (`--time`) are rough**: eager PyTorch on one A100. Three layers nobody here had modelled were predicted before their published timings were opened ([page](predictions/layer_ssm_bench.md)): plain attention came out 1.6 to 2 times
  too fast, two loops over tokens within 1.33 times. [Half of the miss is explained](results/layer_attention_miss.md) and mended. Now 171 published points lie between 0.52 and 1.34 of what was measured. Matrix products with a narrow inner
  side and a large result, such as the scores of attention written out by hand, are the ones that come out too fast. `scaled_dot_product_attention` is priced as FlashAttention and is not one of them.

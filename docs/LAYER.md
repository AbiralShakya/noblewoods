# Your layer against another one

`vlsr layer` reads a layer you wrote in PyTorch, counts what it does, prices it on an A100, and says where the faster of two layers changes. It needs PyTorch, and neither weights nor a GPU.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
vlsr layer mla --against gqa                                 # the two that ship: examples/layers/attention.py
vlsr layer my_layer.py:MyMixer --set heads=16 --batch 16 --context 32768
```

## What the layer looks like

```python
class MyMixer(torch.nn.Module):
    def __init__(self, width): ...
    def forward(self, x): ...                    # x is [batch, tokens, width]
    def state(self, batch, context): ...         # what is kept for each user with `context` tokens, the new one included
    def step(self, x, state): ...                # one new token: write it into the state, then read what the step needs
```

Without `state` and `step` you get the forward and backward pass only.

## What is counted

The layer runs on tensors with a shape and no contents, and every call that would start a kernel is recorded below autograd.

- A multiply-add is 2 operations. A view costs nothing. An expanded dimension is read once.
- `scaled_dot_product_attention` is one kernel, and with `is_causal=True` it skips the masked half. Scores you compute and mask yourself are counted in full, because that is what the code does.
- Products with stored weights are kernels of their own. Everything between two of them is one kernel: what comes from outside moves once, and what is made and used inside stays on the chip. This is the best a hand-written kernel does, so it favours a layer nobody has written kernels for.
- `torch.cat((cache, new))` copies the whole cache for every token, and is charged for it. Write the new row into the cache instead.
- A call without a count is named under NOT COUNTED. Its bytes are in and its operations are not.

## Where it turns

The chip line uses two limits only: operations over a peak rate and bytes over a memory rate. Per token of context, MLA does 16 x (576 + 512) x 2 = 34,816 operations on 1,152 bytes and GQA 8,192 on 2,048. MLA is the
faster one where 34,816 operations take less time than 2,048 bytes: above 17 operations a byte. The context and batch lines come from the whole priced step, small kernels and weights included.

## How far to trust it

- **Counts.** GQA and MLA give the products, weights and state of our hand counts exactly, and the same products as VLSR's own builder, which was written separately (`tests/test_layer.py`).
- **Times are rough.** Two layers nobody here had modelled were predicted for an A100 before their published timings were opened ([page](predictions/layer_ssm_bench.md)). A state-space loop over tokens came within
  1.12 times at the median and 1.33 at worst over 24 points. A one-head attention without a mask was 1.6 to 2 times too fast on all 12, and we do not know why. Both ran as plain PyTorch (`--eager`). Layers with kernels of
  their own, which is what the command prices by default, have not been timed; the A100 file came within 13% of measured attention and products in a standard model ([page](results/a100_training_blind2.md)).
- **Not there yet.** Other chips, energy, layers that loop over many tokens (every turn is traced, which is slow).

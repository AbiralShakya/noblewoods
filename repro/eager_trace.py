"""Every kernel-launching aten call of one eager training step under bf16 autocast, from PyTorch's own dispatcher (no GPU).

A dispatch mode below autograd and autocast sees the calls the CUDA backend would get: name, dtypes and shapes of tensors read and written.
Views launch nothing. Uses the script the measured runs used (validation/a100_train/train_steps.py): transformers' model built from its config,
flash-only attention, F.cross_entropy on logits.float().
usage: eager_trace.py CONFIG_DIR BATCH CONTEXT LAYERS OUT.json"""
import json
import sys

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

path, batch, context, layers, out = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]
NO_KERNEL = {"detach", "alias", "lift_fresh", "empty", "empty_like", "new_empty", "empty_strided", "new_empty_strided"}


class Flash(torch.autograd.Function):
    """Stands for the flash kernel: one call each way, outputs in the shapes and dtypes the real one gives."""
    @staticmethod
    def forward(ctx, q, k, v):
        ctx.shapes = q, k, v
        return MODE.fake("flash_fwd", (q, k, v), (q,))[0]

    @staticmethod
    def backward(ctx, g):
        q, k, v = ctx.shapes
        return MODE.fake("flash_bwd", (g, q, k, v, q), (q, k, v))


class Record(TorchDispatchMode):
    rows, phase, quiet = [], "forward", False

    @staticmethod
    def desc(t):
        real = 1
        for size, stride in zip(t.shape, t.stride()):
            real *= size if stride else 1        # an expanded (stride 0) dimension reads one element
        return [str(t.dtype)[6:], list(t.shape), int(real)]

    def fake(self, name, reads, like):
        self.rows.append({"phase": self.phase, "op": name, "reads": [self.desc(t) for t in reads], "writes": [self.desc(t) for t in like]})
        self.quiet = True
        # The flash kernels allocate batch x length x heads x width and hand back a transposed view (ATen, transformers/cuda/attention.cu).
        result = tuple(t.new_zeros(t.transpose(1, 2).shape).transpose(1, 2) for t in like)
        self.quiet = False
        return result

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[1]
        if self.quiet or func.is_view or name in NO_KERNEL:
            return result
        ins = [t for t in tree_flatten((args, kwargs or {}))[0] if isinstance(t, torch.Tensor)]
        outs = [t for t in tree_flatten(result)[0] if isinstance(t, torch.Tensor)]
        self.rows.append({"phase": self.phase, "op": name, "reads": [self.desc(t) for t in ins], "writes": [self.desc(t) for t in outs],
                          "scalars": [a for a in args if isinstance(a, (int, float))]})
        return result


MODE = Record()


def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    dtype = torch.get_autocast_dtype("cpu")
    out_ = Flash.apply(*(t.to(dtype) for t in (query, key, value)))      # scaled_dot_product_attention is on CUDA autocast's lower-precision list
    return out_.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("sdpa", attention)
config = AutoConfig.from_pretrained(path)
config._attn_implementation, config.use_cache, config.num_hidden_layers = "sdpa", False, layers
if getattr(config, "layer_types", None):
    config.layer_types = config.layer_types[:layers]
model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).train()
ids = torch.randint(0, config.vocab_size, (batch, context))
labels = ids.roll(-1, 1)
with MODE:
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(input_ids=ids).logits
    loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), labels.view(-1))
    MODE.phase = "backward"
    loss.backward()
json.dump({"torch": torch.__version__, "config": path.split("/")[-1], "batch": batch, "context": context, "layers": layers, "rows": MODE.rows}, open(out, "w"))
print(len(MODE.rows))

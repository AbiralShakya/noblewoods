"""Attention written out as products and a softmax, on another published A100 benchmark, with ``vlsr layer --time``'s pricing as it is now. Not a prediction: the table had been read.

    python repro/layer_blind/written_out_attention.py"""
import json
import math
import statistics
from pathlib import Path

import torch
from torch import nn

from vlsr.layer_price import operations
from vlsr.layer_time import run
from vlsr.layer_trace import build, trace


class Attention(nn.Module):
    def __init__(self, heads, dim):
        super().__init__()
        self.h, self.d = heads, dim

    def forward(self, x):
        q = k = v = x.view(x.shape[0], x.shape[1], self.h, self.d).transpose(1, 2)
        return (torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d), dim=-1) @ v).view(x.shape)         # the benchmark returns the heads as they are; a view launches nothing


def table():
    out = []
    for batch, tokens, dim, heads, ms in json.loads((Path(__file__).with_name("written_out_attention.json")).read_text())["rows"]:
        with torch.no_grad():
            t = trace(build(lambda: Attention(heads, dim), "fp16"), heads * dim, batch, tokens)
        out.append((batch, tokens, dim, heads, ms, run(operations(t, "forward", "train_fwd"), "train_fwd", batch) * 1e3))
    return out


if __name__ == "__main__":
    rows = table()
    for name, keep in (("under 0.2 ms, launches", lambda r: r[4] < 0.2), ("0.2 ms and more, heads 32 wide", lambda r: r[4] >= 0.2 and r[2] == 32), ("heads 64 wide", lambda r: r[4] >= 0.2 and r[2] == 64),
                       ("heads 128 wide", lambda r: r[4] >= 0.2 and r[2] == 128)):
        ratio = [r[5] / r[4] for r in rows if keep(r)]
        print(f"{name}: {len(ratio)} points, priced over measured {statistics.median(ratio):.2f} at the median, {min(ratio):.2f} to {max(ratio):.2f}")

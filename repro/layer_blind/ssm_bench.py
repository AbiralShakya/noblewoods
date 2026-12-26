"""A selective state-space loop and a one-head attention, as github.com/Continum-Computing/ssm-bench runs them (commit 90a333d, Apache-2.0; model/pytorch_impl/selective_ssm.py and
profiling/benchmark_runner.py): eager PyTorch 2.14, BF16, batch 1, on an A100-SXM4-40GB. Written again here as modules, the same tensor calls in the same order.

    python repro/layer_blind/ssm_bench.py > repro/layer_blind/predictions.json          the predictions, committed before the results were opened"""
import json

import torch
from torch import nn


def empty(*shape):
    return nn.Parameter(torch.empty(*shape))


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q, self.k, self.v, self.o = (empty(width, width) for _ in range(4))

    def forward(self, x):
        x = x[0]
        q, k, v = x @ self.q, x @ self.k, x @ self.v
        scores = q @ k.T / (k.shape[-1] ** 0.5)
        return (torch.softmax(scores, dim=-1) @ v) @ self.o


class Recurrent(nn.Module):
    """selective_ssm_recurrent: a dense state matrix, a step size from the input at every token, one token after another."""

    def __init__(self, width, state):
        super().__init__()
        self.A, self.B, self.C, self.D = empty(state, state), empty(state, width), empty(width, state), empty(width, width)
        self.W, self.b = empty(state, width), empty(state)

    def discretize(self, delta):
        delta = delta.unsqueeze(1)
        return torch.eye(self.A.shape[0], dtype=self.A.dtype) + self.A * delta, self.B * delta

    def delta(self, u):
        return nn.functional.softplus(u @ self.W.T + self.b.unsqueeze(0))

    def forward(self, x):
        u = x[0]
        delta = self.delta(u)
        y, s = torch.zeros(u.shape, dtype=u.dtype), torch.zeros(self.A.shape[0], dtype=u.dtype).clone()
        for k in range(len(u)):
            y[k] = self.C @ s + self.D @ u[k]
            A, B = self.discretize(delta[k])
            s = A @ s + B @ u[k]
        return y


class Scan(Recurrent):
    """selective_ssm_scan: the same in four loops, with every step's matrices kept."""

    def forward(self, x):
        u, n, m = x[0], x.shape[1], self.A.shape[0]
        delta = self.delta(u)
        s0 = torch.zeros(m, dtype=u.dtype)
        A, B = torch.zeros((n, m, m), dtype=u.dtype), torch.zeros((n, m, u.shape[1]), dtype=u.dtype)
        for k in range(n):
            A[k], B[k] = self.discretize(delta[k])
        Bu = torch.zeros((n, m), dtype=u.dtype)
        for k in range(n):
            Bu[k] = B[k] @ u[k]
        s = torch.zeros((n, m), dtype=u.dtype)
        s[0] = s0.clone()
        for k in range(n - 1):
            s[k + 1] = A[k] @ s[k] + Bu[k]
        y = torch.zeros(u.shape, dtype=u.dtype)
        for k in range(n):
            y[k] = self.C @ s[k] + self.D @ u[k]
        A[-1] @ s[-1] + Bu[-1]
        return y


def machine():
    """The A100 file for eager PyTorch with the 40 GB part's memory: 1,555 GB/s in place of 2,039 (NVIDIA A100 datasheet)."""
    from dataclasses import replace
    from vlsr.layer_answer import _hardware
    hw = _hardware(True)
    return replace(hw, memory=[replace(m, bandwidth_bytes_per_s=1555e9, capacity_bytes=40 * 2**30) if m.name == "hbm" else m for m in hw.memory])


def milliseconds(make, tokens, hw):
    from vlsr.layer_answer import _time
    from vlsr.layer_price import operations
    from vlsr.layer_trace import build, trace
    with torch.no_grad():
        t = trace(build(make), 256, 1, tokens)
    assert not t.unknown, t.unknown
    ops = operations(t, "forward", "train_fwd", True)
    return _time(ops, "train_fwd", 1, True, hw)["time_s"] * 1e3, len(ops)


def predictions():
    hw, out = machine(), []
    for tokens in (512, 1024, 2048, 4096):
        ms, kernels = milliseconds(lambda: Attention(256), tokens, hw)
        out.append({"model": "attention", "tokens": tokens, "ms": round(ms, 4), "kernels": kernels})
    for name, kind in (("ssm_recurrent", Recurrent), ("ssm_scan", Scan)):
        for state in (64, 128, 256):
            (few, a), (more, b) = (milliseconds(lambda: kind(256, state), n, hw) for n in (24, 48))          # every token costs the same: a line through two short runs
            for tokens in (512, 1024, 2048, 4096):
                out.append({"model": name, "state": state, "tokens": tokens, "ms": round(few + (more - few) / 24 * (tokens - 24), 2), "kernels": round(a + (b - a) / 24 * (tokens - 24))})
    return out


if __name__ == "__main__":
    print(json.dumps(predictions(), indent=1))

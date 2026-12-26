"""Two recurrent layers in ordinary PyTorch, for ``vlsr layer``: a state of fixed size, updated once a token. ``forward`` loops over the tokens, as the equations do.

The kernels people run for a forward pass work in chunks instead, and do a few more or fewer operations (docs/LAYER.md)."""
import torch
import torch.nn.functional as F
from torch import nn


class ShortConv(nn.Module):
    """A causal convolution of each channel with its last ``kernel`` values."""

    def __init__(self, width, kernel=4, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, 1, kernel))
        self.bias = nn.Parameter(torch.empty(width)) if bias else None

    def forward(self, x):
        k = self.weight.shape[-1]
        return F.conv1d(F.pad(x.transpose(1, 2), (k - 1, 0)), self.weight, self.bias, groups=len(self.weight)).transpose(1, 2)

    def step(self, x, last):
        last = torch.cat((last[..., 1:], x[..., None]), -1)
        y = (last * self.weight[:, 0]).sum(-1)
        return (y if self.bias is None else y + self.bias), last


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet (arXiv 2412.06464), as Qwen3-Next and Qwen3.5 use it. For each head, with a state S of k by v:
    S <- a S + k (beta (v - S^T k))^T, where S is decayed first, and the output is S^T q."""

    def __init__(self, width=2048, heads=11, k_dim=128, v_dim=128):
        super().__init__()
        self.h, self.k, self.v = heads, k_dim, v_dim
        self.qkv = nn.Linear(width, heads * (2 * k_dim + v_dim), bias=False)
        self.z = nn.Linear(width, heads * v_dim, bias=False)
        self.ab = nn.Linear(width, 2 * heads, bias=False)
        self.conv = ShortConv(heads * (2 * k_dim + v_dim))
        self.rate, self.shift = nn.Parameter(torch.empty(heads)), nn.Parameter(torch.empty(heads))
        self.norm = nn.RMSNorm(v_dim)
        self.o = nn.Linear(heads * v_dim, width, bias=False)

    def parts(self, x, mixed):
        """Everything of a token that does not need the state. The state and what enters it are FP32."""
        q, k, v = (t.unflatten(-1, (self.h, -1)) for t in F.silu(mixed).split((self.h * self.k, self.h * self.k, self.h * self.v), -1))
        a, b = self.ab(x).chunk(2, -1)
        decay = torch.exp(-torch.exp(self.rate) * F.softplus(a + self.shift))
        return F.normalize(q, dim=-1).float(), F.normalize(k, dim=-1).float(), v.float(), decay.float(), torch.sigmoid(b).float()

    def token(self, q, k, v, a, b, S):
        S = S * a[..., None, None]
        delta = b[..., None] * (v - (k[..., None, :] @ S)[..., 0, :])
        S = S + k[..., None] * delta[..., None, :]
        return (q[..., None, :] @ S)[..., 0, :], S

    def finish(self, y, x):
        return self.o((self.norm(y.to(x.dtype)) * F.silu(self.z(x)).unflatten(-1, (self.h, -1))).flatten(-2))

    def forward(self, x):
        parts, S, out = self.parts(x, self.conv(self.qkv(x))), x.new_zeros(x.shape[0], self.h, self.k, self.v, dtype=torch.float32), []
        for t in range(x.shape[1]):
            y, S = self.token(*(p[:, t] for p in parts), S)
            out.append(y)
        return self.finish(torch.stack(out, 1), x)

    def state(self, batch, context):
        return torch.empty(batch, self.qkv.out_features, 4, dtype=self.o.weight.dtype), torch.empty(batch, self.h, self.k, self.v, dtype=torch.float32)

    def step(self, x, state):
        x = x[:, 0]
        mixed, last = self.conv.step(self.qkv(x), state[0])
        y, S = self.token(*self.parts(x, mixed), state[1])
        return self.finish(y, x)[:, None], (last, S)


class Mamba2(nn.Module):
    """Mamba-2 (arXiv 2405.21060; mamba_ssm/modules/mamba2.py, ``step``). For each head, with a state S of head_dim by N: S <- exp(-A dt) S + (dt x) B^T, and the output is S C + D x."""

    def __init__(self, width=2048, heads=36, head_dim=64, N=128):
        super().__init__()
        self.h, self.d, self.N, self.inner = heads, head_dim, N, heads * head_dim
        self.i = nn.Linear(width, 2 * self.inner + 2 * N + heads, bias=False)
        self.conv = ShortConv(self.inner + 2 * N, bias=True)
        self.A, self.shift, self.D = (nn.Parameter(torch.empty(heads)) for _ in range(3))
        self.norm = nn.RMSNorm(self.inner)
        self.o = nn.Linear(self.inner, width, bias=False)

    def parts(self, mixed, dt):
        x, B, C = F.silu(mixed).split((self.inner, self.N, self.N), -1)
        dt = F.softplus(dt + self.shift)
        return x.unflatten(-1, (self.h, self.d)).float(), B.float(), C.float(), dt.float(), torch.exp(-torch.exp(self.A) * dt).float()

    def token(self, x, B, C, dt, a, S):
        S = S * a[..., None, None] + (x * dt[..., None])[..., None] * B[..., None, None, :]
        return (S @ C[..., None, :, None])[..., 0] + self.D[:, None] * x, S

    def finish(self, y, z, dtype):
        return self.o(self.norm(y.flatten(-2).to(dtype) * F.silu(z)))

    def forward(self, x):
        z, mixed, dt = self.i(x).split((self.inner, self.inner + 2 * self.N, self.h), -1)
        parts, S, out = self.parts(self.conv(mixed), dt), x.new_zeros(x.shape[0], self.h, self.d, self.N, dtype=torch.float32), []
        for t in range(x.shape[1]):
            y, S = self.token(*(p[:, t] for p in parts), S)
            out.append(y)
        return self.finish(torch.stack(out, 1), z, x.dtype)

    def state(self, batch, context):
        return torch.empty(batch, self.inner + 2 * self.N, 4, dtype=self.o.weight.dtype), torch.empty(batch, self.h, self.d, self.N, dtype=torch.float32)

    def step(self, x, state):
        z, mixed, dt = self.i(x[:, 0]).split((self.inner, self.inner + 2 * self.N, self.h), -1)
        mixed, last = self.conv.step(mixed, state[0])
        y, S = self.token(*self.parts(mixed, dt), state[1])
        return self.finish(y, z, x.dtype)[:, None], (last, S)

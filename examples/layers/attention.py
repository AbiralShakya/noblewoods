"""Two attention layers in ordinary PyTorch, for ``vlsr layer``.

``forward(x)`` runs T tokens at once. ``state(batch, context)`` gives what a server keeps for each user and ``step(x, state)`` runs one new token with it:
write the new token into the state, then read what the step needs."""
import torch
import torch.nn.functional as F
from torch import nn


def rotate(x, start=0):
    """Rotary positions on the last dimension."""
    d, T = x.shape[-1], x.shape[-2]
    angle = torch.empty(T, d // 2, dtype=x.dtype)            # a table of cos and sin, made once
    a, b = x.chunk(2, -1)
    return torch.cat((a * angle - b * angle, b * angle + a * angle), -1)


class GQA(nn.Module):
    """Grouped-query attention: ``heads`` queries share ``kv_heads`` keys and values."""

    def __init__(self, width=2048, heads=8, kv_heads=2, head_dim=256):
        super().__init__()
        self.h, self.g, self.d = heads, kv_heads, head_dim
        self.q = nn.Linear(width, heads * head_dim, bias=False)
        self.k = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.v = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.o = nn.Linear(heads * head_dim, width, bias=False)

    def attend(self, q, k, v, causal):
        B, share = q.shape[0], self.h // self.g
        fold = lambda t: t.reshape(B * self.g, 1, -1, self.d).expand(-1, share, -1, -1)          # no copy: the queries of a group read one key
        return F.scaled_dot_product_attention(q.reshape(B * self.g, share, -1, self.d), fold(k), fold(v), is_causal=causal).view(B, self.h, -1, self.d)

    def heads(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.d).transpose(1, 2)
        k, v = (f(x).view(B, T, self.g, self.d).transpose(1, 2) for f in (self.k, self.v))
        return rotate(q), rotate(k), v

    def forward(self, x):
        q, k, v = self.heads(x)
        return self.o(self.attend(q, k, v, True).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))

    def state(self, batch, context):
        return tuple(torch.empty(batch, self.g, context, self.d, dtype=self.k.weight.dtype) for _ in "kv")

    def step(self, x, state):
        q, k, v = self.heads(x)
        keys, values = state
        keys[:, :, -1:], values[:, :, -1:] = k, v
        return self.o(self.attend(q, keys, values, False).transpose(1, 2).reshape(x.shape[0], 1, -1))


class MLA(nn.Module):
    """Multi-head latent attention (DeepSeek-V2, arXiv 2405.04434): one latent row of ``latent + rope`` values a token, shared by all heads. ``step`` is the absorbed form."""

    def __init__(self, width=2048, heads=16, head_dim=128, latent=512, rope=64, q_latent=1408):
        super().__init__()
        self.h, self.d, self.c, self.r = heads, head_dim, latent, rope
        self.qa, self.qb = nn.Linear(width, q_latent, bias=False), nn.Linear(q_latent, heads * (head_dim + rope), bias=False)
        self.a = nn.Linear(width, latent + rope, bias=False)
        self.kb = nn.Parameter(torch.empty(heads, latent, head_dim))
        self.vb = nn.Parameter(torch.empty(heads, latent, head_dim))
        self.qn, self.an = nn.RMSNorm(q_latent), nn.RMSNorm(latent)
        self.o = nn.Linear(heads * head_dim, width, bias=False)

    def parts(self, x):
        B, T, _ = x.shape
        q = self.qb(self.qn(self.qa(x))).view(B, T, self.h, -1).transpose(1, 2)
        q, qr = q.split((self.d, self.r), -1)
        c, r = self.a(x).split((self.c, self.r), -1)
        return q, rotate(qr), self.an(c), rotate(r)

    def forward(self, x):
        B, T, _ = x.shape
        q, qr, c, r = self.parts(x)
        k = torch.einsum("btc,hcd->bhtd", c, self.kb)
        v = torch.einsum("btc,hcd->bhtd", c, self.vb)
        k = torch.cat((k, r[:, None].expand(-1, self.h, -1, -1)), -1)
        y = F.scaled_dot_product_attention(torch.cat((q, qr), -1), k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))

    def state(self, batch, context):
        return torch.empty(batch, context, self.c + self.r, dtype=self.o.weight.dtype)

    def step(self, x, rows):
        B = x.shape[0]
        q, qr, c, r = self.parts(x)
        rows[:, -1:, :self.c], rows[:, -1:, self.c:] = c, r
        q = torch.cat((torch.einsum("bhtd,hcd->bhtc", q, self.kb), qr), -1)          # the query in the latent's space
        y = F.scaled_dot_product_attention(q[:, :, 0], rows, rows[..., :self.c])     # every head on the same rows
        return self.o(torch.einsum("bhc,hcd->bhd", y, self.vb).reshape(B, 1, -1))

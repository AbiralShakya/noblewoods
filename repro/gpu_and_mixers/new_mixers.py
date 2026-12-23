"""Mixers VLSR does not have, each in one function of open_mixer.py. python new_mixers.py prints their counts for one token of one user (2,048 wide, 4,096 tokens)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from open_mixer import count, install, mixer  # noqa: E402


@mixer
def mamba2_open(m, x, heads, width, state):
    """VLSR's own Mamba-2 decode, rewritten here, to check the interface against the engine (short convolution left out)."""
    inner, cells = heads * width, heads * width * state
    p = m.linear("in", x, 2 * inner + 2 * state + heads)
    s = m.state("s", cells)
    m.elements("update", (inner, state), reads=[p], state=[s], mul=cells + inner, fma=2 * cells + inner)
    m.out(p, inner)


@mixer
def mamba3(m, x, heads, width, state, rank):
    """Mamba-3 (arXiv 2603.15569, Appendix C). H <- a H + B X^T, Y = H^T C, with B, C: state x rank and X, Y: width x rank. Rotations sit in B and C.
    rank 1 runs as element operations, as its decode kernel does; rank > 1 runs both products on the matrix units."""
    inner, cells = heads * width, heads * width * state
    p = m.linear("in", x, 2 * inner + 2 * state * rank + 3 * heads + state // 2)
    s = m.state("s", cells)
    if rank == 1:
        m.elements("update", (inner, state), reads=[p], state=[s], mul=cells, fma=2 * cells, rotate=2 * heads * state)
    else:
        m.elements("decay", (inner, state), state=[s], mul=cells)
        m.elements("expand", (inner, rank), reads=[p], mul=2 * inner * rank, rotate=2 * heads * state * rank)
        m.product("bx", state, width, rank, heads)
        m.product("hc", width, rank, state, heads)
    m.elements("gate", (rank, inner), exp=inner, mul=2 * inner * rank, fma=inner * rank)
    m.out(p, inner)


@mixer
def mamba2_replay(m, x, heads, width, state, window):
    """Mamba-2 with ReplaySSM (arXiv 2610.13778): read the state, append (v, k) to a buffer, write the state once every ``window`` steps.
    On average window / 2 buffered inputs are replayed. The flush is one product, (width x window)(window x state), spread over the window."""
    inner, cells, h = heads * width, heads * width * state, window / 2
    p = m.linear("in", x, 2 * inner + 2 * state + heads)
    s = m.state("s", cells, writes=1 / window)
    r = m.state("buffer", window * (inner + state + heads), reads=0.5, writes=1 / window, fmt="bf16")
    m.elements("readout", (inner, state), reads=[p], state=[s, r], fma=cells + h * (state + inner), mul=h * heads)
    m.product("flush", width, state, window, heads / window)   # one rank-``window`` product every ``window`` steps
    m.elements("flush_decay", (inner, state), mul=cells / window)
    m.out(p, inner)


@mixer
def rwkv7(m, x, heads, width, lora=128):
    """RWKV-7 time mixing (arXiv 2503.14456): S <- S diag(w) - (S a) b^T + v k^T, read by r. Receptance, key, value, gate and output are d x d."""
    inner, cells = heads * width, heads * width * width
    p = m.linear("rkvg", x, 4 * inner)
    low = m.linear("lora_a", x, 4 * lora)
    m.linear("lora_b", low, 4 * inner, lora)              # decay, in-context learning rate, value residual, token shift gate
    s = m.state("s", cells)
    m.elements("update", (inner, width), reads=[p], state=[s], mul=cells, fma=4 * cells, exp=2 * inner)
    m.out(p, inner)


@mixer
def long_conv(m, x, kernel):
    """A causal depthwise convolution as long as ``kernel``, one token at a time: it reads that many past inputs. The taps are shared and small."""
    p = m.linear("in", x, 2 * m.d)
    c = m.cache("past", m.d, read=min(kernel, m.context))
    m.elements("taps", (m.d, kernel), reads=[p], state=[c], fma=m.d * min(kernel, m.context), exp=m.d, mul=m.d)
    m.out(p, m.d)


@mixer
def block_sparse(m, x, heads, kv_heads, width, block, keep):
    """Block-sparse attention (as MoBA and NSA select): score one key per block of context, then attend to the best ``keep`` blocks."""
    n, blocks = min(m.context, block * keep), m.context // block
    p = m.linear("qkv", x, (heads + 2 * kv_heads) * width)
    index = m.cache("block_keys", kv_heads * width / block)
    kv = m.cache("kv", 2 * kv_heads * width, read=n)
    m.product("score_blocks", heads // kv_heads, blocks, width, kv_heads, reads=[p], state=[index])
    m.elements("select", (heads, blocks), compare=2 * heads * blocks)
    m.product("qk", heads // kv_heads, n, width, kv_heads, state=[kv])
    m.elements("softmax", (heads, n), compare=heads * n, add=heads * n, exp=heads * n, reduce=heads * n, mul=2 * heads * n, convert=heads * n)
    m.product("pv", heads // kv_heads, width, n, kv_heads)
    m.out(p, heads * width)


@mixer
def ttt_mlp(m, x, heads, hidden_ratio):
    """Test-time training (arXiv 2407.04620): the state is a small network per head. Each token: one forward, one backward, one gradient step, one forward."""
    w = m.d // heads
    r, cells = hidden_ratio * w, 2 * heads * w * hidden_ratio * w
    p = m.linear("qkv", x, 3 * m.d)
    s = m.state("net", cells)
    m.product("forward", 1, 2 * w, r, 2 * heads, reads=[p], state=[s])        # the training view and the output, two matrices each
    m.product("backward", 1, w, r, heads)
    m.product("step", w, r, 1, 2 * heads)                                     # two outer products, on the matrix units
    m.elements("activations", (heads, r), exp=4 * heads * r, mul=4 * heads * r, add=2 * heads * r)
    m.out(p, m.d)


SIZES = {  # published or proportional widths at 2,048
    "mamba2_open": dict(heads=64, width=64, state=128), "mamba3 rank 1": dict(heads=64, width=64, state=128, rank=1),
    "mamba3 rank 4": dict(heads=64, width=64, state=128, rank=4), "mamba3 rank 16": dict(heads=64, width=64, state=128, rank=16), "mamba2_replay": dict(heads=64, width=64, state=128, window=16),
    "rwkv7": dict(heads=32, width=64), "long_conv": dict(kernel=1024), "block_sparse": dict(heads=16, kv_heads=4, width=128, block=512, keep=4), "ttt_mlp": dict(heads=16, hidden_ratio=4)}

if __name__ == "__main__":
    install()
    print("mixer            params M   product MFLOP   element Mop   private MB a step   product FLOP/B at 1 user, and as users grow")
    for name, args in SIZES.items():
        c = count(name.split()[0], **args)
        weights = 2 * sum(c.params.values())
        print(f"{name:15s} {weights / 2e6:8.1f} {c.flops / 1e6:13.1f} {c.element_ops / 1e6:14.2f} {c.private_bytes / 1e6:15.2f} {c.flops / (weights + c.private_bytes):22.2f} {c.flops / c.private_bytes:12.1f}")

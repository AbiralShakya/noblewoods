"""Gated DeltaNet's one-token step written three ways, as mixers of VLSR's own interface (docs/OPEN_MIXERS.md), to simulate a kernel nobody has written.

``vlsr run --mixers repro/recurrent_state/recurrent_state_mixers.py`` with ``"vlsr_swap": {"mixer": {"type": "gdn_written", "how": "deferred", ...}, "layers": [0, 1, 2, 4, ...]}``.
The algebra is checked in tests/test_recurrent_state_study.py. Counts are for one token of one user."""
from workloads.open_mixer import mixer


@mixer
def gdn_written(m, x, how, rows=128, cols=128, keys=16, heads=32, window=16):
    """how: fused (decay, read, write, read), scaled (the decay is one number beside the state), deferred (read once at k and q, written once in ``window`` steps), deferred_arrays (that write on the matrix units)."""
    inner, cells, conv = heads * cols, rows * cols * heads, 2 * keys * rows + heads * cols
    qkv = m.linear("qkv", x, conv)
    m.linear("z", x, inner)
    m.linear("ab", x, 2 * heads)
    last = m.state("conv", 4 * conv, fmt="bf16")
    m.elements("around", (1, conv), state=[last], fma=4 * conv + 3 * inner, mul=3 * conv + 2 * inner, exp=conv + inner)      # short convolution, SiLU, norms, output gate: rounded
    if how in ("fused", "scaled"):
        s = m.state("s", cells)
        m.elements("state_update", (inner, rows), reads=[qkv], state=[s], fma=3 * cells, mul=cells if how == "fused" else heads, add=inner)
    elif how in ("deferred", "deferred_arrays"):
        s, past = m.state("s", cells, writes=1 / window), (window - 1) / 2
        pairs = m.state("pairs", window * heads * (rows + cols), reads=past / window, writes=1 / window)
        on_arrays = how == "deferred_arrays"
        m.elements("state_update", (inner, rows), reads=[qkv], state=[s, pairs], fma=(2 if on_arrays else 3) * cells + 2 * past * heads * (rows + cols) + heads * (rows + cols), mul=inner + cells / window, add=inner)
        if on_arrays:
            m.product("state_write", rows, cols, window, heads / window)
    else:
        raise ValueError(f"gdn_written: how is fused, scaled, deferred or deferred_arrays, not {how}")
    m.out(qkv, inner)

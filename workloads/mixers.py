"""Mixers added through workloads/open_mixer.py. Each cites the kernel its counts were read from; tests/test_open_mixers.py redoes them by hand."""
from __future__ import annotations

from workloads.open_mixer import mixer


@mixer
def mamba3(m, x, heads, width, state, rank=1, products="vector"):
    """Mamba-3 (arXiv 2603.15569; mamba_ssm/modules/mamba3.py and ops/cute/mamba3/mamba3_step_fn.py), one decode step, output norm off as in the paper.

    H <- a H + B X^T + B' X'^T with B', X' from the last step, then Y = H^T C, with B, C: state x rank and X, Y: width x rank. As released, all of it runs on the
    single-precision units. ``products="matrix"`` puts the outer products (as one of rank 2 x rank) and the readout on the matrix units."""
    inner, cells, angles = heads * width, heads * width * state, state // 4
    p = m.linear("in", x, 2 * inner + 2 * state * rank + 3 * heads + angles)                       # gate, X, B, C, step, decay, trapezoid weight, angles
    h = m.state("ssm", cells)
    last = m.state("last_inputs", heads * state * rank + inner, fmt="bf16")                        # B' for every head, and X'
    turn = m.state("angles", heads * angles, fmt="fp32")
    turned = 2 * heads * state * rank                                                              # B and C, normalized, turned and biased for every head
    m.elements("inputs", (heads, state), reads=[p], state=[last, turn], rotate=turned, add=turned, mul=2 * inner * rank + 4 * state * rank, exp=5 * heads)
    if products == "matrix":
        m.elements("decay", (inner, state), state=[h], mul=cells)
        m.product("outer", state, width, 2 * rank, heads)
        m.product("readout", width, rank, state, heads)
    elif products == "vector":
        m.elements("update", (inner, state), state=[h], mul=cells, fma=3 * rank * cells)
    else:
        raise ValueError("mamba3: products is vector or matrix")
    m.elements("gate", (rank, inner), exp=inner, mul=3 * inner * rank, fma=2 * inner * rank)       # D x, SiLU of the gate for each rank, the sum over ranks
    m.out(p, inner)


@mixer
def rwkv7(m, x, heads, width, lora=128):
    """RWKV-7 time mixing (arXiv 2503.14456, section 4): S <- S diag(w) - (S a) b^T + v k^T, read by r. Receptance, key, value and output are d x d; the decay, the
    learning rate, the value residual and the gate are low rank. Token shift and the group norm are left out of the element count (under 1%)."""
    inner, cells = heads * width, heads * width * width
    p = m.linear("rkv", x, 3 * inner)
    low = m.linear("lora_a", x, 4 * lora)
    m.linear("lora_b", low, 4 * inner, lora)
    s = m.state("wkv", cells)
    m.elements("update", (inner, width), reads=[p], state=[s], mul=cells, fma=4 * cells, exp=2 * inner)
    m.out(p, inner)

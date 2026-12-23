"""The backward pass of every block: formulas derived by hand and checked against finite differences, and the workload builder's operations
against them. ``docs/results/backward_pass.md`` lists the derivations. Plain numpy, double precision, small sizes."""
import numpy as np
import pytest

RNG = np.random.default_rng(0)
N = lambda *shape: RNG.standard_normal(shape)
sigmoid = lambda x: 1 / (1 + np.exp(-x))


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def check(forward, backward, inputs, tolerance=1e-6):
    """``backward(cache, dY)`` returns one gradient an input; compare each with central differences of <dY, forward>."""
    y, cache = forward(*inputs)
    dy = N(*y.shape)
    for i, (x, g) in enumerate(zip(inputs, backward(cache, dy))):
        assert g.shape == x.shape, i
        for _ in range(6):                                  # directional derivatives: every entry takes part in each
            v, h = N(*x.shape), 1e-6
            step = lambda s: [a + s * v if j == i else a for j, a in enumerate(inputs)]
            slope = (np.sum(dy * forward(*step(h))[0]) - np.sum(dy * forward(*step(-h))[0])) / (2 * h)
            assert np.sum(g * v) == pytest.approx(slope, rel=tolerance, abs=1e-7), i


# ---------------------------------------------------------------- pieces

def test_linear():
    check(lambda x, w: (x @ w, (x, w)), lambda c, dy: (dy @ c[1].T, c[0].T @ dy), (N(5, 4), N(4, 3)))


def rms_forward(x, g):
    r = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    return x * r * g, (x, g, r)


def rms_backward(cache, dy):
    """q = dy g;  dx = r q - x r^3 mean(q x);  dg = sum of dy x r over the tokens."""
    x, g, r = cache
    q = dy * g
    return r * q - x * r ** 3 * (q * x).mean(-1, keepdims=True), (dy * x * r).sum(tuple(range(x.ndim - 1)))


def test_rms_norm():
    check(rms_forward, rms_backward, (N(5, 8), N(8)))


def softmax_backward(p, dp):
    """dS = P (dP - sum(P dP))."""
    return p * (dp - (p * dp).sum(-1, keepdims=True))


def test_softmax():
    check(lambda s: ((p := softmax(s)), p), lambda p, dy: (softmax_backward(p, dy),), (N(4, 6),))


def silu(x):
    return x * sigmoid(x)


def dsilu(x):
    return sigmoid(x) * (1 + x * (1 - sigmoid(x)))


def test_gated_feed_forward():
    """dgate = dy up silu'(g), dup = dy silu(g): the activation reads the wide vector, the products read their inputs."""
    def forward(x, wg, wu, wd):
        g, u = x @ wg, x @ wu
        a = silu(g) * u
        return a @ wd, (x, wg, wu, wd, g, u, a)

    def backward(c, dy):
        x, wg, wu, wd, g, u, a = c
        da = dy @ wd.T
        dg, du = da * u * dsilu(g), da * silu(g)
        return dg @ wg.T + du @ wu.T, x.T @ dg, x.T @ du, a.T @ dy
    check(forward, backward, (N(5, 4), N(4, 7), N(4, 7), N(7, 4)))


# ---------------------------------------------------------------- attention

def attention(q, k, v, mask):
    s = np.where(mask, q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1]), -1e9)
    p = softmax(s)
    return p @ v, (q, k, v, p, mask)


def attention_backward(c, dy):
    """dP = dY V^T, dV = P^T dY, dS = softmax'(dP), dQ = dS K, dK = dS^T Q. P is not kept: Q, K and V are, and P is computed again."""
    q, k, v, p, mask = c
    dp, dv = dy @ np.swapaxes(v, -1, -2), np.swapaxes(p, -1, -2) @ dy
    ds = softmax_backward(p, dp) * mask / np.sqrt(q.shape[-1])
    return ds @ k, np.swapaxes(ds, -1, -2) @ q, dv


def causal(t, window=None):
    i = np.arange(t)
    ok = i[:, None] >= i
    return ok if window is None else ok & (i[:, None] - i < window)


@pytest.mark.parametrize("window", [None, 3])
def test_grouped_and_sliding_window_attention(window):
    """Four query heads on two key heads: a key head's gradient is the sum over the query heads that read it."""
    t, mask = 6, causal(6, window)

    def forward(q, k, v):                                    # q [4, t, d], k and v [2, t, d]
        y, c = attention(q, np.repeat(k, 2, 0), np.repeat(v, 2, 0), mask)
        return y, c

    def backward(c, dy):
        dq, dk, dv = attention_backward(c, dy)
        return dq, dk.reshape(2, 2, t, -1).sum(1), dv.reshape(2, 2, t, -1).sum(1)
    check(forward, backward, (N(4, t, 5), N(2, t, 5), N(2, t, 5)))


def test_latent_attention():
    """MLA in training: one latent row expands to every head's key and value, so its gradient sums over both expansions."""
    t, h, mask = 6, 3, causal(6)

    def forward(x, wq, wl, wk, wv):
        q, z = np.einsum("td,hdk->htk", x, wq), x @ wl
        k, v = np.einsum("tr,hrk->htk", z, wk), np.einsum("tr,hrk->htk", z, wv)
        y, c = attention(q, k, v, mask)
        return y, (x, wq, wl, wk, wv, z, c)

    def backward(cache, dy):
        x, wq, wl, wk, wv, z, c = cache
        dq, dk, dv = attention_backward(c, dy)
        dz = np.einsum("htk,hrk->tr", dk, wk) + np.einsum("htk,hrk->tr", dv, wv)
        dx = np.einsum("htk,hdk->td", dq, wq) + dz @ wl.T
        return (dx, np.einsum("td,htk->hdk", x, dq), x.T @ dz, np.einsum("tr,htk->hrk", z, dk), np.einsum("tr,htk->hrk", z, dv))
    check(forward, backward, (N(t, 5), N(h, 5, 4), N(5, 3), N(h, 3, 4), N(h, 3, 4)))


def test_sparse_attention_has_no_gradient_through_its_choice():
    """The kept set does not move under a small change of the index scores: attention's gradients are those of the masked products, and the
    index gets none from them. It learns from a loss of its own."""
    t, keep = 8, 3
    ix_q, ix_k = N(t, 4), N(t, 4)

    def chosen(iq, ik):
        s = np.where(causal(t), iq @ ik.T, -np.inf)
        best = np.argsort(-s, -1)[:, :keep]
        mask = np.zeros((t, t), bool)
        np.put_along_axis(mask, best, True, -1)
        return mask & causal(t)

    def forward(q, k, v, iq, ik):
        return attention(q, k, v, chosen(iq, ik))
    check(forward, lambda c, dy: (*attention_backward(c, dy), np.zeros_like(ix_q), np.zeros_like(ix_k)), (N(t, 5), N(t, 5), N(t, 5), ix_q, ix_k))


def test_index_loss():
    """DeepSeek V3.2: KL(attention's own weights, held fixed || softmax of the index scores). dScores = softmax(I) - target; then two products."""
    t = 6
    target, mask = softmax(np.where(causal(t), N(t, t), -1e9)), causal(t)

    def forward(iq, ik):
        p = softmax(np.where(mask, iq @ ik.T, -1e9))
        return np.array([np.sum(target * (np.log(target + 1e-300) - np.log(p + 1e-300)) * mask)]), (iq, ik, p)

    def backward(c, dy):
        iq, ik, p = c
        ds = (p - target) * mask * dy[0]
        return ds @ ik, ds.T @ iq
    check(forward, backward, (N(t, 4), N(t, 4)))


def test_compressed_attention():
    """DeepSeek V4: K = V = one row a token for all heads; pooled rows of ``r`` tokens join the window's. dRow = dK + dV, summed over heads."""
    t, r, h = 8, 4, 2
    groups = t // r
    mask = np.concatenate([causal(t, 3), np.arange(t)[:, None] >= (np.arange(groups) + 1) * r - 1], 1)

    def forward(q, z, gate):                                 # rows z [t, d], pooling gates [t, d]
        a = softmax(np.moveaxis(gate.reshape(groups, r, -1), 1, -1))                 # over the r tokens of a group, a column at a time
        pooled = np.einsum("gdr,grd->gd", a, z.reshape(groups, r, -1))
        rows = np.concatenate([z, pooled])
        y, c = attention(q, np.broadcast_to(rows, (h, *rows.shape)), np.broadcast_to(rows, (h, *rows.shape)), mask)
        return y, (z, a, c)

    def backward(cache, dy):
        z, a, c = cache
        dq, dk, dv = attention_backward(c, dy)
        d = (dk + dv).sum(0)
        dz, dp = d[:t].copy(), d[t:]
        dz += np.einsum("gdr,gd->grd", a, dp).reshape(t, -1)
        da = np.einsum("grd,gd->gdr", z.reshape(groups, r, -1), dp)
        return dq, dz, np.moveaxis(softmax_backward(a, da), -1, 1).reshape(t, -1)
    check(forward, backward, (N(h, t, 5), N(t, 5), N(t, 5)))


# ---------------------------------------------------------------- recurrent mixers, token by token and in chunks

def delta_net(q, k, v, beta, g):
    """S_t = G_t S_{t-1};  S_t += beta_t k_t (v_t - S_t^T k_t)^T;  o_t = S_t^T q_t.  g [t, 1]: Gated DeltaNet. g [t, d]: Kimi Delta Attention."""
    s, out, tape = np.zeros((k.shape[1], v.shape[1])), [], []
    for i in range(len(q)):
        old = s
        decayed = np.exp(g[i])[:, None] * old
        err = v[i] - decayed.T @ k[i]
        s = decayed + beta[i] * np.outer(k[i], err)
        out.append(s.T @ q[i])
        tape.append((old, decayed, err, s))
    return np.array(out), (q, k, v, beta, g, tape)


def delta_net_backward(cache, dy):
    """dS runs from the last token to the first: dS_t = q_t dy_t^T + G_{t+1}(I - beta k k^T) dS_{t+1}."""
    q, k, v, beta, g, tape = cache
    dq, dk, dv, db, dg = (np.zeros_like(a) for a in (q, k, v, beta, g))
    ds = np.zeros_like(tape[0][0])
    for i in reversed(range(len(q))):
        old, decayed, err, s = tape[i]
        dq[i] = s @ dy[i]
        ds = ds + np.outer(q[i], dy[i])
        u = ds.T @ k[i]                                      # the state's gradient read with the key
        dv[i], db[i] = beta[i] * u, u @ err
        dk[i] = beta[i] * (ds @ err - decayed @ u)
        ds = ds - beta[i] * np.outer(k[i], u)                # through decayed
        dg[i] = (ds * decayed).sum(1) if g.shape[1] > 1 else (ds * decayed).sum()
        ds = np.exp(g[i])[:, None] * ds
    return dq, dk, dv, db, dg


@pytest.mark.parametrize("channels", [1, 4], ids=["gated_delta_net", "kimi_delta_attention"])
def test_delta_nets_token_by_token(channels):
    t, d = 6, 4
    check(delta_net, delta_net_backward, (N(t, d), N(t, d), N(t, 3), sigmoid(N(t)), -0.1 * np.abs(N(t, channels))), 1e-5)


def chunk(q, k, v, beta, g, s0):
    """One chunk with a triangular solve in place of the loop. L = I + tril(beta K K^T decays, -1);  A = L^-1 beta (V - decayed K S0);
    o = Q S0 decays + (Q K^T decays, lower) A;  S1 = decayed S0 + (decayed K)^T A."""
    t = len(q)
    cum = np.cumsum(g[:, 0])
    pair = np.exp(cum[:, None] - cum)
    lower, strict = np.tril(np.ones((t, t))), np.tril(np.ones((t, t)), -1)
    kk, qk = k @ k.T, q @ k.T
    rhs = beta[:, None] * (v - np.exp(cum)[:, None] * (k @ s0))
    solve = np.eye(t) + beta[:, None] * kk * pair * strict
    a = np.linalg.solve(solve, rhs)
    o = np.exp(cum)[:, None] * (q @ s0) + (qk * pair * lower) @ a
    return o, np.exp(cum[-1]) * s0 + (np.exp(cum[-1] - cum)[:, None] * k).T @ a, (kk, qk, pair, lower, strict, solve, a)


def test_chunk_equals_the_loop_and_its_solve_has_a_full_second_gradient():
    """The engine's chunk operations give the loop's output. A X = B: dB = A^-T dX, one more solve; dA = -dB X^T, a full t x t product."""
    t, d = 5, 4
    q, k, v, beta, g, s0 = N(t, d), N(t, d), N(t, 3), sigmoid(N(t)), -0.1 * np.abs(N(t, 1)), np.zeros((d, 3))
    first, s1, _ = chunk(q[:3], k[:3], v[:3], beta[:3], g[:3], s0)
    second, _, _ = chunk(q[3:], k[3:], v[3:], beta[3:], g[3:], s1)
    np.testing.assert_allclose(np.concatenate([first, second]), delta_net(q, k, v, beta, g)[0], atol=1e-12)
    a = np.eye(t) + np.tril(N(t, t), -1)

    def backward(c, dy):
        db = np.linalg.solve(c[0].T, dy)
        return -db @ c[1].T, db
    check(lambda a, b: ((x := np.linalg.solve(a, b)), (a, x)), backward, (a, N(t, 3)))


def mamba2(x, b, c, a):
    """h_t = a_t h_{t-1} + b_t x_t^T;  y_t = h_t^T c_t.  One head: x [t, p], b and c [t, n], one decay a token."""
    h, out, tape = np.zeros((b.shape[1], x.shape[1])), [], []
    for i in range(len(x)):
        old = h
        h = a[i] * old + np.outer(b[i], x[i])
        out.append(h.T @ c[i])
        tape.append((old, h))
    return np.array(out), (x, b, c, a, tape)


def mamba2_backward(cache, dy):
    """dh_t = c_t dy_t^T + a_{t+1} dh_{t+1}: the state's gradient walks backward through time, one state in size."""
    x, b, c, a, tape = cache
    dx, db, dc, da = (np.zeros_like(v) for v in (x, b, c, a))
    dh = np.zeros_like(tape[0][0])
    for i in reversed(range(len(x))):
        old, h = tape[i]
        dc[i] = h @ dy[i]
        dh = dh + np.outer(c[i], dy[i])
        dx[i], db[i], da[i] = dh.T @ b[i], dh @ x[i], np.sum(dh * old)
        dh = a[i] * dh
    return dx, db, dc, da


def test_mamba2_through_time():
    t = 6
    check(mamba2, mamba2_backward, (N(t, 3), N(t, 4), N(t, 4), np.exp(-np.abs(N(t)))), 1e-5)


def test_mamba2_chunk_form():
    """y = (C B^T decays, lower) X inside a chunk, C h0 decays across it: the four products the engine charges."""
    t = 6
    x, b, c, a = N(t, 3), N(t, 4), N(t, 4), np.exp(-np.abs(N(t)))
    want = mamba2(x, b, c, a)[0]
    cum, h0, out = np.cumsum(np.log(a)), np.zeros((4, 3)), []
    for lo, hi in ((0, 3), (3, 6)):
        w = cum[lo:hi] - (cum[lo - 1] if lo else 0)
        kernel = np.tril((c[lo:hi] @ b[lo:hi].T) * np.exp(w[:, None] - w))          # ssm_chunk_gram, ssm_chunk_decay
        out.append(kernel @ x[lo:hi] + np.exp(w)[:, None] * (c[lo:hi] @ h0))         # ssm_chunk_mix, ssm_chunk_readout
        h0 = np.exp(w[-1]) * h0 + (np.exp(w[-1] - w)[:, None] * b[lo:hi]).T @ x[lo:hi]    # ssm_chunk_state
    np.testing.assert_allclose(np.concatenate(out), want, atol=1e-12)


# ---------------------------------------------------------------- experts, streams, loops

def test_experts_and_router():
    """Token i goes to its best experts with weights from the router. dW_e sums the tokens expert e served; the router learns through the
    weights of the chosen experts, not through the choice."""
    t, d, e, top = 6, 4, 5, 2
    chosen = np.argsort(-N(t, e), -1)[:, :top]
    rows = np.arange(t)[:, None]

    def forward(x, wr, w):                                   # one matrix an expert
        s = sigmoid(x @ wr)[rows, chosen]
        g = s / s.sum(-1, keepdims=True)
        y = np.einsum("td,tkdo->tko", x, w[chosen])
        return np.einsum("tk,tko->to", g, y), (x, wr, w, s, g, y)

    def backward(c, dy):
        x, wr, w, s, g, y = c
        dyk = g[..., None] * dy[:, None]                     # combine
        dg = np.einsum("tko,to->tk", y, dy)
        total = s.sum(-1, keepdims=True)
        ds = (dg - (dg * g).sum(-1, keepdims=True)) / total
        dl = np.zeros((t, e))
        dl[rows, chosen] = ds * s * (1 - s)
        dw = np.zeros_like(w)
        for i in range(t):
            for j, which in enumerate(chosen[i]):
                dw[which] += np.outer(x[i], dyk[i, j])
        return np.einsum("tko,tkdo->td", dyk, w[chosen]) + dl @ wr.T, x.T @ dl, dw
    check(forward, backward, (N(t, d), N(d, e), N(e, d, 3)))


def test_hyper_connections():
    """n streams X, a block input sum_s a_s X_s, and each stream plus its share of the block output. The weights come from the streams."""
    t, n, d = 4, 3, 5

    def forward(x, w):                                       # x [t, n, d]; the weights read the joined streams
        a = np.tanh(x.reshape(t, -1) @ w)
        return np.einsum("tn,tnd->td", a, x), (x, w, a)

    def backward(c, dy):
        x, w, a = c
        dm = np.einsum("tnd,td->tn", x, dy) * (1 - a * a)
        return np.einsum("tn,td->tnd", a, dy) + (dm @ w.T).reshape(x.shape), x.reshape(t, -1).T @ dm
    check(forward, backward, (N(t, n, d), N(n * d, n)))


def test_sinkhorn():
    """mHC's mixing matrix is made doubly stochastic by dividing rows, then columns, in turn. Each division's backward is one more."""
    def forward(m):
        p, tape = np.exp(m), []
        for i in range(6):
            axis = -1 - i % 2
            total = p.sum(axis, keepdims=True)
            p = p / total
            tape.append((axis, total, p))
        return p, (m, tape)

    def backward(c, dy):
        m, tape = c
        for axis, total, p in reversed(tape):
            dy = (dy - (dy * p).sum(axis, keepdims=True)) / total
        return (dy * np.exp(m),)
    y, _ = forward(N(3, 3))
    np.testing.assert_allclose(y.sum(-2), 1, atol=1e-2)
    check(forward, backward, (N(3, 3),))


def test_attention_residuals():
    """The input of a layer is a softmax average of the saved blocks H: every saved block gets a gradient from every later layer."""
    t, m, d = 4, 3, 5

    def forward(h, q):                                       # h [t, m, d], one learned query
        p = softmax(h @ q)
        return np.einsum("tm,tmd->td", p, h), (h, q, p)

    def backward(c, dy):
        h, q, p = c
        ds = softmax_backward(p, np.einsum("tmd,td->tm", h, dy))
        return np.einsum("tm,td->tmd", p, dy) + ds[..., None] * q, np.einsum("tm,tmd->d", ds, h)
    check(forward, backward, (N(t, m, d), N(d)))


def test_a_loop_sums_the_gradients_of_its_passes():
    """One stored matrix used twice: dW = X1^T dY1 + X2^T dY2, and both passes' inputs are kept."""
    def forward(x, w):
        a = np.tanh(x @ w)
        return np.tanh(a @ w), (x, w, a, np.tanh(a @ w))

    def backward(c, dy):
        x, w, a, y = c
        d2 = dy * (1 - y * y)
        d1 = (d2 @ w.T) * (1 - a * a)
        return d1 @ w.T, a.T @ d2 + x.T @ d1
    check(forward, backward, (N(5, 4), N(4, 4)))

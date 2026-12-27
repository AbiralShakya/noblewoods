"""docs/studies/recurrent_state.md: the three ways to write the update give one answer, the counts behind the equation, and the page's points."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro/recurrent_state"))
import recurrent_state_study as study  # noqa: E402


def inputs(steps, k, v, seed=0):
    r = np.random.default_rng(seed)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    return unit(r.normal(size=(steps, k))), unit(r.normal(size=(steps, k))), r.normal(size=(steps, v)), r.uniform(0.9, 1.0, steps), r.uniform(0.1, 0.9, steps)


def plain(q, k, v, a, b, S):
    """The equation: decay, read at k, write, read at q. S is rows by columns, one row a key element."""
    out = []
    for t in range(len(a)):
        S = a[t] * S
        S = S + np.outer(k[t], b[t] * (v[t] - k[t] @ S))
        out.append(q[t] @ S)
    return np.array(out), S


def scaled(q, k, v, a, b, S):
    """The decay is one number beside the state: S = c T. Three multiply-adds a cell."""
    out, T, c = [], S.copy(), 1.0
    for t in range(len(a)):
        c *= a[t]
        d = b[t] * (v[t] - c * (k[t] @ T))
        T += np.outer(k[t], d / c)
        out.append(c * (q[t] @ T))
    return np.array(out), c * T


def deferred(q, k, v, a, b, S, window):
    """T is read at k and q together, never rebuilt, and written once in ``window`` steps, as one product with ``window`` inputs."""
    out, T, c, keys, writes, reads, stores = [], S.copy(), S.dtype.type(1), [], [], 0, 0
    for t in range(len(a)):
        c *= a[t]
        at_k, at_q = np.stack([k[t], q[t]]) @ T
        reads += 1
        if keys:
            old = np.stack([k[t], q[t]]) @ np.array(keys).T @ np.array(writes)
            at_k, at_q = at_k + old[0], at_q + old[1]
        d = b[t] * (v[t] - c * at_k)
        out.append(c * at_q + (q[t] @ k[t]) * d)
        keys.append(k[t]); writes.append(d / c)
        if len(keys) == window:
            T = c * (T + np.array(keys).T @ np.array(writes))         # rescaled when written, so c starts again at one
            keys, writes, stores, c = [], [], stores + 1, S.dtype.type(1)
    return np.array(out), c * (T + (np.array(keys).T @ np.array(writes) if keys else 0)), reads, stores


@pytest.mark.parametrize("k,v", [(16, 16), (32, 8)])
def test_the_ways_to_write_the_update_agree(k, v):
    x, S = inputs(64, k, v), np.random.default_rng(1).normal(size=(k, v))
    y, end = plain(*x, S)
    for got, last in (scaled(*x, S), deferred(*x, S, 16)[:2]):
        np.testing.assert_allclose(got, y, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(last, end, rtol=1e-9, atol=1e-10)
    assert deferred(*x, S, 16)[2:] == (64, 4)            # read once a token, written once in 16


def test_the_deferred_write_is_as_exact_in_fp32():
    """1,024 tokens at the real size. Rescaling at each write keeps the decays' product in range; the error stays near the plain loop's."""
    x64 = inputs(1024, 128, 128)
    x, S = [z.astype(np.float32) for z in x64], np.zeros((128, 128), np.float32)
    right = plain(*[z.astype(np.float64) for z in x], S.astype(np.float64))[0]
    late = deferred(*x, S, 16)[0]
    assert late.dtype == np.float32
    assert np.abs(late - right).max() < 3 * np.abs(plain(*x, S)[0] - right).max() < 1e-4


def test_a_column_needs_no_other_column():
    x, S = inputs(20, 16, 12), np.random.default_rng(2).normal(size=(16, 12))
    whole = plain(*x, S)[0]
    q, k, v, a, b = x
    for j in range(12):
        np.testing.assert_allclose(plain(q, k, v[:, j:j + 1], a, b, S[:, j:j + 1])[0][:, 0], whole[:, j], rtol=1e-12)


def test_the_sizes_of_the_state():
    assert study.state_bytes("released") == 2 * study.MIB and study.state_bytes("wide") == 8 * study.MIB
    assert study.state_bytes("released", 16, 30) == 960 * study.MIB and 2 * study.state_bytes("wide", 16, 30) == 7.5 * 2**30
    assert study.state_bytes("wide_half") == study.state_bytes("heads64") == 4 * study.MIB


def test_the_equation_counts_what_the_engine_builds(tmp_path):
    """Lane operations a cell and the state's bytes in one pass, against the workload builder, for each variant."""
    from vlsr.run import make_scenario
    from workloads.builders import BuildOptions, build_workload
    from workloads.hf import load_config
    for name in study.VARIANTS:
        path = tmp_path / name / "config.json"
        path.parent.mkdir()
        path.write_text(json.dumps(study.config(name)))
        w = build_workload(load_config(str(path)), make_scenario("decode", 2, 1024, {}), BuildOptions(gdn_fused_decode=True))
        op = next(o for o in w.ops if o.name == "L0.state_fused")
        n = 2 * study.cells(name)
        assert (op.vector_ops["fma"] + op.vector_ops["mul"]) / n == pytest.approx(study.lane_ops(name), rel=0.03)
        assert sum(a.read_bytes + a.write_bytes for a in op.accesses if a.tensor.name.endswith("gdn_state")) == study.bytes_a_cell(name) * n


def test_the_mixers_count_what_the_equation_counts():
    import recurrent_state_mixers  # noqa: F401
    from workloads.open_mixer import count
    for name in ("released", "wide"):
        rows, cols, keys, heads = study.VARIANTS[name]
        size, n = dict(rows=rows, cols=cols, keys=keys, heads=heads), study.cells(name)
        around = count("gdn_written", how="scaled", **size)
        assert around.params["qkv"] + around.params["z"] + around.params["ab"] + around.params["out"] == study.projection_weights(name)
        lanes = {h: (lambda c: c.by_kind["fma"] + c.by_kind["mul"])(count("gdn_written", how=h, **size)) for h in ("fused", "scaled", "deferred", "deferred_arrays")}
        assert (lanes["fused"] - lanes["scaled"]) / n == pytest.approx(1, rel=0.01)
        assert (lanes["deferred"] - lanes["scaled"]) / n == pytest.approx(study.lane_ops(name, "deferred") - 3, abs=0.03)
        assert (lanes["deferred"] - lanes["deferred_arrays"]) / n == pytest.approx(1)
        kept = {h: count("gdn_written", how=h, **size).kept_bytes_moved for h in ("fused", "deferred")}
        assert (kept["fused"] - kept["deferred"]) / n == pytest.approx(8 - study.bytes_a_cell(name, "deferred"), abs=0.02)


def test_the_page_holds_its_points():
    import recurrent_state_tables as tables
    held = study.load()
    assert held and all("tokens_per_s" in p for p in held.values()), [k for k, p in held.items() if "tokens_per_s" not in p]
    assert tables.table(held) in tables.PAGE.read_text()


def test_two_points_still_come_out():
    held = study.load()
    for job in (dict(machine="split", variant="wide", users=16, how=True), dict(machine="h100", variant="wide", users=16, how=False)):
        assert study.price(job)["tokens_per_s"] == pytest.approx(held[study.key(job)]["tokens_per_s"], rel=1e-6)


def test_the_published_measurements():
    """vLLM's kernel on an H100: the gain of a deferred write within 7% from 32 users, the whole step's within 2 points, and the window of least bytes is the one they found best."""
    import recurrent_state_published as published
    held = {int(k): v for k, v in json.loads(published.HELD.read_text()).items()}
    for users in (32, 128, 256, 512):
        assert held[users]["speedup"] == pytest.approx(published.SPEEDUP[users], rel=0.07)
    for users, step in published.STEP.items():
        assert held[users]["step"] == pytest.approx(step, abs=0.025)
    assert held[1]["share_of_peak"] > 3 * published.SHARE_OF_PEAK[1]             # known miss: a small batch does not fill the memory's queue
    assert min(range(2, 65), key=published.bytes_with_half_pairs) == 16 == max(published.BEST_BUFFER, key=published.BEST_BUFFER.get)

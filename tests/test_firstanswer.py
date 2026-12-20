"""The per-op re-timing model: NNLS, exactness at anchors, recovery of a model in its own basis, hull test."""
import math

import numpy as np
import pytest

from noblewoods.firstanswer import Retimer, basis, energy_groups, leave_one_out, limit_groups, nnls


def test_nnls_matches_known_solution():
    A = np.array([[1, 0], [0, 1], [1, 1.0]]); x = np.array([2.0, 0.0])
    assert np.allclose(nnls(A, A @ x), x)
    assert (nnls(A, np.array([-1.0, -1.0, -2.0])) >= 0).all()


def _anchor(b, n):
    # two op types whose times lie in the basis; energy: one dynamic component and a static power of 10 W
    t1 = 2e-3 + 1e-4 * b
    t2 = 1e-6 * b * n / 1e4 + 5e-5 * math.sqrt(b)
    step = t1 + t2
    return {"batch": b, "context": n, "feasible": True, "step_time_s": step, "tokens_per_s": b / step,
            "by_op": {"matmul": {"time_s": t1}, "attention": {"time_s": t2}},
            "energy_j_per_token_by_component": {"memory:hbm": (1e-3 + 2e-5 * b) / b, "static": 10 * step / b},
            "energy_j_per_token": ((1e-3 + 2e-5 * b) + 10 * step) / b}


PTS = [(1, 1024), (1, 131072), (16, 131072), (256, 1024), (16, 8192), (4, 32768)]


def test_exact_at_anchors_and_recovers_in_basis_model():
    rt = Retimer([_anchor(*p) for p in PTS])
    for p in PTS:
        q = rt.predict(*p); a = _anchor(*p)
        assert q["tokens_per_s"] == pytest.approx(a["tokens_per_s"], rel=1e-9)
        assert q["energy_j_per_token"] == pytest.approx(a["energy_j_per_token"], rel=1e-9)
    for p in [(4, 1024), (64, 8192), (2, 4096)]:
        assert rt.predict(*p)["tokens_per_s"] == pytest.approx(_anchor(*p)["tokens_per_s"], rel=0.02)


def test_hull_and_extrapolation_flag():
    rt = Retimer([_anchor(*p) for p in PTS[:5]])
    assert rt.inside(16, 8192) and rt.inside(4, 8192)
    assert not rt.inside(1024, 1024) and not rt.inside(256, 131072)


def test_leave_one_out_reports_every_anchor():
    rows = leave_one_out([_anchor(*p) for p in PTS])
    assert len(rows) == len(PTS) and all("tok_s_err_pct" in r for r in rows)


def test_groups_sum_to_one():
    g = dict(energy_groups({"compute:mxu": 1, "memory:hbm": 2, "static:leak": 1, "weird": 0}))
    assert sum(g.values()) == pytest.approx(1.0)
    lim = dict(limit_groups({"compute:mxu": 3, "memory:hbm": 1, "min_kernel": 1}))
    assert lim["compute"] == pytest.approx(0.6) and lim["fixed per-kernel cost"] == pytest.approx(0.2)


def test_grid_and_anchors_clamped_to_model_context(tmp_path):
    import json
    from noblewoods.firstanswer import fit_to_model
    cfg = json.loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "tests/fixtures/hf_configs/qwen3_8b/config.json").read_text())
    p = tmp_path / "config.json"; p.write_text(json.dumps(cfg))
    cs, an = fit_to_model(p, (1024, 8192, 32768, 131072), ((1, 1024), (1, 131072), (16, 131072), (16, 8192)))
    m = cfg["max_position_embeddings"]
    assert cs == (1024, 8192, 32768, m) and (1, m) in an and (16, m) in an and all(n <= m for _, n in an)

"""Unit tests of the cross-kernel weight prefetch plan (noblewoods.weight_prefetch.plan)."""
import pytest
from noblewoods.weight_prefetch import plan, PrefetchConfig

SRC = ("memory:hbm", "link:bus")
KW = dict(source_keys=SRC, staging_key="memory:sram")


def run(d, t, B, W, gate, bw=1e12, cap=1e9):
    return plan(d, t, source_bytes=B, weight_bytes=W, gate=gate, staging_bw=bw, capacity=cap, **KW)


def test_vector_then_hbm_bound_matmul():
    # vector kernel 10 us with no HBM use, then a matmul whose 1 MB stream takes 10 us (100 GB/s) against
    # 4 us of compute: 6 us can hide, needing 0.6 MB, which the 10 us window at 100 GB/s covers.
    d = [10e-6, 10e-6]
    t = [{"compute:vpu": 10e-6}, {"compute:mxu": 4e-6, "memory:hbm": 10e-6, "link:bus": 8e-6}]
    nd, nt, p = run(d, t, [0, 1e6], [0, 1e6], [-1, -1])
    assert p.bytes_total == pytest.approx(0.6e6)
    assert nd[1] == pytest.approx(4e-6)          # floor: compute (the staged read, 0.6 us at 1 TB/s, is below it)
    assert nt[1]["memory:hbm"] == pytest.approx(4e-6)
    assert nd[0] == d[0]


def test_capacity_bounds_bytes():
    d = [10e-6, 10e-6]
    t = [{"compute:vpu": 10e-6}, {"compute:mxu": 1e-6, "memory:hbm": 10e-6}]
    nd, _, p = run(d, t, [0, 1e6], [0, 1e6], [-1, -1], cap=0.2e6)
    assert p.bytes_total == pytest.approx(0.2e6)
    assert nd[1] == pytest.approx(8e-6)


def test_window_bounds_bytes_and_hbm_busy_kernels_give_no_idle():
    # the window kernel uses HBM for 8 of its 10 us: 2 us idle -> 0.2 MB at 100 GB/s
    d = [10e-6, 10e-6]
    t = [{"compute:vpu": 10e-6, "memory:hbm": 8e-6}, {"compute:mxu": 1e-6, "memory:hbm": 10e-6}]
    nd, _, p = run(d, t, [1e6, 1e6], [0, 1e6], [-1, -1])
    assert p.bytes_total == pytest.approx(0.2e6)
    assert nd[1] == pytest.approx(8e-6)


def test_gather_gate_closes_window():
    # kernel 2 gathers rows chosen by kernel 1: the idle time of kernel 0 cannot be used
    d = [10e-6, 1e-6, 10e-6]
    t = [{"compute:vpu": 10e-6}, {"compute:vpu": 1e-6}, {"memory:hbm": 10e-6}]
    nd, _, p = run(d, t, [0, 0, 1e6], [0, 0, 1e6], [-1, -1, 1])
    assert p.bytes_total == pytest.approx(0.0)
    assert nd[2] == d[2]
    nd, _, p = run(d, t, [0, 0, 1e6], [0, 0, 1e6], [-1, -1, -1])
    assert p.bytes_total == pytest.approx(1e6 / 1.1)   # 10 us (1 - p/1 MB) = p / 1 TB/s


def test_non_weight_bytes_and_compute_bound_untouched():
    d = [10e-6, 10e-6, 10e-6]
    t = [{"compute:vpu": 10e-6}, {"memory:hbm": 10e-6}, {"compute:mxu": 10e-6, "memory:hbm": 5e-6}]
    nd, _, p = run(d, t, [0, 1e6, 1e6], [0, 0, 1e6], [-1, -1, -1])   # kernel 1 streams state, not weights
    assert p.bytes_total == 0 and nd == d


def test_windows_are_disjoint():
    # two targets share no idle time: the second's window starts after the first target
    d = [10e-6, 10e-6, 10e-6]
    t = [{"compute:vpu": 10e-6}, {"memory:hbm": 10e-6}, {"memory:hbm": 10e-6}]
    nd, _, p = run(d, t, [0, 1e6, 1e6], [0, 1e6, 1e6], [-1, -1, -1])
    assert len(p.targets) == 1 and p.targets[0]["index"] == 1 and p.bytes_total == pytest.approx(1e6 / 1.1)
    assert nd[2] == d[2]


def test_staging_port_floor():
    # a slow staging port (0.1 TB/s) makes reading 0.9 MB staged take 9 us: the kernel cannot drop below it
    d = [100e-6, 10e-6]
    t = [{"compute:vpu": 100e-6}, {"compute:mxu": 1e-6, "memory:hbm": 10e-6}]
    nd, _, p = run(d, t, [0, 1e6], [0, 1e6], [-1, -1], bw=0.1e12)
    assert p.bytes_total == pytest.approx(0.5e6) and nd[1] == pytest.approx(5e-6)   # 10(1-p/1MB) = p/0.1TB/s


def test_config_parse():
    assert PrefetchConfig.parse(None) is None and PrefetchConfig.parse(False) is None
    assert PrefetchConfig.parse(True).staging == "sram"
    assert PrefetchConfig.parse({"staging_bytes": 4e6}).staging_bytes == 4e6
    with pytest.raises(ValueError):
        PrefetchConfig.parse({"bogus": 1})


# Speculative gathers (docs/predictions/weight_prefetch_speculation.md, hand derivation in section 2).
# One vector kernel leaves the source path idle; the target gathers B = W = 1 MB, its source term is
# 10 us (100 GB/s), its other term 1 us; staging 1 TB/s; hit rate h = 0.5.

def _spec(idle_us, mode, h=0.5):
    d = [idle_us * 1e-6, 10e-6]
    t = [{"compute:vpu": idle_us * 1e-6}, {"compute:mxu": 1e-6, "memory:hbm": 10e-6}]
    return plan(d, t, source_bytes=[0, 1e6], weight_bytes=[0, 1e6], gate=[-1, -1], staging_bw=1e12,
                capacity=1e9, hit=[1.0, h], mode=mode, **KW)


def test_wasted_bytes_occupy_the_source_path():
    # 10 us idle at 100 GB/s carries f = 1 MB in total; only u = h f = 0.5 MB of it is useful (the old model
    # let the full 0.9 MB be useful and moved the 0.9 MB of waste for free). Target: 10 (1 - 0.5) = 5 us.
    for mode in ("overfetch", "demand"):
        nd, nt, p = _spec(10, mode)
        tg = p.targets[0]
        assert tg["fetched"] == pytest.approx(1e6) and tg["bytes"] == pytest.approx(0.5e6)
        assert tg["wasted"] == pytest.approx(0.5e6)
        assert nt[1]["memory:hbm"] == pytest.approx(5e-6) and nd[1] == pytest.approx(5e-6)


def test_overfetch_stages_everything_demand_exposes_misses():
    # 30 us idle carries 3 MB. Overfetch: useful needed 0.9 MB (down to the 1 us floor), fetched 1.8 MB,
    # wasted 0.9 MB = u (1 - h) / h, target 1 us. Demand: fetched <= W = 1 MB, useful 0.5 MB, the 0.5 MB of
    # misses stay on the target (5 us), wasted 0.5 MB = (1 - h) f.
    nd, _, p = _spec(30, "overfetch")
    tg = p.targets[0]
    assert tg["bytes"] == pytest.approx(0.9e6) and tg["fetched"] == pytest.approx(1.8e6)
    assert tg["wasted"] == pytest.approx(0.9e6) and nd[1] == pytest.approx(1e-6)
    nd, nt, p = _spec(30, "demand")
    tg = p.targets[0]
    assert tg["bytes"] == pytest.approx(0.5e6) and tg["fetched"] == pytest.approx(1e6)
    assert tg["wasted"] == pytest.approx(0.5e6)
    assert nt[1]["memory:hbm"] == pytest.approx(5e-6) and nd[1] == pytest.approx(5e-6)


def test_hit_rate_one_is_the_non_speculative_plan():
    for mode in ("overfetch", "demand"):
        a = _spec(30, mode, h=1.0)
        b = plan([30e-6, 10e-6], [{"compute:vpu": 30e-6}, {"compute:mxu": 1e-6, "memory:hbm": 10e-6}],
                 source_bytes=[0, 1e6], weight_bytes=[0, 1e6], gate=[-1, -1], staging_bw=1e12, capacity=1e9, **KW)
        assert a[0] == pytest.approx(b[0]) and a[2].bytes_total == pytest.approx(b[2].bytes_total)
        assert a[2].targets[0]["wasted"] == 0


def test_capacity_holds_fetched_bytes():
    # 0.4 MB of staging holds 0.4 MB fetched, of which 0.2 MB is useful at h = 0.5: target 10 (1 - 0.2) = 8 us
    d = [30e-6, 10e-6]
    t = [{"compute:vpu": 30e-6}, {"compute:mxu": 1e-6, "memory:hbm": 10e-6}]
    nd, _, p = plan(d, t, source_bytes=[0, 1e6], weight_bytes=[0, 1e6], gate=[-1, -1], staging_bw=1e12,
                    capacity=0.4e6, hit=[1.0, 0.5], **KW)
    assert p.fetched_total == pytest.approx(0.4e6) and p.bytes_total == pytest.approx(0.2e6)
    assert nd[1] == pytest.approx(8e-6)


def test_speculation_parse():
    assert PrefetchConfig.parse({"speculation": "demand"}).speculation == "demand"
    assert PrefetchConfig.parse({}).speculation == "overfetch"
    with pytest.raises(ValueError):
        PrefetchConfig.parse({"speculation": "magic"})

"""Clock-independent reuse of placed branch service and long cache keys."""

import pytest


def _placed_kernel():
    from noblewoods.evaluate import _Kernel
    from noblewoods.floorplan_traffic import panel_payloads
    from noblewoods.mappers.base import LevelTraffic
    from noblewoods.spec import hardware_from_dict
    from test_clock_domains import hardware

    raw = hardware()
    raw["clock_domains"] = {"mode": "shared"}
    raw["memory"][0].update(link="bank", io_included=False)
    raw["links"] = {"bank": {"kind": "wire_2d", "lanes": 8, "wires_per_bit": 1,
                             "lane_rate_gbps": 4.0, "activity": 0.5, "energy_pj_per_bit": 1.0}}
    hw = hardware_from_dict(raw)
    hw.meta["floorplan_branches"] = {"bank": [{"family": "wire", "bandwidth_bytes_per_s": 4e9, "latency_ns": 80.0}]}
    hw.meta["fabric"] = {"memory": {"scratch": {}},
                         "logic": {"array_count": 1, "ingress": {"peak_bytes_per_s": {"fp32": 16e9}}}}
    access = {"scratch": {"data": LevelTraffic(read_bytes=80)}}
    kernel = _Kernel("placed load", [], ("arithmetic",), False, access=access,
                     placed_panels=panel_payloads(hw, (((access, 1),),)), placed_wave_latency=True)
    return hw, kernel


def _trace_record(trace):
    return (trace.distance, frozenset(trace.events), frozenset(trace.unsupported), trace.reverse_distance,
            frozenset(trace.reverse_events), trace.side_sensitive, frozenset(trace.unrepresentable))


def test_traced_clock_trials_price_placed_service_at_every_clock(monkeypatch):
    import noblewoods.floorplan_traffic as traffic
    from noblewoods.backends.builtin import Fields
    from noblewoods.evaluate import _kernel_terms
    from noblewoods.marginal_trace import Trace

    hw, kernel = _placed_kernel()
    calls = []
    service = traffic.placed_link_service

    def counted(*args, **kwargs):
        # Count the kernel's own access record; per-level probes are always priced afresh.
        if args[1] is kernel.access:
            calls.append(args[1])
        return service(*args, **kwargs)

    monkeypatch.setattr(traffic, "placed_link_service", counted)
    clocks = (1.0, 0.5)

    def priced(memo):
        rows = []
        for clock in clocks:
            with Trace(clock, 1) as trace:
                elapsed, terms, _ = _kernel_terms(hw, kernel, trace.variable(clock, 1.0), False, Fields(),
                                                  placed_memo=memo)
            rows.append((float(elapsed), {name: float(value) for name, value in terms.items()},
                         _trace_record(trace)))
        return rows

    uncached = priced(None)
    assert len(calls) == len(clocks)
    calls.clear()
    memo = {}
    # Each traced clock records the comparisons inside placed service, so none is answered from the memo.
    assert priced(memo) == uncached
    assert len(calls) == len(clocks) and not memo

    # Untraced repricing at another clock reuses the clock-independent service and divides it by that clock.
    calls.clear()
    plain = [_kernel_terms(hw, kernel, clock, False, Fields(), placed_memo=memo) for clock in clocks]
    assert len(calls) == 1 and len(memo) == 1
    for (elapsed, terms, _), (traced_elapsed, traced_terms, _) in zip(plain, uncached):
        assert float(elapsed) == traced_elapsed
        assert {name: float(value) for name, value in terms.items()} == traced_terms
    assert plain[1][1]["link:bank"] == pytest.approx(2 * plain[0][1]["link:bank"])


def test_long_tuple_keys_match_fresh_keys_and_are_rebuilt_while_tracing():
    import noblewoods.marginal_trace as marginal
    from noblewoods.marginal_trace import Number, Trace, exact_key

    ledger = tuple((pc, 64 * pc, Number(2.0 * pc, 1.0, labels=frozenset({"bank"})), 0.0) for pc in range(100))
    fresh = (tuple, tuple(exact_key(item) for item in ledger))
    assert exact_key(ledger) == fresh
    assert exact_key(ledger) is exact_key(ledger)
    assert exact_key(tuple(ledger)) == fresh
    with Trace(1.0, 1):
        traced = exact_key(ledger)
    assert traced == fresh and traced is not exact_key(ledger)
    with pytest.raises(TypeError):
        exact_key(tuple([[]] * (marginal._LONG_TUPLE + 1)))

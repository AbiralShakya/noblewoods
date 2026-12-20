"""Unit tests of opt-in kernel concurrency (noblewoods.kernel_concurrency)."""
from types import SimpleNamespace as NS

import pytest

from noblewoods import evaluate as E
from noblewoods import kernel_concurrency as KC


def _op(name, reads=(), writes=()):
    acc = [NS(tensor=NS(name=t), read_bytes=1, write_bytes=0) for t in reads] + \
          [NS(tensor=NS(name=t), read_bytes=0, write_bytes=1) for t in writes]
    return NS(name=name, deps=(), kind="vector", accesses=acc)


WL = NS(ops=[_op("a", writes=["x"]), _op("b", reads=["w"], writes=["y"]), _op("c", reads=["x", "y"], writes=["z"]),
             _op("d")])


def test_dataflow_drops_program_order_but_keeps_hazards():
    KC._STATE.clear()
    serial = [d for d, _, _ in E._operation_dependencies(WL, False)]
    assert serial[1] == {0} and serial[2] == {0, 1}
    KC._STATE.update(KC.parse({"units": ["mxu", "vpu"]}))
    flow = [d for d, _, _ in E._operation_dependencies(WL, False)]
    KC._STATE.clear()
    assert flow[1] == set()                       # b reads only a weight: free to overlap a
    assert flow[2] == {0, 1}                      # c reads what a and b wrote
    assert flow[3] == {2}                         # d touches no tensor: keeps the program-order edge


def test_units_and_floor():
    c = KC.parse({"units": ["mxu", "vpu"], "shared_bandwidth": "floor"})
    KC._STATE.clear(); KC._STATE.update(c)
    assert KC.concurrent("mxu", "vpu") and not KC.concurrent("vpu", "vpu") and not KC.concurrent("mxu", "dma")
    fl = KC.shared_floor([{"memory:hbm": 1.0, "compute:mxu": 3.0, "link:bus": 0.5}, {"memory:hbm": 2.0}], ["memory:hbm"])
    assert fl == {"memory:hbm": 3.0, "link:bus": 0.5}
    KC._STATE.clear()
    for bad in ({"units": ["mxu"]}, {"units": ["mxu", "vpu"], "dependencies": "magic"},
                {"units": ["mxu", "vpu"], "shared_bandwidth": "share"}, {"units": ["a", "b"], "x": 1}):
        with pytest.raises(ValueError):
            KC.parse(bad)

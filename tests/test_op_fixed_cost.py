from types import SimpleNamespace as NS
import pytest
from noblewoods import op_fixed_cost as ofc


def test_issue_and_vector_fill():
    hw = NS(compute=[NS(name="mxu", freq_ghz=0.5, kind="systolic"), NS(name="vpu", freq_ghz=0.5, kind="vector")])
    ofc.configure(hw, {"issue": 4, "vector_fill": 4})
    assert ofc.seconds({"compute:mxu": 1e-6}) == pytest.approx(4 / 0.5e9)
    assert ofc.seconds({"compute:vpu:mul": 1e-6}) == pytest.approx(8 / 0.5e9)
    assert ofc.seconds({"memory:hbm": 1e-6}) == pytest.approx(4 / 0.5e9)
    ofc.configure(hw, None)
    assert not ofc.active() and ofc.seconds({"compute:mxu": 1.0}) == 0.0

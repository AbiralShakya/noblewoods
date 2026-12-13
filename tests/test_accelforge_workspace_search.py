import math

import pytest

from noblewoods.mappers.accelforge import _run_tree, accelforge_available
from noblewoods.mappers.base import EvaluationError
from test_design_accelforge import _actions, _evaluate, _hardware, _pin_to_external
from test_evaluate_helpers import gemm


pytestmark = pytest.mark.skipif(not accelforge_available(), reason="pinned AccelForge is unavailable")


@pytest.mark.parametrize("columns, free_bytes, panel_width", [(16, 32, 8), (16, 16, 4), (13, 24, 6)])
def test_workspace_budget_sizes_native_subfolds(columns, free_bytes, panel_width):
    op = gemm("projection", 1, columns, 32)
    hw = _hardware(shape=(16, 16), size=free_bytes)
    report = _evaluate(hw, [op], pin=_pin_to_external(op))
    result = report.ops[0]
    plan = result.tile_plans[op.name]
    panels = math.ceil(columns / panel_width)

    assert plan.tile == {"m": 1, "n": panel_width, "k": 16}
    assert plan.grid == {"g": 1, "m": 1, "n": panels}
    assert plan.waves == panels
    assert plan.reserved_bytes == {"sram": free_bytes}
    assert report.levels[0].reserved_scratch_bytes == free_bytes
    assert _actions(plan, "Mac", None, "compute") == op.flops / 2
    assert result.bytes_by_level == {"dram": 64 * panels + 66 * columns, "sram": 16 * columns}


@pytest.fixture
def native_spec():
    from accelforge.frontend.spec import Spec

    _run_tree.cache_clear()
    yield Spec
    _run_tree.cache_clear()


@pytest.mark.parametrize("failure", [
    "The mapping uses too many spatial instances for this panel",
    "Missing loop with shape 1 for rank variables {'n'} in Einsum Gemm",
])
def test_native_panel_rejection_preserves_other_candidates(monkeypatch, native_spec, failure):
    from accelforge.model.main import InvalidMappingError

    op = gemm("projection", 2, 16, 32)
    hw = _hardware(shape=(16, 16), size=64)
    evaluate_mapping = native_spec.evaluate_mapping
    visited = []

    def reject_eight_columns(spec):
        columns = spec.workload.iteration_space_shape["n"]
        visited.append(columns)
        if columns == "0 <= n < 8":
            raise InvalidMappingError(failure)
        return evaluate_mapping(spec)

    monkeypatch.setattr(native_spec, "evaluate_mapping", reject_eight_columns)
    plan = _evaluate(hw, [op], pin=_pin_to_external(op)).ops[0].tile_plans[op.name]
    assert visited == ["0 <= n < 8", "0 <= n < 16"]
    assert plan.tile == {"m": 1, "n": 16, "k": 16}
    assert _actions(plan, "Mac", None, "compute") == op.flops / 2


def test_native_panel_rejection_reports_search_coverage(monkeypatch, native_spec):
    from accelforge.model.main import InvalidMappingError

    op = gemm("projection", 1, 16, 32)
    hw = _hardware(shape=(16, 16), size=32)

    def reject_panel(spec):
        raise InvalidMappingError("Missing loop with shape 1")

    monkeypatch.setattr(native_spec, "evaluate_mapping", reject_panel)
    with pytest.raises(EvaluationError, match="bounded AccelForge panel search.*1×8 panel.*Missing loop") as exc:
        _evaluate(hw, [op], pin=_pin_to_external(op))
    assert type(exc.value) is EvaluationError
    assert isinstance(exc.value.__cause__.__cause__, InvalidMappingError)


def test_unexpected_native_failure_propagates(monkeypatch, native_spec):
    op = gemm("projection", 2, 16, 32)
    hw = _hardware(shape=(16, 16), size=64)
    failure = EvaluationError("unexpected backend failure")

    def fail_evaluation(spec):
        raise failure

    monkeypatch.setattr(native_spec, "evaluate_mapping", fail_evaluation)
    with pytest.raises(EvaluationError, match="unexpected backend failure") as exc:
        _evaluate(hw, [op], pin=_pin_to_external(op))
    assert exc.value is failure

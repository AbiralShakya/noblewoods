"""The HotSpot qualification budget is charged projected solver seconds, never elapsed time."""

import time
from collections import OrderedDict
from pathlib import Path

import pytest

from noblewoods.backends import hotspot as hs


def test_budget_charges_projected_seconds_and_names_the_solve_it_refuses():
    budget = hs.SolverBudget(180)
    cells = hs._SOLVER_MEASURED_CELLS
    assert hs.projected_solve_seconds(cells) == hs._SOLVER_MEASURED_SECONDS
    assert budget.charge(cells) == hs._SOLVER_MEASURED_SECONDS
    with pytest.raises(hs.HotSpotBudgetError, match=r"HotSpot: qualification budget exhausted: the next 241,664-cell "
                                                    r"solve is projected at 133 s and 47 s of projected solver time remain"):
        budget.charge(cells)
    assert (budget.solves, budget.charged_s) == (1, hs._SOLVER_MEASURED_SECONDS)


def test_child_budget_is_charged_to_its_parent_and_capped_by_it():
    parent = hs.SolverBudget(10)
    child = parent.child(100)
    quarter = hs._SOLVER_MEASURED_CELLS // 8
    cost = child.charge(quarter)
    assert parent.charged_s == child.charged_s == cost
    assert child.remaining_s == parent.remaining_s == 10 - cost
    with pytest.raises(hs.HotSpotBudgetError):
        while True:
            child.charge(quarter)
    assert parent.charged_s <= 10


def test_host_hang_guard_is_not_a_budget_verdict(tmp_path):
    solver = tmp_path / "solver.sh"
    solver.write_text("#!/bin/sh\nsleep 30\n")
    solver.chmod(0o755)
    files = {"stack.config": "-grid_rows 4\n-grid_cols 4\n", "layer00_die.flp": ""}
    with pytest.raises(hs.HotSpotHostTimeout, match="host hang guard after 0.2 seconds on a 48-cell mesh") as caught:
        hs._run_grid(solver, ["-steady_file", "out.steady"], files, tmp_path, 0.2)
    assert not isinstance(caught.value, hs.HotSpotRunError)
    # The default guard is far above the projected cost of any solve the cell cap admits.
    assert hs.hang_guard_seconds(350_000) > 10 * hs.projected_solve_seconds(350_000)


@pytest.mark.skipif(not hs.available(), reason="HotSpot executable is required")
@pytest.mark.usefixtures("hotspot_default", "compact_package_mesh")
def test_design_verdict_does_not_depend_on_elapsed_time(monkeypatch):
    """The same design on the same code gives the same thermal record when the clock races ahead."""
    import yaml

    from noblewoods.design import evaluate_config
    from test_dram_energy_paths import _reference_dram_circuit

    designs = Path(__file__).resolve().parents[1] / "examples/design"
    example = yaml.safe_load((designs / "causal_attention.yaml").read_text())
    example["workload"]["model"] = str(designs / example["workload"]["model"])
    # The thermal verdict needs complete die power. The preset leaves the HBM array rails and the
    # scale-out port idle unresolved, so one package carries a synthetic array circuit (DQ stays
    # priced by the preset's clocked coupon).
    circuit = {key: value for key, value in _reference_dram_circuit().items() if key != "dq"}
    example["hardware"] = {"extends": example["hardware"], "system": {"packages": 1, "between": None},
                           "asserted": {"memory.hbm.dram_circuit": {
                               "scope": "memory.hbm", "value": circuit,
                               "source": "Synthetic circuit fixture for thermal budget determinism."}}}

    def run():
        # Solve every grid afresh rather than answer from the process cache.
        monkeypatch.setattr(hs, "_grid_cache", OrderedDict())
        monkeypatch.setattr(hs, "_grid_cache_size", 0)
        result = evaluate_config(example)
        thermal = result["constraints"].get("thermal") or {}
        return (result["results"]["feasible"], result["results"]["tokens_per_s"], result["results"]["metrics_scope"],
                thermal.get("status"), thermal.get("margin_c"), thermal.get("operating_clock_factor"))

    steady = run()
    assert steady[0] is True and steady[2:4] == ("estimated", "within modeled junction limit")
    real = time.monotonic
    # Each clock read advances an hour, as on a node so loaded that every solve looks slow.
    skew = iter(range(1, 10**9))
    monkeypatch.setattr(time, "monotonic", lambda: real() + 3600 * next(skew))
    assert run() == steady


def test_host_kill_is_not_a_budget_verdict(tmp_path):
    # SIGKILL without SuperLU's allocation failure comes from outside the solver, e.g. a node memory limit.
    solver = tmp_path / "solver.sh"
    solver.write_text("#!/bin/sh\nkill -KILL $$\n")
    solver.chmod(0o755)
    files = {"stack.config": "-grid_rows 4\n-grid_cols 4\n", "layer00_die.flp": ""}
    with pytest.raises(hs.HotSpotHostTimeout, match=r"killed by the host \(signal 9\) on a 48-cell mesh") as caught:
        hs._run_grid(solver, ["-steady_file", "out.steady"], files, tmp_path, 30)
    assert not isinstance(caught.value, hs.HotSpotRunError)


@pytest.mark.skipif(not hs.available(), reason="HotSpot executable is required")
@pytest.mark.usefixtures("hotspot_default", "compact_package_mesh")
def test_assessment_results_do_not_depend_on_request_order(monkeypatch):
    """Power-only changes share one stack; each assessment answers from its own anchors and fields."""
    import json

    from noblewoods.design import _hardware, _load_design_hardware
    from noblewoods.thermal import PackageThermal

    root = Path(__file__).resolve().parents[1]
    hw = _load_design_hardware(_hardware("fabric_hbm", root))
    unit = f"compute:{hw.compute[0].name}"
    first, second = {unit: 30.0, f"static:{unit}": 4.0}, {unit: 55.0, f"static:{unit}": 7.0}

    def in_order(*maps):
        # Exact grids may be shared (they are exact); start each order from an empty grid cache.
        monkeypatch.setattr(hs, "_grid_cache", OrderedDict())
        monkeypatch.setattr(hs, "_grid_cache_size", 0)
        model = PackageThermal(hw, link_die_fraction=hw.meta["thermal_attribution"]["link_die_fraction"])
        return [json.dumps(model.assess(power), sort_keys=True, default=str) for power in maps]

    a_then_b = in_order(first, second)
    b_then_a = in_order(second, first)
    assert all(json.loads(row)["status"] for row in a_then_b)
    assert a_then_b == b_then_a[::-1]
    assert in_order(first, first) == [a_then_b[0]] * 2

"""Installed idle rank slots are charged by one rule, whichever thermal model the run selects."""
from pathlib import Path

import pytest
from conftest import SYNTHETIC_LINK_STANDBY_W_PER_LANE
from priced_inputs import priced

from noblewoods import backends
from noblewoods.design import evaluate_config
from noblewoods.spec import load_yaml

CAUSAL_ATTENTION = Path(__file__).resolve().parents[1] / "examples/design/causal_attention.yaml"


def _evaluate(monkeypatch, default_model, hotspot=None):
    monkeypatch.setattr(backends, "DEFAULT_THERMAL_MODEL", default_model)
    monkeypatch.setenv("NOBLEWOODS_DEFAULT_THERMAL_MODEL", default_model or "none")
    if hotspot is not None:
        monkeypatch.setenv("NOBLEWOODS_HOTSPOT", hotspot)
    config = load_yaml(CAUSAL_ATTENTION)
    config["workload"]["model"] = str(CAUSAL_ATTENTION.with_suffix(".json"))
    # The shipped preset leaves HBM array energy and 40GBASE-KR4 installed port idle unresolved.
    # Assert synthetic values through the general mechanism so the ledger is priced and labeled asserted.
    config["hardware"] = priced(config["hardware"])
    config["hardware"]["asserted"]["links.fabric_between.leakage_w_per_lane"] = {
        "scope": "links.fabric_between", "value": SYNTHETIC_LINK_STANDBY_W_PER_LANE,
        "source": "Synthetic scale-out port standby for installed idle accounting."}
    result = evaluate_config(config)
    return result["results"], result["constraints"]["thermal"]


def test_idle_slots_cost_the_same_without_hotspot_and_with_the_thermal_model_off(monkeypatch):
    missing, thermal_missing = _evaluate(monkeypatch, "hotspot", hotspot="/nonexistent")
    off, thermal_off = _evaluate(monkeypatch, None)
    idle_missing, idle_off = thermal_missing["installed_idle"], thermal_off["installed_idle"]
    assert idle_off["idle_rank_slots"] == idle_missing["idle_rank_slots"] > 0
    assert idle_off["installed_rank_slots"] == idle_off["idle_rank_slots"] + idle_off["mapped_ranks"]
    assert idle_off["energy_j"] > 0
    assert idle_off["energy_j"] == pytest.approx(idle_missing["energy_j"], rel=1e-12)
    assert off["tokens_per_j"] == pytest.approx(missing["tokens_per_j"], rel=1e-12)
    assert idle_off["energy_j"] == pytest.approx(idle_off["power_w"] * off["step_time_s"])


# The idle-slot pricing is not spatial: solve the real package on the compact mesh so the
# leakage balance finishes inside the assessment budget.
@pytest.mark.usefixtures("compact_package_mesh")
@pytest.mark.skipif(not backends.hotspot_installed(), reason="HotSpot is not installed")
def test_hotspot_prices_the_same_idle_slots_at_their_solved_temperature(monkeypatch):
    _, thermal_off = _evaluate(monkeypatch, None)
    hot, thermal = _evaluate(monkeypatch, "hotspot")
    idle_off, idle_hot = thermal_off["installed_idle"], thermal["installed_idle"]
    assert idle_hot["idle_rank_slots"] == idle_off["idle_rank_slots"] > 0
    assert thermal["leakage_feedback"]["status"] == "converged"
    # Premise: every idle slot is a rank of a package with no mapped rank, so each idle slot is
    # solved alike and the record's max_idle_static_w (static at the solved temperature plus the
    # idle rank's grid loss) is the static of every idle slot. This design has no supply grid,
    # so the solved grid standby term is zero.
    assert "power_delivery" not in thermal and not thermal.get("pdn_grid_loss")
    mapped = [row for row in thermal["package_occupancy"] if row["active_ranks_per_package"]]
    empty = [row for row in thermal["package_occupancy"] if not row["active_ranks_per_package"]]
    assert all(row["idle_w_per_package"] == 0 for row in mapped)
    assert sum(row["packages"] for row in empty) * thermal["package_ranks"] == idle_hot["idle_rank_slots"]
    assert idle_hot["power_w"] == pytest.approx(idle_hot["idle_rank_slots"] * thermal["max_idle_static_w"], rel=1e-12)
    assert idle_hot["energy_j"] == pytest.approx(idle_hot["power_w"] * hot["step_time_s"], rel=1e-12)
    assert thermal["energy_balance"]["installed_idle_j"] == pytest.approx(idle_hot["energy_j"], rel=1e-12)

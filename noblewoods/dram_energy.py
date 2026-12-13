"""Conditional DRAM core energy in the absence of qualifying rail data."""

from functools import lru_cache

from noblewoods.default_assumptions import use_default
from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml


@lru_cache
def budgets():
    return load_yaml(HW_DIR.parent / "memory" / "energy_budgets.yaml")


def core_budget(backend, timing, *, core_parallelism):
    """Price physical bursts, ACT/PRE pairs and average background per device."""
    records = budgets()
    scope = "memory.energy_budgets"
    core = records["core"]

    def value(record, group, field, unit):
        return use_default(f"{scope}.{group}.{field}", record[field], unit, record["source"],
                           relative_sensitivity=True, conditional=True)

    standby = records["standby"][backend]
    background_w = value(standby, f"standby.{backend}", "watts_per_instance", "W")
    org = timing["organization"]
    banks = org["pseudochannels_per_instance"] * org["banks_per_pseudochannel"] * core_parallelism
    refreshes_per_bank_per_ns = timing["refresh_rate_multiplier"] / timing["timings_ns"]["tREFI"]
    refresh_pj = value(core, "core", "refresh_pj_per_bank", "pJ/bank refresh")
    # Each bank is refreshed once in tREFI, regardless of how the commands
    # group the banks. A pJ/ns is a mW.
    refresh_w = refresh_pj * banks * refreshes_per_bank_per_ns * 1e-3
    return {
        "energy_pj_per_bit": value(core, "core", "read_pj_per_dq_bit", "pJ/physical DQ bit"),
        "write_energy_pj_per_bit": value(core, "core", "write_pj_per_dq_bit", "pJ/physical DQ bit"),
        "activation_energy_pj_per_page": value(core, "core", "activation_precharge_pj_per_page",
                                                "pJ/opened device page") * core_parallelism,
        "activation_page_bytes": org["page_bytes"],
        "leakage_w": background_w + refresh_w,
        "io_included": False,
    }, {
        "scope": "Conditional aggregate background and physical command budgets",
        "standby_w_per_instance": background_w, "refresh_w_per_instance": refresh_w,
        "refresh_rate_per_bank_per_ns": refreshes_per_bank_per_ns,
        "refresh_mode": timing["refresh_mode"], "refresh_energy_pj_per_bank": refresh_pj,
        "devices_per_logical_bank": core_parallelism,
        "source": core["source"] + " " + standby["source"],
    }

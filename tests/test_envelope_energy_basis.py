"""Capped presets charge their idle once, price their memory path, and keep compute inside the power limit.

A preset whose compute coefficients are a share of its module or card power limit takes that share after the
idle it charges and the memory traffic of a compute-bound GEMM, so a peak-rate GEMM fills the limit without
exceeding it. Every capped preset, whatever its compute basis, runs a full-bandwidth memory stream unthrottled,
charges its idle on it, and prices at least one memory tier on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_evaluate_helpers import H100_TEST_STAGING, gemm, wl_of  # noqa: E402

from noblewoods.evaluate import evaluate  # noqa: E402
from noblewoods.ir import Access, Op, Tensor  # noqa: E402
from noblewoods.run import load_hw, resolve_hardware_path  # noqa: E402

# Presets whose compute coefficients are the share of a power limit left after the charged idle and the memory
# traffic of a compute-bound GEMM.
ENVELOPE_SPLIT = ("nvidia_b200", "intel_gaudi3", "tenstorrent_blackhole_p150", "nvidia_h100_sxm")
# Presets with a power limit whose compute coefficients come from a calibrated or measured component source.
COMPONENT_MODEL = ("nvidia_a100_sxm4_80gb", "amd_mi300x")
CAPPED = ENVELOPE_SPLIT + COMPONENT_MODEL
# Presets whose measured per-operation energy exceeds the power limit at the modelled peak, so the evaluator
# clock-limits a peak-rate step, with the physical reason.
EXPECTED_THROTTLE = {
    "amd_mi300x": "SC25 socket-power logs show the matrix units at the 750 W cap with the clock at 1,975-2,023 MHz",
}
TOLERANCE = 1e-6
SIDE = 8192


def _hw(name, overrides=None, patch=()):
    patches = ([H100_TEST_STAGING] if name == "nvidia_h100_sxm" else []) + list(patch)
    return load_hw(name, overrides=overrides, patch=patches or None)


def _gemm_step(hw):
    return evaluate(hw, wl_of([gemm("g", SIDE, SIDE, SIDE)]), mapper="analytic")


def _read_stream(hw):
    n = 1 << 28
    x = Tensor("x", "activation", n * 2, "bf16", False)
    y = Tensor("y", "activation", 64, "bf16", False)
    op = Op("v", "vector", "decode", float(n), "bf16", (Access(x, x.bytes), Access(y, 0.0, y.bytes)),
            vector_ops={"add": n})
    return evaluate(hw, wl_of([op]), mapper="analytic")


def _watts(report, *prefixes):
    return sum(v for k, v in report.energy_by_component.items() if k.startswith(prefixes)) / report.step_time_s


def _charged_idle_w(hw):
    """The idle a preset charges: its package idle, or the component leakage it states instead."""
    if hw.package.static_power_w is not None:
        return hw.package.static_power_w
    return sum(unit.leakage_w for unit in hw.compute) + sum(level.leakage_w for level in hw.memory)


def _unit_peak_w(unit):
    """Highest dynamic power one unit draws at its own peak rate in any format or operation class."""
    peaks = [0.0]
    for fmt, energy in (unit.energy_pj_per_mac or {}).items():
        if energy is not None:
            peaks.append(energy * 1e-12 * unit.peak_macs_per_s(fmt))
    clock = unit.count * unit.freq_ghz * 1e9
    if unit.energy_pj_per_flop is not None and unit.flops_per_cycle:
        peaks.append(unit.energy_pj_per_flop * 1e-12 * clock * unit.flops_per_cycle)
    for op, energy in (unit.energy_pj_per_vector_op or {}).items():
        if energy is not None and op in unit.vector_rates:
            peaks.append(energy * 1e-12 * clock * unit.vector_rates[op])
    return max(peaks)


def _peak_compute_w(hw):
    """Highest dynamic power of any group of units that can run together, each at its own peak."""
    units = {unit.name: unit for unit in hw.compute}
    return max(sum(_unit_peak_w(units[name]) for name in {unit.name, *unit.concurrent_with}) for unit in hw.compute)


def _reference_fill(name):
    """Peak compute, charged idle and the uncapped GEMM's memory power, as a share of the limit."""
    hw = _hw(name)
    uncapped = _hw(name, patch=[{"package": {"power_limit_w": 1e9}}])
    memory_w = _watts(_gemm_step(uncapped), "memory:", "link:")
    return (_peak_compute_w(hw) + _charged_idle_w(hw) + memory_w) / hw.package.power_limit_w


def _memory(hw):
    return next(level for level in hw.memory if level.name in ("hbm", "hbm3", "gddr6"))


@pytest.mark.parametrize("name", CAPPED)
def test_peak_compute_idle_and_reference_memory_fit_the_limit(name):
    fill = _reference_fill(name)
    if name in EXPECTED_THROTTLE:
        # The measured per-operation energy exceeds the limit at the modelled peak; the evaluator clock-limits it.
        assert fill > 1
        return
    assert fill <= 1 + TOLERANCE
    if name in ENVELOPE_SPLIT:
        assert fill >= 0.99


@pytest.mark.parametrize("name", CAPPED)
def test_every_capped_preset_charges_its_idle_once(name):
    hw = _hw(name)
    assert _charged_idle_w(hw) > 0
    if hw.package.static_power_w is not None:
        # One package idle; no component leakage beside it.
        assert all(not unit.leakage_w for unit in hw.compute)
        assert all(not level.leakage_w for level in hw.memory)


@pytest.mark.parametrize("name", CAPPED)
def test_peak_rate_gemm_stays_inside_the_power_limit(name):
    hw = _hw(name)
    step = _gemm_step(hw)
    assert step.power_w <= hw.package.power_limit_w * (1 + TOLERANCE)
    assert bool(step.clock_limited_by) == (name in EXPECTED_THROTTLE)
    if name in EXPECTED_THROTTLE:
        # The clock limit holds the step exactly at the power limit.
        assert step.power_w == pytest.approx(hw.package.power_limit_w, rel=TOLERANCE)


@pytest.mark.parametrize("name", CAPPED)
def test_full_bandwidth_stream_charges_idle_and_memory_unthrottled(name):
    hw = _hw(name)
    stream = _read_stream(hw)
    level = _memory(hw)
    achieved = 2 * (1 << 28) / stream.step_time_s
    assert achieved >= 0.9 * level.bandwidth_bytes_per_s * (level.stream_efficiency or 1)
    assert not stream.clock_limited_by
    assert stream.power_w <= hw.package.power_limit_w
    assert _watts(stream, "static") >= _charged_idle_w(hw) * (1 - TOLERANCE)
    assert any(joules > 0 for key, joules in stream.energy_by_component.items() if key.startswith("memory:"))


@pytest.mark.parametrize("name", CAPPED)
def test_each_charged_tier_and_link_carries_energy_and_changes_the_result(name):
    hw = _hw(name)
    stream = _read_stream(hw)
    charged = {key.split(":", 1)[1]: key.split(":", 1)[0] for key, joules in stream.energy_by_component.items()
               if key.startswith(("memory:", "link:")) and joules > 0}
    assert any(section == "memory" for section in charged.values())
    for component, section in charged.items():
        field = f"{'memory' if section == 'memory' else 'links'}.{component}.energy_pj_per_bit"
        if section == "link":
            # A link's energy is bound to the product's published link scope, so it is not overridden here;
            # its charged share is part of the reported step energy.
            assert hw.links[component].energy_pj_per_bit > 0, field
            continue
        energy = next(level for level in hw.memory if level.name == component).energy_pj_per_bit
        assert energy > 0, field
        halved = _read_stream(_hw(name, {field: energy / 2}))
        assert sum(halved.energy_by_component.values()) < sum(stream.energy_by_component.values()), field


@pytest.mark.parametrize("name", ENVELOPE_SPLIT)
def test_no_tier_or_link_energy_is_counted_inside_and_outside_the_envelope(name):
    """A nonzero per-bit energy is on the subtracted GEMM memory path or stated as outside the compute share."""
    hw = _hw(name)
    reference = _gemm_step(_hw(name, patch=[{"package": {"power_limit_w": 1e9}}]))
    on_path = {key.split(":", 1)[1] for key, joules in reference.energy_by_component.items()
               if key.startswith(("memory:", "link:")) and joules > 0}
    raw = yaml.safe_load(Path(resolve_hardware_path(name)).read_text())
    records = {level["name"]: level for level in raw.get("memory", [])}
    records.update(raw.get("links", {}) or {})
    priced = {level.name: level.energy_pj_per_bit for level in hw.memory}
    priced.update({link: spec.energy_pj_per_bit for link, spec in hw.links.items()})
    for component, energy in priced.items():
        if not energy or component in on_path:
            continue
        evidence = (records.get(component, {}).get("evidence") or {}).get("energy_pj_per_bit")
        text = str(evidence)
        assert "outside" in text and "compute share" in text, component


def test_staged_bytes_are_charged_one_access_on_a_fill_tier():
    """A byte staged through a "fill" tier costs its fill only; the default charges the fill and the read."""
    import dataclasses

    hw = _hw("nvidia_a100_sxm4_80gb")
    l2 = next(level for level in hw.memory if level.name == "l2")
    assert l2.staging_access == "fill"
    both = dataclasses.replace(hw, memory=[dataclasses.replace(level, staging_access="fill_and_read")
                                           if level.name == "l2" else level for level in hw.memory])
    once, twice = _read_stream(hw), _read_stream(both)
    assert twice.energy_by_component["memory:l2"] == pytest.approx(2 * once.energy_by_component["memory:l2"], rel=1e-9)
    assert once.step_time_s == pytest.approx(twice.step_time_s, rel=1e-12)
    with pytest.raises(ValueError, match="staging_access"):
        _hw("nvidia_a100_sxm4_80gb", patch=[{"memory": [{"name": "l2", "staging_access": "twice"}]}])

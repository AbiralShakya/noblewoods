"""AccelForge joined-kernel service time (vlsr.evaluate.joined_service_time): each expected value is the hand
formula in docs/predictions/accelforge_overlap.md applied to the per-resource busy times of the nw45 Qwen3-8B decode
attention record (microseconds, one layer)."""
import pytest

from vlsr.evaluate import joined_service_time

US = 1e-6
ATTENTION = {"compute:vpu": 315.4 * US, "compute:mxu": 125.3 * US, "logic_ingress:mxu": 102.8 * US,
             "memory:local": 217.2 * US, "memory:sram": 0.1 * US, "memory:hbm": 145.6 * US,
             "link:hbm_attachment": 65.5 * US, "link:logic_controller_to_bank": 164.4 * US}
KW = dict(workspace="memory:local", matrix="compute:mxu", waves=16)


def test_one_wave_without_double_buffering_is_serial_as_today():
    # serial: compute + intake + the sum of transfers (the 925 us of the record, plus HBM and sram listed separately)
    assert joined_service_time("", ATTENTION, **KW) == pytest.approx(sum(ATTENTION.values()))


def test_staged_matrix_stage_then_vector_stage():
    # max(bus 164.4, HBM 145.6, intake 102.8, array 125.3, attachment 65.5, sram 0.1) + max(vector 315.4, local 217.2)
    assert joined_service_time("staged", ATTENTION, **KW) == pytest.approx(479.8 * US)


def test_two_waves_fit_prologue_busiest_epilogue():
    # first wave's stream 164.4/16 + busiest resource 315.4 + last wave's compute 315.4/16
    assert joined_service_time("pipelined", ATTENTION, **KW) == pytest.approx((164.4 / 16 + 315.4 + 315.4 / 16) * US)


def test_shared_port_adds_not_overlaps():
    # two accesses on the workspace port arrive already summed into one entry: 100 + 150 us on local is 250 us of
    # port time, which then bounds the vector stage above the 200 us of vector compute
    busy = {"compute:vpu": 200 * US, "compute:mxu": 50 * US, "memory:local": (100 + 150) * US, "memory:hbm": 80 * US}
    assert joined_service_time("staged", busy, **KW) == pytest.approx((80 + 250) * US)
